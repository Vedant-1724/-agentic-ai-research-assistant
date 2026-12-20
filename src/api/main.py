"""Local, single-worker FastAPI service around the frozen agent."""
import logging
from pathlib import Path
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.agent.schemas import AgentInput
from src.api.schemas import AskRequest, AskResponse, EvaluationResponse, HealthResponse
from src.api.service import ROOT, Executor, configured_execute, load_public_evaluation, public_response

logger = logging.getLogger(__name__)


def create_app(executor: Executor | None = None, *, evaluation_dir: Path | None = None) -> FastAPI:
    """Factory supports offline dependency injection; the default calls the real runner."""
    execute = configured_execute if executor is None else executor
    results_dir = ROOT / "artifacts/evaluation_results" if evaluation_dir is None else evaluation_dir
    gate = Lock()
    app = FastAPI(title="TechMentor API", version="1.0.0",
                  description="Local technical research and analysis agent. One active run at a time.")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _exc: RequestValidationError):
        # Pydantic's default errors may embed the submitted (possibly sensitive) input.
        return JSONResponse(status_code=422,
                            content={"detail": "Invalid request. Supply a nonempty query of at most 8000 characters and a supported prompt_variant."})

    @app.get("/health", response_model=HealthResponse)
    def health():
        # Process liveness only; does not check credentials, index or upstream quota.
        return HealthResponse()

    @app.get("/api/v1/evaluation", response_model=EvaluationResponse)
    def evaluation():
        try:
            return load_public_evaluation(results_dir)
        except (OSError, ValueError, KeyError, TypeError):
            raise HTTPException(status_code=503, detail="Final evaluation reports are unavailable.") from None

    @app.post("/api/v1/ask", response_model=AskResponse)
    def ask(body: AskRequest):
        if not gate.acquire(blocking=False):
            raise HTTPException(status_code=503, detail="Agent is busy. Try again after the active run finishes.",
                                headers={"Retry-After": "10"})
        started = perf_counter()
        try:
            result, secrets = execute(AgentInput(query=body.query, prompt_variant=body.prompt_variant))
            if result.prompt_variant != body.prompt_variant:
                raise ValueError("Unexpected prompt variant.")
            return public_response(result, secrets, perf_counter() - started)
        except Exception:
            # Avoid leaking paths, exception bodies, inputs or provider payloads.
            logger.error("Agent request failed before a public result could be returned.")
            raise HTTPException(status_code=500, detail="Agent request failed. See private local logs.") from None
        finally:
            gate.release()

    return app


app = create_app()
