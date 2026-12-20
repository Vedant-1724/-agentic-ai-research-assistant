"""Public Python entry point for baseline and customised agent runs."""
from pathlib import Path
from typing import Any

from src.agent.execution import PURPOSES
from src.agent.graph import BASELINE_PROMPT, build_graph
from src.prompts.variants import prompt_metadata, select_prompt
from src.agent.schemas import AgentError, AgentInput, AgentResponse
from src.agent.state import build_response, initialize_state
from src.observability.tracer import RunTrace, classify_error, configured_secrets


def get_tools() -> dict[str, Any]:
    from src.tools.calculator import calculator
    from src.tools.web_search import web_search
    from src.tools.retriever import retrieve_documents
    return {tool.name: tool for tool in (calculator, web_search, retrieve_documents)}


def run_agent(request: AgentInput, *, settings: Any = None, model: Any = None,
              tools: dict[str, Any] | None = None, trace_dir: Path | str | None = None,
              trace_enabled: bool = True, trace_inputs: bool = True) -> AgentResponse:
    """Run one isolated request; injected model/tools are intended for offline tests.

    By default traces are stored under settings.logs_dir/traces. Test settings
    without a logs_dir do not write files unless trace_dir is explicitly supplied.
    """
    if not isinstance(request, AgentInput):
        raise TypeError("Expected validated AgentInput.")
    system_prompt = select_prompt(request.prompt_variant, baseline_prompt=BASELINE_PROMPT)
    if settings is None:
        from src.config import get_settings
        settings = get_settings()
    state = initialize_state(request, settings=settings)
    logs_dir = getattr(settings, "logs_dir", None)
    directory = trace_dir if trace_dir is not None else (
        Path(logs_dir) / "traces" if logs_dir is not None else None)
    trace = RunTrace(directory if trace_enabled else None, state["run_id"],
                     secrets=configured_secrets(settings) if trace_enabled and directory is not None else (),
                     include_inputs=trace_inputs)
    trace.emit("run_started", model_id=state["model_id"],
               model_mode="configured" if model is None else "injected",
               tool_mode="configured" if tools is None else "injected",
               prompt=prompt_metadata(request.prompt_variant, baseline_prompt=BASELINE_PROMPT),
               budget=state["budget"].model_dump(), inputs_included=trace_inputs)
    try:
        registry = get_tools() if tools is None else dict(tools)
        if not registry or not set(registry) <= set(PURPOSES):
            raise ValueError("Invalid tool registry.")
        try:
            if model is None:
                from src.llm import create_llm
                model = create_llm(settings)
            bound = model.bind_tools(list(registry.values()))
        except Exception as exc:
            trace.emit("model_binding_failed", error=classify_error(exc))
            state.update(status="failed", error=AgentError(code="MODEL_BINDING",
                         message="Could not initialise or bind the model."))
            response = build_response(state)
        else:
            graph = build_graph(bound, registry, system_prompt=system_prompt, trace=trace)
            # Logical budget is authoritative; superstep cap is a secondary guard.
            result = graph.invoke(state, config={"recursion_limit": 2 * state["budget"].max_steps + 5})
            response = build_response(result)
    except Exception as exc:
        trace.emit("run_aborted", error=classify_error(exc))
        raise
    trace.finish(response)
    return response
