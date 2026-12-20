"""Streamlit AppTest acceptance with injected HTTP results; no provider calls."""
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from frontend.api_client import ApiClient, ApiError
from src.api.schemas import AskResponse, EvaluationResponse, HealthResponse

ROOT = Path(__file__).resolve().parents[1]


MATH_FIXTURE = r"$$\text{F1} = \frac{2\times0.80\times0.60}{0.80+0.60}\approx0.6857$$"


def fixture():
    return AskResponse.model_validate({
        "run_id": "a"*32, "model_id": "offline-ui-fixture", "prompt_variant": "customised",
        "status": "completed", "answer": "UI fixture answer: 42. [KB:fixture]\n\n" + MATH_FIXTURE,
        "sources": [{"citation_id":"KB:fixture", "title":"Fixture note", "source_type":"curated_note",
                     "source_url":"https://example.com/reference", "source_url_role":"further_reading"}],
        "actions": [{"tool_name":"retrieve_documents","step":1,"status":"success",
                     "purpose":"Retrieve the relevant note.","arguments":{"query":"fixture"},
                     "result_count":1,"result":None,"elapsed_seconds":0.05},
                    {"tool_name":"calculator","step":2,"status":"success",
                     "purpose":"Calculate the requested value.","arguments":{"expression":"6*7"},
                     "result_count":None,"result":42,"elapsed_seconds":0.01}],
        "budget":{"max_steps":10,"max_tool_calls":15,"steps_used":3,"tool_calls_used":2},
        "token_usage":{"input_tokens":10,"output_tokens":10,"total_tokens":20},
        "error":None,"elapsed_seconds":0.1,
    })


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print("PASS |",message,flush=True)


def submit(app, question):
    app.text_area(key="query").set_value(question)
    next(button for button in app.button if button.label=="Run agent").click()
    return app.run()


def main():
    report=EvaluationResponse.model_validate({
        "benchmark_id":"techmentor-benchmark-v1","mode":"live_model_frozen_web",
        "baseline":{"planned":30,"passed":21,"failed":9,"pass_rate_percent":70.0,"model_failure_count":4},
        "customised":{"planned":30,"passed":27,"failed":3,"pass_rate_percent":90.0,"model_failure_count":0}
    })
    print("Stage 19 UI acceptance: injected fixtures only (not live evaluation).")
    with patch.object(ApiClient,"health",return_value=HealthResponse()), \
         patch.object(ApiClient,"evaluation",return_value=report), \
         patch.object(ApiClient,"ask",side_effect=[fixture(),ApiError("Controlled connection failure.")]) as ask:
        app=AppTest.from_file(str(ROOT/"frontend/app.py"),default_timeout=30).run()
        check(not app.exception,"initial Streamlit render")
        metrics={m.label:m.value for m in app.metric}
        check(metrics.get("Baseline pass rate")=="70%" and metrics.get("Customised pass rate")=="90%",
              "evaluation scores displayed")
        check(ask.call_count==0,"no model request on initial render")
        app=submit(app,"fixture question")
        check(not app.exception,"successful request render")
        check(any("UI fixture answer: 42" in m.value for m in app.markdown),"answer displayed")
        check(any(MATH_FIXTURE in m.value for m in app.markdown),"LaTeX command sequence reaches renderer intact")
        check(app.session_state["latest_result"]["sources"][0]["citation_id"]=="KB:fixture",
              "source state retained")
        check(len(app.session_state["latest_result"]["actions"])==2
              and any("Knowledge retrieval" in x.label for x in app.expander)
              and any("Calculator" in x.label for x in app.expander),"ordered actions displayed")
        check(ask.call_count==1,"one request for one submission")
        app=app.run()
        check(not app.exception and ask.call_count==1,"rerun does not resubmit")
        app=submit(app,"another question")
        check(not app.exception,"error state rendered safely")
        check(any("Controlled connection failure." in e.value for e in app.error),
              "connection failure displayed")
        check(app.session_state["latest_result"] is None and ask.call_count==2,
              "failed request does not display stale answer or retry")
    print("STAGE 19 STREAMLIT UI ACCEPTANCE PASSED")


if __name__ == "__main__":
    main()
