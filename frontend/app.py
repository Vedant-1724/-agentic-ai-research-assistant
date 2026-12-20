"""TechMentor local research workbench. Run from the repository root."""
from pathlib import Path
import sys

# Streamlit executes this script directly; ensure the shared API contracts resolve.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from frontend.api_client import ApiClient, ApiError, display_markdown, safe_source_url
from src.api.schemas import AskResponse, EvaluationResponse

st.set_page_config(page_title="TechMentor · Research workspace", page_icon="🔎", layout="wide",
                   initial_sidebar_state="expanded")

# Only fixed CSS is injected. Model and tool text is always rendered separately.
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background:#f6f8fc;}
[data-testid="stMainBlockContainer"] {max-width:1280px;padding-top:2.1rem;padding-bottom:3rem;}
[data-testid="stSidebar"] {border-right:1px solid #e2e8f0;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:14px;background:#fff;}
[data-testid="stMetricValue"] {font-weight:650;font-variant-numeric:tabular-nums;}
h1 {letter-spacing:-0.045em;} h2,h3 {letter-spacing:-0.025em;}
.stTabs [data-baseweb="tab-list"] {gap:1.5rem;}
.stTabs [data-baseweb="tab"] {font-weight:600;padding-bottom:0.8rem;}
[data-testid="stText"] {white-space:pre-wrap;overflow-wrap:anywhere;}
</style>
""", unsafe_allow_html=True)

TOOL_LABELS = {"retrieve_documents": "Knowledge retrieval", "calculator": "Calculator",
               "web_search": "Web search", "unsupported": "Unsupported tool"}
STATUS_LABELS = {"completed": "Completed", "partial": "Partial answer",
                 "failed": "Failed", "budget_exhausted": "Budget exhausted"}
EXAMPLES = {
    "Retrieve + calculate": "Using our local technical notes, retrieve the F1 score formula and calculate it for precision 0.80 and recall 0.60. Cite the supporting note.",
    "Search + calculate": "Find an authoritative source for the speed of light in vacuum in metres per second, then calculate the distance light travels in 2 seconds. Cite the source.",
    "Calculator": "Calculate (1250 * 1.18) + 75. Explain the result.",
    "Evidence not found": "Use local technical notes to identify the serial number of the blue telescope in my office. If evidence is missing, say so."
}


def refresh_health(client):
    try:
        client.health()
        st.session_state.backend_online = True
        st.session_state.health_error = None
    except ApiError as exc:
        st.session_state.backend_online = False
        st.session_state.health_error = str(exc)


def refresh_evaluation(client):
    try:
        st.session_state.evaluation = client.evaluation().model_dump()
        st.session_state.evaluation_error = None
    except ApiError as exc:
        st.session_state.evaluation = None
        st.session_state.evaluation_error = str(exc)


def render_result(result: AskResponse):
    left, right = st.columns([1.85, 1.0], gap="large")
    with left:
        with st.container(border=True):
            st.subheader("Answer")
            if result.status == "completed":
                st.success(STATUS_LABELS[result.status])
            elif result.status == "partial":
                st.warning(STATUS_LABELS[result.status])
            else:
                st.error(STATUS_LABELS[result.status])
            if result.error:
                st.caption(display_markdown(result.error.code))
                st.warning(display_markdown(result.error.message))
            if result.answer:
                st.markdown(display_markdown(result.answer), unsafe_allow_html=False)
            else:
                st.info("No usable answer was returned for this run.")
        with st.container(border=True):
            st.subheader("Sources")
            if not result.sources:
                st.caption("No sources were cited. Pure calculations may not require citations.")
            for i, source in enumerate(result.sources, 1):
                st.markdown(f"**{i}. {display_markdown(source.title)}**")
                role = ("Local note · further reading" if source.source_url_role == "further_reading"
                        else "Web · retrieved source")
                st.caption(role)
                st.code(source.citation_id, language=None)
                url = safe_source_url(source.source_url)
                if url:
                    st.link_button(f"Open source {i}", url)
                else:
                    st.caption("No safe link is available.")
                if i < len(result.sources):
                    st.divider()
    with right:
        with st.container(border=True):
            st.subheader("Run details")
            first, second = st.columns(2)
            first.metric("Elapsed time", f"{result.elapsed_seconds:.2f} s")
            second.metric("Tool actions", len(result.actions))
            st.caption(f"Model: {display_markdown(result.model_id)}")
            st.caption(f"Prompt: {result.prompt_variant.title()}")
            st.caption("Run ID")
            st.code(result.run_id, language=None)
            st.caption(f"Model steps: {result.budget.steps_used} / {result.budget.max_steps}")
            st.progress(result.budget.steps_used / result.budget.max_steps)
            st.caption(f"Tool calls: {result.budget.tool_calls_used} / {result.budget.max_tool_calls}")
            st.progress(result.budget.tool_calls_used / result.budget.max_tool_calls)
            st.metric("Reported tokens", f"{result.token_usage.total_tokens:,}")
            st.caption("Provider-reported total; zero can also mean usage was unavailable.")
        with st.container(border=True):
            st.subheader("Tool actions")
            if not result.actions:
                st.caption("No tool actions were recorded.")
            for index, action in enumerate(result.actions, 1):
                name = TOOL_LABELS[action.tool_name]
                with st.expander(f"{index}. Step {action.step} · {name} · {action.status.title()}",
                                 expanded=index == 1):
                    st.markdown(display_markdown(action.purpose))
                    if action.arguments:
                        st.json(action.arguments, expanded=False)
                    if action.result is not None:
                        st.metric("Result", str(action.result))
                    if action.result_count is not None:
                        st.metric("Results retrieved", action.result_count)
                    st.caption(f"Tool elapsed: {action.elapsed_seconds:.3f} s")
            st.caption("Actions are observable tool events, not hidden model reasoning.")


def render_evaluation(report: EvaluationResponse):
    with st.container(border=True):
        st.subheader("Final benchmark results")
        cols = st.columns(3)
        cols[0].metric("Baseline pass rate", f"{report.baseline.pass_rate_percent:g}%")
        cols[1].metric("Customised pass rate", f"{report.customised.pass_rate_percent:g}%")
        difference = report.customised.pass_rate_percent - report.baseline.pass_rate_percent
        cols[2].metric("Observed difference", f"{difference:+.2f} pp")
        for name, score in [("Baseline", report.baseline), ("Customised", report.customised)]:
            st.markdown(f"**{name}** · {score.passed}/{score.planned} passed")
            st.progress(score.pass_rate_percent / 100)
        st.table([{"Prompt": "Baseline", "Planned": report.baseline.planned,
                   "Passed": report.baseline.passed, "Failed": report.baseline.failed,
                   "Provider failures": report.baseline.model_failure_count},
                  {"Prompt": "Customised", "Planned": report.customised.planned,
                   "Passed": report.customised.passed, "Failed": report.customised.failed,
                   "Provider failures": report.customised.model_failure_count}])
        st.caption(f"Benchmark: {report.benchmark_id} · {report.review_method}")
    st.info("Both runs used the real model and frozen web fixtures. Different request pacing and provider failures "
            "confound the comparison; the observed difference is not proof of a prompt-only improvement.")
    st.caption("The reports are read from the backend. No evaluation or model call is triggered here.")


client = ApiClient()
if "backend_online" not in st.session_state:
    refresh_health(client)
if "evaluation" not in st.session_state:
    refresh_evaluation(client)
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
    st.session_state.request_error = None

with st.sidebar:
    st.title("TechMentor")
    st.caption("Local research assistant")
    if st.button("Check backend", key="check_backend", use_container_width=True):
        refresh_health(client)
    if st.session_state.backend_online:
        st.success("Backend reachable")
    else:
        st.error("Backend offline")
        st.caption(st.session_state.health_error)
    st.caption("Process liveness only; provider quota and credentials are not checked.")
    st.divider()
    st.radio("Prompt strategy", ["customised", "baseline"], key="prompt_variant",
             format_func=lambda value: {"customised": "Customised · TechMentor", "baseline": "Baseline"}[value],
             help="The same underlying tools and execution budget are used by both strategies.")
    st.divider()
    st.markdown("**Available tools**")
    st.caption("Knowledge retrieval · Web search · Calculator")
    st.caption("Runs are independent. Avoid submitting confidential information; local traces may record inputs.")

st.title("Research workspace")
st.caption("Ask a technical question, let the agent select and sequence its tools, then inspect the answer and sources.")
workspace, evaluation = st.tabs(["Research", "Evaluation"])

with workspace:
    with st.container(border=True):
        sample_col, button_col = st.columns([3, 1], gap="small")
        with sample_col:
            st.selectbox("Example task", list(EXAMPLES), key="example_task")
        with button_col:
            st.write("")
            if st.button("Use example", key="use_example", use_container_width=True):
                st.session_state.query = EXAMPLES[st.session_state.example_task]
        with st.form("research_form", clear_on_submit=False):
            question = st.text_area("Your question", key="query", max_chars=8000, height=155,
                                    placeholder="Ask for a technical explanation, research with sources, or a calculation…")
            submitted = st.form_submit_button("Run agent", type="primary", use_container_width=True)
        if submitted:
            st.session_state.latest_result = None
            st.session_state.request_error = None
            try:
                with st.spinner("Agent is running. Retrieval and provider requests can take several minutes."):
                    result = client.ask(question, st.session_state.prompt_variant)
                st.session_state.latest_result = result.model_dump()
            except ApiError as exc:
                st.session_state.request_error = str(exc)
    if st.session_state.request_error:
        st.error(st.session_state.request_error)
    if st.session_state.latest_result:
        render_result(AskResponse.model_validate(st.session_state.latest_result))
    elif not st.session_state.request_error:
        st.info("Submit a task to see its answer, evidence, tool actions and execution metrics.")

with evaluation:
    if st.button("Refresh evaluation", key="refresh_evaluation"):
        refresh_evaluation(client)
    if st.session_state.evaluation_error:
        st.warning(st.session_state.evaluation_error)
    elif st.session_state.evaluation:
        render_evaluation(EvaluationResponse.model_validate(st.session_state.evaluation))
