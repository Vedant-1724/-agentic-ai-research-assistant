
"""Live integration tests for the Gemini API."""

import json

import pytest

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from langchain_core.tools import tool

from src.llm import (
    get_llm,
    invoke_llm,
    extract_text,
    get_token_usage,
)


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return the result."""

    return a * b


@pytest.mark.live
@pytest.mark.integration
def test_gemini_connectivity():
    """Verify actual Gemini API connectivity."""

    response = invoke_llm(
        "Reply with exactly: GEMINI_CONNECTION_OK"
    )

    text = extract_text(response)

    print("\nResponse:", text)
    print("Token usage:", get_token_usage(response))

    assert "GEMINI_CONNECTION_OK" in text


@pytest.mark.live
@pytest.mark.integration
def test_gemini_system_message():
    """Verify that the model accepts system instructions."""

    messages = [
        SystemMessage(
            content=(
                "You are a test assistant. "
                "Respond only with SYSTEM_MESSAGE_OK."
            )
        ),
        HumanMessage(
            content="Please introduce yourself."
        ),
    ]

    response = invoke_llm(messages)

    text = extract_text(response)

    print("\nResponse:", text)

    assert "SYSTEM_MESSAGE_OK" in text


@pytest.mark.live
@pytest.mark.integration
def test_gemini_tool_calling_round_trip():
    """Verify tool selection, execution and final response."""

    model = get_llm()

    model_with_tools = model.bind_tools(
        [multiply]
    )

    messages = [
        SystemMessage(
            content=(
                "You must use the multiply tool "
                "for multiplication. "
                "After receiving the tool result, "
                "provide the final numerical answer."
            )
        ),
        HumanMessage(
            content=(
                "Use the multiply tool to calculate "
                "17 multiplied by 23."
            )
        ),
    ]

    first_response = invoke_llm(
        messages,
        model=model_with_tools,
    )

    assert first_response.tool_calls
    assert not first_response.invalid_tool_calls

    assert len(first_response.tool_calls) == 1

    tool_call = first_response.tool_calls[0]

    assert tool_call["name"] == "multiply"

    assert sorted(
        tool_call["args"].values()
    ) == [17, 23]

    assert tool_call["id"]

    print("\nTool:", tool_call["name"])
    print("Arguments:", tool_call["args"])
    print("Tool call ID:", tool_call["id"])

    result = multiply.invoke(tool_call["args"])

    assert result == 391

    print("Tool output:", result)

    messages.append(first_response)

    messages.append(
        ToolMessage(
            content=json.dumps(
                {"result": result}
            ),
            name=tool_call["name"],
            tool_call_id=tool_call["id"],
        )
    )

    final_response = invoke_llm(
        messages,
        model=model_with_tools,
    )

    final_text = extract_text(final_response)

    print("Final response:", final_text)

    assert not final_response.tool_calls
    assert "391" in final_text
