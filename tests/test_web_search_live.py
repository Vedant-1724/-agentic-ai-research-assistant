
"""Live integration test for the Tavily search API."""

from time import perf_counter

import pytest

from src.tools.web_search import web_search


@pytest.mark.live
@pytest.mark.integration
def test_tavily_live_search():
    """Verify real Tavily search and source processing."""

    start = perf_counter()

    result = web_search.invoke({
        "query": (
            "Python official documentation "
            "programming language tutorial"
        ),
        "max_results": 3,
    })

    elapsed = perf_counter() - start

    assert result["status"] == "success", (
        result.get("error", "Unknown search error")
    )

    assert 1 <= result["result_count"] <= 3

    assert result["result_count"] == len(
        result["results"]
    )

    print("\n===== TAVILY LIVE SEARCH =====")

    print("Query:", result["query"])

    print("Results:", result["result_count"])

    print("Latency:", round(elapsed, 3), "seconds")

    for index, source in enumerate(
        result["results"],
        start=1,
    ):
        assert source["title"]

        assert source["url"].startswith(
            ("https://", "http://")
        )

        assert source["content"]

        print(f"\nSource {index}")
        print("Title:", source["title"])
        print("URL:", source["url"])
        print("Relevance:", source["score"])
        print("Content:", source["content"][:200])

    print("\nTavily live integration: PASSED")
