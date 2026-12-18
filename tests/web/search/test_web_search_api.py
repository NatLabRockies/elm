# -*- coding: utf-8 -*-
"""ELM Web searches using search engines tests"""
import os
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

import elm.web.search.duckduckgo
import elm.web.search.google
from elm.web.search.base import (APISearchEngineLinkSearch,
                                 PatchedSerpApiClient,
                                 SearchEngineLinkSearch,
                                 format_search_results,
                                 _format_url_results)
from elm.web.search.run import _single_query_api


SE_API_TO_TEST = [(elm.web.search.duckduckgo.APIDuckDuckGoSearch,
                   {"verify": False})]
if os.getenv(elm.web.search.google.APIGoogleCSESearch.API_KEY_VAR):
    SE_API_TO_TEST.append((elm.web.search.google.APIGoogleCSESearch, {}))


def test_api_key_read_from_env(monkeypatch):
    """Test that API search engine reads environ"""
    monkeypatch.setenv("TEST_API_KEY_VAR", "TEST-KEY")

    class MockAPISearchEngine(APISearchEngineLinkSearch):
        """MockAPISearchEngine"""

        API_KEY_VAR = "TEST_API_KEY_VAR"

        async def _search(self, *__, **___):
            return []

    assert MockAPISearchEngine().api_key == "TEST-KEY"


def test_no_api_key_var():
    """Test that API search engine does not break if var name is None"""

    class MockAPISearchEngine(APISearchEngineLinkSearch):
        """MockAPISearchEngine"""

        async def _search(self, *__, **___):
            return []

    assert MockAPISearchEngine().api_key is None


@pytest.mark.asyncio
@pytest.mark.parametrize("status, data, expected", [
    (401, {"error": "Invalid key"}, "SerpAPI authentication failed"),
    (429, {"error": "Too many requests"}, "rate limit or quota exceeded"),
    (500, {}, "HTTP 500): Internal Server Error"),
    (400, {"error": "No results found"}, "HTTP 400): No results found"),
    (200, {"error": "Bad key TEST-KEY"}, "HTTP 200): Bad key [REDACTED]"),
])
async def test_async_get_dict_raises_for_search_errors(status, data, expected):
    """Report SerpAPI failures without exposing the API key"""
    client = PatchedSerpApiClient({"api_key": "TEST-KEY"})
    client.async_get_response = AsyncMock(
        return_value=httpx.Response(status, json=data)
    )

    with pytest.raises(RuntimeError) as exc:
        await client.async_get_dict()

    assert expected in str(exc.value)
    assert "TEST-KEY" not in str(exc.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [
    {"organic_results": [{"link": "https://example.com"}]},
    {"error": "Google hasn't returned any results for this query."},
    {"error": "Google did not return any results."},
    {"error": "No results found"},
])
async def test_async_get_dict_returns_search_results(data):
    """Preserve successful SerpAPI responses, including empty searches"""
    client = PatchedSerpApiClient({"api_key": "TEST-KEY"})
    client.async_get_response = AsyncMock(
        return_value=httpx.Response(200, json=data)
    )

    assert await client.async_get_dict() == data


def test_format_search_results_raw():
    """Test raw structured results preserve URL and attrs"""
    results = [{"href": "https://example.com/a+b", "title": "Result A"},
               {"href": "", "title": "Missing URL"}]

    out = format_search_results("test_se", "query", results, "href", raw=False)
    assert out == ["https://example.com/a%20b"]

    out = format_search_results("test_se", "query", results, "href", raw=True)
    assert out == [{
        "url": "https://example.com/a%20b",
        "query": "query",
        "search_engine": "test_se",
        "query_rank": 1,
        "attrs": {"href": "https://example.com/a+b", "title": "Result A"},
    }]


def test_format_search_results_decodes_json_escaped_urls():
    """Normalize JSON-escaped URLs returned by search APIs"""
    results = [{
        "link": "https:\\/\\/www.daconoco.gov\\/Archive.aspx?ADID\\u003d1188"
    }]

    out = format_search_results("test_se", "query", results, "link")

    assert out == ["https://www.daconoco.gov/Archive.aspx?ADID=1188"]


def test_format_url_results_raw():
    """Test raw URL-only results still include URL keys"""
    out = _format_url_results("test_se", "query",
                              ["https://example.com/a+b", ""])
    assert out == ["https://example.com/a%20b"]

    out = _format_url_results("test_se", "query",
                              ["https://example.com/a+b", ""], raw=True)
    assert out == [
        {
            "url": "https://example.com/a%20b",
            "query": "query",
            "search_engine": "test_se",
            "query_rank": 1,
        }
    ]


@pytest.mark.asyncio
async def test_results_passes_raw_flag():
    """Test SearchEngineLinkSearch.results forwards raw to _search"""

    class MockSearchEngine(SearchEngineLinkSearch):
        """MockSearchEngine"""

        async def _search(self, query, num_results=10, raw=False):
            if raw:
                return [{"url": query, "attrs": {"query": query}}]
            return [query]

    search_engine = MockSearchEngine()

    assert await search_engine.results("https://example.com") == [[
        "https://example.com"
    ]]
    assert await search_engine.results("https://example.com", raw=True) == [[{
        "url": "https://example.com",
        'attrs': {'query': 'https://example.com'},
    }]]


@pytest.mark.asyncio
async def test_single_query_api_passes_raw_flag():
    """Test internal API runner preserves raw search outputs"""

    class MockSearchEngine:
        """MockSearchEngine"""

        _SE_NAME = "Mock"

        async def results(self, *queries, num_results=10, raw=False):
            assert queries == ("query",)
            assert num_results > 0
            return [[{"url": "https://example.com", "attrs": {}}]] if raw else [[
                "https://example.com"
            ]]

    search_engine = MockSearchEngine()

    assert await _single_query_api(search_engine, "query", raw=True) == [[{
        "url": "https://example.com",
        "attrs": {},
    }]]


@pytest.mark.skipif(os.getenv("GITHUB_ACTIONS") == "true",
                    reason="Fails in GHA due to rate limiting")
@pytest.mark.parametrize("queries", [['1. "NatLabRockies elm"'],
                                     ['1. "NatLabRockies elm"',
                                      "NatLabRockies reV"],])
@pytest.mark.parametrize("se", SE_API_TO_TEST)
@pytest.mark.asyncio
async def test_basic_search_query(queries, se):
    """Test basic web search query functionality"""

    num_results = 7
    se_class, kwargs = se
    search_engine = se_class(**kwargs)
    out = await search_engine.results(*queries, num_results=num_results)

    assert len(out) == len(queries)
    for results in out:
        assert 0 < len(results) <= num_results
        assert all(link.startswith("http") for link in results)
        assert all("+" not in link for link in results)


@pytest.mark.asyncio
async def test_search_hook_reports_results_and_errors():
    """Test the search hook is called for successful and failed searches"""

    class MockSearchEngine(SearchEngineLinkSearch):
        """MockSearchEngine"""

        _SE_NAME = "mock"

        async def _search(self, query, num_results=10, raw=False):
            if query == "bad":
                raise TimeoutError("too slow")
            return [query]

    calls = []

    async def hook(**kwargs):
        calls.append(kwargs)

    search_engine = MockSearchEngine()
    search_engine.on_search_hook = hook

    assert await search_engine.results("good", "bad", num_results=3) == [
        ["good"], []
    ]

    by_query = {call["query"]: call for call in calls}
    assert set(by_query) == {"good", "bad"}
    assert by_query["good"]["results"] == ["good"]
    assert by_query["good"]["error"] is None
    assert by_query["bad"]["results"] is None
    assert isinstance(by_query["bad"]["error"], TimeoutError)
    for call in calls:
        assert call["engine"] is search_engine
        assert call["num_results"] == 3
        assert call["seconds"] >= 0


@pytest.mark.asyncio
async def test_search_without_hook_is_unchanged():
    """Test searches run as before when no search hook is set"""

    class MockSearchEngine(SearchEngineLinkSearch):
        """MockSearchEngine"""

        async def _search(self, query, num_results=10, raw=False):
            raise TimeoutError("too slow")

    assert MockSearchEngine.on_search_hook is None
    assert await MockSearchEngine().results("query") == [[]]


if __name__ == "__main__":
    pytest.main(["-q", "--show-capture=all", Path(__file__), "-rapP"])
