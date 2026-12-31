# -*- coding: utf-8 -*-
"""ELM Web searches using search engines tests"""
import os
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from ddgs.exceptions import DDGSException, RatelimitException
from googleapiclient.errors import HttpError

import elm.web.search.duckduckgo
import elm.web.search.dux
import elm.web.search.google
import elm.web.search.keenable
import elm.web.search.tavily
from elm.web.search.base import (APISearchEngineLinkSearch,
                                 PatchedSerpApiClient,
                                 SearchEngineLinkSearch,
                                 _navigate_to_se_url,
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


@pytest.mark.asyncio
@pytest.mark.parametrize("status, data, expected", [
    (401, None, "authentication failed"),
    (403, {"message": "Invalid TEST-KEY"}, "Invalid [REDACTED]"),
    (200, {"statusCode": 429, "message": "Too many requests"}, "rate limit"),
    (200, {"message": "Invalid query"}, "Invalid query"),
    (500, None, "Internal Server Error"),
    (200, None, "invalid JSON"),
    (200, {"organic": []}, []),
    (200, {"organic": [{"link": "https://example.com"}]},
     ["https://example.com"]),
])
async def test_serper_search_response(monkeypatch, status, data, expected):
    """Detect Serper HTTP and JSON failures while allowing empty hits"""
    response = httpx.Response(status, json=data)
    monkeypatch.setattr(httpx.AsyncClient, "post",
                        AsyncMock(return_value=response))
    monkeypatch.setattr(elm.web.search.google.asyncio, "sleep", AsyncMock())
    engine = elm.web.search.google.APISerperSearch(api_key="TEST-KEY")

    await _check_search_response(engine, expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("status, data, expected", [
    (432, {}, "quota exceeded"),
    (200, {"detail": {"error": "Bad key TEST-KEY"}}, "Bad key [REDACTED]"),
    (400, {"detail": "No results found"}, "HTTP 400"),
    (200, {"error": "No results found"}, []),
    (200, {"results": []}, []),
    (200, {"results": [{"url": "https://example.com"}]},
     ["https://example.com"]),
])
async def test_tavily_search_response(monkeypatch, status, data, expected):
    """Check Tavily errors before the SDK supplies an empty results list"""
    response = Mock(status_code=status, reason="Bad Request")
    response.json.return_value = data
    monkeypatch.setattr(elm.web.search.tavily.requests, "post",
                        Mock(return_value=response))
    engine = elm.web.search.tavily.APITavilySearch(api_key="TEST-KEY")

    await _check_search_response(engine, expected)


@pytest.mark.asyncio
async def test_google_cse_search_response(monkeypatch, caplog):
    """Keep Google request URLs out of hook errors and exception logs"""
    build = Mock()
    monkeypatch.setattr(elm.web.search.google, "build", build)
    execute = build.return_value.cse.return_value.list.return_value.execute
    execute.side_effect = [
        HttpError(Mock(status=403, reason="Forbidden"),
                  b'{"error":{"message":"Invalid TEST-KEY"}}',
                  uri="https://example.com/?key=TEST-KEY"),
        {"error": {"code": 429, "message": "Too many requests"}},
        {"searchInformation": {"totalResults": "0"}},
    ]
    engine = elm.web.search.google.APIGoogleCSESearch(api_key="TEST-KEY")
    engine.on_search_hook = AsyncMock()

    assert await engine.results("query") == [[]]
    error = engine.on_search_hook.await_args.kwargs["error"]
    assert "HTTP 403): Invalid [REDACTED]" in str(error)
    assert "TEST-KEY" not in caplog.text
    with pytest.raises(RuntimeError, match="quota exceeded"):
        await engine._search("query")
    assert await engine._search("query") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("module, engine", [
    (elm.web.search.duckduckgo, elm.web.search.duckduckgo.APIDuckDuckGoSearch),
    (elm.web.search.dux, elm.web.search.dux.DuxDistributedGlobalSearch),
])
async def test_ddgs_search_hook(monkeypatch, module, engine):
    """Distinguish DDGS no-hit responses from actual search failures"""
    client = Mock()
    client.text.side_effect = [DDGSException("No results found."),
                               RatelimitException("Too many requests")]
    monkeypatch.setattr(module, "DDGS", Mock(return_value=client))
    search = engine()
    if isinstance(search, elm.web.search.duckduckgo.APIDuckDuckGoSearch):
        search._sleep_after_query = AsyncMock()
    search.on_search_hook = AsyncMock()

    assert await search.results("empty") == [[]]
    assert search.on_search_hook.await_args.kwargs["error"] is None
    assert await search.results("limited") == [[]]
    error = search.on_search_hook.await_args.kwargs["error"]
    assert isinstance(error, RatelimitException)


@pytest.mark.asyncio
async def test_search_page_http_failure():
    """Report browser navigation errors before attempting link extraction"""
    page = AsyncMock()
    page.goto.return_value = Mock(status=429, status_text="Too Many Requests")
    with pytest.raises(RuntimeError, match="HTTP 429"):
        await _navigate_to_se_url(page, "https://example.com")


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


async def _check_search_response(engine, expected):
    """Check returned links or the redacted provider error"""
    if isinstance(expected, list):
        assert await engine._search("query") == expected
        return

    with pytest.raises(RuntimeError) as exc:
        await engine._search("query")
    assert expected in str(exc.value)
    assert "TEST-KEY" not in str(exc.value)


if __name__ == "__main__":
    pytest.main(["-q", "--show-capture=all", Path(__file__), "-rapP"])


@pytest.mark.asyncio
@pytest.mark.parametrize("status, data, expected", [
    (401, {"error": {"message": "Authentication failed"}},
     "authentication failed"),
    (429, {}, "rate limit or quota exceeded"),
    (200, {"results": []}, []),
    (200, {"results": [{"title": "x", "url": "https://example.com",
                       "snippet": "s"}]},
     ["https://example.com"]),
])
async def test_keenable_search_response(monkeypatch, status, data, expected):
    """Send the Keenable key in X-API-Key and read the results list"""
    response = Mock(status_code=status, reason="Bad Request")
    response.json.return_value = data
    post = Mock(return_value=response)
    monkeypatch.setattr(elm.web.search.keenable.requests, "post", post)
    engine = elm.web.search.keenable.APIKeenableSearch(api_key="TEST-KEY")

    await _check_search_response(engine, expected)

    assert post.call_args.args[0] == "https://api.keenable.ai/v1/search"
    assert post.call_args.kwargs["headers"]["X-API-Key"] == "TEST-KEY"
    assert post.call_args.kwargs["json"]["query"] == "query"


def test_keenable_is_selectable_and_defaults_unchanged():
    """Keenable is an option by name; the default engines stay as they are"""
    from elm.web.search.run import SEARCH_ENGINE_OPTIONS, _DEFAULT_SE

    option = SEARCH_ENGINE_OPTIONS["APIKeenableSearch"]
    assert option.se_class is elm.web.search.keenable.APIKeenableSearch
    assert "APIKeenableSearch" not in _DEFAULT_SE
