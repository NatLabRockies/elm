# -*- coding: utf-8 -*-
"""ELM Web Scraping - Base class for search engine search"""
import os
import random
import asyncio
import logging
import time
import requests
import httpx
from urllib.parse import quote
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager

from serpapi.serp_api_client import SerpApiClient
from rebrowser_playwright.async_api import async_playwright
from playwright_stealth import Stealth

from elm.web.utilities import (PWKwargs, clean_json_escaped_url,
                               clean_search_query, pw_page)


logger = logging.getLogger(__name__)


class SearchEngineLinkSearch(ABC):
    """Abstract class to retrieve links for a query using a search engine"""

    _SE_NAME = "<unknown se>"

    on_search_hook = None
    """Optional coroutine function called after every search attempt

    It is awaited once per query, whether the search returned results or
    raised an error. A successful search with no hits reports an empty
    list, whereas provider failures report an exception and no results.
    The keyword arguments are ``engine`` (this
    instance), ``query``, ``num_results``, ``results`` (``None`` if the
    search failed), ``error`` (the exception, or ``None``), and
    ``seconds`` (how long the attempt took). It can be used to record
    what each search engine returned, which is otherwise lost once
    results from several queries and engines are merged.
    """

    async def results(self, *queries, num_results=10, raw=False):
        """Retrieve links for the first `num_results` of each query

        This function executes a search for each input query and
        returns a list of links corresponding to the top `num_results`.

        Parameters
        ----------
        *queries : str
            One or more queries to search for.
        num_results : int, optional
            Maximum number of top results to retrieve for each query.
            Note that this value can never exceed the number of results
            per page (typically 10). If you pass in a larger value, it
            will be reduced to the number of results per page. There is
            also no guarantee that the search query will return this
            many results - the actual number of results returned is
            determined by the number of results on a page (excluding
            ads). You can, however, use this input to limit the number
            of results returned. By default, ``10``.
        raw : bool, optional
            If ``True``, return provider-specific records that always
            include a ``"url"`` field. By default, ``False``.

        Returns
        -------
        list
            List equal to the length of the input queries, where each
            entry is another list containing no more than `num_results`
            links or raw result records.
        """
        queries = map(clean_search_query, queries)
        return await self._get_links(queries, num_results, raw=raw)

    async def _get_links(self, queries, num_results, raw=False):
        """Get links for multiple queries"""
        outer_task_name = asyncio.current_task().get_name()

        searches = [
            asyncio.create_task(
                self._skip_exc_search(query, num_results=num_results,
                                      raw=raw),
                name=outer_task_name,
            )
            for query in queries
        ]
        logger.trace("Kicking off %s search for %d queries",
                     self._SE_NAME, len(searches))
        results = await asyncio.gather(*searches)
        logger.trace("Got results for link search:\n%r", results)
        return results

    async def _skip_exc_search(self, query, num_results=10, raw=False):
        """Perform search while ignoring errors"""
        started = time.monotonic()
        try:
            results = await self._search(query, num_results=num_results,
                                         raw=raw)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            msg = "Could not complete search for query=%r\nGot error type: %r"
            logger.exception(msg, query, type(e))
            await self._call_search_hook(query, num_results, started, error=e)
            return []

        await self._call_search_hook(query, num_results, started,
                                     results=results)
        return results

    async def _call_search_hook(self, query, num_results, started,
                                results=None, error=None):
        """Report a finished search attempt to the hook, if there is one"""
        if self.on_search_hook is None:
            return

        await self.on_search_hook(engine=self, query=query,
                                  num_results=num_results, results=results,
                                  error=error,
                                  seconds=time.monotonic() - started)

    async def _move_mouse(self, page):
        """Simulate mouse movement"""
        logger.trace("Moving mouse")
        vp = page.viewport_size or {}
        logger.trace("VP: %r", vp)
        width, height = vp.get('width', 300), vp.get('height', 300)
        min_width, max_width = int(width * 0.1), int(width * 0.9)
        min_height, max_height = int(height * 0.1), int(height * 0.9)
        logger.trace("Moving mouse to random position within: %d-%d, %d-%d",
                     min_width, max_width, min_height, max_height)

        await page.mouse.move(random.randint(min_width, max_width),
                              random.randint(min_height, max_height),
                              steps=10)
        await asyncio.sleep(random.uniform(1.5, 3.5))

    async def _move_and_click(self, page, input_el):
        """Move mouse to an element and click on it"""
        box = await input_el.bounding_box()
        if box is None:
            return await input_el.click()

        x = box["x"] + int(box["width"] / random.uniform(1.1, 10))
        y = box["y"] + int(box["height"] / random.uniform(1.1, 10))

        await page.mouse.move(x, y, steps=random.randint(5, 30))
        await asyncio.sleep(random.uniform(0.2, 0.6))
        return await page.mouse.click(x, y)

    @abstractmethod
    async def _search(self, query, num_results=10, raw=False):
        """Search web for links related to a query"""
        raise NotImplementedError


class PlaywrightSearchEngineLinkSearch(SearchEngineLinkSearch):
    """Abstract class to search the web using playwright and a search engine"""

    MAX_RESULTS_CONSIDERED_PER_PAGE = 10
    """Number of results considered per search engine page"""

    PAGE_LOAD_TIMEOUT = 60_000
    """Default page load timeout value in milliseconds"""

    _SC = Stealth(navigator_user_agent=False)

    def __init__(self, use_homepage=True, use_scrapling_stealth=False,
                 **launch_kwargs):
        """

        Parameters
        ----------
        use_homepage : bool, default=True
            If ``True``, the browser will be navigated to the search
            engine homepage and the query will be input into the search
            bar. If ``False``, the query will be embedded in the URL
            and the browser will navigate directly to the filled-out
            URL. By default, ``False``.
        use_scrapling_stealth : bool, default=False
            Option to use scrapling stealth scripts instead of
            playwright-stealth. If set to ``True``, the `_SC` class
            attribute will be ignored. By default, ``False``.
        **launch_kwargs
            Keyword arguments to be passed to
            `playwright.chromium.launch`. For example, you can pass
            ``headless=False, slow_mo=50`` for a visualization of the
            search.
        """
        self.use_homepage = use_homepage
        self.use_scrapling_stealth = use_scrapling_stealth
        self.launch_kwargs = PWKwargs.launch_kwargs()
        self.launch_kwargs.update(launch_kwargs)
        self._browser = None

    async def _load_browser(self, pw_instance):
        """Launch a chromium instance and load a page"""
        self._browser = await pw_instance.chromium.launch(**self.launch_kwargs)

    async def _close_browser(self):
        """Close browser instance and reset internal attributes"""
        logger.trace("Closing browser...")
        if self._browser is None:
            return

        await self._browser.close()
        self._browser = None

    @asynccontextmanager
    async def _browser_page(self):
        """Get page to use for search"""
        page_kwargs = {"browser": self._browser, "stealth_config": self._SC,
                       "ignore_https_errors": True,  # no sensitive inputs
                       "timeout": self.PAGE_LOAD_TIMEOUT,
                       "use_scrapling_stealth": self.use_scrapling_stealth}

        async with pw_page(**page_kwargs) as page:
            yield page

    async def _search(self, query, num_results=10, raw=False):
        """Search web for links related to a query"""
        logger.debug("Searching %s: %r", self._SE_NAME, query)
        num_results = min(num_results, self.MAX_RESULTS_CONSIDERED_PER_PAGE)

        async with self._browser_page() as page:
            if self.use_homepage:
                logger.trace("Navigating to %s homepage", self._SE_NAME)
                await _navigate_to_se_url(page, se_url=self._SE_URL,
                                          timeout=self.PAGE_LOAD_TIMEOUT)
                logger.trace("Performing %s search for query: %r",
                             self._SE_NAME, query)
                await self._perform_homepage_search(page, query)
            else:
                url = self._SE_QUERY_URL.format(quote(query))
                logger.trace("Submitting URL: %r", url)
                await _navigate_to_se_url(page, se_url=url,
                                          timeout=self.PAGE_LOAD_TIMEOUT)
            logger.trace("Extracting links for query: %r", query)
            return await self._extract_links(page, num_results, query, raw=raw)

    async def _get_links(self, queries, num_results, raw=False):
        """Get links for multiple queries"""
        outer_task_name = asyncio.current_task().get_name()
        async with async_playwright() as pw_instance:
            await self._load_browser(pw_instance)
            searches = [
                asyncio.create_task(
                    self._skip_exc_search(query, num_results=num_results,
                                          raw=raw),
                    name=outer_task_name,
                )
                for query in queries
            ]
            logger.trace("Kicking off %s search for %d queries",
                         self._SE_NAME, len(searches))
            results = await asyncio.gather(*searches)
            logger.trace("Got results for link search:\n%r", results)
            await self._close_browser()
        return results

    async def _extract_links(self, page, num_results, query, raw=False):
        """Extract links for top `num_results` on page"""
        await page.wait_for_load_state("networkidle",
                                       timeout=self.PAGE_LOAD_TIMEOUT)
        await page.wait_for_selector(self._SE_SR_TAG)
        locator = page.locator(self._SE_SR_TAG)
        count = await locator.count()
        links = []

        for i in range(count):
            element = locator.nth(i)
            try:
                link = await element.get_attribute("href")
                if link is not None:
                    links.append(link)
            except Exception:
                logger.exception("Skipped extracting link %d for query %r",
                                 i, query)

            if len(links) >= num_results:
                break

        return _format_url_results(self._SE_NAME, query, links, raw=raw)

    @property
    @abstractmethod
    def _SE_URL(self):
        """str: Search engine URL"""
        raise NotImplementedError

    @property
    @abstractmethod
    def _SE_SR_TAG(self):
        """str: Search engine search results tag"""
        raise NotImplementedError

    @property
    @abstractmethod
    def _SE_QUERY_URL(self):
        """str: Search engine query URL template"""
        raise NotImplementedError

    @abstractmethod
    async def _perform_homepage_search(self, page, search_query):
        """Search query using search engine homepage"""
        raise NotImplementedError


class APISearchEngineLinkSearch(SearchEngineLinkSearch):
    """Abstract class to search the web using a search engine API"""

    API_KEY_VAR = None
    """Name of environment variable that should contain the API key"""

    def __init__(self, api_key=None):
        """

        Parameters
        ----------
        api_key : str, optional
            API key for search engine. If ``None``, will look up the API
            key using the :obj:`API_KEY_VAR` environment variable.
            By default, ``None``.
        """
        self.api_key = api_key or os.environ.get(self.API_KEY_VAR or "")


class PatchedSerpApiClient(SerpApiClient):
    """SerpApiClient patched to allow bypassing of SSL verification"""

    def __init__(self, params_dict, engine=None, timeout=120, verify=True):
        """

        Parameters
        ----------
        params_dict : dict
            Dictionary of parameters to be passed to the SerpAPI client.
        engine : str, optional
            Search engine to use with the SerpAPI client.
            By default, ``None``.
        timeout : int, optional
            Timeout for the SerpAPI client in seconds.
            By default, ``120``.
        verify : bool, default=True
            Option to use SSL verification when making request to API
            endpoint. By default, ``True``.

        """
        super().__init__(params_dict=params_dict, engine=engine,
                         timeout=timeout * 1000)
        self.verify = verify

    def get_response(self, path='/search'):
        """Get search response

        Parameters
        ----------
        path : str, default='/search'
            API path to use for the search.

        Returns
        -------
            Response object provided by ``requests.get``.
        """
        url = None
        try:
            url, parameter = self.construct_url(path)
            response = requests.get(url, parameter, timeout=self.timeout,
                                    verify=self.verify)
            return response
        except requests.HTTPError as e:
            logger.error("fail: " + url)
            logger.error(e, e.response.status_code)
            raise e

    async def async_get_response(self, path='/search'):
        """Get search response

        Parameters
        ----------
        path : str, default='/search'
            API path to use for the search.

        Returns
        -------
            Response object provided by ``httpx.AsyncClient.get``.
        """
        url = None
        try:
            url, parameter = self.construct_url(path)
            timeout = self.timeout / 1000
            async with httpx.AsyncClient(verify=self.verify,
                                         timeout=timeout) as client:
                response = await client.get(url, params=parameter)
            return response
        except httpx.HTTPError as e:
            logger.error("fail: " + url)
            if hasattr(e, "response") and e.response is not None:
                logger.error(e, e.response.status_code)
            else:
                logger.error(e)
            raise e

    async def async_get_dict(self, path='/search'):
        """Get search response as dict

        Parameters
        ----------
        path : str, default='/search'
            API path to use for the search.

        Returns
        -------
        Dict with the formatted response content
        """
        self.params_dict["output"] = "json"
        response = await self.async_get_response(path)
        return _checked_search_response("SerpAPI", response,
                                        self.params_dict.get("api_key"))


def format_search_results(se_name, query, results, url_key, raw=False):
    """Normalize structured search results into a consistent shape

    Parameters
    ----------
    se_name : str
        Name of the search engine that produced the results.
    query : str
        The search query corresponding to the search results.
    results : iterable of dict
        Iterable of search result records, where each record is a dict
        containing at least a key corresponding to `url_key` whose value
        is the URL of the search result.
    url_key : str
        Key in each search result record that corresponds to the URL of
        the search result.
    raw : bool, optional
        Option to return a list of dicts with attrs for each query
        instead of only a list of url strings. By default, ``False``.

    Returns
    -------
    list
        List of URLs corresponding to the search results, or if
        `raw=True`, a list of dicts containing the URL and attrs for
        each search result.
    """
    formatted_results = []
    for rank, info in enumerate(results, start=1):
        url = _clean_search_result_url(info.get(url_key, ""))
        if not url:
            continue

        if raw:
            formatted_results.append({"url": url, "query": query,
                                      "search_engine": se_name,
                                      "query_rank": rank,
                                      "attrs": info})
        else:
            formatted_results.append(url)

    return formatted_results


async def _navigate_to_se_url(page, se_url, timeout=90_000):
    """Navigate to search engine url"""
    response = await page.goto(se_url)
    if response is not None and response.status >= 400:
        raise RuntimeError(f"Search page failed (HTTP {response.status}): "
                           f"{response.status_text}")
    logger.trace("Waiting for load")
    await page.wait_for_load_state("networkidle", timeout=timeout)


def _format_url_results(se_name, query, urls, raw=False):
    """Normalize URL-only search results into a consistent shape"""
    formatted_results = list(filter(None, (_clean_search_result_url(url)
                                           for url in urls)))
    if not raw:
        return formatted_results

    return [{"url": url, "query": query, "search_engine": se_name,
             "query_rank": rank,}
            for rank, url in enumerate(formatted_results, start=1)]


def _checked_search_response(provider, response, api_key):
    """Validate a requests or httpx search response before reading hits"""
    try:
        data = response.json()
    except ValueError:
        if response.status_code == 200:
            raise RuntimeError(f"{provider} returned invalid JSON") from None
        data = {}

    reason = (response.reason_phrase if isinstance(response, httpx.Response)
              else response.reason)
    _raise_if_search_error(provider, response.status_code, data, api_key,
                           reason)
    return data


def _raise_if_search_error(provider, status_code, data, api_key, reason=""):
    """Report HTTP and provider failures without exposing the API key"""
    code, error = _search_error_details(provider, data)
    if status_code == 200 and isinstance(code, int) and code >= 400:
        status_code = code
        reason = "Provider reported an error"

    if status_code == 401:
        raise RuntimeError(f"{provider} authentication failed. Check "
                           f"your {provider} key.")

    if status_code == 429 or (provider == "Tavily API"
                              and status_code in (432, 433)):
        raise RuntimeError(f"{provider} rate limit or quota exceeded.")

    if status_code == 200 and not error:
        return

    message = str(error or reason)
    if api_key:
        message = message.replace(api_key, "[REDACTED]")

    if status_code == 200 and _reported_no_results(provider, message):
        logger.debug("%s: %s", provider, message)
        return

    raise RuntimeError(f"{provider} search failed (HTTP {status_code}): "
                       f"{message}")


def _search_error_details(provider, data):
    """Read the provider's error code and message from the JSON body"""
    if not isinstance(data, dict):
        return None, "Invalid search response"

    code = None
    error = data.get("error")
    if provider == "Tavily API":
        error = error or data.get("detail")
    elif provider == "Google Serper API":
        code = data.get("statusCode")
        error = error or data.get("message")

    if isinstance(error, dict):
        code = code or error.get("code")
        error = error.get("message") or error.get("error") or error

    return code, error


def _reported_no_results(provider, error):
    """Check whether a successful search explicitly reported no hits"""
    if provider != "SerpAPI":
        return error.lower().rstrip(".") == "no results found"

    no_results_messages = (
        "hasn't returned any results",
        "did not return any results",
        "no results found",
    )
    message = error.lower()
    return any(msg in message for msg in no_results_messages)


def _clean_search_result_url(url):
    """Normalize a search result URL"""
    return clean_json_escaped_url(url).replace("+", "%20")
