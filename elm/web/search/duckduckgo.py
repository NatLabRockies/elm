# -*- coding: utf-8 -*-
"""ELM Web Scraping - DuckDuckGo search"""
import random
import asyncio
import logging

from ddgs import DDGS

from elm.web.search.base import (PlaywrightSearchEngineLinkSearch,
                                 APISearchEngineLinkSearch,
                                 PatchedSerpApiClient,
                                 SearchEngineLinkSearch,
                                 format_search_results)
from elm.web.search.dux import _ddgs_text


logger = logging.getLogger(__name__)


_DDGS_SEMAPHORE = asyncio.Semaphore(1)


class PlaywrightDuckDuckGoLinkSearch(PlaywrightSearchEngineLinkSearch):
    """Search for top links on the main DuckDuckGo search engine"""

    MAX_RESULTS_CONSIDERED_PER_PAGE = 10
    """Number of results displayed per DuckDuckGo page"""

    _SE_NAME = "DuckDuckGo"
    _SE_URL = "https://duckduckgo.com/"
    _SE_SR_TAG = '[data-testid="result-extras-url-link"]'
    _SE_QUERY_URL = (
        "https://duckduckgo.com/?q={}&kl=us-en&kc=-1&kz=-1&kaf=1&ia=web"
    )

    async def _perform_homepage_search(self, page, search_query):
        """Fill in search bar with user query and hit enter"""
        await self._move_mouse(page)

        logger.trace("Clicking on search bar")

        search_bar = page.locator('#searchbox_input')
        await self._move_and_click(page, search_bar)
        await asyncio.sleep(random.uniform(0.5, 1.5))

        logger.trace("Typing in query: %r", search_query)
        await page.keyboard.type(search_query, delay=random.randint(80, 150))
        await asyncio.sleep(random.uniform(0.5, 1.5))

        logger.trace("Hitting enter for query: %r", search_query)
        await page.keyboard.press("Enter")


class APIDuckDuckGoSearch(SearchEngineLinkSearch):
    """Search the web for links using the DuckDuckGo API"""

    _SE_NAME = "DuckDuckGo API"

    def __init__(self, region="us-en", timeout=10, verify=False,
                 sleep_min_seconds=10, sleep_max_seconds=20):
        """

        Parameters
        ----------
        region : str, optional
            DDG search region param. By default, ``"us-en"``.
        timeout : int, optional
            Timeout for HTTP requests, in seconds. By default, ``10``.
        verify : bool, optional
            Apply SSL verification when making the request.
            By default, ``False``.
        sleep_min_seconds : int, optional
            Minimum number of seconds to sleep between queries. We
            recommend not setting this below ``5`` seconds to avoid
            rate limiting errors thrown by DuckDuckGo.
            By default, ``10``.
        sleep_max_seconds : int, optional
            Maximum number of seconds to sleep between queries.
            By default, ``20``.
        """
        self.region = region
        self.timeout = timeout
        self.verify = verify
        self.sleep_min_seconds = sleep_min_seconds
        self.sleep_max_seconds = sleep_max_seconds

    async def _search(self, query, num_results=10, raw=False):
        """Search web for links related to a query"""

        ddgs = DDGS(timeout=self.timeout, verify=self.verify)
        results = _ddgs_text(ddgs, query, region=self.region,
                             backend="duckduckgo", num_results=num_results)

        return format_search_results(self._SE_NAME, query, results,
                                     url_key="href", raw=raw)

    async def _skip_exc_search(self, query, num_results=10, raw=False):
        """Sleep between DDG searches to avoid rate limiting"""
        async with _DDGS_SEMAPHORE:
            try:
                out = await self._search(query, num_results=num_results,
                                         raw=raw)
            except Exception as e:
                logger.exception(e)
                out = []

            await self._sleep_after_query(query)

        return out

    async def _sleep_after_query(self, query):
        """Sleep for a random time after a query"""
        delay = random.uniform(self.sleep_min_seconds, self.sleep_max_seconds)
        logger.debug("DDG search sleeping for %.2f seconds after query: %s",
                     delay, query)
        await asyncio.sleep(delay)


class SerpAPIDuckDuckGoSearch(APISearchEngineLinkSearch):
    """Search Duck Duck Go for links using the SerpAPI service"""

    _SE_NAME = "SerpAPI (Duck Duck Go)"

    API_KEY_VAR = "SERPAPI_KEY"
    """Environment variable that should contain the SerpAPI key"""

    def __init__(self, api_key=None, verify=False, param_kwargs=None,
                 timeout=120):
        """

        Parameters
        ----------
        api_key : str, optional
            API key for serper search API. If ``None``, will look up the
            API key using the ``"SERPAPI_KEY"`` environment variable.
            By default, ``None``.
        verify : bool, default=False
            Option to use SSL verification when making request to API
            endpoint. By default, ``False``.
        param_kwargs : dict, optional
            Additional parameters to be passed to the SerpAPI client.
            By default, ``None``.
        timeout : int, optional
            Timeout for the SerpAPI client in seconds.
            By default, ``120``.
        """
        super().__init__(api_key=api_key)
        self.verify = verify
        self.param_kwargs = param_kwargs or {}
        self.timeout = timeout

    async def _search(self, query, num_results=10, raw=False):
        """Search web for links related to a query"""

        params = {"q": query, "hl": "en", "gl": "us", "api_key": self.api_key}
        params.update(self.param_kwargs)

        client = PatchedSerpApiClient(params, engine="duckduckgo",
                                      timeout=self.timeout,
                                      verify=self.verify)
        results = await client.async_get_dict()
        results = (results or {}).get("organic_results", [])
        return format_search_results(self._SE_NAME, query, results,
                                     url_key="link", raw=raw)[:num_results]
