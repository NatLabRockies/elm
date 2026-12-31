# -*- coding: utf-8 -*-
"""ELM Web Scraping - Keenable API search"""
import logging

import requests

from elm.web.search.base import (APISearchEngineLinkSearch,
                                 _checked_search_response,
                                 format_search_results)


logger = logging.getLogger(__name__)

_KEENABLE_SEARCH_URL = "https://api.keenable.ai/v1/search"


class APIKeenableSearch(APISearchEngineLinkSearch):
    """Search the web for links using the Keenable API"""

    _SE_NAME = "Keenable API"

    API_KEY_VAR = "KEENABLE_API_KEY"
    """Environment variable that should contain the Keenable API key"""

    def __init__(self, api_key=None, verify=True, timeout=60):
        """

        Parameters
        ----------
        api_key : str, optional
            API key for the Keenable search API. If ``None``, will look up
            the API key using the ``"KEENABLE_API_KEY"`` environment
            variable. By default, ``None``.
        verify : bool, default=True
            Option to use SSL verification when making request to API
            endpoint. By default, ``True``.
        timeout : int, default=60
            Request timeout in seconds. By default, ``60``.
        """
        super().__init__(api_key=api_key)
        self.verify = verify
        self.timeout = timeout

    async def _search(self, query, num_results=10, raw=False):
        """Search web for links related to a query"""

        response = requests.post(
            _KEENABLE_SEARCH_URL,
            headers={"X-API-Key": self.api_key or "",
                     "Content-Type": "application/json"},
            json={"query": query, "max_results": num_results},
            timeout=self.timeout,
            verify=self.verify,
        )
        data = _checked_search_response(self._SE_NAME, response, self.api_key)
        results = data.get("results", [])
        return format_search_results(self._SE_NAME, query, results,
                                     url_key="url", raw=raw)
