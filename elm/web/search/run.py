# -*- coding: utf-8 -*-
"""ELM Web Scraping - functions to run a search"""
import pprint
import asyncio
import random
import logging
from collections import namedtuple
from itertools import zip_longest, chain
from contextlib import AsyncExitStack
from warnings import warn

from elm.web.file_loader import AsyncWebFileLoader
from elm.web.search.bing import PlaywrightBingLinkSearch, SerpAPIBingSearch
from elm.web.search.duckduckgo import (APIDuckDuckGoSearch,
                                       PlaywrightDuckDuckGoLinkSearch,
                                       SerpAPIDuckDuckGoSearch)
from elm.web.search.dux import DuxDistributedGlobalSearch
from elm.web.search.google import (APIGoogleCSESearch, APISerperSearch,
                                   SerpAPIGoogleSearch,
                                   SerpAPIGoogleLightSearch,
                                   CamoufoxGoogleLinkSearch,
                                   PlaywrightGoogleCSELinkSearch,
                                   PlaywrightGoogleLinkSearch)
from elm.web.search.keenable import APIKeenableSearch
from elm.web.search.tavily import APITavilySearch
from elm.web.search.yahoo import PlaywrightYahooLinkSearch, SerpAPIYahooSearch
from elm.exceptions import ELMKeyError, ELMInputError


logger = logging.getLogger(__name__)


_RESULTS_PER_QUERY = 10
_SE_OPT = namedtuple('_SE_OPT', ['se_class', 'uses_browser', 'kwg_key_name'])
SEARCH_ENGINE_OPTIONS = {
    "APIDuckDuckGoSearch": _SE_OPT(APIDuckDuckGoSearch, False,
                                   "ddg_api_kwargs"),
    "SerpAPIDuckDuckGoSearch": _SE_OPT(SerpAPIDuckDuckGoSearch, False,
                                       "ddg_serpapi_kwargs"),
    "APIGoogleCSESearch": _SE_OPT(APIGoogleCSESearch, False,
                                  "google_cse_api_kwargs"),
    "APISerperSearch": _SE_OPT(APISerperSearch, False,
                               "google_serper_api_kwargs"),
    "SerpAPIGoogleSearch": _SE_OPT(SerpAPIGoogleSearch, False,
                                   "google_serpapi_kwargs"),
    "SerpAPIGoogleLightSearch": _SE_OPT(SerpAPIGoogleLightSearch, False,
                                        "google_light_serpapi_kwargs"),
    "APITavilySearch": _SE_OPT(APITavilySearch, False, "tavily_api_kwargs"),
    "APIKeenableSearch": _SE_OPT(APIKeenableSearch, False,
                                   "keenable_api_kwargs"),
    "SerpAPIBingSearch": _SE_OPT(SerpAPIBingSearch, False,
                                     "bing_serpapi_kwargs"),
    "SerpAPIYahooSearch": _SE_OPT(SerpAPIYahooSearch, False,
                                  "yahoo_serpapi_kwargs"),
    "CamoufoxGoogleLinkSearch": _SE_OPT(CamoufoxGoogleLinkSearch, True,
                                        "cf_google_se_kwargs"),
    "DuxDistributedGlobalSearch": _SE_OPT(DuxDistributedGlobalSearch, False,
                                          "ddgs_kwargs"),
    "PlaywrightBingLinkSearch": _SE_OPT(PlaywrightBingLinkSearch, True,
                                        "pw_bing_se_kwargs"),
    "PlaywrightDuckDuckGoLinkSearch": _SE_OPT(PlaywrightDuckDuckGoLinkSearch,
                                              True, "pw_ddg_se_kwargs"),
    "PlaywrightGoogleCSELinkSearch": _SE_OPT(PlaywrightGoogleCSELinkSearch,
                                             True, "pw_google_cse_kwargs"),
    "PlaywrightGoogleLinkSearch": _SE_OPT(PlaywrightGoogleLinkSearch, True,
                                          "pw_google_se_kwargs"),
    "PlaywrightYahooLinkSearch": _SE_OPT(PlaywrightYahooLinkSearch, True,
                                         "pw_yahoo_se_kwargs")
}
"""Supported search engines"""
_DEFAULT_SE = ("PlaywrightGoogleLinkSearch", "PlaywrightDuckDuckGoLinkSearch",
               "DuxDistributedGlobalSearch")


async def web_search_links_as_docs(queries, search_engines=_DEFAULT_SE,
                                   num_urls=None, url_ignore_substrings=None,
                                   url_keep_substrings=None,
                                   search_semaphore=None,
                                   browser_semaphore=None, task_name=None,
                                   use_fallback_per_query=True,
                                   on_search_complete_hook=None,
                                   **kwargs):
    """Retrieve top ``N`` search results as document instances

    Parameters
    ----------
    queries : collection of str
        Collection of strings representing google queries. Documents for
        the top `num_urls` google search results (from all of these
        queries _combined_ will be returned from this function.
    search_engines : iterable of str
        Ordered collection of search engine names to attempt for web
        search. If the first search engine in the list returns a set
        of URLs, then iteration will end and documents for each URL will
        be returned. Otherwise, the next engine in this list will be
        used to run the web search. If this also fails, the next engine
        is used and so on. If all web searches fail, an empty list is
        returned. See :obj:`~elm.web.search.run.SEARCH_ENGINE_OPTIONS`
        for supported search engine options.
        By default, ``("PlaywrightGoogleLinkSearch",
        "PlaywrightDuckDuckGoLinkSearch",
        "DuxDistributedGlobalSearch")``.
    num_urls : int, optional
        Number of unique top Google search result to return as docs. The
        google search results from all queries are interleaved and the
        top `num_urls` unique URL's are downloaded as docs. If this
        number is less than ``len(queries)``, some of your queries may
        not contribute to the final output. By default, ``None``, which
        sets ``num_urls = 3 * len(queries)``.
    url_ignore_substrings : iterable of str, optional
        Optional URL components to blacklist. For example, supplying
        `url_ignore_substrings={"wikipedia.org"}` will ignore all URLs
        that contain "wikipedia.org". Substrings are applied
        case-insensitively. By default, ``None``.
    url_keep_substrings : list of str, optional
        URL substrings that should be included in search results even if
        they match an ignore substring. Substrings are applied
        case-insensitively. By default, ``None``.
    search_semaphore : :class:`asyncio.Semaphore`, optional
        Semaphore instance that can be used to limit the number of
        playwright browsers used to submit search engine queries open
        concurrently. For backwards-compatibility, if this input is
        ``None``, the input from `browser_semaphore` will be used in its
        place (i.e. the searches and file downloads will be limited
        using the same semaphore). By default, ``None``.
    browser_semaphore : :class:`asyncio.Semaphore`, optional
        Semaphore instance that can be used to limit the number of
        playwright browsers used to download files open concurrently.
        If ``None``, no limits are applied. By default, ``None``.
    task_name : str, optional
        Optional task name to use in :func:`asyncio.create_task`.
        By default, ``None``.
    use_fallback_per_query : bool, default=True
        Option to use the fallback list of search engines on a per-query
        basis. This means if a single query fails with one search
        engine, the fallback search engines will be attempted for that
        query. If this input is ``False``, the fallback search engines
        are only used if *all* search queries fail for a single search
        engine. By default, ``True``.
    on_search_complete_hook : callable, optional
        If provided, this async callable will be called after the search
        engine links have been retrieved. A single argument will be
        passed to this function containing a list of URL's that were the
        result of the search queries (this list cna be empty if the
        search failed). By default, ``None``.
    **kwargs
        Keyword-argument pairs to initialize
        :class:`elm.web.file_loader.AsyncWebFileLoader`. This input can
        also include and any/all of the following keywords:

            - ddg_api_kwargs
            - google_cse_api_kwargs
            - google_serper_api_kwargs
            - google_serpapi_kwargs
            - tavily_api_kwargs
            - ddgs_kwargs
            - cf_google_se_kwargs
            - pw_bing_se_kwargs
            - pw_ddg_se_kwargs
            - pw_google_cse_kwargs
            - pw_google_se_kwargs
            - pw_yahoo_se_kwargs
            - pw_launch_kwargs

        Each of these inputs should be a dictionary with
        keyword-argument pairs that you can use to initialize the search
        engines in the `search_engines` input. If ``pw_launch_kwargs``
        is detected, it will be added to the kwargs for all of the
        Playwright-based search engines so that you do not have to
        repeatedly specify the launch parameters. For example, you may
        specify ``pw_launch_kwargs={"headless": False}`` to
        have all Playwright-based searches show the browser and _also_
        specify ``google_serper_api_kwargs={"api_key": "..."}`` to
        specify the API key for the Google Serper search.

    Returns
    -------
    list of :class:`elm.web.document.BaseDocument`
        List of documents representing the top `num_urls` results from
        the google searches across all `queries`.
    """
    if search_semaphore is None:
        # backward-compatibility
        search_semaphore = browser_semaphore

    fpq = use_fallback_per_query
    ignore, kwargs = _handle_old_ignore_key(url_ignore_substrings, kwargs)
    urls = await search_with_fallback(queries, search_engines=search_engines,
                                      num_urls=num_urls,
                                      url_ignore_substrings=ignore,
                                      url_keep_substrings=url_keep_substrings,
                                      browser_semaphore=search_semaphore,
                                      task_name=task_name,
                                      use_fallback_per_query=fpq, **kwargs)
    if on_search_complete_hook is not None:
        await on_search_complete_hook(urls)

    logger.debug("Downloading documents for URLS: \n\t-%s", "\n\t-".join(urls))
    logger.trace("kwargs for AsyncWebFileLoader:\n%s",
                 pprint.PrettyPrinter().pformat(kwargs))
    file_loader = AsyncWebFileLoader(browser_semaphore=browser_semaphore,
                                     **kwargs)
    docs = await load_docs(urls, file_loader)
    return docs


async def search_with_fallback_with_attrs(queries, search_engines=_DEFAULT_SE,
                                          num_urls=None,
                                          url_ignore_substrings=None,
                                          url_keep_substrings=None,
                                          browser_semaphore=None,
                                          task_name=None,
                                          use_fallback_per_query=True,
                                          **kwargs):
    """Retrieve search query URLs using multiple search engines if needed

    Parameters
    ----------
    queries : collection of str
        Collection of strings representing google queries. Documents for
        the top `num_urls` google search results (from all of these
        queries _combined_ will be returned from this function.
    search_engines : iterable of str
        Ordered collection of search engine names to attempt for web
        search. If the first search engine in the list returns a set
        of URLs, then iteration will end and documents for each URL will
        be returned. Otherwise, the next engine in this list will be
        used to run the web search. If this also fails, the next engine
        is used and so on. If all web searches fail, an empty list is
        returned. See :obj:`~elm.web.search.run.SEARCH_ENGINE_OPTIONS`
        for supported search engine options.
        By default, ``("PlaywrightGoogleLinkSearch", )``.
    num_urls : int, optional
        Number of unique top Google search result to return as docs. The
        google search results from all queries are interleaved and the
        top `num_urls` unique URL's are downloaded as docs. If this
        number is less than ``len(queries)``, some of your queries may
        not contribute to the final output. By default, ``None``, which
        sets ``num_urls = 3 * len(queries)``.
    url_ignore_substrings : iterable of str, optional
        Optional URL components to blacklist. For example, supplying
        `url_ignore_substrings={"wikipedia.org"}` will ignore all URLs
        that contain "wikipedia.org". Substrings are applied
        case-insensitively. By default, ``None``.
    url_keep_substrings : list of str, optional
        URL substrings that should be included in search results even if
        they match an ignore substring. Substrings are applied
        case-insensitively. By default, ``None``.
    browser_semaphore : :class:`asyncio.Semaphore`, optional
        Semaphore instance that can be used to limit the number of
        playwright browsers open concurrently. If ``None``, no limits
        are applied. By default, ``None``.
    task_name : str, optional
        Optional task name to use in :func:`asyncio.create_task`.
        By default, ``None``.
    use_fallback_per_query : bool, default=True
        Option to use the fallback list of search engines on a per-query
        basis. This means if a single query fails with one search
        engine, the fallback search engines will be attempted for that
        query. If this input is ``False``, the fallback search engines
        are only used if *all* search queries fail for a single search
        engine. By default, ``True``.
    **kwargs
        Keyword-argument pairs to initialize search engines. This input
        can include and any/all of the following keywords:

            - ddg_api_kwargs
            - google_cse_api_kwargs
            - google_serper_api_kwargs
            - google_serpapi_kwargs
            - tavily_api_kwargs
            - ddgs_kwargs
            - cf_google_se_kwargs
            - pw_bing_se_kwargs
            - pw_ddg_se_kwargs
            - pw_google_cse_kwargs
            - pw_google_se_kwargs
            - pw_yahoo_se_kwargs
            - pw_launch_kwargs

        Each of these inputs should be a dictionary with
        keyword-argument pairs that you can use to initialize the search
        engines in the `search_engines` input. If ``pw_launch_kwargs``
        is detected, it will be added to the kwargs for all of the
        PLaywright-based search engines so that you do not have to
        repeatedly specify the launch parameters. For example, you may
        specify ``pw_launch_kwargs={"headless": False}`` to
        have all Playwright-based searches show the browser and _also_
        specify ``google_serper_api_kwargs={"api_key": "..."}`` to
        specify the API key for the Google Serper search.

    Returns
    -------
    list of dict
        Selected URL records with their ``"url"`` and
        ``"search_engines"`` values (empty if search failed).

    Raises
    ------
    ELMInputError
        If `search_engines` input is empty.
    """
    num_urls = num_urls or 3 * len(queries)
    if len(search_engines) < 1:
        msg = f"Must provide at least one search engine! Got {search_engines=}"
        logger.error(msg)
        raise ELMInputError(msg)

    ignore, kwargs = _handle_old_ignore_key(url_ignore_substrings, kwargs)
    if use_fallback_per_query:
        results = await _multi_se_search(search_engines, queries, num_urls,
                                         ignore, url_keep_substrings,
                                         browser_semaphore, task_name, kwargs)
        if results:
            return results
    else:
        for se_name in search_engines:
            results = await _single_se_search(se_name, queries, num_urls,
                                              ignore, url_keep_substrings,
                                              browser_semaphore, task_name,
                                              kwargs, raw=False)
            if results:
                return results

    logger.warning("No web results found using %d search engines: %r",
                   len(search_engines), search_engines)
    return []


async def search_with_fallback(queries, search_engines=_DEFAULT_SE,
                               num_urls=None, url_ignore_substrings=None,
                               url_keep_substrings=None,
                               browser_semaphore=None, task_name=None,
                               use_fallback_per_query=True, **kwargs):
    """Retrieve search query URLs using multiple search engines if needed

    Parameters
    ----------
    queries : collection of str
        Collection of strings representing google queries. Documents for
        the top `num_urls` google search results (from all of these
        queries _combined_ will be returned from this function.
    search_engines : iterable of str
        Ordered collection of search engine names to attempt for web
        search. If the first search engine in the list returns a set
        of URLs, then iteration will end and documents for each URL will
        be returned. Otherwise, the next engine in this list will be
        used to run the web search. If this also fails, the next engine
        is used and so on. If all web searches fail, an empty list is
        returned. See :obj:`~elm.web.search.run.SEARCH_ENGINE_OPTIONS`
        for supported search engine options.
        By default, ``("PlaywrightGoogleLinkSearch", )``.
    num_urls : int, optional
        Number of unique top Google search result to return as docs. The
        google search results from all queries are interleaved and the
        top `num_urls` unique URL's are downloaded as docs. If this
        number is less than ``len(queries)``, some of your queries may
        not contribute to the final output. By default, ``None``, which
        sets ``num_urls = 3 * len(queries)``.
    url_ignore_substrings : iterable of str, optional
        Optional URL components to blacklist. For example, supplying
        `url_ignore_substrings={"wikipedia.org"}` will ignore all URLs
        that contain "wikipedia.org". Substrings are applied
        case-insensitively. By default, ``None``.
    url_keep_substrings : list of str, optional
        URL substrings that should be included in search results even if
        they match an ignore substring. Substrings are applied
        case-insensitively. By default, ``None``.
    browser_semaphore : :class:`asyncio.Semaphore`, optional
        Semaphore instance that can be used to limit the number of
        playwright browsers open concurrently. If ``None``, no limits
        are applied. By default, ``None``.
    task_name : str, optional
        Optional task name to use in :func:`asyncio.create_task`.
        By default, ``None``.
    use_fallback_per_query : bool, default=True
        Option to use the fallback list of search engines on a per-query
        basis. This means if a single query fails with one search
        engine, the fallback search engines will be attempted for that
        query. If this input is ``False``, the fallback search engines
        are only used if *all* search queries fail for a single search
        engine. By default, ``True``.
    **kwargs
        Keyword-argument pairs to initialize search engines. This input
        can include and any/all of the following keywords:

            - ddg_api_kwargs
            - google_cse_api_kwargs
            - google_serper_api_kwargs
            - google_serpapi_kwargs
            - tavily_api_kwargs
            - ddgs_kwargs
            - cf_google_se_kwargs
            - pw_bing_se_kwargs
            - pw_ddg_se_kwargs
            - pw_google_cse_kwargs
            - pw_google_se_kwargs
            - pw_yahoo_se_kwargs
            - pw_launch_kwargs

        Each of these inputs should be a dictionary with
        keyword-argument pairs that you can use to initialize the search
        engines in the `search_engines` input. If ``pw_launch_kwargs``
        is detected, it will be added to the kwargs for all of the
        PLaywright-based search engines so that you do not have to
        repeatedly specify the launch parameters. For example, you may
        specify ``pw_launch_kwargs={"headless": False}`` to
        have all Playwright-based searches show the browser and _also_
        specify ``google_serper_api_kwargs={"api_key": "..."}`` to
        specify the API key for the Google Serper search.

    Returns
    -------
    set
        Set of URL's for the queries (empty if search failed).

    Raises
    ------
    ELMInputError
        If `search_engines` input is empty.
    """
    results = await search_with_fallback_with_attrs(
        queries, search_engines=search_engines, num_urls=num_urls,
        url_ignore_substrings=url_ignore_substrings,
        url_keep_substrings=url_keep_substrings,
        browser_semaphore=browser_semaphore, task_name=task_name,
        use_fallback_per_query=use_fallback_per_query, **kwargs
    )
    return {result["url"] for result in results}


async def search_all_se(queries, search_engines=_DEFAULT_SE,
                        num_urls=None, url_ignore_substrings=None,
                        url_keep_substrings=None, browser_semaphore=None,
                        task_name=None, **kwargs):
    """Retrieve search query URLs using multiple search engines if needed

    Parameters
    ----------
    queries : collection of str
        Collection of strings representing google queries. Documents for
        the top `num_urls` google search results (from all of these
        queries _combined_ will be returned from this function.
    search_engines : iterable of str
        Ordered collection of search engine names to attempt for web
        search. If the first search engine in the list returns a set
        of URLs, then iteration will end and documents for each URL will
        be returned. Otherwise, the next engine in this list will be
        used to run the web search. If this also fails, the next engine
        is used and so on. If all web searches fail, an empty list is
        returned. See :obj:`~elm.web.search.run.SEARCH_ENGINE_OPTIONS`
        for supported search engine options.
        By default, ``("PlaywrightGoogleLinkSearch", )``.
    num_urls : int, optional
        Number of unique top Google search result to return as docs. The
        google search results from all queries are interleaved and the
        top `num_urls` unique URL's are downloaded as docs. If this
        number is less than ``len(queries)``, some of your queries may
        not contribute to the final output. By default, ``None``, which
        sets ``num_urls = 3 * len(queries)``.
    url_ignore_substrings : iterable of str, optional
        Optional URL components to blacklist. For example, supplying
        `url_ignore_substrings={"wikipedia.org"}` will ignore all URLs
        that contain "wikipedia.org". Substrings are applied
        case-insensitively. By default, ``None``.
    url_keep_substrings : list of str, optional
        URL substrings that should be included in search results even if
        they match an ignore substring. Substrings are applied
        case-insensitively. By default, ``None``.
    browser_semaphore : :class:`asyncio.Semaphore`, optional
        Semaphore instance that can be used to limit the number of
        playwright browsers open concurrently. If ``None``, no limits
        are applied. By default, ``None``.
    task_name : str, optional
        Optional task name to use in :func:`asyncio.create_task`.
        By default, ``None``.
    **kwargs
        Keyword-argument pairs to initialize search engines. This input
        can include and any/all of the following keywords:

            - ddg_api_kwargs
            - google_cse_api_kwargs
            - google_serper_api_kwargs
            - google_serpapi_kwargs
            - tavily_api_kwargs
            - ddgs_kwargs
            - cf_google_se_kwargs
            - pw_bing_se_kwargs
            - pw_ddg_se_kwargs
            - pw_google_cse_kwargs
            - pw_google_se_kwargs
            - pw_yahoo_se_kwargs
            - pw_launch_kwargs

        Each of these inputs should be a dictionary with
        keyword-argument pairs that you can use to initialize the search
        engines in the `search_engines` input. If ``pw_launch_kwargs``
        is detected, it will be added to the kwargs for all of the
        PLaywright-based search engines so that you do not have to
        repeatedly specify the launch parameters. For example, you may
        specify ``pw_launch_kwargs={"headless": False}`` to
        have all Playwright-based searches show the browser and _also_
        specify ``google_serper_api_kwargs={"api_key": "..."}`` to
        specify the API key for the Google Serper search.

    Returns
    -------
    list of list of dict
        List of search results for each query, where each search result
        is represented as a dictionary containing the following keys:

            - url: URL of the search result
            - query: The search query that resulted in this search result
            - search_engine: The search engine that returned this result
            - query_rank: The rank of this search result for the query

        Other keys such as "attrs" may also be included depending on the
        search engine.


    Raises
    ------
    ELMInputError
        If `search_engines` input is empty.
    """
    logger.debug("Running %d queries over these search engines: %r\n"
                 "Queries:\n\t- %s", len(queries), search_engines,
                 "\n\t- ".join(queries))
    num_urls = num_urls or 3 * len(queries)
    if len(search_engines) < 1:
        msg = f"Must provide at least one search engine! Got {search_engines=}"
        logger.error(msg)
        raise ELMInputError(msg)

    ignore, kwargs = _handle_old_ignore_key(url_ignore_substrings, kwargs)
    searchers = [asyncio.create_task(
        _single_se_search(se_name, queries, num_urls, ignore,
                          url_keep_substrings, browser_semaphore,
                          task_name, kwargs, raw=True),
        name=task_name) for se_name in search_engines]

    return await asyncio.gather(*searchers)


async def load_docs(sources, file_loader):
    """Load a document for each input URL

    Parameters
    ----------
    sources : iterable of str
        Iterable of URL's or filepaths (as strings) to fetch.
    file_loader : class:`elm.web.file_loader.AsyncWebFileLoader`
        File loader instance used to fetch content from URL's.

    Returns
    -------
    list
        List of non-empty document instances containing information from
        the URL's. If a URL could not be fetched (i.e. document instance
        is empty), it will not be included in the output list.
    """
    logger.trace("Downloading docs for the following sources:\n%r", sources)
    docs = await file_loader.fetch_all(*sources)
    logger.debug("Loaded %d docs from %d sources", len(docs), len(sources))
    docs = [doc for doc in docs if not doc.empty]
    if len(docs) == 1:
        logger.debug("%d doc is not empty", len(docs))
    else:
        logger.debug("%d docs are not empty", len(docs))

    page_lens = {}
    for doc in docs:
        source = doc.attrs.get("source", "Unknown")
        page_lens.setdefault(source, []).append(len(doc.pages))
    page_lens = {k: v if len(v) > 1 else v[0] for k, v in page_lens.items()}
    logger.debug("Loaded the following number of pages for docs:\n%s",
                 pprint.PrettyPrinter().pformat(page_lens))
    return docs


async def _single_se_search(se_name, queries, num_urls, url_ignore_substrings,
                            url_keep_substrings, browser_sem, task_name,
                            kwargs, raw=False):
    """Search for links using a single search engine"""
    se_name_out = _validate_se_name(se_name)
    logger.debug("Searching web using %r", se_name)
    links = await _run_search(se_name, queries, browser_sem, task_name,
                              kwargs, raw)
    if raw:
        return [link[0] for link in links]
    paired_results = [(results[0], se_name_out) for results in links]
    return _down_select_urls(paired_results, [se_name_out], num_urls=num_urls,
                             url_ignore_substrings=url_ignore_substrings,
                             url_keep_substrings=url_keep_substrings)


async def _multi_se_search(search_engines, queries, num_urls,
                           url_ignore_substrings, url_keep_substrings,
                           browser_sem, task_name, kwargs):
    outputs = {query: ([], None) for query in queries}
    remaining_queries = list(queries)
    ordered_se_names_out = []
    for se_name in search_engines:
        se_name_out = _validate_se_name(se_name)
        ordered_se_names_out.append(se_name_out)

        logger.debug("Searching web using %r", se_name)
        links = await _run_search(se_name, remaining_queries, browser_sem,
                                  task_name, kwargs, raw=False)
        logger.trace("Links: %r", links)

        failed_queries = []
        for query, se_result in zip(remaining_queries, links):
            if not se_result or not se_result[0]:
                failed_queries.append(query)
                continue
            outputs[query] = (se_result[0], se_name_out)

        remaining_queries = failed_queries
        logger.trace("Remaining queries to search: %r", remaining_queries)

        if not remaining_queries:
            break

    return _down_select_urls(outputs.values(), ordered_se_names_out,
                             num_urls=num_urls,
                             url_ignore_substrings=url_ignore_substrings,
                             url_keep_substrings=url_keep_substrings)


async def _run_search(se_name, queries, browser_sem, task_name, kwargs, raw):
    """Run a search for multiple queries on a single search engine"""
    searchers = [asyncio.create_task(_single_query_search(se_name, query,
                                                          browser_sem, kwargs,
                                                          raw),
                                     name=task_name) for query in queries]
    return await asyncio.gather(*searchers)


async def _single_query_search(se_name, query, browser_sem, kwargs, raw):
    """Execute a single search query on a single search engine"""
    try:
        search_engine, uses_browser = _init_se(se_name, kwargs)
    except Exception as e:
        logger.error("Could not instantiate %s", se_name)
        logger.exception(e)
        return [[]]

    if uses_browser:
        # help avoid some detection by staggering the browser launches
        await asyncio.sleep(random.uniform(1, 10))
        return await _single_query_pw(search_engine, query,
                                      browser_sem=browser_sem,
                                      raw=raw)

    return await _single_query_api(search_engine, query, raw=raw)


async def _single_query_pw(search_engine, question, browser_sem, raw=False):
    """Perform a single browser-based search"""
    if browser_sem is None:
        browser_sem = AsyncExitStack()

    logger.trace("Single search browser_semaphore=%r", browser_sem)
    async with browser_sem:
        logger.trace("Starting %s search for %r with browser_semaphore=%r",
                     search_engine._SE_NAME, question, browser_sem)
        return await search_engine.results(question,
                                           num_results=_RESULTS_PER_QUERY,
                                           raw=raw)


async def _single_query_api(search_engine, question, raw=False):
    """Perform a single api-based search"""
    logger.trace("Starting %s search for %r", search_engine._SE_NAME, question)
    return await search_engine.results(question,
                                       num_results=_RESULTS_PER_QUERY,
                                       raw=raw)


def _init_se(se_name, kwargs):
    """Initialize a search engine class"""
    se_class, uses_browser, kwarg_key = SEARCH_ENGINE_OPTIONS[se_name]
    init_kwargs = {}
    if uses_browser:
        init_kwargs = kwargs.get("pw_launch_kwargs", {})

    # Cannot use 'pop' here because _run_search is invoked once per query.
    init_kwargs.update(kwargs.get(kwarg_key, {}))
    search_engine = se_class(**init_kwargs)
    if kwargs.get("on_search_hook") is not None:
        search_engine.on_search_hook = kwargs["on_search_hook"]
    return search_engine, uses_browser


def _down_select_urls(search_results, search_engines, num_urls=5,
                      url_ignore_substrings=None, url_keep_substrings=None):
    """Select top URLs and associate each with its source search engines"""
    url_ignore_substrings = _as_set(url_ignore_substrings)
    url_keep_substrings = _as_set(url_keep_substrings)
    all_urls = chain.from_iterable(zip_longest(*[
        results for results, __ in search_results
    ]))
    ordered_selected_urls = []
    for url in all_urls:
        if not url:
            continue

        is_whitelisted = any(substr in url for substr in url_keep_substrings)
        is_blacklisted = any(substr in url for substr in url_ignore_substrings)
        if not is_whitelisted and is_blacklisted:
            continue

        if url in ordered_selected_urls:
            continue
        if len(ordered_selected_urls) == num_urls:
            break
        ordered_selected_urls.append(url)

    engine_priority = {engine: index
                       for index, engine in enumerate(search_engines)}
    results_by_url = {url: set() for url in ordered_selected_urls}
    for result, se_name in search_results:
        if se_name is None:
            continue
        for url in result:
            if url in results_by_url:
                results_by_url[url].add(se_name)

    return [{"url": url,
             "search_engines": sorted(results_by_url[url],
                                      key=engine_priority.__getitem__)}
            for url in ordered_selected_urls]


def _as_set(user_input):
    """Convert user input (possibly None or str) to set of strings"""
    if isinstance(user_input, str):
        user_input = {user_input}
    return {substr.casefold() for substr in (user_input or [])}


def _validate_se_name(se_name):
    """Validate user search engine name input"""
    if se_name not in SEARCH_ENGINE_OPTIONS:
        msg = (f"'se_name' must be one of: {list(SEARCH_ENGINE_OPTIONS)}\n"
               f"Got {se_name=}")
        logger.error(msg)
        raise ELMKeyError(msg)

    return SEARCH_ENGINE_OPTIONS[se_name].se_class._SE_NAME


def _handle_old_ignore_key(url_ignore_substrings, kwargs):
    """Handle old input gracefully"""
    old_ignore_key = kwargs.pop("ignore_url_parts", None)
    if old_ignore_key is None:
        return url_ignore_substrings, kwargs

    msg = ("`ignore_url_parts` is deprecated. Please use "
           "`url_ignore_substrings` instead.")
    warn(msg, DeprecationWarning)
    if url_ignore_substrings is not None:
        msg = ("Got both `ignore_url_parts` and `url_ignore_substrings`. "
               "Using `url_ignore_substrings` and ignoring "
               "`ignore_url_parts`.")
        warn(msg, UserWarning)
    else:
        url_ignore_substrings = old_ignore_key

    return url_ignore_substrings, kwargs
