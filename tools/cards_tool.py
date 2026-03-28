from typing import Annotated
import os
import ssl

from agent_framework import tool
from pydantic import Field
import urllib.parse
import certifi
import requests
from requests.adapters import HTTPAdapter
from urllib3.poolmanager import PoolManager
import urllib3
from helpers.custom_logger import log_custom


class _SSLContextAdapter(HTTPAdapter):
    def __init__(self, ssl_context: ssl.SSLContext, **kwargs):
        self._ssl_context = ssl_context
        super().__init__(**kwargs)

    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        pool_kwargs["ssl_context"] = self._ssl_context
        self.poolmanager = PoolManager(
            num_pools=connections,
            maxsize=maxsize,
            block=block,
            **pool_kwargs,
        )


def _build_ssl_context() -> ssl.SSLContext:
    # Keep behavior aligned with ingestion TLS handling.
    ssl_context = ssl.create_default_context(cafile=certifi.where())

    relax_x509_strict = (
        os.environ.get("RAG_HTTP_RELAX_X509_STRICT", "false").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    if relax_x509_strict and hasattr(ssl, "VERIFY_X509_STRICT"):
        ssl_context.verify_flags &= ~ssl.VERIFY_X509_STRICT

    ca_bundle = os.environ.get("RAG_HTTP_CA_BUNDLE", "").strip()
    if ca_bundle:
        if not os.path.isfile(ca_bundle):
            raise ValueError(f"RAG_HTTP_CA_BUNDLE does not point to a file: {ca_bundle}")
        ssl_context.load_verify_locations(cafile=ca_bundle)

    return ssl_context


def _build_requests_session() -> requests.Session:
    session = requests.Session()

    insecure_skip_verify = (
        os.environ.get("RAG_HTTP_INSECURE_SKIP_VERIFY", "false").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    if insecure_skip_verify:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        session.verify = False
        return session

    adapter = _SSLContextAdapter(_build_ssl_context())
    session.mount("https://", adapter)
    return session


def _cards_lookup(card_name: str) -> str:
    """
    Core Scryfall lookup — callable directly from a coded workflow without going
    through the @tool wrapper.

    # Agent Framework coded-workflow pattern (direct invocation):
    # https://github.com/microsoft/agent-framework/blob/main/python/samples/01-get-started/01_hello_agent.py
    """
    log_custom("debug", "[TOOL] tool=cards_tool input card_name=%r", card_name)

    # Encode the card name to be URL safe
    encoded_argument = urllib.parse.quote(card_name)

    # Construct the URL
    url = f"https://api.scryfall.com/cards/named?fuzzy={encoded_argument}"

    try:
        with _build_requests_session() as session:
            # Make the first GET request (card general info)
            response = session.get(url, timeout=15)
            log_custom("debug", "[TOOL] tool=cards_tool first request url=%r status_code=%d", url, response.status_code)

            if response.status_code != 200:
                log_custom("debug", "[TOOL] tool=cards_tool output=<Error> first request failed")
                return "Error"

            # Parse the response and make the second GET request (card rulings)
            response_obj = response.json()
            url2 = response_obj["rulings_uri"]
            response2 = session.get(url2, timeout=15)
            log_custom("debug", "[TOOL] tool=cards_tool second request url=%r status_code=%d", url2, response2.status_code)
    except (requests.RequestException, KeyError, ValueError) as ex:
        if "CERTIFICATE_VERIFY_FAILED" in str(ex):
            log_custom(
                "warning",
                "[TOOL] tool=cards_tool tls verify failed; set RAG_HTTP_CA_BUNDLE or RAG_HTTP_INSECURE_SKIP_VERIFY=true",
            )
        log_custom("warning", "[TOOL] tool=cards_tool exception=%r", ex)
        return "Error"

    if response2.status_code == 200:
        log_custom("debug", "[TOOL] tool=cards_tool output=<OK>")
        return response.text + " " + response2.text
    else:
        log_custom("debug", "[TOOL] tool=cards_tool output=<Error>")
        return "Error"


@tool(approval_mode="never_require")
def cards_tool(
    card_name: Annotated[str, Field(description="A focused query to run against card database accepting the name of a card.")],
) -> str:
    """
    Executes database search of a specific card and retrieve information about a card, such as rules, text, cost, colors, abilities an others info.
    Input is always a card name, and output is json with card details.

    # Tool decorator docs (Agent Framework):
    # https://github.com/microsoft/agent-framework/blob/main/python/samples/01-get-started/02_add_tools.py
    """
    return _cards_lookup(card_name)
