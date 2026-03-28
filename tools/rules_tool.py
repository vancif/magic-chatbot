from typing import Annotated

from agent_framework import tool
from pydantic import Field

from tools.rag_store import get_rag_store
from helpers.custom_logger import log_custom


async def _rules_lookup(rules_query: str) -> str:
    """
    Core RAG lookup — callable directly from a coded workflow without going
    through the @tool wrapper.

    # Agent Framework coded-workflow pattern (direct agent/tool invocation):
    # https://github.com/microsoft/agent-framework/blob/main/python/samples/01-get-started/01_hello_agent.py
    """
    log_custom("debug", "[TOOL] tool=rules_tool input rules_query=%r", rules_query)

    rag_results = await get_rag_store().search(rules_query, top_k=3, max_distance=1.3)
    if not rag_results:
        output = "Search produced no results"
        log_custom("debug", "[TOOL] tool=rules_tool output=%r", output)
        return output

    lines = []
    for idx, row in enumerate(rag_results, start=1):
        source = row.get("source") or "unknown"
        distance = row.get("distance")
        formatted_distance = f"{distance:.4f}" if isinstance(distance, (int, float)) else "n/a"
        lines.append(
            f"[{idx}] source={source} chunk={row.get('chunk_index', -1)} distance={formatted_distance}\n"
            f"{row.get('text', '')}"
        )

    output = "\n\n".join(lines)
    log_custom("debug", "[TOOL] tool=rules_tool output=<rag %s chunks>", len(rag_results))
    log_custom("debug", "[TOOL] tool=rules_tool output=%r", output)
    return output


@tool(approval_mode="never_require")
async def rules_tool(
    rules_query: Annotated[str, Field(description="A focused query to run against ingested Magic: The Gathering rules documents.")],
) -> str:
    """
    Executes semantic retrieval over the local RAG vector store for game rules.

    # Tool decorator docs (Agent Framework):
    # https://github.com/microsoft/agent-framework/blob/main/python/samples/01-get-started/02_add_tools.py
    """
    return await _rules_lookup(rules_query)
