import json
import re
import logging

from helpers.custom_logger import log_custom
from agents.plan_agent import _compact_rules_query

logger = logging.getLogger(__name__)

def build_context(history: list[dict], max_turns: int = 5) -> str:
    """Build a compact conversation context string from the most recent turns."""
    if not history:
        return ""
    # Keep only the last N user+assistant turn pairs.
    recent = history[-(max_turns * 2):]
    lines = [f"{e['role'].capitalize()}: {e['content']}" for e in recent]
    return "\n".join(lines)