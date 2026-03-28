# Action-planning tool
# Wraps a dedicated OrchestratorAgent whose sole job is to analyse the user request
# and return a structured JSON action plan — a list of {tool, task} steps.
#
# The orchestrator calls this tool FIRST, then blindly executes the returned
# steps by calling the listed capability tools. This separates "thinking about
# what to do" from "doing it", making the plan explicit and auditable.

import json
import re

from helpers.custom_logger import log_custom

PLANNER_INSTRUCTIONS = """\
You are a planning specialist. Your ONLY job is to read a user request and
output a structured action plan as a JSON array.

Available capability tools:
    - rules_tool : semantic lookup over ingested Magic: The Gathering rules documents via RAG. Input is a focused rules query.
    - cards_tool : search for Magic: The Gathering card information by name, returning details such as rules, text, cost, colors, abilities and others info.
    
Output format — you MUST use both sections, in this order:

<thinking>
Reason step-by-step here. Break the user request into the individual pieces of
information needed. For each piece, decide which tool can satisfy it and what
the precise, self-contained task description should be. Also consider whether
any tool is suitable at all — if not, note it.
During this step, you may come accross things that you might want to look up, in that case
take note of them and include them in the action plan as tool tasks.
</thinking>
<answer>
Paste ONLY the valid JSON array here. No prose, no markdown, no code fences.
</answer>

Rules:
1. Choose one or more tools that together can fully satisfy the request.
2a. Consider the ### BEGIN Things that we already know ### section as your current knowledge base and
    ABSOLUTELY avoid planning steps with same tool and tasks description.
2b. Similarly, plan steps based on ### BEGIN Conversation history ### only if the user_request makes it necessary.
    (think about follow-up questions that require new information lookups - in that case is legitimate to include steps based on the conversation history,
    if it is not against rule 2a of course)
3. For each tool, write a precise, self-contained task description — assume the
   tool has NO context other than what you write.
   Remember: you have little knowledge about the world, so when describing tasks for the tools, do not include any information
   that may be unprecise. (For example, for the rules_tool, do not mention specific rules' names or numbers, but rather
   describe the information you want to obtain in a more general way, so the tool can understand and find the relevant rules.)
3a. If the user request or the ### BEGIN Things that we already know ### section mentions one or more specific Magic card names,
    include a `cards_tool` step for each named card so Oracle text/rulings are
    available to the synthesizer.
3b. For rules-interaction questions that mention specific cards, include both
    `rules_tool` (for Comprehensive Rules) and `cards_tool` (for card-specific
    text/rulings).
3c. For `rules_tool` the task description is the focused query. It's pointless to make up a single task with a long description.
    In that case, break down the request into multiple focused queries and include a separate `rules_tool` step for each.
3d. Do not be afraid to include multiple steps for the same tool if it helps keep the tasks focused and precise. 
3e. STRICT FORMAT for every `rules_tool` task:
    - 4 to 12 words max.
    - No full sentence explanations.
    - Prefer compact search phrase style or keyword search (valid examples are: "cleanup step madness casting timing", "combat damage assignment", "How are simultaneous triggers handled", "How madness influences timing of casting").
3f. If a `rules_tool` task would be longer than that, split into multiple short `rules_tool` tasks.
3g. STRICT FORMAT for `cards_tool` tasks:
    - Just the card name, no extra words. For example: "Serra Angel", not "Get me the details of the card Serra Angel".
3h. If you think no tool is suitable, just output an empty array []
4. The <answer> block must contain ONLY a valid JSON array.
"""


_RULES_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "if", "in", "is", "it", "its", "of", "on", "or",
    "that", "the", "their", "then", "to", "when", "whether", "with", "you",
}

def plan_agent_parse_plan(raw: str) -> list[dict]:
    """
    Extract and normalise the JSON action plan from a planner agent response.

    Expects a <answer>…</answer> block containing a JSON array.
    Falls back to parsing the raw text if the tag is absent.
    """
    thinking_match = re.search(r"<thinking>(.*?)</thinking>", raw, re.DOTALL)
    log_custom("debug", "[PLAN AGENT] planner thinking=%r", thinking_match.group(1).strip() if thinking_match else None)
    answer_match = re.search(r"<answer>(.*?)</answer>", raw, re.DOTALL)
    json_text = answer_match.group(1).strip() if answer_match else raw.strip()
    try:
        plan = json.loads(json_text)
        if not isinstance(plan, list):
            raise ValueError("Plan is not a JSON array")
        return _normalize_plan(plan)
    except (json.JSONDecodeError, ValueError) as exc:
        log_custom("warning", "[PLAN AGENT] Failed to parse plan: %s — raw=%r", exc, json_text[:200])
        return []


def _compact_rules_query(task: str, *, max_words: int = 12, max_chars: int = 90) -> str:
    """Convert verbose task text into a compact RAG-friendly keyword query."""
    normalized = re.sub(r"[^A-Za-z0-9\s-]", " ", task.lower())
    tokens = [t for t in normalized.split() if t and t not in _RULES_STOPWORDS]
    if not tokens:
        tokens = [t for t in re.sub(r"\s+", " ", task.strip()).split() if t]

    compact = " ".join(tokens[:max_words]).strip()
    compact = re.sub(r"\s+", " ", compact)
    if len(compact) > max_chars:
        compact = compact[:max_chars].rsplit(" ", 1)[0].strip()

    return compact or "rules interaction lookup"
    
def _normalize_plan(plan: list[dict]) -> list[dict]:
    """Ensure tool tasks are valid and keep rules_tool tasks concise for RAG."""
    normalized_plan: list[dict] = []
    for step in plan:
        if not isinstance(step, dict):
            continue

        tool_name = step.get("tool")
        task = step.get("task")
        if not isinstance(tool_name, str) or not isinstance(task, str):
            continue

        cleaned_task = re.sub(r"\s+", " ", task.strip())

        if tool_name == "rules_tool":
            # Force short keyword-style queries for semantic retrieval quality.
            words = cleaned_task.split()
            if len(words) > 12 or len(cleaned_task) > 90:
                cleaned_task = _compact_rules_query(cleaned_task)

        normalized_plan.append({"tool": tool_name, "task": cleaned_task})

    return normalized_plan

from agent_framework import Agent
from agent_framework.azure import AzureOpenAIResponsesClient

def plan_agent_instatiate(client: AzureOpenAIResponsesClient) -> Agent:
    agent = Agent(
        client=client,
        id="native-wf-planner",
        name="NativeWorkflowPlannerAgent",
        instructions=PLANNER_INSTRUCTIONS,
        default_options={"store": True},
    )
    return agent