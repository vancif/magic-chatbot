from agent_framework import Executor, WorkflowContext, handler

from helpers.custom_logger import log_custom
from tools.cards_tool import _cards_lookup
from tools.rules_tool import _rules_lookup
from models import KnowledgeItem

class ExecuteExecutor(Executor):
    def __init__(self):
        super().__init__(id="execute")

    @handler
    async def process(self, steps: list[dict[str, str]], ctx: WorkflowContext[str]) -> None:
        parts: list[str] = []

        current_session = ctx.get_state("session", None)
        current_knowledge: list[KnowledgeItem] = []
        if current_session is not None:
            current_knowledge = current_session.knowledge

        for item in current_knowledge:
            log_custom("debug", "[EXECUTE EXECUTOR] EXISTING knowledge tool=%r task=%r result=%r", item['tool'], item['task'], item['result'])

        for step in steps:
            tool_name = step.get("tool", "")
            task = step.get("task", "")
            if tool_name == "rules_tool":
                result = await _rules_lookup(task)
            elif tool_name == "cards_tool":
                result = _cards_lookup(task)
            else:
                result = f"[Unknown tool '{tool_name}' — step skipped]"
            current_knowledge.append(KnowledgeItem(tool=tool_name, task=task, result=result))
            log_custom("debug", "[EXECUTE EXECUTOR] NEW tool=%r task=%r result=%r", tool_name, task, result)

        current_session.knowledge = current_knowledge
        ctx.set_state("session", current_session)

        # Extract all the knowledge into a single string to pass to the writer agent
        for item in current_knowledge:
            part = f"[{item['tool']}] {item['task']}: {item['result']}"
            parts.append(part)

        gathered = "\n\n---\n\n".join(parts)
        ctx.set_state("gathered_knowledge", gathered) # To be red by the writer agent in the next step
        await ctx.send_message(gathered)