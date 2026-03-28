import json
from typing import Any

from agent_framework import Agent, Executor, WorkflowContext, handler

from agents.plan_agent import plan_agent_parse_plan
from helpers.custom_logger import log_custom
from models import KnowledgeItem, WorkflowSession


class ExplainerExecutor(Executor):
    def __init__(self, agent: Agent):
        super().__init__(id="explainer")
        self._agent = agent

    @handler
    async def process(self, payload: dict[str, Any], ctx: WorkflowContext[Any, str]) -> None:
        raw_session = payload.get("session")
        if not raw_session:
            await ctx.yield_output("No session data available for explanation.")
            return
        session: WorkflowSession = raw_session
        
        history = session.history
        knowledge = session.knowledge
        writer_thinking = session.writer_thinking

        explainer_input = (
            f"<ConversationHistory>\n{json.dumps(history, indent=2)}</ConversationHistory>\n\n"
            f"<GatheredKnowledge>\n{json.dumps(knowledge, indent=2)}</GatheredKnowledge>\n\n"
            f"<WritersThinkingProcess>\n{json.dumps(writer_thinking, indent=2)}</WritersThinkingProcess>\n\n"
        )

        explainer_result = await self._agent.run(explainer_input)

        await ctx.yield_output(explainer_result.text)