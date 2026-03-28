import json
from typing import Any

from agent_framework import Agent, Executor, WorkflowContext, handler

from agents.plan_agent import plan_agent_parse_plan
from helpers.custom_logger import log_custom
from models import KnowledgeItem, WorkflowSession


class PlanExecutor(Executor):
    def __init__(self, agent: Agent):
        super().__init__(id="plan")
        self._agent = agent

    @handler
    async def process(self, payload: dict[str, Any], ctx: WorkflowContext[list[dict[str, str]]]) -> None:
        user_request = payload.get("user_request", "")
        conversation_history = payload.get("conversation_history")
        raw_session = payload.get("session")
        if not isinstance(raw_session, WorkflowSession):
            raise ValueError("Missing or invalid 'session' in plan payload")
        session = raw_session

        ctx.set_state("user_request", user_request)
        ctx.set_state("conversation_history", conversation_history)
        ctx.set_state("session", session)

        parts: list[str] = []
        current_knowledge: list[KnowledgeItem] = session.knowledge
        for item in current_knowledge:
            part = f"[{item['tool']}] {item['task']}: {item['result']}"
            log_custom("debug", "[PLAN EXECUTOR] old knowledge part=%r", item["tool"]+":"+item["task"])
            parts.append(part)

        planner_input = (
            f"### BEGIN user_request ###\n{user_request}\n### END user_request ###\n\n"
            f"{conversation_history}"
            f"### BEGIN Things that we already know ###\n{parts}\n### END Things that we already know ###\n\n"
        )

        log_custom("debug", "[PLAN EXECUTOR] planner input user_request=%r", user_request)
        log_custom("debug", "[PLAN EXECUTOR] planner input conversation_history=%r", conversation_history)

        planner_result = await self._agent.run(planner_input)
        steps = plan_agent_parse_plan(planner_result.text)

        log_custom("debug", "[PLAN EXECUTOR] plan steps=%s", json.dumps(steps))
        await ctx.send_message(steps)