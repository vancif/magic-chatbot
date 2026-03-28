import json

from agent_framework import Agent, Executor, WorkflowContext, handler

from agents.validator_agent import validator_agent_parse_plan
from helpers.custom_logger import log_custom


class ValidatorExecutor(Executor):
    def __init__(self, agent: Agent):
        super().__init__(id="validate")
        self._agent = agent

    @handler
    async def process(self, gathered_knowledge: str, ctx: WorkflowContext[list[dict[str, str]]]) -> None:
        user_request = str(ctx.get_state("user_request", ""))
        conversation_history = str(ctx.get_state("conversation_history", ""))
        prompt = (
            f"{conversation_history}"
            f"### BEGIN user_request ###\n{user_request}\n### END user_request ###\n\n"
            f"### BEGIN gathered_knowledge ###\n{gathered_knowledge}\n### END gathered_knowledge ###"
        )

        log_custom("debug", "[VALIDATOR EXECUTOR] validator input user_request=%r", user_request)
        log_custom("debug", "[VALIDATOR EXECUTOR] validator input conversation_history=%r", conversation_history)
        log_custom("debug", "[VALIDATOR EXECUTOR] validator input gathered_knowledge=%r", gathered_knowledge)

        validator_result = await self._agent.run(prompt)
        steps = validator_agent_parse_plan(validator_result.text)

        log_custom("debug", "[VALIDATOR EXECUTOR] validator plan steps=%s", json.dumps(steps))
        await ctx.send_message(steps)