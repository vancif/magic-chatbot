from typing import Any

from agent_framework import Agent, Executor, WorkflowContext, handler

from agents.writer_agent import parse_writer_output
from helpers.custom_logger import log_custom


class WriteExecutor(Executor):
    def __init__(self, agent: Agent):
        super().__init__(id="write")
        self._agent = agent

    @handler
    async def process(self, steps: list[dict[str, str]], ctx: WorkflowContext[Any, str]) -> None:
        user_request = str(ctx.get_state("user_request", ""))
        conversation_history = str(ctx.get_state("conversation_history", ""))
        gathered_knowledge = str(ctx.get_state("gathered_knowledge", ""))

        prompt = (
            f"{conversation_history}\n\n"
            f"### BEGIN user_request ###\n{user_request}\n### END user_request ###\n\n"
            f"### BEGIN gathered_knowledge ###\n{gathered_knowledge}\n### END gathered_knowledge ###"
        )

        log_custom("debug", "[WRITE EXECUTOR] writer input user_request=%r", user_request)
        log_custom("debug", "[WRITE EXECUTOR] writer input conversation_history=%r", conversation_history)
        log_custom("debug", "[WRITE EXECUTOR] writer input gathered_knowledge=%r", gathered_knowledge)

        writer_result = await self._agent.run(prompt)
        final_answer_obj = parse_writer_output(writer_result.text)

        final_answer = final_answer_obj["answer"] if isinstance(final_answer_obj, dict) else final_answer_obj
        final_thinking = final_answer_obj["thinking"] if isinstance(final_answer_obj, dict) else ""

        # Writer executor updates the session state with latest thinking for debugging purposes
        raw_session = ctx.get_state("session")
        if raw_session:
            raw_session.writer_thinking.append(final_thinking)
            ctx.set_state("session", raw_session)

        log_custom("debug", "[WRITE EXECUTOR] answer head=%r", final_answer[:200])
        await ctx.yield_output(final_answer)