from dataclasses import dataclass

from agent_framework import Agent, Case, Default, WorkflowBuilder
from agent_framework.azure import AzureOpenAIResponsesClient

from agents.explainer_agent import EXPLAINER_INSTRUCTIONS
from executors.execute_executor import ExecuteExecutor
from executors.explainer_executor import ExplainerExecutor
from executors.plan_executor import PlanExecutor
from executors.validator_executor import ValidatorExecutor
from executors.write_executor import WriteExecutor

from agents.plan_agent import PLANNER_INSTRUCTIONS, plan_agent_instatiate
from agents.validator_agent import VALIDATOR_INSTRUCTIONS
from agents.writer_agent import WRITER_INSTRUCTIONS
from helpers.module_helpers import build_context
from models import WorkflowSession


@dataclass
class WorkflowResult:
    """Result returned from workflow execution."""
    text: str



class MagicChatbotWorkflow:
    """
    Workflow builder creation class.
    """

    def __init__(self, client: AzureOpenAIResponsesClient) -> None:
        self._planner = plan_agent_instatiate(client)
        self._validator = Agent(
            client=client,
            id="validator",
            name="ValidatorAgent",
            instructions=VALIDATOR_INSTRUCTIONS,
            default_options={"store": True},
        )
        self._writer = Agent(
            client=client,
            id="writer",
            name="WriterAgent",
            instructions=WRITER_INSTRUCTIONS,
            default_options={"store": True},
        )
        self._explainer = Agent(
            client=client,
            id="explainer",
            name="ExplainerAgent",
            instructions=EXPLAINER_INSTRUCTIONS,
            default_options={"store": True},
        )

    def create_session(self) -> WorkflowSession:
        return WorkflowSession()

    async def run(self, message: str, *, session: WorkflowSession) -> WorkflowResult:
        """ Entry point for running the workflow.

        The session object is passed in to maintain state (chat history) across the workflow execution.
        """
        # Note: pass to the first executor the full conversation history and the current user message.
        # The planner then will load into execution memory (set_state) those details, so that subsequent executors
        # can access them without needing to have them in the payload or re-passed along the workflow chain.
        conversation_history = build_context(session.history)
        if conversation_history:
            conversation_history = (
                f"### BEGIN Conversation history ###\n{conversation_history}\n### END Conversation history ###\n\n"
            )
        else:
            conversation_history = (f"### BEGIN Conversation history ###\n--- no conversation history ---\n### END Conversation history ###\n\n")

        payload = {
            "user_request": message,
            "conversation_history": conversation_history,
            "session": session,  # Pass the session for executors to read/write as needed
        }
        workflow = self._build_workflow()

        result = await workflow.run(payload)
        outputs = result.get_outputs()
        answer = str(outputs[-1]) if outputs else ""

        session.history.append({"role": "user", "content": message})
        session.history.append({"role": "assistant", "content": answer})

        return WorkflowResult(text=answer)

    def _build_workflow(self):
        plan = PlanExecutor(self._planner)
        execute = ExecuteExecutor()
        validate = ValidatorExecutor(self._validator)
        write = WriteExecutor(self._writer)

        return (
            WorkflowBuilder(start_executor=plan)
            .add_edge(plan, execute)
            .add_edge(execute, validate)
            .add_switch_case_edge_group(
                validate,
                [
                    # If the validator returns remaining steps, loop back to execute
                    Case(condition=lambda steps: len(steps) > 0, target=execute),
                    # If the validator returns an empty list, knowledge is complete — write the answer
                    Default(target=write),
                ],
            )
            .build()
        )

    async def run_explain(self, *, session: WorkflowSession) -> WorkflowResult:
        workflow = self._build_explain_workflow()
        payload = {
            "session": session,  # Pass the session for executors to read/write as needed
        }
        workflow = self._build_explain_workflow()
        result = await workflow.run(payload)
        outputs = result.get_outputs()
        answer = str(outputs[-1]) if outputs else ""
        return WorkflowResult(text=answer)


    def _build_explain_workflow(self):
        explainer = ExplainerExecutor(self._explainer)

        return (
            WorkflowBuilder(start_executor=explainer)
            .build()
        )

