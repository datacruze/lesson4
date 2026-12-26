import logging
import os
from typing import AsyncGenerator, Literal, Optional

from google.adk.agents import (
    BaseAgent, InvocationContext, LlmAgent, ParallelAgent, SequentialAgent,
)
from google.adk.agents.remote_a2a_agent import (
    AGENT_CARD_WELL_KNOWN_PATH,
    RemoteA2aAgent,
)
from google.adk.events import Event, EventActions
from google.adk.tools import AgentTool, ToolContext
from google.genai.types import Content, Part
from pydantic import BaseModel, ConfigDict
from toolbox_core import ToolboxSyncClient


logger = logging.getLogger(__name__)
MODEL = "gemini-3.8-flash"
CUSTOMER_ID = int(os.environ.get("LOAN_CUSTOMER_ID", "1"))


def load_instructions(prompt_file: str) -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    instruction_file_path = os.path.join(script_dir, prompt_file)
    with open(instruction_file_path, "r", encoding="utf-8") as prompt_file_handle:
        return prompt_file_handle.read()


def _pdf_part_from_gcs_env(env_var: str) -> Part:
    uri = os.environ.get(env_var)
    if not uri:
        raise RuntimeError(f"{env_var} must be configured")
    if not uri.startswith("gs://"):
        raise ValueError(f"{env_var} must be a gs:// URI")
    return Part.from_uri(file_uri=uri, mime_type="application/pdf")


Rating = Literal["Excellent", "Great", "Good", "Fair", "Poor"]


class ApprovalOutput(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)


class LoanRequest(ApprovalOutput):
    loan_type: Literal["auto", "recreational_vehicle", "home_improvement", "personal"] | None
    requested_amount: float | None
    clarification_needed: bool


class OutstandingBalance(ApprovalOutput):
    # ADK 1.18's set_model_response tool needs Optional for nullable parameters.
    total_outstanding_balance: Optional[float]


class LoanPolicy(ApprovalOutput):
    policy_match: bool
    debt_to_equity_ratio: float | None
    minimum_customer_rating: Rating | None


class CustomerRating(ApprovalOutput):
    customer_rating: Rating | None


class TotalValueAgent(BaseAgent):
    customer_id: int

    def __init__(self, name: str, customer_id: int):
        super().__init__(name=name, customer_id=customer_id)

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        request = ctx.session.state.get("loan_request")
        policy = ctx.session.state.get("loan_policy")
        balance_data = ctx.session.state.get("outstanding_balance")
        requested_amount = request.get("requested_amount") if request else None
        debt_to_equity_ratio = (
            policy.get("debt_to_equity_ratio") if policy else None
        )
        outstanding_balance = (
            balance_data.get("total_outstanding_balance")
            if balance_data
            else None
        )

        if policy and policy.get("policy_match") is False:
            yield Event(
                author=self.name,
                actions=EventActions(
                    state_delta={
                        "approval_calculation_error": False,
                        "minimum_deposit_balance": 0.0,
                        "customer_id": self.customer_id,
                    }
                ),
            )
            return

        if (
            requested_amount is None
            or debt_to_equity_ratio is None
            or debt_to_equity_ratio <= 0
            or outstanding_balance is None
            or requested_amount < 0
            or outstanding_balance < 0
        ):
            logger.error("Cannot calculate the minimum deposit balance from agent state")
            yield Event(
                author=self.name,
                actions=EventActions(
                    state_delta={
                        "approval_calculation_error": True,
                        "customer_id": self.customer_id,
                    }
                ),
            )
            return

        minimum_deposit_balance = round(
            (outstanding_balance + requested_amount) / debt_to_equity_ratio, 2
        )
        yield Event(
            author=self.name,
            actions=EventActions(
                state_delta={
                    "minimum_deposit_balance": minimum_deposit_balance,
                    "customer_id": self.customer_id,
                    "approval_calculation_error": False,
                }
            ),
        )


def _clarification(request: dict | None) -> str | None:
    if request is None:
        return "I couldn't confirm the loan details. Please tell me the loan type and amount you'd like to request."
    amount = request.get("requested_amount")
    missing_amount = amount is None or amount <= 0
    if not request.get("loan_type"):
        if missing_amount:
            return "What type of loan and what amount would you like to request?"
        return "What type of loan would you like to request?"
    if missing_amount:
        return "How much would you like to borrow?"
    if request.get("clarification_needed"):
        return "Could you clarify the loan type and amount you'd like to request?"
    return None


class LoanDecisionAgent(BaseAgent):
    def __init__(self, name: str):
        super().__init__(name=name)

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        request = state.get("loan_request")
        policy = state.get("loan_policy")
        profile = state.get("customer_rating")
        balance = state.get("outstanding_balance")
        equity = state.get("equity_check")

        question = _clarification(request)
        if question:
            response = question
        else:
            results = {
                "loan_policy": policy,
                "customer_rating": profile,
                "outstanding_balance": balance,
                "equity_check": equity,
            }
            missing = [key for key, value in results.items() if not value]
            if state.get("approval_calculation_error"):
                missing.append("minimum_deposit_balance")
            if missing:
                logger.error("Loan review missing or invalid: %s", ", ".join(missing))
                response = "I’m unable to complete the loan review right now. Please try again later."
            else:
                rating_order = {
                    "poor": 0,
                    "fair": 1,
                    "good": 2,
                    "great": 3,
                    "excellent": 4,
                }
                customer_rating = str(profile.get("customer_rating", "")).lower()
                minimum_rating = str(policy.get("minimum_customer_rating", "")).lower()
                ratio = policy.get("debt_to_equity_ratio")
                approved = (
                    policy.get("policy_match") is True
                    and ratio is not None
                    and ratio > 0
                    and customer_rating in rating_order
                    and minimum_rating in rating_order
                    and rating_order[customer_rating] >= rating_order[minimum_rating]
                    and equity.get("equity_sufficient") is True
                )
                if approved:
                    response = (
                        "Good news! Your loan request has been approved. "
                        "A loan officer will be contacting you shortly."
                    )
                else:
                    response = (
                        "Thank you for your application. We’re unable to approve "
                        "the loan request at this time."
                    )

        state_delta = {
            "loan_approval_response": response,
            "pending_loan": request if question else None,
        }
        yield Event(
            author=self.name,
            content=Content(role="model", parts=[Part(text=response)]),
            turn_complete=True,
            actions=EventActions(state_delta=state_delta),
        )


toolbox_url = os.environ.get(
    "LOAN_TOOLBOX_URL", "http://127.0.0.1:5001"
)
db_client = ToolboxSyncClient(toolbox_url)
outstanding_balance_tool = db_client.load_tool("get-total-outstanding-balance")

get_requested_value_agent = LlmAgent(
    name="get_requested_value_agent",
    model=MODEL,
    instruction=load_instructions("loan-request-prompt.txt"),
    output_schema=LoanRequest,
    output_key="loan_request",
)

outstanding_balance_agent = LlmAgent(
    name="outstanding_balance_agent",
    model=MODEL,
    instruction=load_instructions("outstanding-balance-prompt.txt").replace(
        "__CUSTOMER_ID__", str(CUSTOMER_ID)
    ),
    tools=[outstanding_balance_tool],
    output_schema=OutstandingBalance,
    output_key="outstanding_balance",
)

policy_instruction = """Use the attached loan policy PDF as the authoritative
lending policy. Use the loan_request from state to select the applicable policy
for both loan type and requested amount. The policy's debt-to-equity ratio
applies to existing outstanding loans plus the new amount requested.

Loan request: {loan_request}
If clarification_needed is true, return policy_match=false with null criteria.

Return ONLY JSON with these fields:
{"policy_match": boolean, "debt_to_equity_ratio": number or null,
"minimum_customer_rating": "Excellent" | "Great" | "Good" | "Fair" | "Poor" | null}

Set policy_match to false and both criteria to null if no policy applies. Do not
invent criteria, and do not include excerpts or explanations from the policy."""

policy_agent = LlmAgent(
    name="policy_agent",
    model=MODEL,
    instruction=policy_instruction,
    static_instruction=Content(
        role="user",
        parts=[_pdf_part_from_gcs_env("LOAN_POLICY_GCS_URI")],
    ),
    output_schema=LoanPolicy,
    output_key="loan_policy",
)

total_value_agent = TotalValueAgent(
    name="total_value_agent",
    customer_id=CUSTOMER_ID,
)

deposit_agent_url = os.environ.get(
    "DEPOSIT_AGENT_URL", "http://localhost:8000/a2a/deposit"
).rstrip("/")
deposit_agent = RemoteA2aAgent(
    name="deposit_agent",
    description="Checks whether the customer's combined deposit balances exceed a threshold.",
    agent_card=f"{deposit_agent_url}{AGENT_CARD_WELL_KNOWN_PATH}",
)


class EquityCheckAgent(BaseAgent):
    """Ask the remote agent a specific question and retain control of the review."""

    deposit_tool: AgentTool

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        state = ctx.session.state
        policy = state.get("loan_policy") or {}
        result = None
        if policy.get("policy_match") is False:
            # No applicable policy, so no deposit lookup is necessary.
            result = False
        elif policy.get("policy_match") is True and not state.get("approval_calculation_error"):
            request = load_instructions("check-equity-prompt.txt").format(
                customer_id=state["customer_id"],
                minimum_deposit_balance=state["minimum_deposit_balance"],
            )
            try:
                reply = await self.deposit_tool.run_async(
                    args={"request": request}, tool_context=ToolContext(ctx)
                )
            except Exception as exc:
                logger.error("Deposit agent call failed (%s)", type(exc).__name__)
            else:
                answer = str(reply).strip().lower().removesuffix(".")
                if answer in ("true", "false"):
                    result = answer == "true"
                else:
                    logger.error("Deposit agent did not return a boolean")

        # Clear a previous review's result on failure. An unavailable check
        # must never count as a negative balance check.
        equity = {"equity_sufficient": result} if result is not None else None
        yield Event(
            author=self.name,
            actions=EventActions(state_delta={"equity_check": equity}),
        )


check_equity_agent = EquityCheckAgent(
    name="check_equity_agent",
    deposit_tool=AgentTool(agent=deposit_agent),
)

user_profile_agent = LlmAgent(
    name="user_profile_agent",
    model=MODEL,
    instruction=load_instructions("user-profile-base-prompt.txt"),
    static_instruction=Content(
        role="user",
        parts=[_pdf_part_from_gcs_env("LOAN_PROFILE_GCS_URI")],
    ),
    output_schema=CustomerRating,
    output_key="customer_rating",
)


approval_checks = ParallelAgent(
    name="approval_checks",
    description="Check outstanding debt, lending policy and customer rating concurrently.",
    sub_agents=[outstanding_balance_agent, policy_agent, user_profile_agent],
)


class LoanApprovalAgent(SequentialAgent):
    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        # Never reuse a previous application's outputs if a branch returns no data.
        yield Event(
            author=self.name,
            actions=EventActions(
                state_delta={
                    "loan_request": None,
                    "outstanding_balance": None,
                    "loan_policy": None,
                    "customer_rating": None,
                    "minimum_deposit_balance": None,
                    "approval_calculation_error": None,
                    "equity_check": None,
                    "loan_approval_response": None,
                }
            ),
        )
        # Keep internal outputs in session state while preserving tool events.
        report = self.sub_agents[-1]
        for step in self.sub_agents:
            async for event in step.run_async(ctx):
                if step is not report and event.content:
                    parts = [p for p in event.content.parts or [] if p.text is None]
                    content = event.content.model_copy(update={"parts": parts}) if parts else None
                    event = event.model_copy(update={"content": content})
                yield event
            if step is self.sub_agents[0] and _clarification(
                ctx.session.state.get("loan_request")
            ):
                async for event in report.run_async(ctx):
                    yield event
                return


loan_approval_agent = LoanApprovalAgent(
    name="loan_approval_agent",
    description="Evaluates a loan request using loan history, policy, deposit equity, and customer profile.",
    sub_agents=[
        get_requested_value_agent,
        approval_checks,
        total_value_agent,
        check_equity_agent,
        LoanDecisionAgent(name="approval_report_agent"),
    ],
)
