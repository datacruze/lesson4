import json
import logging
import os
from io import BytesIO
from typing import AsyncGenerator
from urllib.parse import urlparse

from google.adk.agents import BaseAgent, InvocationContext, LlmAgent, SequentialAgent
from google.adk.agents.remote_a2a_agent import (
    AGENT_CARD_WELL_KNOWN_PATH,
    RemoteA2aAgent,
)
from google.adk.events import Event, EventActions
from google.cloud import storage
from google.genai.types import Content, Part
from pypdf import PdfReader
from toolbox_core import ToolboxSyncClient


logger = logging.getLogger(__name__)
MODEL = "gemini-3.8-flash"
CUSTOMER_ID = int(os.environ.get("LOAN_CUSTOMER_ID", "1"))


def load_instructions(prompt_file: str) -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    instruction_file_path = os.path.join(script_dir, prompt_file)
    with open(instruction_file_path, "r", encoding="utf-8") as prompt_file_handle:
        return prompt_file_handle.read()


def _read_pdf_from_gcs(uri: str) -> str:
    parsed_uri = urlparse(uri)
    object_name = parsed_uri.path.lstrip("/")
    if parsed_uri.scheme != "gs" or not parsed_uri.netloc or not object_name:
        raise ValueError(f"Expected a gs://bucket/object URI, got {uri!r}")

    content = (
        storage.Client()
        .bucket(parsed_uri.netloc)
        .blob(object_name)
        .download_as_bytes()
    )
    reader = PdfReader(BytesIO(content))
    text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if not text:
        raise ValueError(f"No extractable text found in PDF at {uri}")
    return text


def load_loan_policy_pdf() -> str:
    """Load the loan eligibility policy PDF from LOAN_POLICY_GCS_URI."""
    uri = os.environ.get("LOAN_POLICY_GCS_URI")
    if not uri:
        raise RuntimeError("LOAN_POLICY_GCS_URI must be configured")
    return _read_pdf_from_gcs(uri)


def load_customer_profile_pdf() -> str:
    """Load the customer profile PDF from LOAN_PROFILE_GCS_URI."""
    uri = os.environ.get("LOAN_PROFILE_GCS_URI")
    if not uri:
        raise RuntimeError("LOAN_PROFILE_GCS_URI must be configured")
    return _read_pdf_from_gcs(uri)


def _json_state_value(ctx: InvocationContext, key: str) -> dict | None:
    value = ctx.session.state.get(key)
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return None

    text = value.strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        logger.error("Agent state %r did not contain valid JSON", key)
        return None
    return parsed if isinstance(parsed, dict) else None


def _number(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip().replace(",", "").replace("$", ""))
        except ValueError:
            return None
    return None


class TotalValueAgent(BaseAgent):
    def __init__(self, name: str, customer_id: int):
        super().__init__(name=name)
        self.customer_id = customer_id

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        request = _json_state_value(ctx, "loan_request")
        policy = _json_state_value(ctx, "loan_policy")
        balance_data = _json_state_value(ctx, "outstanding_balance")
        requested_amount = _number(request.get("requested_amount")) if request else None
        debt_to_equity_ratio = (
            _number(policy.get("debt_to_equity_ratio")) if policy else None
        )
        outstanding_balance = (
            _number(balance_data.get("total_outstanding_balance"))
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


class LoanDecisionAgent(BaseAgent):
    def __init__(self, name: str):
        super().__init__(name=name)

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        request = _json_state_value(ctx, "loan_request")
        policy = _json_state_value(ctx, "loan_policy")
        profile = _json_state_value(ctx, "customer_rating")
        balance = _json_state_value(ctx, "outstanding_balance")
        equity = _json_state_value(ctx, "equity_check")
        state = ctx.session.state

        if request is None:
            response = "I couldn't confirm the loan details. Please tell me the loan type and amount you'd like to request."
        else:
            requested_amount = _number(request.get("requested_amount"))
            loan_type = request.get("loan_type")
            if requested_amount is None or requested_amount <= 0 or not loan_type:
                missing_type = not loan_type
                missing_amount = requested_amount is None or requested_amount <= 0
                if missing_type and missing_amount:
                    response = "What type of loan and what amount would you like to request?"
                elif missing_type:
                    response = "What type of loan would you like to request?"
                else:
                    response = "How much would you like to borrow?"
            elif request.get("clarification_needed"):
                response = "Could you clarify the loan type and amount you'd like to request?"
            elif (
                state.get("approval_calculation_error")
                or not policy
                or not profile
                or not balance
                or not equity
            ):
                logger.error("Loan approval workflow did not produce all required results")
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
                ratio = _number(policy.get("debt_to_equity_ratio"))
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

        state_delta = {"loan_approval_response": response}
        yield Event(
            author=self.name,
            content=Content(role="assistant", parts=[Part(text=response)]),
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
    output_key="loan_request",
)

outstanding_balance_agent = LlmAgent(
    name="outstanding_balance_agent",
    model=MODEL,
    instruction=load_instructions("outstanding-balance-prompt.txt").replace(
        "__CUSTOMER_ID__", str(CUSTOMER_ID)
    ),
    tools=[outstanding_balance_tool],
    output_key="outstanding_balance",
)

policy_instruction = """Call load_loan_policy_pdf to load the authoritative lending policy. Use the
loan_request from state to select the applicable policy for both loan type and
requested amount. The policy's debt-to-equity ratio applies to existing
outstanding loans plus the new amount requested.

Loan request: {loan_request}
If clarification_needed is true, do not call the document tool and return
policy_match=false with null criteria.

Return ONLY JSON with these fields:
{"policy_match": boolean, "debt_to_equity_ratio": number or null,
"minimum_customer_rating": "Excellent" | "Great" | "Good" | "Fair" | "Poor" | null}

Set policy_match to false and both criteria to null if no policy applies. Do not
invent criteria, and do not include excerpts or explanations from the policy."""

policy_agent = LlmAgent(
    name="policy_agent",
    model=MODEL,
    instruction=policy_instruction,
    tools=[load_loan_policy_pdf],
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
check_equity_agent = LlmAgent(
    name="check_equity_agent",
    model=MODEL,
    instruction=load_instructions("check-equity-prompt.txt"),
    sub_agents=[deposit_agent],
    output_key="equity_check",
)

user_profile_agent = LlmAgent(
    name="user_profile_agent",
    model=MODEL,
    instruction=load_instructions("user-profile-base-prompt.txt"),
    tools=[load_customer_profile_pdf],
    output_key="customer_rating",
)

loan_approval_agent = SequentialAgent(
    name="loan_approval_agent",
    description="Evaluates a loan request using loan history, policy, deposit equity, and customer profile.",
    sub_agents=[
        get_requested_value_agent,
        outstanding_balance_agent,
        policy_agent,
        user_profile_agent,
        total_value_agent,
        check_equity_agent,
        LoanDecisionAgent(name="approval_report_agent"),
    ],
)
