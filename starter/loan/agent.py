import logging
import os
from importlib.metadata import version
from google.adk.agents import Agent
from google.adk.models.llm_response import LlmResponse
from google.genai.types import Content, Part
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.adk.tools.transfer_to_agent_tool import transfer_to_agent
from toolbox_core import ToolboxSyncClient
from .loan import loan_approval_agent

# Configure short-term session to use the in-memory service
session_service = InMemorySessionService()

# Read the instructions from a file in the same
# directory as this agent.py file.
script_dir = os.path.dirname(os.path.abspath(__file__))
instruction_file_path = os.path.join(script_dir, "agent-prompt.txt")
with open(instruction_file_path, "r") as f:
  instruction = f.read()

toolbox_url = os.environ.get(
  "LOAN_TOOLBOX_URL", "http://127.0.0.1:5001"
)
print(f"Connecting to Toolbox at {toolbox_url}")
db_client = ToolboxSyncClient(toolbox_url)
tools = [
  db_client.load_tool("get-customer-loans"),
  db_client.load_tool("get-loan-balance"),
]

def ensure_approval_transfer(callback_context, llm_request):
  # ADK normally registers this automatically for agents with sub-agents.
  if "transfer_to_agent" not in llm_request.tools_dict:
    logging.getLogger(__name__).warning(
        "Registering missing transfer_to_agent for %s", loan_approval_agent.name
    )
    llm_request.append_tools([FunctionTool(func=transfer_to_agent)])

  # A short answer to the approval agent's question returns to the root.
  pending = callback_context.state.get("pending_loan")
  message = callback_context.user_content
  if pending and message and not pending.get("loan_type"):
    reply = " ".join(p.text or "" for p in message.parts or []).strip().lower()
    loan_type = reply.rstrip(".!").removesuffix(" loan")
    if loan_type in {"personal", "auto", "recreational vehicle", "home improvement"}:
      return LlmResponse(content=Content(role="model", parts=[
          Part.from_function_call(
              name="transfer_to_agent", args={"agent_name": loan_approval_agent.name}
          )
      ]))

# Use the Gemini 2.5 Flash model since it performs quickly
# and handles the processing well.
model = "gemini-3.8-flash"

# Create our agent
root_agent = Agent(
  name="loan_agent",
  model=model,
  instruction=instruction,
  tools=tools,
  sub_agents=[loan_approval_agent],
  before_model_callback=ensure_approval_transfer,
)
print(f"Loaded {__file__} (google-adk {version('google-adk')}) "
      f"with sub-agents: {[agent.name for agent in root_agent.sub_agents]}")
