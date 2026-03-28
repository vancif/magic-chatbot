"""
Chatbot entry point — multi-turn conversation with an orchestrator agent.

Architecture (no handoff):
  1. OrchestratorAgent receives the user message.
  2. It creates an action plan and calls capability agent-tools as needed:
       research_agent_tool    — factual questions / knowledge look-ups
       calculator_agent_tool  — maths and numerical analysis
       writer_agent_tool      — drafting, summarising, reformatting text
  3. It synthesises all tool results and returns ONE answer to the user.

Multi-turn is handled via AgentSession — the framework's InMemoryHistoryProvider
stores the full conversation in the session's state dict, so the orchestrator always
has the context of previous turns without any extra bookkeeping here.

Key concepts:
- Agent creation:     python/samples/01-get-started/01_hello_agent.py
- Tools (@tool):      python/samples/01-get-started/02_add_tools.py
- Multi-turn session: python/samples/01-get-started/03_multi_turn.py
"""
import logging
import os

# For API server
import uvicorn
import sys

from dotenv import load_dotenv

from helpers.custom_logger import initialize_custom_log_file

# Load environment variables from .env
load_dotenv()

# ---------------------------------------------------------------------------
# Logging — writes DEBUG output to debug.log only; terminal stays clean.
# ---------------------------------------------------------------------------
log_level = os.getenv("LOG_LEVEL", "INFO").upper()
if log_level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
    log_level = "INFO"

logging.basicConfig(
    level=getattr(logging, log_level),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)

def start_api_server():
    # Start FastAPI API service (blocking call)
    print("\nStarting API service at http://0.0.0.0:8000 ...")
    print("API docs: http://127.0.0.1:8000/docs\n")
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
        access_log=False,
    )

if __name__ == "__main__":
    # Clear custom tool logs on startup for a clean slate.
    initialize_custom_log_file(clear=True)
    try:
        start_api_server()
    except KeyboardInterrupt:
        print("\nShutting down...")
        sys.exit(0)