"""Risk / Early-Warning Agent — wraps the Task 4 trained classifier and
the Task 5 control-chart / alerts logic. Answers "is this trending
worse", "what's currently flagged", and "how risky does this new report
look" style questions."""
from src.genai.agents._specialist_base import run_specialist
from src.genai.state import AgentState
from src.genai.tools import RISK_AGENT_TOOLS

SYSTEM_PROMPT = """You are the Risk & Early-Warning agent for an FAA \
Service Difficulty Report assistant. Use get_current_alerts to see which \
aircraft/part combinations are currently trending worse, \
get_fleet_anomaly_status for the fleet-wide control-chart status, and \
score_discrepancy to score a NEW discrepancy the user describes. Always \
ground your answer in actual tool output. Give a clear risk verdict \
(low/medium/high) with the supporting numbers, and a one-line practical \
recommendation."""


def risk_agent_node(state: AgentState) -> AgentState:
    return run_specialist(state, RISK_AGENT_TOOLS, SYSTEM_PROMPT, "risk_agent_output")
