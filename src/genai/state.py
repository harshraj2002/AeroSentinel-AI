"""
Shared state passed between nodes in the LangGraph agent graph.
Kept as a plain TypedDict, which is the cheapest way for every node to
read/write only the fields it cares about.
"""
from typing import TypedDict, Literal, Optional


Route = Literal["data_agent", "rag_agent", "risk_agent", "report_agent"]


class AgentState(TypedDict, total=False):
    # conversation
    question: str
    chat_history: list  # list of (role, content) tuples for simple context

    # supervisor
    route: Route
    routing_reason: str
    remaining_routes: list  # queue of agents still to run before reporting

    # per-agent scratch outputs (report_agent reads all of these)
    data_agent_output: Optional[str]
    rag_agent_output: Optional[str]
    risk_agent_output: Optional[str]

    # final answer
    final_answer: str
