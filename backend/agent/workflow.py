from typing import Literal
from langgraph.graph import StateGraph, END
from backend.models.state import AgentState
from backend.database.retriever import get_retriever
from backend.agent.tools import (
    summarizer_chain, qa_chain, comparator_chain, 
    extractor_chain, insight_chain
)
from backend.services.llm import get_llm
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from backend.agent.nodes import (
    router_node, retrieve_node, summarize_node, 
    compare_node, extract_node, insight_node, qa_node,
    evaluate_context_node, web_search_node,
    query_decomposer_node, parallel_investigator_node,
    gap_analyzer_node, deep_synthesizer_node
)

def build_graph():
    """
    Initializes and compiles the LangGraph state machine for the research agent.
    
    This function defines the computational graph by:
    1. Registering nodes for retrieval, routing, specialized single-turn tools,
       and autonomous iterative multi-hop deep research.
    2. Establishing entry retrieval flow and adaptive web search evaluation.
    3. Implementing conditional branching for single-turn vs deep research workflows.
    4. Managing the multi-hop reflection loop (decomposer -> investigator -> gap reflection -> synthesizer).
    
    Returns:
        CompiledGraph: A compiled LangGraph instance ready to invoke with an AgentState.
    """

    workflow = StateGraph(AgentState)

    # --- Node Definitions ---
    workflow.add_node("router", router_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("evaluate_context", evaluate_context_node)
    workflow.add_node("web_search", web_search_node)
    workflow.add_node("summarize", summarize_node)
    workflow.add_node("compare", compare_node)
    workflow.add_node("extract", extract_node)
    workflow.add_node("insight", insight_node)
    workflow.add_node("qa", qa_node)

    # Deep Research Nodes
    workflow.add_node("query_decomposer", query_decomposer_node)
    workflow.add_node("parallel_investigator", parallel_investigator_node)
    workflow.add_node("gap_analyzer", gap_analyzer_node)
    workflow.add_node("deep_synthesizer", deep_synthesizer_node)

    # --- Edge Definitions ---
    # Entry flow: First retrieve context, then evaluate if web search is needed.
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "evaluate_context")

    def decide_web_search(state: AgentState) -> Literal["web_search", "router"]:
        """
        Conditional edge function to determine if a web search fallback is required.
        """
        if state.get("needs_search", False):
            return "web_search"
        return "router"

    workflow.add_conditional_edges(
        "evaluate_context",
        decide_web_search,
        {
            "web_search": "web_search",
            "router": "router"
        }
    )
    
    # After web search completes, it goes to the router node
    workflow.add_edge("web_search", "router")

    def route_decision(state: AgentState) -> Literal["summarize", "compare", "extract", "insight", "qa", "query_decomposer"]:
        """
        A conditional edge function that reads the classification from the router node.
        """
        if state.get("is_deep_research", False):
            return "query_decomposer"

        category = state.get("generation", "qa")
        if category == "deep_research":
            return "query_decomposer"
        if category in ["summarize", "compare", "extract", "insight", "qa"]:
            return category
        return "qa"  # Default fallback
    
    # --- Routing Configuration ---
    workflow.add_conditional_edges(
        "router",
        route_decision,
        {
            "summarize": "summarize",
            "compare": "compare",
            "extract": "extract",
            "insight": "insight",
            "qa": "qa",
            "query_decomposer": "query_decomposer"
        }
    )

    # --- Deep Research Multi-Hop Loop Wiring ---
    workflow.add_edge("query_decomposer", "parallel_investigator")
    workflow.add_edge("parallel_investigator", "gap_analyzer")

    def should_continue_research(state: AgentState) -> Literal["parallel_investigator", "deep_synthesizer"]:
        """
        Evaluates whether gap analyzer detected critical missing dimensions
        and safe iteration budget permits another hop.
        """
        if state.get("generation") == "continue_research":
            return "parallel_investigator"
        return "deep_synthesizer"

    workflow.add_conditional_edges(
        "gap_analyzer",
        should_continue_research,
        {
            "parallel_investigator": "parallel_investigator",
            "deep_synthesizer": "deep_synthesizer"
        }
    )

    # --- Exit Edges ---
    # All tool nodes conclude the workflow by transitioning to the END state.
    workflow.add_edge("summarize", END)
    workflow.add_edge("compare", END)
    workflow.add_edge("extract", END)
    workflow.add_edge("insight", END)
    workflow.add_edge("qa", END)
    workflow.add_edge("deep_synthesizer", END)

    return workflow.compile()

# The executable instance of the research agent
research_agent = build_graph()