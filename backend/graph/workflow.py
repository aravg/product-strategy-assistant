from typing import TypedDict, Annotated, List, Callable
import operator
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from backend.config import settings
from backend.tools.vector_store import VectorStore
from backend.agents.customer_feedback_agent import run_customer_feedback_agent
from backend.agents.market_research_agent import run_market_research_agent
from backend.agents.competitor_analysis_agent import run_competitor_analysis_agent
from backend.agents.swot_agent import run_swot_agent
from backend.agents.feature_prioritization_agent import run_feature_prioritization_agent
from backend.agents.strategy_recommendation_agent import run_strategy_recommendation_agent
from backend.agents.executive_report_agent import run_executive_report_agent


class StrategyState(TypedDict):
    raw_summary: str
    customer_insights: str
    market_insights: str
    competitor_analysis: str
    swot_analysis: str
    feature_priorities: str
    strategy_recommendations: str
    executive_summary: str
    status_log: Annotated[List[str], operator.add]
    error: str


def make_node(agent_fn, output_key: str, status_msg: str, **extra_kwargs):
    def node(state: StrategyState) -> dict:
        try:
            result = agent_fn(**extra_kwargs, **_pick_inputs(agent_fn, state))
            return {output_key: result, "status_log": [f"âœ… {status_msg}"]}
        except Exception as e:
            err = f"âŒ {status_msg} failed: {str(e)[:200]}"
            return {output_key: f"Analysis unavailable: {e}", "status_log": [err], "error": err}
    return node


def _pick_inputs(fn, state: StrategyState) -> dict:
    """Pass only the state fields the agent function expects."""
    import inspect
    sig = inspect.signature(fn)
    mapping = {
        "raw_summary": state.get("raw_summary", ""),
        "customer_insights": state.get("customer_insights", ""),
        "market_insights": state.get("market_insights", ""),
        "competitor_analysis": state.get("competitor_analysis", ""),
        "swot_analysis": state.get("swot_analysis", ""),
        "feature_priorities": state.get("feature_priorities", ""),
        "strategy_recommendations": state.get("strategy_recommendations", ""),
    }
    return {k: v for k, v in mapping.items() if k in sig.parameters}


class StrategyWorkflow:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store
        self._graph = self._build_graph()

    def _build_graph(self):
        vs = self.vector_store

        def node_customer(state: StrategyState):
            try:
                result = run_customer_feedback_agent(vs, state.get("raw_summary", ""))
                return {"customer_insights": result, "status_log": ["âœ… Customer Feedback Analysis complete"]}
            except Exception as e:
                return {"customer_insights": f"Analysis error: {e}", "status_log": [f"âŒ Customer Feedback failed: {e}"]}

        def node_market(state: StrategyState):
            try:
                result = run_market_research_agent(vs, state.get("raw_summary", ""))
                return {"market_insights": result, "status_log": ["âœ… Market Research Analysis complete"]}
            except Exception as e:
                return {"market_insights": f"Analysis error: {e}", "status_log": [f"âŒ Market Research failed: {e}"]}

        def node_competitor(state: StrategyState):
            try:
                result = run_competitor_analysis_agent(vs, state.get("raw_summary", ""))
                return {"competitor_analysis": result, "status_log": ["âœ… Competitor Analysis complete"]}
            except Exception as e:
                return {"competitor_analysis": f"Analysis error: {e}", "status_log": [f"âŒ Competitor Analysis failed: {e}"]}

        def node_swot(state: StrategyState):
            try:
                result = run_swot_agent(
                    vs,
                    state.get("customer_insights", ""),
                    state.get("market_insights", ""),
                    state.get("competitor_analysis", ""),
                )
                return {"swot_analysis": result, "status_log": ["âœ… SWOT Analysis complete"]}
            except Exception as e:
                return {"swot_analysis": f"Analysis error: {e}", "status_log": [f"âŒ SWOT failed: {e}"]}

        def node_features(state: StrategyState):
            try:
                result = run_feature_prioritization_agent(
                    vs,
                    state.get("customer_insights", ""),
                    state.get("market_insights", ""),
                    state.get("swot_analysis", ""),
                )
                return {"feature_priorities": result, "status_log": ["âœ… Feature Prioritization complete"]}
            except Exception as e:
                return {"feature_priorities": f"Analysis error: {e}", "status_log": [f"âŒ Feature Prioritization failed: {e}"]}

        def node_strategy(state: StrategyState):
            try:
                result = run_strategy_recommendation_agent(
                    state.get("customer_insights", ""),
                    state.get("market_insights", ""),
                    state.get("competitor_analysis", ""),
                    state.get("swot_analysis", ""),
                    state.get("feature_priorities", ""),
                )
                return {"strategy_recommendations": result, "status_log": ["âœ… Strategy Recommendations complete"]}
            except Exception as e:
                return {"strategy_recommendations": f"Analysis error: {e}", "status_log": [f"âŒ Strategy failed: {e}"]}

        def node_executive(state: StrategyState):
            try:
                result = run_executive_report_agent(
                    state.get("customer_insights", ""),
                    state.get("market_insights", ""),
                    state.get("competitor_analysis", ""),
                    state.get("swot_analysis", ""),
                    state.get("feature_priorities", ""),
                    state.get("strategy_recommendations", ""),
                )
                return {"executive_summary": result, "status_log": ["âœ… Executive Report complete"]}
            except Exception as e:
                return {"executive_summary": f"Analysis error: {e}", "status_log": [f"âŒ Executive Report failed: {e}"]}

        graph = StateGraph(StrategyState)
        graph.add_node("customer_feedback", node_customer)
        graph.add_node("market_research", node_market)
        graph.add_node("competitor_analysis", node_competitor)
        graph.add_node("swot_analysis", node_swot)
        graph.add_node("feature_prioritization", node_features)
        graph.add_node("strategy_recommendations", node_strategy)
        graph.add_node("executive_report", node_executive)

        graph.set_entry_point("customer_feedback")
        graph.add_edge("customer_feedback", "market_research")
        graph.add_edge("market_research", "competitor_analysis")
        graph.add_edge("competitor_analysis", "swot_analysis")
        graph.add_edge("swot_analysis", "feature_prioritization")
        graph.add_edge("feature_prioritization", "strategy_recommendations")
        graph.add_edge("strategy_recommendations", "executive_report")
        graph.add_edge("executive_report", END)

        return graph.compile()

    def run(self, raw_summary: str, progress_callback: Callable[[str], None] | None = None) -> StrategyState:
        initial_state: StrategyState = {
            "raw_summary": raw_summary,
            "customer_insights": "",
            "market_insights": "",
            "competitor_analysis": "",
            "swot_analysis": "",
            "feature_priorities": "",
            "strategy_recommendations": "",
            "executive_summary": "",
            "status_log": ["ðŸš€ Analysis pipeline started"],
            "error": "",
        }

        result = self._graph.invoke(initial_state)

        if progress_callback:
            for msg in result.get("status_log", []):
                progress_callback(msg)

        return result

    def chat(self, query: str, chat_history: list) -> str:
        llm = ChatOpenAI(
            model=settings.chat_model,
            openai_api_key=settings.openai_api_key,
            openai_api_base=settings.openai_base_url,
            temperature=0.6,
        )
        context = self.vector_store.get_context(query, k=4)
        history_text = "\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
            for m in chat_history[-6:]
        )

        messages = [
            SystemMessage(content="""You are an AI Product Strategy Assistant. Answer questions about the uploaded business data.
Be concise, insightful, and cite specific data points. If you don't have enough context, say so."""),
            HumanMessage(content=f"""Context from uploaded documents:
{context}

Conversation history:
{history_text}

User question: {query}

Answer based on the data context provided."""),
        ]
        return llm.invoke(messages).content

