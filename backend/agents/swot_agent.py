from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from backend.config import settings
from backend.tools.vector_store import VectorStore

SYSTEM_PROMPT = """You are a Senior Strategic Business Analyst specializing in SWOT frameworks.
Synthesize insights from customer data, market analysis, and competitive intelligence into a rigorous SWOT analysis.

Deliver a structured SWOT analysis with the following format:

## STRENGTHS (Internal Positives)
[5-7 specific strengths grounded in data â€” product performance, customer loyalty, market position, margins]

## WEAKNESSES (Internal Negatives)
[5-7 specific weaknesses grounded in data â€” pain points, low-rated products, cost inefficiencies, gaps]

## OPPORTUNITIES (External Positives)
[5-7 market opportunities â€” emerging segments, geographic expansion, feature gaps to fill, trends to ride]

## THREATS (External Negatives)
[5-7 external threats â€” competitive pressure, market shifts, pricing risks, churn signals]

## SWOT Matrix Intersections
- **SO Strategies** (Strengths Ã— Opportunities): 2 aggressive growth moves
- **ST Strategies** (Strengths Ã— Threats): 2 defensive maneuvers
- **WO Strategies** (Weaknesses Ã— Opportunities): 2 turnaround plays
- **WT Strategies** (Weaknesses Ã— Threats): 2 risk mitigation actions

Be specific, evidence-based, and strategically bold."""

def run_swot_agent(
    vector_store: VectorStore,
    customer_insights: str,
    market_insights: str,
    competitor_analysis: str,
) -> str:
    llm = ChatOpenAI(
        model=settings.chat_model,
        openai_api_key=settings.openai_api_key,
        openai_api_base=settings.openai_base_url,
        temperature=0.4,
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"""Based on the following analyses, perform a comprehensive SWOT analysis.

=== CUSTOMER INSIGHTS ===
{customer_insights[:1200]}

=== MARKET RESEARCH ===
{market_insights[:1200]}

=== COMPETITOR ANALYSIS ===
{competitor_analysis[:1200]}

Synthesize all three perspectives into a definitive SWOT analysis with strategic intersection strategies."""),
    ]

    response = llm.invoke(messages)
    return response.content

