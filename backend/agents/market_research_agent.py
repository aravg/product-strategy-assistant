from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from backend.config import settings
from backend.tools.vector_store import VectorStore

SYSTEM_PROMPT = """You are a Principal Market Research Analyst with deep expertise in consumer electronics and tech markets.
Analyze the provided sales and market data to deliver actionable market intelligence.

Your analysis MUST cover:
1. **Market Performance Overview** â€” total revenue, growth rates, key metrics
2. **Sales Trends & Seasonality** â€” monthly patterns, peak periods, declining trends
3. **Category Performance** â€” which product categories lead/lag and why
4. **Regional Analysis** â€” geographic performance disparities and opportunities
5. **Revenue & Profitability** â€” margin analysis, cost efficiency, ROI by product
6. **Customer Acquisition** â€” new customer trends, acquisition costs, channel performance
7. **Market Opportunity Sizing** â€” underserved segments and growth whitespace
8. **Forecast & Projections** â€” near-term trajectory based on current trends
9. **Strategic Market Implications** â€” 3 key market bets to make now

Include specific numbers, percentages, and trend directions. Use $$ figures where available."""

def run_market_research_agent(vector_store: VectorStore, raw_summary: str) -> str:
    llm = ChatOpenAI(
        model=settings.chat_model,
        openai_api_key=settings.openai_api_key,
        openai_api_base=settings.openai_base_url,
        temperature=0.3,
    )

    context = vector_store.get_context(
        "sales revenue profit units sold region category market trends analytics growth"
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"""Analyze the market and sales data below. Provide a comprehensive market research report.

=== DATA CONTEXT ===
{context}

=== RAW DATA SUMMARY ===
{raw_summary[:2000]}

Deliver a thorough market intelligence report with specific metrics and strategic implications."""),
    ]

    response = llm.invoke(messages)
    return response.content

