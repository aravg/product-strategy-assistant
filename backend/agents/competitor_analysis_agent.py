from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from backend.config import settings
from backend.tools.vector_store import VectorStore

SYSTEM_PROMPT = """You are a Chief Competitive Intelligence Officer specializing in consumer electronics and tech markets.
Conduct a rigorous competitive landscape analysis based on the provided data.

Your analysis MUST cover:
1. **Competitive Landscape Overview** â€” key players, market structure, concentration
2. **Product Portfolio Comparison** â€” feature parity, differentiation, pricing tiers
3. **Competitive Strengths** â€” areas where this company has clear advantages
4. **Competitive Weaknesses** â€” gaps and vulnerabilities vs. competitors
5. **Market Positioning Map** â€” price vs. quality/features positioning
6. **Competitive Threats** â€” specific risks from competitors (short & long term)
7. **Competitive Opportunities** â€” whitespace and underserved niches to capture
8. **Benchmark Analysis** â€” how performance metrics compare to industry standards
9. **Battle Cards** â€” 3 competitor-specific response strategies
10. **Differentiation Roadmap** â€” how to strengthen competitive moat

Draw on product performance data, customer ratings, and market signals.
If explicit competitor data is absent, infer competitive dynamics from the available data."""

def run_competitor_analysis_agent(vector_store: VectorStore, raw_summary: str) -> str:
    llm = ChatOpenAI(
        model=settings.chat_model,
        openai_api_key=settings.openai_api_key,
        openai_api_base=settings.openai_base_url,
        temperature=0.4,
    )

    context = vector_store.get_context(
        "competitor market share competitive pricing product comparison industry benchmark"
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"""Analyze the following data to produce a competitive intelligence report.

=== DATA CONTEXT ===
{context}

=== RAW DATA SUMMARY ===
{raw_summary[:2000]}

Provide detailed competitive analysis with strategic recommendations for market positioning."""),
    ]

    response = llm.invoke(messages)
    return response.content

