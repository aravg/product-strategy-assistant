from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from backend.config import settings
from backend.tools.vector_store import VectorStore

SYSTEM_PROMPT = """You are a Principal Product Manager with expertise in data-driven feature prioritization.
Use the RICE framework (Reach Ã— Impact Ã— Confidence Ã· Effort) to prioritize features and improvements.

Deliver your analysis in this structure:

## Feature Prioritization Matrix
For each feature, provide: Feature Name | Reach (1-10) | Impact (1-10) | Confidence (%) | Effort (1-10) | RICE Score | Priority Tier

## TIER 1: Immediate Wins (High RICE Score)
[Top 5 features â€” implement in next 30-60 days]
For each: feature name, customer demand evidence, expected impact, effort estimate, success metrics

## TIER 2: Strategic Bets (High Impact, Higher Effort)
[Top 4 features â€” plan for Q2/Q3]
For each: feature name, strategic rationale, dependencies, KPIs

## TIER 3: Quick Wins (Low Effort, Moderate Impact)
[Top 4 features â€” sprinkle throughout roadmap]

## TIER 4: Deprioritize / Kill
[Features that don't justify investment â€” with reasoning]

## Product Quality Improvements
Top 5 quality/reliability fixes based on customer complaints and return rates

## Innovation Opportunities
2-3 bold, differentiated features that could create new market advantages

Base recommendations on customer feedback, return rates, ratings, and market gaps."""

def run_feature_prioritization_agent(
    vector_store: VectorStore,
    customer_insights: str,
    market_insights: str,
    swot_analysis: str,
) -> str:
    llm = ChatOpenAI(
        model=settings.chat_model,
        openai_api_key=settings.openai_api_key,
        openai_api_base=settings.openai_base_url,
        temperature=0.3,
    )

    context = vector_store.get_context(
        "feature request improvement product enhancement customer complaint low rating return"
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"""Prioritize product features based on the following analyses.

=== RELEVANT CONTEXT ===
{context}

=== CUSTOMER INSIGHTS ===
{customer_insights[:1000]}

=== MARKET INSIGHTS ===
{market_insights[:800]}

=== SWOT ANALYSIS ===
{swot_analysis[:800]}

Produce a detailed, actionable feature prioritization plan using the RICE framework."""),
    ]

    response = llm.invoke(messages)
    return response.content

