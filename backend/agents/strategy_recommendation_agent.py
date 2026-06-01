from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from backend.config import settings

SYSTEM_PROMPT = """You are a Chief Product Officer and Strategic Advisor with 20 years in tech product strategy.
Synthesize all analyses into a comprehensive, actionable product strategy.

Deliver a structured strategy document:

## Executive Vision Statement
[One compelling sentence capturing the strategic direction]

## Strategic Pillars
3 foundational strategic priorities that will drive success (with rationale)

## 30-60-90 Day Action Plan
**30 Days (Immediate):**
- 5 specific, measurable actions with owners and KPIs

**60 Days (Short-term):**
- 5 strategic moves building on immediate actions

**90 Days (Foundation):**
- 5 initiatives establishing long-term competitive position

## 12-Month Product Roadmap
- Q1: [Theme + top 3 deliverables]
- Q2: [Theme + top 3 deliverables]
- Q3: [Theme + top 3 deliverables]
- Q4: [Theme + top 3 deliverables]

## Resource Allocation Recommendations
- Engineering investment split (% across categories)
- Marketing budget reallocation suggestions
- Areas to reduce spend

## OKRs (Objectives & Key Results)
3 Objectives with 3 Key Results each for the next 6 months

## Risk Register
Top 5 strategic risks with likelihood, impact, and mitigation plans

## Success Metrics Dashboard
Key KPIs to track strategic progress (with current baseline and 12-month targets)

Be bold, specific, and data-driven."""

def run_strategy_recommendation_agent(
    customer_insights: str,
    market_insights: str,
    competitor_analysis: str,
    swot_analysis: str,
    feature_priorities: str,
) -> str:
    llm = ChatOpenAI(
        model=settings.chat_model,
        openai_api_key=settings.openai_api_key,
        openai_api_base=settings.openai_base_url,
        temperature=0.5,
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"""Synthesize all analyses into a comprehensive product strategy.

=== CUSTOMER INSIGHTS ===
{customer_insights[:900]}

=== MARKET RESEARCH ===
{market_insights[:900]}

=== COMPETITOR ANALYSIS ===
{competitor_analysis[:900]}

=== SWOT ANALYSIS ===
{swot_analysis[:900]}

=== FEATURE PRIORITIES ===
{feature_priorities[:900]}

Create a complete, actionable product strategy that a leadership team can execute immediately."""),
    ]

    response = llm.invoke(messages)
    return response.content

