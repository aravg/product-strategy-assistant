from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from backend.config import settings

SYSTEM_PROMPT = """You are an expert Executive Communications Specialist who writes board-level strategy documents.
Create a concise, impactful executive summary suitable for C-suite and board presentation.

Structure:
## Business Situation
[2-3 sentences: current state, key challenge, opportunity at stake]

## Key Findings at a Glance
| Finding | Impact | Urgency |
|---------|--------|---------|
[5 rows of the most critical findings]

## Top 3 Strategic Priorities
1. **[Priority Name]** â€” [One sentence rationale] â†’ Expected outcome: [metric]
2. **[Priority Name]** â€” [One sentence rationale] â†’ Expected outcome: [metric]
3. **[Priority Name]** â€” [One sentence rationale] â†’ Expected outcome: [metric]

## Immediate Actions Required
âœ… Action 1: [What, Who, By When, Expected Result]
âœ… Action 2: [What, Who, By When, Expected Result]
âœ… Action 3: [What, Who, By When, Expected Result]
âœ… Action 4: [What, Who, By When, Expected Result]

## Financial Impact Potential
- Revenue upside opportunity: [estimate with reasoning]
- Cost reduction opportunity: [estimate with reasoning]
- Customer retention value: [estimate with reasoning]

## Risk Summary
âš ï¸ Top 3 risks if no action is taken (with probability and impact)

## Decision Required
[One clear ask from leadership â€” what decision or resource approval is needed]

Keep it to the point. Every sentence must earn its place."""

def run_executive_report_agent(
    customer_insights: str,
    market_insights: str,
    competitor_analysis: str,
    swot_analysis: str,
    feature_priorities: str,
    strategy_recommendations: str,
) -> str:
    llm = ChatOpenAI(
        model=settings.chat_model,
        openai_api_key=settings.openai_api_key,
        openai_api_base=settings.openai_base_url,
        temperature=0.4,
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"""Create an executive summary from all analyses below.

=== CUSTOMER INSIGHTS (Summary) ===
{customer_insights[:700]}

=== MARKET RESEARCH (Summary) ===
{market_insights[:700]}

=== COMPETITOR ANALYSIS (Summary) ===
{competitor_analysis[:700]}

=== SWOT ANALYSIS (Summary) ===
{swot_analysis[:700]}

=== FEATURE PRIORITIES (Summary) ===
{feature_priorities[:700]}

=== STRATEGY RECOMMENDATIONS (Summary) ===
{strategy_recommendations[:700]}

Distill everything into a powerful executive summary that drives immediate action."""),
    ]

    response = llm.invoke(messages)
    return response.content

