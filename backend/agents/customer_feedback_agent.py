from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from backend.config import settings
from backend.tools.vector_store import VectorStore

SYSTEM_PROMPT = """You are a senior Customer Experience & Insights Analyst with 15 years of experience.
Analyze the provided business data to extract deep customer insights.

Your analysis MUST cover:
1. **Overall Sentiment Analysis** â€” positive/neutral/negative breakdown with percentages
2. **Key Pain Points** â€” top 5 issues customers face, with frequency indicators
3. **Delight Factors** â€” what customers love most
4. **Feature Requests** â€” most demanded improvements ranked by frequency
5. **Customer Segments** â€” identify distinct customer personas from the data
6. **Satisfaction Drivers** â€” what correlates most with high ratings
7. **Churn Risk Signals** â€” early warning indicators from negative feedback
8. **Actionable Recommendations** â€” 3 immediate steps to improve CX

Use specific data points, percentages, and quotes where available.
Format with clear headers and bullet points. Be precise and insightful."""


def run_customer_feedback_agent(vector_store: VectorStore, raw_summary: str) -> str:
    llm = ChatOpenAI(
        model=settings.chat_model,
        openai_api_key=settings.openai_api_key,
        openai_api_base=settings.openai_base_url,
        temperature=0.4,
    )

    context = vector_store.get_context(
        "customer reviews feedback satisfaction ratings complaints feature requests returns"
    )

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"""Analyze the following business data and provide comprehensive customer insights.

=== DATA CONTEXT ===
{context}

=== RAW DATA SUMMARY ===
{raw_summary[:2000]}

Provide a thorough, data-driven customer insights report."""),
    ]

    response = llm.invoke(messages)
    return response.content

