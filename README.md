# Render website link
https://product-strategy-assistant-oh86.onrender.com/

# AI Product Strategy Assistant

A multi-agent AI application that turns your raw business data into actionable product strategy. Upload sales data, market research, or customer feedback and get a full strategic analysis powered by 7 specialized AI agents — with an interactive dashboard, RAG-powered chat, and a downloadable PDF report.

---

## Architecture

![Architecture Diagram](architecture.png)

---

## Features

- **7 Specialized AI Agents** running in a LangGraph pipeline
  - Customer Feedback Analysis
  - Market Research Summary
  - Competitor Analysis
  - SWOT Analysis
  - Feature Prioritization
  - Strategic Recommendations
  - Executive Report Generation

- **Interactive Dashboard** — KPIs, revenue trends, regional breakdown, return rates, and marketing ROI (auto-rendered from CSV)
- **RAG-Powered Chat** — Ask questions about your data using ChromaDB vector search + GPT-4o Mini
- **PDF Export** — Download a full executive strategy report
- **Multi-format ingestion** — CSV, PDF, TXT, Markdown

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| UI | Streamlit |
| Agents | LangGraph + LangChain |
| LLM | GPT-4o Mini (via custom API gateway) |
| Embeddings | text-embedding-3-small |
| Vector Store | ChromaDB |
| PDF Generation | ReportLab |

---

## Local Setup

**1. Clone the repository**
```bash
git clone <repo-url>
cd product-strategy-assistant
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Configure environment variables**

Create a `.env` file in the project root:
```env
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://your-api-gateway/v1
CHROMA_PERSIST_DIR=./chroma_db
```

**4. Run the app**
```bash
python -m streamlit run app.py
```

The app will be available at `http://localhost:8501`.

---

## Usage

1. **Upload** — Drop CSV, PDF, TXT, or MD files in the sidebar, then click **Process Files**. Or click **Load Sample Data** to try it immediately.
2. **Dashboard** — Switch to the Dashboard tab to see auto-generated charts from your CSV data.
3. **Run Analysis** — Click **Run Full Analysis** in the sidebar to trigger all 7 agents.
4. **Analysis tab** — Review each agent's output in expandable sections.
5. **Chat tab** — Ask natural language questions about your data.
6. **Report tab** — Download the full PDF executive report.

---

## Project Structure

```
product-strategy-assistant/
├── app.py                          # Streamlit app entry point
├── requirements.txt
├── .env                            # Local environment variables (not committed)
├── sample_data/
│   └── Sample Sales Data.csv
└── backend/
    ├── config.py                   # Settings loaded from environment
    ├── agents/
    │   ├── customer_feedback_agent.py
    │   ├── market_research_agent.py
    │   ├── competitor_analysis_agent.py
    │   ├── swot_agent.py
    │   ├── feature_prioritization_agent.py
    │   ├── strategy_recommendation_agent.py
    │   └── executive_report_agent.py
    ├── graph/
    │   └── workflow.py             # LangGraph pipeline + chat
    ├── tools/
    │   ├── document_processor.py   # File ingestion and chunking
    │   └── vector_store.py         # ChromaDB wrapper
    └── utils/
        └── pdf_generator.py        # ReportLab PDF generation
```

---

## Deploying to Render

**Build Command**
```
pip install -r requirements.txt
```

**Start Command**
```
python -m streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
```

**Environment Variables** (set in Render dashboard → Environment tab)

| Key | Value |
|-----|-------|
| `OPENAI_API_KEY` | Your API key |
| `OPENAI_BASE_URL` | Your API gateway URL |
| `CHROMA_PERSIST_DIR` | `/tmp/chroma_db` |

> **Note:** Render's filesystem is ephemeral. ChromaDB data resets on every redeploy. For persistent vector storage across deploys, consider a managed vector database.

---

## Supported CSV Columns

The dashboard auto-detects and renders charts for these columns:

| Column | Used For |
|--------|----------|
| `Date` | Monthly revenue trend |
| `Revenue_USD` | Revenue KPI, category breakdown |
| `Profit_USD` | Profit KPI, top products chart |
| `Units_Sold` | Units KPI |
| `Customer_Rating` | Rating KPI, distribution chart |
| `New_Customers` | Customer KPI |
| `Returns` | Return rate chart |
| `Marketing_Spend_USD` | Marketing ROI chart |
| `Category` | Revenue by category pie chart |
| `Product_Name` | Top products, return rate |
| `Region` | Regional revenue chart |

Missing columns are silently skipped — partial CSVs work fine.
