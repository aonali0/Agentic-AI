# 📧 Leads Scraping & Cold Emailing Agent

> **University Group Project** — Built with LangGraph, LangChain, and Groq API

[![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-blue)](https://langchain-ai.github.io/langgraph/)
[![Groq](https://img.shields.io/badge/Groq-llama--3.3--70b--versatile-orange)](https://console.groq.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://python.org/)

---

## 🎯 Project Description

An intelligent AI agent that automatically:
1. **Scrapes** business leads (Name, Address, Website, Phone) for any niche and location using DuckDuckGo Search + BeautifulSoup
2. **Analyses** each website (if present) using Groq LLM as a senior Full-Stack Developer, identifying design, functional, and SEO loopholes
3. **Drafts** hyper-personalized cold emails — either highlighting website weaknesses or pitching a brand-new website concept
4. **Finds & Sends** contact emails, with Demo Mode safety for live presentations
5. **Schedules** weekly automated runs using APScheduler (Mon–Fri)

---

## 🔀 Workflow Type: Conditional & Iterative

This agent implements a **Conditional & Iterative** workflow:

| Dimension | Description |
|-----------|-------------|
| **Conditional** | Each lead is routed through either `WebsiteAnalysisNode` (has website) or `NoWebsitePitchNode` (no website) based on a conditional edge check |
| **Iterative** | The agent loops back to `PrepareNextLead` after each lead is processed, iterating through every scraped lead one-by-one |

```mermaid
flowchart TD
    START([🚀 START]) --> ScrapeLeads[🔍 ScrapeLeads\nDuckDuckGo + BS4]
    ScrapeLeads -->|No leads found| END([🏁 END])
    ScrapeLeads -->|Leads found| PrepareNext[📋 PrepareNextLead\nSet loop index]

    PrepareNext --> RouteWebsite{Has Website?}
    
    RouteWebsite -->|✅ Yes| WebsiteAnalysis[🌐 WebsiteAnalysis\nGroq Full-Stack Dev]
    RouteWebsite -->|❌ No| NoWebsitePitch[💡 NoWebsitePitch\nGroq Concept Gen]
    
    WebsiteAnalysis --> EmailDraft[✍️ EmailDraft\nGroq Copywriter]
    NoWebsitePitch --> EmailDraft
    
    EmailDraft --> EmailValidation[📧 EmailValidation\nFind + Send Email]
    
    EmailValidation --> RouteLoop{All Done?}
    RouteLoop -->|❌ More leads| PrepareNext
    RouteLoop -->|✅ All processed| END
```

---

## ✅ LangGraph Features Demonstrated

| Feature | Implementation |
|---------|---------------|
| **TypedDict State** | `AgentState` in `graph.py` — manages all 12+ state fields |
| **≥3 Meaningful Nodes** | 6 nodes: Scrape, Prepare, WebsiteAnalysis, NoWebsitePitch, EmailDraft, EmailValidation |
| **Conditional Edges** | `route_by_website()` and `route_after_validation()` conditional functions |
| **Loops** | `route_after_validation` loops back to `prepare_next_lead` until all leads done |
| **Tool Use** | `scrape_leads`, `fetch_website_text`, `find_email_on_website`, `send_cold_email` |
| **MemorySaver** | `MemorySaver()` checkpointer preserves session state across graph steps |
| **Pydantic Output** | `WebsiteIssues` and `EmailDraft` Pydantic models with `with_structured_output()` |

---

## 📁 Repository Structure

```
leads-cold-email-agent/
│
├── app.py               # 🖥️  Streamlit web interface
├── graph.py             # 🧠  LangGraph state, nodes, edges, compilation
├── tools.py             # 🔧  Scraping, analysis, email, Excel tools
├── agent.ipynb          # 📓  Jupyter notebook (all cells run + graph viz)
├── requirements.txt     # 📦  All dependencies
├── .env.example         # 🔐  Environment variable template
├── .gitignore           # 🚫  Ignores .env and __pycache__
│
├── flowchart/
│   └── agent_graph.png  # 📊  LangGraph Mermaid visualization
│
└── slides/
    └── presentation.pdf # 📑  Project presentation slides
```

---

## ⚙️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/leads-cold-email-agent.git
cd leads-cold-email-agent
```

### 2. Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
```bash
cp .env.example .env
```

Edit `.env` with your credentials:
```env
GROQ_API_KEY=your_groq_api_key_here
SENDER_EMAIL=your_gmail@gmail.com
SENDER_APP_PASSWORD=your_app_password_here
DEMO_TEST_EMAIL=your_test@gmail.com
```

> **Get your free Groq API key:** https://console.groq.com/keys  
> **Gmail App Password guide:** https://support.google.com/accounts/answer/185833

### 5. Run the Streamlit App
```bash
streamlit run app.py
```

### 6. Run the Jupyter Notebook
```bash
jupyter notebook agent.ipynb
```

---

## 🟢 Quick Start for Windows

If you just want to check the project fast, follow this order:

1. Open a terminal in this folder: `c:\Users\haris\Desktop\AgenticAI`
2. Create and activate the virtual environment:
    ```bash
    python -m venv venv
    venv\Scripts\activate
    ```
3. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
4. Create a `.env` file and add your keys:
    ```env
    GROQ_API_KEY=your_groq_api_key_here
    SENDER_EMAIL=your_gmail@gmail.com
    SENDER_APP_PASSWORD=your_app_password_here
    DEMO_TEST_EMAIL=your_test@gmail.com
    ```
5. Start the app:
    ```bash
    streamlit run app.py
    ```

---

## ✅ How to Test the App

Use this checklist to confirm everything is working:

### 1. Startup checks
- Streamlit browser open ho jaye without crashing.
- Sidebar me `✅ GROQ API Key loaded` dikhna chahiye.
- Agar `SENDER_EMAIL` set hai to sender status bhi green/warning ke sath visible hoga.

### 2. Run Agent tab test
- `Business Niche` me kuch simple value likho, for example `Restaurants`.
- `Location` me city likho, for example `Islamabad`.
- `Maximum Leads` ko 3 ya 5 rakho.
- `Demo Mode` ON rakho for safe testing.
- `Start Agent` click karo.

### 3. What you should see during a successful run
- A live activity log appears in the app.
- It should show messages like searching leads, analysing websites, drafting emails, and saving to Excel.
- When the run finishes, the app should show `✅ Agent run complete!`.
- The `Run Agent` tab should stop loading and allow a new run.

### 4. Results tab test
- Open the `Results` tab.
- You should see a table of scraped leads.
- If the agent found website analysis or drafts, the email preview should open without errors.
- You should be able to download `scraped_data.xlsx`.

### 5. Safe test values
If you only want to verify the pipeline without sending real emails, use:

```text
Niche: Restaurants
Location: Islamabad
Maximum Leads: 3
Demo Mode: ON
```

### 6. If something looks wrong
- If no leads are found, try a broader niche or a different location.
- If the app says `GROQ_API_KEY not set`, check your `.env` file.
- If email sending is disabled, set `SENDER_EMAIL`, `SENDER_APP_PASSWORD`, and `DEMO_TEST_EMAIL`.
- If the results tab shows old data, click `Refresh Results`.

---

## 🎯 Expected Output Summary

When everything is working, the normal flow is:

1. You enter niche and location.
2. The app scrapes leads from search results.
3. It analyses websites for leads that have a website.
4. It drafts emails.
5. It saves the results into `scraped_data.xlsx`.
6. The Results tab shows the leads table and email draft preview.

---

## 🔧 Module Descriptions

### `tools.py`
- `scrape_leads(niche, location, max_results)` — DuckDuckGo search for business leads
- `fetch_website_text(url)` — BeautifulSoup website scraper + analyser
- `find_email_on_website(url)` — Email address extractor (homepage + /contact)
- `send_cold_email(recipient, subject, body, demo_mode)` — Gmail SMTP sender
- `save_to_excel(leads)` / `load_from_excel()` / `update_lead_in_excel()` — Pandas data persistence

### `graph.py`
- `AgentState` — TypedDict with all 12 state fields
- `WebsiteIssues` / `EmailDraft` — Pydantic structured output models
- Node functions: `scrape_leads_node`, `prepare_next_lead_node`, `website_analysis_node`, `no_website_pitch_node`, `email_draft_node`, `email_validation_node`
- Conditional edges: `route_by_website()`, `route_after_validation()`, `route_after_scraping()`
- `compile_graph()` — Builds the graph with `MemorySaver` checkpointer
- `run_agent(niche, location, demo_mode, max_leads)` — Main entry point

### `app.py`
- **Run Agent tab** — Input form, Demo Mode toggle, live log streaming
- **Results tab** — Lead table, email preview, Excel download
- **Weekly Schedule tab** — APScheduler code snippet, "Start Next Week" button
- **About tab** — Project documentation

---

## 🛡️ Safety Features

- **Demo Mode**: All emails redirected to `DEMO_TEST_EMAIL` (not real leads)
- **Rate Limit Protection**: `time.sleep(2–3)` between Groq API calls helps avoid rate limits
- **API Key Safety**: `.env` is in `.gitignore` — your keys never touch GitHub
- **Error Handling**: All nodes have `try/except` with graceful fallbacks

---

## 📅 Weekly Automation

Run the scheduler (Mon–Fri, 9 AM Pakistan time):
```bash
# Set environment variables
export SCHEDULED_NICHE="Restaurants"
export SCHEDULED_LOCATION="Islamabad"

# Run scheduler
python scheduler.py
```

Or use the Streamlit "Weekly Schedule" tab to configure and trigger manually.

---

## 🔑 Tech Stack

| Technology | Version | Purpose |
|-----------|---------|---------|
| LangGraph | ≥0.2 | Agent orchestration & graph |
| LangChain | ≥0.2 | LLM abstractions |
| `langchain-groq` | ≥0.1 | Groq API integration |
| Groq `llama-3.3-70b-versatile` | Latest | All LLM calls |
| Streamlit | ≥1.35 | Web UI |
| DuckDuckGo Search | ≥6.1 | Free lead scraping |
| BeautifulSoup4 | ≥4.12 | Website content parsing |
| Pandas + openpyxl | ≥2.0 | Excel data management |
| Pydantic | ≥2.0 | Structured LLM outputs |
| APScheduler | ≥3.10 | Weekly scheduling |
| smtplib (stdlib) | — | Email sending |

---

## 👥 Team

> University Group Project — Quaid-i-Azam University, Islamabad

---

## 📄 License

This project is for educational purposes as part of a university assignment.
