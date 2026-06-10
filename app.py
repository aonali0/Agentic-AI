"""
app.py
======
Streamlit Interface for the "Leads Scraping & Cold Emailing" Agent.

Run with:   streamlit run app.py

Features:
  - Niche + Location input form
  - Demo Mode toggle (redirects emails to test address)
  - Live streaming of agent log messages
  - Results table from scraped_data.xlsx
  - Email preview panel
  - Weekly Automation "Start Next Week" button
  - APScheduler-based scheduling setup info
"""

import os
import time
import threading
import pandas as pd
import streamlit as st
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Page Config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="🤖 Leads Scraping & Cold Emailing Agent",
    page_icon="📧",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Imports (after page config)
# ---------------------------------------------------------------------------
from graph import run_agent, compile_graph
from tools import load_from_excel, EXCEL_PATH

# ---------------------------------------------------------------------------
# Session State Defaults
# ---------------------------------------------------------------------------
def _init_session():
    defaults = {
        "agent_running": False,
        "run_complete": False,
        "log_messages": [],
        "last_niche": "",
        "last_location": "",
        "run_count": 0,
        "show_next_week": False,
        "scheduler_active": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

_init_session()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image(
        "https://raw.githubusercontent.com/langchain-ai/langgraph/main/docs/static/img/langgraph_logo.png",
        width=180,
    )
    st.markdown("## 🤖 Agent Settings")
    st.markdown("---")

    # Workflow type badge
    st.markdown(
        """
        <div style='background:#1a1a2e;border-left:4px solid #e94560;padding:10px;border-radius:4px'>
        <b>Workflow Type</b><br>
        🔀 <span style='color:#e94560'>Conditional</span> &amp;
        🔁 <span style='color:#0f3460'>Iterative</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown("### 🔑 API Key Status")
    api_key = os.getenv("GROQ_API_KEY", "")
    if api_key:
        st.success("✅ GROQ API Key loaded")
    else:
        st.error("❌ GROQ_API_KEY not set in .env")

    sender = os.getenv("SENDER_EMAIL", "")
    if sender:
        st.success(f"✅ Sender: {sender[:20]}...")
    else:
        st.warning("⚠️ SENDER_EMAIL not set (email sending disabled)")

    st.markdown("---")
    st.markdown("### 📖 LangGraph Features")
    st.markdown(
        """
        - ✅ TypedDict State  
        - ✅ Conditional Edges  
        - ✅ Iterative Loops  
        - ✅ Tool Use  
        - ✅ MemorySaver  
        - ✅ Pydantic Output  
        """
    )
    st.markdown("---")
    st.markdown("**University Group Project**  \n`LangGraph · Gemini API`")


# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.title("📧 Leads Scraping & Cold Emailing Agent")
st.markdown(
    """
    > **Workflow:** `Conditional & Iterative`  
    > Scrapes business leads → Analyses websites → Drafts personalized cold emails → Sends them automatically.
    """
)
st.markdown("---")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_run, tab_results, tab_schedule, tab_about = st.tabs(
    ["🚀 Run Agent", "📊 Results", "📅 Weekly Schedule", "ℹ️ About"]
)

# ===========================================================================
# TAB 1: Run Agent
# ===========================================================================
with tab_run:
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### 🎯 Target Configuration")
        niche = st.text_input(
            "Business Niche",
            value=st.session_state.get("last_niche", ""),
            placeholder="e.g., Restaurants, Dental Clinics, Law Firms",
            help="The type of business you want to target.",
        )
        location = st.text_input(
            "Location",
            value=st.session_state.get("last_location", ""),
            placeholder="e.g., Islamabad, Lahore, Karachi",
            help="City or area to search for businesses.",
        )
        max_leads = st.slider(
            "Maximum Leads to Process",
            min_value=1, max_value=15, value=5,
            help="Higher = longer runtime. Start with 3–5 for demos.",
        )

    with col2:
        st.markdown("### ⚙️ Email Configuration")
        demo_mode = st.toggle(
            "🛡️ Demo Mode (Recommended)",
            value=True,
            help=(
                "When ON: All emails are sent to your DEMO_TEST_EMAIL address only. "
                "Safe for live demos and testing."
            ),
        )
        if demo_mode:
            demo_email = os.getenv("DEMO_TEST_EMAIL", "Not Set")
            st.info(f"📨 Demo emails → `{demo_email}`")
        else:
            st.warning("⚠️ **Live Mode**: Emails will be sent to actual scraped addresses!")

        st.markdown("---")
        st.markdown("### 🔄 Workflow Preview")
        st.markdown(
            """
            ```
            START → ScrapeLeads
                      ↓
                 PrepareNextLead
                      ↓
              [Has Website?] ─────────────
                  ↓ Yes              ↓ No
            WebsiteAnalysis    NoWebsitePitch
                  └──────────┬──────────┘
                             ↓
                        EmailDraft
                             ↓
                      EmailValidation
                      ↓           ↓
                   (loop)        END
            ```
            """
        )

    st.markdown("---")

    # Run button
    run_btn = st.button(
        "🚀 Start Agent",
        type="primary",
        disabled=st.session_state.agent_running or not niche or not location,
        width="stretch",
    )

    if run_btn:
        if not os.getenv("GROQ_API_KEY"):
            st.error("❌ Please set GROQ_API_KEY in your .env file before running.")
        else:
            st.session_state.agent_running = True
            st.session_state.run_complete = False
            st.session_state.log_messages = []
            st.session_state.last_niche = niche
            st.session_state.last_location = location
            st.session_state.show_next_week = False
            st.rerun()

    # Agent execution (runs when flag is set)
    if st.session_state.agent_running:
        st.markdown("### 📡 Agent Activity Log")

        log_container = st.empty()
        progress_bar = st.progress(0)
        status_text = st.empty()

        all_logs = []
        status_text.text("🔄 Agent is running...")

        try:
            with st.spinner("Agent processing leads..."):
                logs = run_agent(
                    niche=st.session_state.last_niche,
                    location=st.session_state.last_location,
                    demo_mode=demo_mode,
                    max_leads=max_leads,
                    thread_id=f"session-{st.session_state.run_count}",
                )

            all_logs = logs
            st.session_state.log_messages = logs
            st.session_state.run_count += 1
            st.session_state.agent_running = False
            st.session_state.run_complete = True
            st.session_state.show_next_week = True

        except Exception as e:
            st.session_state.agent_running = False
            all_logs = [f"❌ Agent error: {str(e)}"]
            st.session_state.log_messages = all_logs

        # Display logs
        log_text = "\n\n".join(all_logs)
        log_container.markdown(
            f"""
            <div style='background:#0e1117;border:1px solid #333;border-radius:8px;
                        padding:16px;height:400px;overflow-y:auto;font-family:monospace;
                        font-size:0.85rem;color:#e0e0e0;'>
            {log_text.replace(chr(10), '<br>')}
            </div>
            """,
            unsafe_allow_html=True,
        )
        progress_bar.progress(100)
        status_text.text("✅ Agent run complete!")
        st.rerun()

    # Show logs from completed run
    if st.session_state.run_complete and st.session_state.log_messages:
        st.markdown("### 📡 Last Run Log")
        log_text = "\n\n".join(st.session_state.log_messages)
        st.markdown(
            f"""
            <div style='background:#0e1117;border:1px solid #28a745;border-radius:8px;
                        padding:16px;height:350px;overflow-y:auto;font-family:monospace;
                        font-size:0.85rem;color:#e0e0e0;'>
            {log_text.replace(chr(10), '<br>')}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.success(f"✅ Agent completed! Processed leads for **{st.session_state.last_niche}** in **{st.session_state.last_location}**.")


# ===========================================================================
# TAB 2: Results
# ===========================================================================
with tab_results:
    st.markdown("### 📊 Scraped Leads & Email Status")

    if st.button("🔄 Refresh Results"):
        st.rerun()

    leads = load_from_excel()

    if not leads:
        st.info("No results yet. Run the agent first to see leads here.")
    else:
        df = pd.DataFrame(leads)

        # Summary metrics
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Total Leads", len(df))
        with m2:
            has_web = df["has_website"].sum() if "has_website" in df.columns else 0
            st.metric("Has Website", int(has_web))
        with m3:
            has_email = (df["IsEmail"] == "Yes").sum() if "IsEmail" in df.columns else 0
            st.metric("Email Found", int(has_email))
        with m4:
            sent = df["email_sent"].sum() if "email_sent" in df.columns else 0
            st.metric("Emails Sent", int(sent))

        st.markdown("---")

        # Display table
        display_cols = [c for c in ["name", "address", "website", "phone", "email", "IsEmail", "email_sent", "has_website"] if c in df.columns]
        st.dataframe(df[display_cols], width="stretch")

        # Email preview section
        st.markdown("---")
        st.markdown("### 📨 Email Drafts Preview")

        leads_with_drafts = [l for l in leads if l.get("email_draft")]
        if leads_with_drafts:
            selected_lead_name = st.selectbox(
                "Select a lead to preview its email draft:",
                options=[l["name"] for l in leads_with_drafts],
            )
            selected = next((l for l in leads_with_drafts if l["name"] == selected_lead_name), None)
            if selected:
                st.markdown(f"**To:** `{selected.get('email', 'N/A')}`")
                website_issues = selected.get("website_issues", "N/A")
                if pd.isna(website_issues):
                    website_issues = "N/A"
                else:
                    website_issues = str(website_issues)
                st.markdown(f"**Website Issues Noted:** {website_issues[:200]}...")
                st.markdown("**Email Body:**")
                draft_html = selected.get("email_draft", "")
                st.markdown(
                    f"<div style='font-family:sans-serif;border:1px solid #333;padding:12px;border-radius:8px;max-height:300px;overflow:auto'>{draft_html}</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No email drafts available yet.")

        # Download button
        st.markdown("---")
        if os.path.exists(EXCEL_PATH):
            with open(EXCEL_PATH, "rb") as f:
                st.download_button(
                    label="⬇️ Download scraped_data.xlsx",
                    data=f,
                    file_name="scraped_data.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )


# ===========================================================================
# TAB 3: Weekly Schedule
# ===========================================================================
with tab_schedule:
    st.markdown("### 📅 Weekly Automation (APScheduler)")
    st.markdown(
        """
        This agent can be scheduled to run **5 days a week** automatically.
        The scheduling logic uses `APScheduler` — see the code snippet below.
        In this Streamlit demo, you can simulate starting a new weekly run.
        """
    )

    st.markdown("---")

    # Weekly continuation prompt (shown after a successful run)
    if st.session_state.show_next_week and st.session_state.run_count > 0:
        st.markdown("### 🗓️ Start Next Week's Run")
        st.info(
            f"Last week you targeted: **{st.session_state.last_niche}** in **{st.session_state.last_location}**"
        )
        next_week_choice = st.radio(
            "What would you like to do for this week's run?",
            options=[
                f"✅ Continue with same niche: '{st.session_state.last_niche}' in '{st.session_state.last_location}'",
                "🆕 Enter a new niche and location",
            ],
        )

        if "Continue with same" in next_week_choice:
            if st.button("▶️ Start Next Week (Same Niche)", type="primary"):
                st.session_state.run_complete = False
                st.session_state.agent_running = True
                st.session_state.show_next_week = False
                st.rerun()
        else:
            new_niche = st.text_input("New Niche", placeholder="e.g., Dental Clinics")
            new_location = st.text_input("New Location", placeholder="e.g., Lahore")
            if st.button("▶️ Start Next Week (New Niche)", type="primary"):
                if new_niche and new_location:
                    st.session_state.last_niche = new_niche
                    st.session_state.last_location = new_location
                    st.session_state.run_complete = False
                    st.session_state.agent_running = True
                    st.session_state.show_next_week = False
                    st.rerun()
                else:
                    st.warning("Please enter both a niche and location.")

    st.markdown("---")
    st.markdown("### 📝 APScheduler Setup Code")
    st.markdown(
        "Copy this snippet to a `scheduler.py` file to run the agent automatically on weekdays:"
    )
    st.code(
        """
# scheduler.py — Run the agent automatically Mon–Fri at 9 AM
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from graph import run_agent
import os

scheduler = BlockingScheduler(timezone="Asia/Karachi")

def scheduled_job():
    niche    = os.getenv("SCHEDULED_NICHE", "Restaurants")
    location = os.getenv("SCHEDULED_LOCATION", "Islamabad")
    print(f"[Scheduler] Running agent for {niche} in {location}")
    logs = run_agent(
        niche=niche,
        location=location,
        demo_mode=True,
        max_leads=5,
    )
    for log in logs:
        print(log)

# Every weekday (Mon-Fri) at 09:00 AM Pakistan time
scheduler.add_job(
    scheduled_job,
    trigger=CronTrigger(day_of_week="mon-fri", hour=9, minute=0),
)

if __name__ == "__main__":
    print("Scheduler started. Ctrl+C to stop.")
    scheduler.start()
        """,
        language="python",
    )

    st.markdown(
        """
        **Set environment variables for the scheduler:**
        ```bash
        export SCHEDULED_NICHE="Restaurants"
        export SCHEDULED_LOCATION="Islamabad"
        python scheduler.py
        ```
        """
    )


# ===========================================================================
# TAB 4: About
# ===========================================================================
with tab_about:
    st.markdown("## ℹ️ About This Agent")

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown(
            """
            ### 🎯 Project Overview
            **Title:** Leads Scraping & Cold Emailing Agent  
            **Framework:** LangGraph + LangChain  
            **LLM:** Google Gemini (`gemini-2.0-flash`)  
            **UI:** Streamlit  

            ### 🔀 Workflow Type
            **Conditional & Iterative**

            - **Conditional:** Each lead is routed through either  
              `WebsiteAnalysisNode` (has website) or  
              `NoWebsitePitchNode` (no website).

            - **Iterative:** The agent loops through every scraped  
              lead one-by-one until all are processed.

            ### 🛠️ Tech Stack
            | Tool | Purpose |
            |------|---------|
            | LangGraph | Agent orchestration |
            | Gemini API | LLM calls |
            | DuckDuckGo Search | Lead scraping |
            | BeautifulSoup4 | Website analysis |
            | Pandas / openpyxl | Data persistence |
            | smtplib | Email sending |
            | APScheduler | Weekly automation |
            | Pydantic | Structured output |
            """
        )

    with col_b:
        st.markdown(
            """
            ### 🗺️ Agent Nodes
            | Node | Purpose |
            |------|---------|
            | `ScrapeLeads` | DuckDuckGo + BeautifulSoup |
            | `PrepareNextLead` | Loop iterator |
            | `WebsiteAnalysis` | LLM website audit |
            | `NoWebsitePitch` | LLM pitch generator |
            | `EmailDraft` | LLM copywriter |
            | `EmailValidation` | Find & send email |

            ### ✅ LangGraph Features
            - **TypedDict** — `AgentState` manages all session data
            - **Conditional Edges** — `route_by_website`, `route_after_validation`
            - **Loops** — Iterates over every scraped lead
            - **Tool Use** — scrape, fetch, find_email, send_email
            - **MemorySaver** — Persists state across graph steps
            - **Pydantic** — `WebsiteIssues` and `EmailDraft` structured outputs

            ### 📁 Repository Structure
            ```
            ├── app.py              # Streamlit UI
            ├── graph.py            # LangGraph logic
            ├── tools.py            # Scraping & email tools
            ├── agent.ipynb         # Jupyter notebook
            ├── requirements.txt
            ├── .env.example
            ├── .gitignore
            ├── flowchart/          # Graph visualisation
            └── slides/             # Presentation slides
            ```
            """
        )

    st.markdown("---")
    st.markdown(
        "<center><small>Built with ❤️ using LangGraph · Gemini API · Streamlit</small></center>",
        unsafe_allow_html=True,
    )
