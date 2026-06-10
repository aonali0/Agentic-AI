"""
graph.py
========
LangGraph-based "Leads Scraping & Cold Emailing" Agent.

Workflow Type: CONDITIONAL & ITERATIVE
  - Conditional : Routes each lead through WebsiteAnalysis OR NoWebsitePitch
                  based on whether a website was found.
  - Iterative   : Loops through every scraped lead one-by-one until all are
                  processed (loop_index advances on each iteration).

LangGraph Features Used:
  ✔ TypedDict state management  (AgentState)
  ✔ ≥3 meaningful nodes          (scrape, analyze/pitch, draft, validate)
  ✔ Conditional edges            (route_by_website, route_after_validation)
  ✔ Loops                        (process_leads loops back via route_after_validation)
  ✔ Tool use                     (scrape_leads, fetch_website_text, find_email, send_email)
  ✔ MemorySaver                  (checkpointer for session persistence)
  ✔ Pydantic structured output   (LeadAnalysis, EmailDraft)
"""

import os
import time
import logging
from typing import Annotated, Any, Optional
import operator

from typing_extensions import TypedDict

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from tools import (
    scrape_leads,
    fetch_website_text,
    find_email_on_website,
    send_cold_email,
    save_to_excel,
    update_lead_in_excel,
)

load_dotenv()
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pydantic Structured Output Models
# ---------------------------------------------------------------------------

class WebsiteIssues(BaseModel):
    """Structured analysis of a business website by the AI developer agent."""
    overall_score: int = Field(
        ..., ge=1, le=10,
        description="Website quality score from 1 (terrible) to 10 (excellent)."
    )
    design_issues: list[str] = Field(
        default_factory=list,
        description="Visual / UX design problems found on the site."
    )
    functional_issues: list[str] = Field(
        default_factory=list,
        description="Missing features, broken links, or functional gaps."
    )
    seo_issues: list[str] = Field(
        default_factory=list,
        description="SEO problems: missing meta, poor headings, etc."
    )
    top_recommendation: str = Field(
        ...,
        description="Single most impactful improvement for this business."
    )


class EmailDraft(BaseModel):
    """A cold email draft produced by the AI copywriter."""
    subject: str = Field(..., description="Compelling email subject line.")
    body: str = Field(..., description="Full cold email body in HTML format.")
    pitch_type: str = Field(
        ...,
        description="One of: 'website_improvement' or 'new_website_pitch'."
    )


# ---------------------------------------------------------------------------
# Agent State (TypedDict)
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    # User inputs
    niche: str
    location: str
    demo_mode: bool
    max_leads: int

    # Scraped leads list (list of dicts)
    leads: list[dict]

    # Iteration tracking
    loop_index: int          # which lead we are currently processing
    processing_done: bool    # True when all leads are processed

    # Per-lead working data (reset each iteration)
    current_lead: dict
    website_data: dict
    website_issues: Optional[dict]
    email_draft: Optional[dict]
    email_found: Optional[str]

    # Aggregated log messages for UI streaming
    log_messages: Annotated[list[str], operator.add]


# ---------------------------------------------------------------------------
# LLM Initialisation
# ---------------------------------------------------------------------------

def _get_llm(temperature: float = 0.7) -> ChatGroq:
    """Return a configured Groq LLM instance."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set. Check your .env file.")
    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        groq_api_key=api_key,
        temperature=temperature,
    )


def _invoke_with_retry(llm, messages: list, max_retries: int = 4):
    """
    Invoke LLM with automatic retry on 429 RESOURCE_EXHAUSTED errors.
    Reads the suggested retry delay from the error message and waits exactly that long.
    Works with both plain LLM and structured_output LLM instances.
    """
    import re as _re
    for attempt in range(1, max_retries + 1):
        try:
            return llm.invoke(messages)
        except Exception as exc:
            err_str = str(exc)
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                delay_match = _re.search(r"retry[^\d]*(\d+)", err_str, _re.IGNORECASE)
                wait_secs = int(delay_match.group(1)) + 5 if delay_match else 65
                logger.warning(
                    f"[retry] 429 Rate limit hit (attempt {attempt}/{max_retries}). "
                    f"Waiting {wait_secs}s before retry..."
                )
                time.sleep(wait_secs)
                if attempt == max_retries:
                    raise
            else:
                raise


# ---------------------------------------------------------------------------
# Node 1 — ScrapeLeadsNode
# ---------------------------------------------------------------------------

def scrape_leads_node(state: AgentState) -> dict:
    """
    Node: ScrapeLeads
    -----------------
    Uses the scrape_leads() tool to find businesses for the given niche/location.
    Stores results in state["leads"] and saves initial Excel file.
    """
    niche = state["niche"]
    location = state["location"]
    max_leads = state.get("max_leads", 5)

    log = [f"🔍 Searching for **{niche}** businesses in **{location}**..."]

    leads = scrape_leads(niche, location, max_results=max_leads)

    if not leads:
        log.append("⚠️ No leads found. Try a broader niche or different location.")
        return {
            "leads": [],
            "loop_index": 0,
            "processing_done": True,
            "log_messages": log,
        }

    # Initialise extra columns
    for lead in leads:
        lead.setdefault("website_issues", "")
        lead.setdefault("email_draft", "")
        lead.setdefault("email_sent", False)
        lead.setdefault("IsEmail", "")

    new_leads, total_leads = save_to_excel(leads)
    log.append(
        f"✅ Found **{len(leads)}** leads. "
        f"**{new_leads}** new unique leads added. "
        f"**{total_leads}** total leads in file."
    )

    return {
        "leads": leads,
        "loop_index": 0,
        "processing_done": False,
        "log_messages": log,
    }


# ---------------------------------------------------------------------------
# Node 2a — WebsiteAnalysisNode
# ---------------------------------------------------------------------------

def website_analysis_node(state: AgentState) -> dict:
    """
    Node: WebsiteAnalysis
    ----------------------
    Visits the business website, extracts content via BeautifulSoup,
    then asks the Groq LLM (acting as a senior Full-Stack Developer)
    to identify design, functional, and SEO loopholes.

    Uses Pydantic structured output (WebsiteIssues).
    """
    lead = state["current_lead"]
    url = lead.get("website", "")
    log = [f"🌐 Analysing website: `{url}`"]

    # Fetch website content
    website_data = fetch_website_text(url)

    if not website_data["page_load_ok"]:
        log.append(f"⚠️ Could not load website ({website_data.get('error', 'unknown error')}). Skipping analysis.")
        return {
            "website_data": website_data,
            "website_issues": None,
            "log_messages": log,
        }

    # Build prompt for the LLM
    system_prompt = (
        "You are a senior Full-Stack Web Developer and UX expert with 10+ years of experience. "
        "Analyse the provided website information and identify specific, actionable loopholes. "
        "Be concise, technical, and professional. Focus on issues a web agency could fix to win a contract."
    )

    user_prompt = f"""
Website URL: {url}
Page Title: {website_data['title']}
Meta Description: {website_data['meta_description']}
Headings: {', '.join(website_data['headings'][:5])}
Has Contact Form: {website_data['has_contact_form']}
Has Social Links: {website_data['has_social_links']}
Mobile Viewport Meta: {website_data['is_mobile_meta']}
Body Text Preview: {website_data['body_text'][:500]}

Identify all design, functional, and SEO issues. Return your findings as a JSON object matching:
{{
  "overall_score": <1-10>,
  "design_issues": ["...", "..."],
  "functional_issues": ["...", "..."],
  "seo_issues": ["...", "..."],
  "top_recommendation": "..."
}}
Respond with ONLY the JSON object, no other text.
"""

    try:
        llm = _get_llm(temperature=0.3)
        # Use structured output with Pydantic
        structured_llm = llm.with_structured_output(WebsiteIssues)
        time.sleep(5)  # Rate limit protection for Groq API calls
        result: WebsiteIssues = _invoke_with_retry(structured_llm, [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])
        issues_dict = result.model_dump()
        log.append(f"✅ Website analysis complete. Score: **{issues_dict['overall_score']}/10**")
        log.append(f"   Top issues: {', '.join(issues_dict['design_issues'][:2])}")

    except Exception as exc:
        logger.error(f"[website_analysis_node] LLM call failed: {exc}")
        issues_dict = {
            "overall_score": 0,
            "design_issues": ["Analysis failed due to API error"],
            "functional_issues": [],
            "seo_issues": [],
            "top_recommendation": "Manual review needed",
        }
        log.append(f"⚠️ Website analysis LLM error: {exc}")

    return {
        "website_data": website_data,
        "website_issues": issues_dict,
        "log_messages": log,
    }


# ---------------------------------------------------------------------------
# Node 2b — NoWebsitePitchNode
# ---------------------------------------------------------------------------

def no_website_pitch_node(state: AgentState) -> dict:
    """
    Node: NoWebsitePitch
    ---------------------
    For businesses without a website, the LLM generates a custom pitch idea
    (e.g., "table reservation system for a restaurant") to include in the cold email.
    """
    lead = state["current_lead"]
    niche = state["niche"]
    log = [f"💡 Generating website pitch idea for **{lead['name']}** (no existing website)..."]

    system_prompt = (
        "You are a creative digital consultant. Generate a compelling, specific website concept "
        "tailored to the business type. Focus on revenue-generating features."
    )
    user_prompt = f"""
Business Name: {lead['name']}
Business Type / Niche: {niche}
Location: {lead.get('address', 'N/A')}

Suggest a specific, practical website concept that would boost their sales and customer engagement.
Focus on 2-3 key features unique to their business type.

Return ONLY a JSON object:
{{
  "website_concept": "...",
  "key_features": ["feature1", "feature2", "feature3"],
  "expected_benefit": "..."
}}
"""

    try:
        llm = _get_llm(temperature=0.7)
        time.sleep(5)  # Rate limit protection for Groq API calls
        response = _invoke_with_retry(llm, [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])
        import json, re
        json_match = re.search(r"\{.*\}", response.content, re.DOTALL)
        pitch_data = json.loads(json_match.group(0)) if json_match else {
            "website_concept": f"Professional website for {niche} businesses",
            "key_features": ["Online booking", "Product/service showcase", "Contact form"],
            "expected_benefit": "Increased online visibility and customer conversions",
        }
        log.append(f"✅ Pitch idea: **{pitch_data.get('website_concept', 'N/A')}**")

    except Exception as exc:
        logger.error(f"[no_website_pitch_node] Error: {exc}")
        pitch_data = {
            "website_concept": f"Professional website for {niche}",
            "key_features": ["Online presence", "Contact form", "Service showcase"],
            "expected_benefit": "More customers and credibility",
        }
        log.append(f"⚠️ Pitch generation error, using fallback: {exc}")

    return {
        "website_issues": pitch_data,   # Reuse field to carry pitch data forward
        "log_messages": log,
    }


# ---------------------------------------------------------------------------
# Node 3 — EmailDraftNode
# ---------------------------------------------------------------------------

def email_draft_node(state: AgentState) -> dict:
    """
    Node: EmailDraft
    ----------------
    Drafts a personalized, conversion-focused cold email using Gemini.

    - If website issues exist → highlights loopholes, offers improvement services.
    - If no website → pitches a brand-new website concept.

    Uses Pydantic structured output (EmailDraft).
    """
    lead = state["current_lead"]
    issues = state.get("website_issues") or {}
    has_website = lead.get("has_website", False)
    niche = state["niche"]
    log = [f"✍️ Drafting cold email for **{lead['name']}**..."]

    system_prompt = (
        "You are an expert cold email copywriter specializing in web development and digital marketing "
        "services. Write personalized, professional, conversion-focused cold emails. "
        "Keep the tone helpful and value-first, never pushy. Max 200 words."
    )

    if has_website and issues.get("design_issues"):
        # Condition A: Has website → highlight loopholes
        pitch_type = "website_improvement"
        user_prompt = f"""
Write a cold email to {lead['name']}, a {niche} business.

Their website ({lead.get('website', 'N/A')}) has these issues:
- Design Issues: {', '.join(issues.get('design_issues', [])[:3])}
- Functional Issues: {', '.join(issues.get('functional_issues', [])[:3])}
- SEO Issues: {', '.join(issues.get('seo_issues', [])[:2])}
- Overall Score: {issues.get('overall_score', 'N/A')}/10

Our agency offers: Web Design Revamp, SEO Optimization, Social Media Management.

Return ONLY a JSON object:
{{
  "subject": "...",
  "body": "...(HTML format)...",
  "pitch_type": "website_improvement"
}}
"""
    else:
        # Condition B: No website → pitch new concept
        pitch_type = "new_website_pitch"
        concept = issues.get("website_concept", f"a professional website for {niche}")
        features = issues.get("key_features", ["booking system", "showcase", "contact form"])
        user_prompt = f"""
Write a cold email to {lead['name']}, a {niche} business with NO website.

Pitch them: {concept}
Key features to mention: {', '.join(features)}
Expected benefit: {issues.get('expected_benefit', 'increased sales and customers')}

Our agency will build this for them at an affordable price.

Return ONLY a JSON object:
{{
  "subject": "...",
  "body": "...(HTML format)...",
  "pitch_type": "new_website_pitch"
}}
"""

    try:
        llm = _get_llm(temperature=0.8)
        structured_llm = llm.with_structured_output(EmailDraft)
        time.sleep(6)  # Rate limit protection for Groq API calls
        draft: EmailDraft = _invoke_with_retry(structured_llm, [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ])
        draft_dict = draft.model_dump()
        log.append(f"✅ Email drafted. Subject: **{draft_dict['subject']}**")

    except Exception as exc:
        logger.error(f"[email_draft_node] LLM error: {exc}")
        draft_dict = {
            "subject": f"Quick question about {lead['name']}'s online presence",
            "body": (
                f"<p>Hi {lead['name']},</p>"
                f"<p>We noticed your {niche} business could benefit from our digital services. "
                f"We'd love to help you grow online. Would you be open to a quick chat?</p>"
                f"<p>Best regards,<br>Your Web Agency</p>"
            ),
            "pitch_type": pitch_type,
        }
        log.append(f"⚠️ Email draft LLM error, using fallback: {exc}")

    return {"email_draft": draft_dict, "log_messages": log}


# ---------------------------------------------------------------------------
# Node 4 — EmailValidationNode
# ---------------------------------------------------------------------------

def email_validation_node(state: AgentState) -> dict:
    """
    Node: EmailValidation
    ----------------------
    Attempts to find the business email address.
    Updates the lead with email found / not found status.
    If found → sends the drafted email (respecting demo_mode).
    If not found → marks IsEmail = 'No' and skips sending.
    """
    lead = state["current_lead"]
    draft = state.get("email_draft") or {}
    demo_mode = state.get("demo_mode", True)
    leads = state["leads"]
    idx = state["loop_index"]
    log = [f"📧 Searching for contact email for **{lead['name']}**..."]

    email_found = None

    # Try to find email on website first
    if lead.get("website"):
        email_found = find_email_on_website(lead["website"])

    # Update lead record
    updates = {}

    if email_found:
        log.append(f"✅ Email found: `{email_found}`")
        updates["email"] = email_found
        updates["IsEmail"] = "Yes"

        # Send the email
        result = send_cold_email(
            recipient_email=email_found,
            subject=draft.get("subject", "Hello from Our Agency"),
            body=draft.get("body", ""),
            demo_mode=demo_mode,
        )

        if result["success"]:
            updates["email_sent"] = True
            mode_label = "(Demo)" if demo_mode else "(Live)"
            log.append(f"📨 Email sent {mode_label} → `{result['sent_to']}`")
        else:
            updates["email_sent"] = False
            log.append(f"❌ Email send failed: {result['message']}")

    else:
        log.append(f"🚫 No email found for **{lead['name']}**. Marking as 'No'.")
        updates["IsEmail"] = "No"
        updates["email_sent"] = False

    # Persist website issues and email draft to the lead record
    updates["website_issues"] = str(state.get("website_issues", ""))
    updates["email_draft"] = draft.get("body", "")

    # Update in-memory leads list and save to Excel
    leads = update_lead_in_excel(leads, idx, updates)

    # Advance the loop index
    next_index = idx + 1
    done = next_index >= len(leads)

    log.append(
        f"✔️ Lead {idx + 1}/{len(leads)} processed. "
        + ("All leads done! 🎉" if done else f"Moving to lead {next_index + 1}...")
    )

    return {
        "leads": leads,
        "email_found": email_found,
        "loop_index": next_index,
        "processing_done": done,
        "log_messages": log,
    }


# ---------------------------------------------------------------------------
# Node 5 — PrepareNextLeadNode
# ---------------------------------------------------------------------------

def prepare_next_lead_node(state: AgentState) -> dict:
    """
    Node: PrepareNextLead
    ----------------------
    Sets up state for the next iteration of the lead-processing loop.
    Resets per-lead fields and loads the next lead into current_lead.
    """
    idx = state["loop_index"]
    leads = state["leads"]

    if idx >= len(leads):
        return {"processing_done": True, "log_messages": ["✅ All leads processed!"]}

    next_lead = leads[idx]
    log = [f"\n{'='*50}\n📋 Processing lead {idx + 1}/{len(leads)}: **{next_lead.get('name', 'Unknown')}**"]

    return {
        "current_lead": next_lead,
        "website_data": {},
        "website_issues": None,
        "email_draft": None,
        "email_found": None,
        "log_messages": log,
    }


# ---------------------------------------------------------------------------
# Conditional Edge Functions
# ---------------------------------------------------------------------------

def route_by_website(state: AgentState) -> str:
    """
    Conditional Edge: route_by_website
    ------------------------------------
    Routes to WebsiteAnalysisNode if the business has a website,
    otherwise routes to NoWebsitePitchNode.
    """
    lead = state.get("current_lead", {})
    has_website = lead.get("has_website", False)
    website_url = lead.get("website", "")

    if has_website and website_url.startswith("http"):
        return "website_analysis"
    else:
        return "no_website_pitch"


def route_after_validation(state: AgentState) -> str:
    """
    Conditional Edge: route_after_validation
    -----------------------------------------
    If all leads are processed → END.
    Otherwise → loop back to prepare_next_lead.
    """
    if state.get("processing_done", False):
        return "end"
    else:
        return "continue"


def route_after_scraping(state: AgentState) -> str:
    """
    Conditional Edge: route_after_scraping
    ----------------------------------------
    If no leads were found → END.
    Otherwise → start processing leads.
    """
    leads = state.get("leads", [])
    if not leads:
        return "end"
    return "continue"


# ---------------------------------------------------------------------------
# Build the LangGraph
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """
    Constructs and compiles the Conditional & Iterative LangGraph.

    Graph Topology:
        START
          │
          ▼
        scrape_leads  ──(no leads)──► END
          │
          ▼ (leads found)
        prepare_next_lead
          │
          ▼
        [route_by_website]
         /              \\
        ▼                ▼
    website_analysis  no_website_pitch
        │                │
        └────────┬────────┘
                 ▼
           email_draft
                 │
                 ▼
        email_validation
                 │
         [route_after_validation]
          /              \\
         ▼                ▼
    prepare_next_lead    END
    (loop back)
    """
    # Initialise graph with state schema
    workflow = StateGraph(AgentState)

    # ----- Register nodes -----
    workflow.add_node("scrape_leads", scrape_leads_node)
    workflow.add_node("prepare_next_lead", prepare_next_lead_node)
    workflow.add_node("website_analysis", website_analysis_node)
    workflow.add_node("no_website_pitch", no_website_pitch_node)
    workflow.add_node("email_draft", email_draft_node)
    workflow.add_node("email_validation", email_validation_node)

    # ----- Entry point -----
    workflow.set_entry_point("scrape_leads")

    # ----- Edges -----

    # After scraping: conditional branch (leads found vs. none)
    workflow.add_conditional_edges(
        "scrape_leads",
        route_after_scraping,
        {"continue": "prepare_next_lead", "end": END},
    )

    # After preparing next lead: branch by website presence
    workflow.add_conditional_edges(
        "prepare_next_lead",
        route_by_website,
        {
            "website_analysis": "website_analysis",
            "no_website_pitch": "no_website_pitch",
        },
    )

    # Both analysis branches converge to email drafting
    workflow.add_edge("website_analysis", "email_draft")
    workflow.add_edge("no_website_pitch", "email_draft")

    # After drafting: validate email
    workflow.add_edge("email_draft", "email_validation")

    # After validation: loop or finish
    workflow.add_conditional_edges(
        "email_validation",
        route_after_validation,
        {"continue": "prepare_next_lead", "end": END},
    )

    return workflow


def compile_graph():
    """
    Compile the graph with MemorySaver checkpointer for session persistence.
    Returns the compiled runnable graph.
    """
    workflow = build_graph()
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)
    return app


# ---------------------------------------------------------------------------
# Public: run the agent
# ---------------------------------------------------------------------------

def run_agent(
    niche: str,
    location: str,
    demo_mode: bool = True,
    max_leads: int = 5,
    thread_id: str = "default-session",
) -> list[str]:
    """
    Run the agent synchronously and yield log messages.

    Args:
        niche:      Business niche (e.g., "Restaurants")
        location:   Geographic area (e.g., "Islamabad")
        demo_mode:  If True, emails are sent to DEMO_TEST_EMAIL only
        max_leads:  Maximum number of leads to process
        thread_id:  LangGraph MemorySaver thread ID (for session continuity)

    Returns:
        List of log messages from the entire run.
    """
    graph = compile_graph()

    initial_state: AgentState = {
        "niche": niche,
        "location": location,
        "demo_mode": demo_mode,
        "max_leads": max_leads,
        "leads": [],
        "loop_index": 0,
        "processing_done": False,
        "current_lead": {},
        "website_data": {},
        "website_issues": None,
        "email_draft": None,
        "email_found": None,
        "log_messages": [],
    }

    config = {"configurable": {"thread_id": thread_id}}
    all_logs: list[str] = []

    for event in graph.stream(initial_state, config=config):
        for node_name, node_output in event.items():
            new_logs = node_output.get("log_messages", [])
            all_logs.extend(new_logs)

    return all_logs