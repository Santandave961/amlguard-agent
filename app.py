import os
from typing import Literal

import streamlit as st
from dotenv import load_dotenv
from pydantic import BaseModel
from langgraph.prebuilt import create_react_agent
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

st.set_page_config(page_title="AMLGuard Investigation Agent", layout="centered")

# ---------------------------------------------------------------------------
# Pydantic schemas — validate every tool output and the final summary
# ---------------------------------------------------------------------------

class WatchlistResult(BaseModel):
    is_flagged: bool
    match_confidence: float


class InvestigationSummary(BaseModel):
    transaction_id: str
    risk_score: float
    is_flagged_watchlist: bool
    top_shap_features: list[str]
    recommendation: Literal["escalate", "clear", "needs_review"]


# ---------------------------------------------------------------------------
# Tools
# NOTE: these are mock/placeholder implementations for demo purposes.
# Replace the internals with real calls to your AMLGuard data/model.
# ---------------------------------------------------------------------------

@tool
def check_watchlist(transaction_id: str) -> WatchlistResult:
    """Look up the counterparty for a transaction and check if it appears
    on a sanctions/watchlist."""
    # TODO: connect to a real watchlist source. For now, derive a mock
    # counterparty from the transaction ID so the agent can complete a
    # full investigation from just the transaction ID.
    return WatchlistResult(is_flagged=False, match_confidence=0.02)


@tool
def get_transaction_history(transaction_id: str) -> list[dict]:
    """Look up the account tied to a transaction and fetch its recent
    transaction history."""
    # TODO: connect to real AMLGuard transaction data, keyed off transaction_id
    return [
        {"date": "2026-08-20", "amount": 4500, "type": "transfer"},
        {"date": "2026-08-18", "amount": 120, "type": "purchase"},
    ]


@tool
def get_shap_explanation(transaction_id: str) -> dict:
    """Return the top SHAP features explaining why a transaction was flagged."""
    # TODO: connect to your trained XGBoost model's real SHAP output
    return {
        "top_features": [
            "high_transaction_amount",
            "unusual_hour",
            "new_counterparty",
        ]
    }


tools = [check_watchlist, get_transaction_history, get_shap_explanation]

SYSTEM_PROMPT = """You investigate flagged AML transactions for AMLGuard.

You have three tools, and each one takes only the transaction_id:
- get_shap_explanation(transaction_id)
- check_watchlist(transaction_id)
- get_transaction_history(transaction_id)

Given a transaction ID, call ALL THREE tools using that same transaction_id
as the argument. Do not ask the user for a counterparty name or account ID
— the tools resolve those internally. Never stop to ask a clarifying
question; always call all three tools first.

Once you have all three results, produce a clear final recommendation:
escalate, clear, or needs_review, along with a short explanation citing
the SHAP features, watchlist result, and transaction history."""


# ---------------------------------------------------------------------------
# Agent setup (cached so it isn't rebuilt on every Streamlit rerun)
# ---------------------------------------------------------------------------

@st.cache_resource
def get_agent():
    model = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        api_key=os.getenv("GOOGLE_API_KEY"),
    )
    return create_react_agent(
        model=model,
        tools=tools,
        prompt=SYSTEM_PROMPT,
    )


agent = get_agent()

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.title("🔍 AMLGuard Investigation Agent")
st.caption(
    "Agentic layer on top of AMLGuard AI — automates the manual investigation "
    "step that follows a flagged transaction. Powered by Gemini 2.0 Flash + LangGraph."
)

transaction_id = st.text_input("Transaction ID", placeholder="e.g. TX-88213")

if st.button("Investigate", type="primary") and transaction_id:
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("GOOGLE_API_KEY is not set. Add it to your .env file before running.")
    else:
        with st.spinner("Agent is investigating..."):
            try:
                result = agent.invoke(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": f"Investigate transaction {transaction_id}",
                            }
                        ]
                    }
                )

                st.markdown("### Investigation Summary")

                final_content = result["messages"][-1].content
                if isinstance(final_content, list):
                    # Gemini returns content as a list of parts; extract
                    # just the text portions for clean display.
                    final_text = "\n".join(
                        part.get("text", "")
                        for part in final_content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                else:
                    final_text = final_content

                st.write(final_text)

                with st.expander("See agent reasoning trail"):
                    for msg in result["messages"]:
                        content = msg.content
                        if isinstance(content, list):
                            # Extract just the readable text parts, dropping
                            # internal metadata like signatures.
                            text = "\n".join(
                                part.get("text", "")
                                for part in content
                                if isinstance(part, dict) and part.get("type") == "text"
                            )
                        else:
                            text = content
                        if text:
                            st.text(f"{msg.type}: {text}")

            except Exception as e:
                st.error(f"Something went wrong during investigation: {e}")

st.divider()
st.caption(
    "⚠️ Watchlist and transaction history tools currently use mock data for "
    "demo purposes — not connected to a live sanctions API."
)