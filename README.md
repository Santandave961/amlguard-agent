# AMLGuard Investigation Agent

An agentic layer built on top of [AMLGuard AI](link-to-original-repo), automating
the manual investigation step that follows a fraud/AML flag.

## Problem

AMLGuard AI scores transactions (ROC-AUC 0.9914, Recall 0.9361 on 5,663 test
transactions), but a human analyst still had to manually pull transaction
history, check watchlists, and review SHAP explanations before acting on
each flag. This doesn't scale.

## What this does

Given a flagged transaction ID, the agent automatically:

1. Retrieves the transaction's SHAP explanation (why it was flagged)
2. Checks the counterparty against a watchlist
3. Pulls recent transaction history for the account
4. Produces a structured, Pydantic-validated recommendation: `escalate` / `clear` / `needs_review`

The human analyst still makes the final call — the agent does the legwork,
not the decision.

## Architecture

- **LangChain** — agent loop and tool orchestration
- **Gemini 2.0 Flash (Google AI)** — reasoning engine
- **Pydantic** — validates every tool output and the final summary
- **Streamlit** — demo interface

The reasoning engine is swappable by design — the model is a single
configuration point in `app.py`, not hardcoded throughout the app.

## Why this design

- Tool structure is built to support concurrent execution (independent
  lookups don't need to run sequentially)
- Every output boundary is validated with Pydantic to prevent malformed
  data from reaching a compliance report
- Human stays in the loop — the agent recommends, it doesn't act
- Every tool call is visible in the reasoning trail for auditability

## ⚠️ Note on data

The `check_watchlist` and `get_transaction_history` tools currently return
**mock data** for demo purposes — this project is not connected to a live
sanctions API or production transaction data. The `get_shap_explanation`
tool is structured to mirror the real SHAP output from the trained
AMLGuard XGBoost model.

## Run it locally

```bash
git clone <repo-url>
cd amlguard-agent
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Add your key to a `.env` file (see `.env.example`):

```
GOOGLE_API_KEY=your_google_api_key_here
```

Then run:

```bash
streamlit run app.py
```

## Roadmap

- Concurrent tool execution with retry/backoff and per-step timeout budgets
- Real watchlist API integration
- Deployment to a live endpoint (building on prior AWS SageMaker exploration)

## Related

- [AMLGuard AI](link-to-original-repo) — the underlying fraud detection model
  this agent investigates flags from