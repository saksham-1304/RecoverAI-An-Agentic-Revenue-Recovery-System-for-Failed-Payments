# RecoverAI: Agentic Revenue Recovery for Failed Payments

RecoverAI is an end-to-end revenue-recovery workflow for failed payments. It combines transaction features, ML recovery scoring, structured recovery planning, deterministic financial policy, controlled tool execution, evaluation, and an audit trail.

> Detect -> Diagnose -> Decide -> Guard -> Execute -> Measure -> Audit

An IIT Guwahati B.Sc. (Honours) Data Science and Artificial Intelligence capstone project. It explores a safe, explainable way to triage failed payment events and simulate bounded recovery actions.

## What It Demonstrates

When a payment fails, RecoverAI:

1. Scores the transaction's recovery potential with a trained scikit-learn model.
2. Plans a bounded intervention: `retry`, `payment_link`, or `escalate`.
3. Validates the proposal with deterministic policy checks.
4. Executes only an authorized action through a local simulator; no external payment service is contacted.
5. Records diagnosis, planning, policy, execution, and failure events in an audit trail.
6. Measures the model on a held-out synthetic batch rather than relying only on hand-picked examples.

The planner never has direct financial authority. The policy engine controls whether a proposed action can execute.

## Demo Scope

The default mode requires no API keys. It uses synthetic payment data, a deterministic planner, and a safe local simulator. The dashboard reports simulator action value, not recovered revenue. No real payment is attempted.

## Quick Start: Windows PowerShell

From the repository root:

```powershell
if (-not (Test-Path .venv\Scripts\python.exe)) { py -3 -m venv .venv }
.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.venv\Scripts\python.exe -m app.seed
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

The same flow is available through `run_windows.bat`. The server binds to localhost by default.

## Quick Start: macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -m app.seed
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The included `run.sh` provides the equivalent launcher.

## Docker

```bash
docker compose up --build
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Docker reads environment variables from `.env`; start with the safe demo defaults in `.env.example`.

## Demo Walkthrough

1. Click **Reset demo** to regenerate 1,000 synthetic failed-payment events and the recovery model.
2. Click **Run evaluation** and show the held-out metrics.
3. Select `txn_00951` and click **Analyze & Recover** to demonstrate an approved retry.
4. Select `txn_01000` and click **Analyze & Recover** to demonstrate the amount-limit and human-approval block.
5. Reset, select `txn_00951`, and click **Simulate Tool Failure** to demonstrate a recorded simulator timeout.
6. Finish on the **Audit trail** and show the full decision chain.

The capstone video guide and timed narration are in [pitch_script.md](pitch_script.md). Follow the official IIT Guwahati title-slide, face-visible, identity-introduction, and thumbnail requirements supplied for the course.

## Verified Evaluation Snapshot

Each evaluation uses 1,000 generated rows, a stratified 75/25 split, 750 training rows, and 250 test rows. Model-selection experiments used generator seed 42; the reported evaluation reserves fresh generator seeds 101–105, each with split seed 17.

| Primary seed-101 logistic regression | Result |
| --- | ---: |
| ROC-AUC | 0.7793 |
| Precision at threshold 0.5 | 0.7937 |
| Recall at threshold 0.5 | 0.9415 |
| F1 at threshold 0.5 | 0.8613 |
| Brier score (lower is better) | 0.1513 |
| Confusion matrix (TN, FP, FN, TP) | (16, 46, 11, 177) |
| Class-weighted model F1 / Brier | 0.7220 / 0.2053 |

| Five-batch mean ± sample standard deviation | Unweighted logistic | Class-weighted logistic | Training-prior baseline |
| --- | ---: | ---: | ---: |
| ROC-AUC | 0.7739 ± 0.0180 | 0.7721 ± 0.0191 | 0.5000 ± 0.0000 |
| Precision | 0.7997 ± 0.0144 | 0.8746 ± 0.0190 | 0.7464 ± 0.0104 |
| Recall | 0.9411 ± 0.0135 | 0.6816 ± 0.0525 | 1.0000 ± 0.0000 |
| F1 | 0.8645 ± 0.0099 | 0.7648 ± 0.0301 | 0.8547 ± 0.0069 |
| Brier score | 0.1536 ± 0.0067 | 0.1954 ± 0.0101 | 0.1892 ± 0.0050 |

On the primary batch, deterministic planning plus the policy engine authorizes 36 of 250 test cases and blocks 214: 14 retry and 22 payment-link proposals are allowed. The authorized rows total INR 178,186.68; INR 146,640.55 of that amount has a positive **synthetic** outcome label (0.8230 of eligible amount). The full test set totals INR 3,703,285.99. These are synthetic transaction and label summaries; the evaluation does not execute simulator actions, estimate real recovered funds, or measure causal uplift. The training-prior baseline predicts every test row positive because the training prevalence is 0.7533. The balanced model makes fewer positive predictions, trading recall for precision; use the results panel to discuss the trade-off. Run the evaluator before recording and state the on-screen values if they differ.

## Safety and Policy Controls

The policy engine enforces:

- Supported actions only: `retry`, `payment_link`, and `escalate`.
- A maximum retry budget, configurable through `MAX_RETRIES` and defaulting to 2.
- An autonomous amount limit, configurable through `MAX_AUTONOMOUS_AMOUNT` and defaulting to INR 10,000.
- A minimum recovery-confidence threshold, configurable through `MIN_RECOVERY_CONFIDENCE` and defaulting to 0.70.
- Autonomous retry is restricted to bank-timeout and network-error cases.
- Proposals marked as requiring approval are blocked from autonomous execution. This prototype does not implement a human-review queue.
- The model score, not a planner-supplied confidence claim, is passed to the policy engine.
- No tool execution when a policy check fails.

An injected tool timeout is recorded as a failure and never marked as recovered revenue.

## Optional LLM Planning

Copy `.env.example` to `.env` and configure only what you need:

```dotenv
MAX_AUTONOMOUS_AMOUNT=10000
MAX_RETRIES=2
MIN_RECOVERY_CONFIDENCE=0.70
```

For optional LLM planning, add `OPENAI_API_KEY` and optionally `OPENAI_MODEL`. If the key is absent or the request fails, RecoverAI falls back to the deterministic planner. Never commit `.env` or credentials. The payment action tools remain simulator-only regardless of LLM configuration.

## API Surface

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Check demo status and transaction count |
| `GET` | `/api/transactions` | List the transaction queue |
| `GET` | `/api/transactions/{id}` | Read one transaction |
| `POST` | `/api/recover/{id}` | Score, plan, authorize, and execute recovery |
| `POST` | `/api/simulate-failure/{id}` | Exercise the controlled tool-failure path |
| `GET` | `/api/metrics` | Read current demo metrics |
| `POST` | `/api/evaluate` | Run held-out evaluation |
| `POST` | `/api/reset` | Regenerate demo data and model |
| `GET` | `/api/audit` | Read the audit trail |

## Tests

Install the requirements, then run:

```bash
python -m pytest -q
```

The current 14-test suite covers policy boundaries, malformed/non-transient proposals, deterministic evaluation summaries, sequential and concurrent duplicate-action rejection, audit events, and simulator success/failure outcomes.

## Capstone Report Package

The draft report sources and submission checklist are in [capstone_report/README.txt](capstone_report/README.txt). The report is configured for standalone DA487, registration trimester 10, session 2025–2026. Complete the student identity, actual submission date, repository URL, and presentation video URL before submission. The official `neurips_2026.sty` and IIT Guwahati title-slide asset were not included in this repository; obtain and use the programme-supplied originals.

## Repository Layout

```text
app/
  main.py            FastAPI routes and workflow orchestration
  data_generator.py  Synthetic transaction generation
  model.py           Model training, loading, prediction, and metrics
  planner.py         Deterministic planner and optional LLM planner
  policy.py          Deterministic authorization rules
  tools.py           Safe local payment-action simulator
  evaluate.py        Held-out batch evaluation
  seed.py            Database and model initialization
  static/            Single-page dashboard
tests/               Policy and simulator tests
capstone_report/     LaTeX report, metadata, references, checklist
architecture.svg     System architecture diagram
```

## Limitations and Honest Claims

- The dataset and labels are synthetic; results do not represent real payment performance.
- All payment-action execution is simulated. The application does not connect to a payment processor or move money.
- The optional LLM proposes structured plans but does not receive financial authority.
- The current test suite is intentionally focused on policy behavior; broader API and UI automation can be added for production hardening.

## Core Principle

**The AI can reason; deterministic code controls financial authority.**