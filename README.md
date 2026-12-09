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
6. Benchmarks six models with training-only cross-validation and a separate validation threshold-selection split.
7. Compares four policies using action-specific, seeded synthetic potential outcomes and stated cost assumptions.

The planner never has direct financial authority. The policy engine controls whether a proposed action can execute.

## Demo Scope

The default mode requires no API keys. It uses synthetic payment data, a deterministic planner, and a safe local simulator. The dashboard reports simulator action value, not recovered revenue. No real payment is attempted.

## Quick Start: Windows PowerShell

From the repository root:

```powershell
if (-not (Test-Path .venv\Scripts\python.exe)) { py -3 -m venv .venv }
.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).
The app initializes its demo data on first startup if the model artifact is missing. Do not run `app.seed` on every launch; it resets demo records.

For a one-click Windows start, double-click `run_windows.bat` from File Explorer. It creates the virtual environment if needed, installs dependencies only if imports are missing, preserves existing demo data, starts the server in a separate console, waits for its health endpoint, and opens the dashboard. Keep the **RecoverAI server** console open while demonstrating; close that console to stop the server. If it is already running, the launcher opens the existing dashboard instead of starting a second server. The server binds to localhost by default.

## Quick Start: macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -m app.seed
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The included `run.sh` provides the equivalent launcher and does not reseed existing demo data.

## Docker

```bash
docker compose up --build
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Docker reads environment variables from `.env`; start with the safe demo defaults in `.env.example`.

## Demo Walkthrough

1. Click **Reset demo** to regenerate 1,000 synthetic failed-payment events and the recovery model.
2. Select **1,000 rows · quick** for a short live run or leave **10,000 rows · full** selected for the principal experiment; click **Run evaluation**.
3. Select a visible case that passes policy and click **Analyze & Recover** to demonstrate a simulated action.
4. Select a high-value case and click **Analyze & Recover** to demonstrate the amount-limit and approval block.
5. Select a policy-eligible case and click **Simulate Tool Failure** to demonstrate a recorded simulator timeout.
6. Finish on the **Audit trail** and show the full decision chain.

The capstone video guide is in [pitch_script.md](pitch_script.md). Slide order and per-slide narration are in [slides/presentation_script.md](slides/presentation_script.md). Use the official IIT Guwahati title-slide asset if required by the course; the generated deck is not a substitute.

## Data Science Experiments

The demo queue contains 1,000 generated records. The reproducible experiment runner defaults to 10,000 rows per seed (use `--rows 20000` for a larger run). Each generated batch is separated into 60% training, 20% validation, and 20% final test with stratification. Five-fold cross-validation is restricted to training data; a validation-only threshold search uses a stated abstract error-cost ratio; the final test is not used to fit models or select thresholds. The five 10,000-row seeds and a separate seed-106 chronological split are synthetic experiments, not independent merchant populations or real drift.

The benchmark compares logistic regression, a decision tree, random forest, scikit-learn gradient boosting, XGBoost, and a training-prior dummy classifier. It reports ROC-AUC, average precision, precision, recall, F1, Brier score, five-fold mean and sample SD, fit time, and inference time. The deployed demo retains logistic regression for its transparent local explanation; test scores alone do not automatically select a model.

Further diagnostics include a reliability curve and expected calibration error, a precision-recall curve, fixed-threshold results, stratified bootstrap intervals, subgroup metrics by synthetic payment/gateway/merchant/failure categories, logistic coefficients, permutation importance, and local log-odds contributions. These are diagnostics on generated data—not fairness evidence, causal feature effects, or guarantees of calibration on real payments.

The four policy strategies (no action, always retry, fixed rule, and RecoverAI) are compared using explicit action-specific synthetic outcome probabilities and shared seeded potential outcomes. The illustrative simulator also states assumed per-action costs and reports simulated/expected value and action counts. These results test the simulator's assumptions only; they are not real recovered money, observed operational costs, or causal uplift. The interactive dashboard's local execution simulator remains separate and never contacts a payment provider.

### Reference results from the 10,000-row run

The seed-101 final test set contains 2,000 rows. At threshold 0.50, logistic regression produced ROC-AUC 0.7672, PR-AUC 0.8890, precision 0.8095, recall 0.9060, F1 0.8550, and Brier score 0.1589. Across five generated seeds, logistic ROC-AUC averaged 0.7754 ± 0.0160 and F1 0.8538 ± 0.0033 (mean ± sample SD).

| Candidate | Test ROC-AUC | PR-AUC | F1 | Brier |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.7672 | 0.8890 | 0.8550 | 0.1589 |
| Decision tree | 0.7527 | 0.8749 | 0.8390 | 0.1707 |
| Random forest | 0.8027 | 0.9099 | 0.8659 | 0.1496 |
| Gradient boosting | 0.8081 | 0.9135 | 0.8593 | 0.1465 |
| XGBoost | 0.8086 | 0.9125 | 0.8605 | 0.1470 |
| Dummy prior | 0.5000 | 0.7340 | 0.8466 | 0.1952 |

Validation selected threshold 0.375 using false-positive cost 1 and false-negative cost 2 abstract units; its test precision/recall/F1 were 0.7704/0.9666/0.8574. The 0.70 minimum-confidence policy rule is separate. Bootstrap intervals, subgroup and temporal summaries, and policy results are conditional on this generated process. The simulated policy's five-seed mean expected net difference versus no action was INR 444,761.60 ± 18,743.03 for RecoverAI on each 2,000-row test partition; this depends on hand-authored action probabilities and assumed costs, and is not measured uplift or actual revenue.

The generator models repeated customer profiles, a gateway-conditioned transient-failure mix, temporal and transaction features, controlled label noise, and configurable sensitivity scenarios. Labels are sampled from a hand-authored synthetic rule; high scores therefore show learning within that rule and do not establish real-world predictive value.

To create a JSON result file, run `.venv\Scripts\python.exe scripts\run_experiments.py --output results\evaluation.json` on Windows or `python scripts/run_experiments.py --output results/evaluation.json` on macOS/Linux. The default is 10,000 rows; pass `--rows 20000` to override, or omit `--output` to print JSON to stdout. The evaluation API defaults to 10,000 rows; its `rows` query parameter accepts 100–20,000, and the dashboard offers 1,000-row quick and 10,000-row full choices.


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
| `POST` | `/api/evaluate?rows=10000` | Run full evaluation (1,000-row quick run also available) |
| `POST` | `/api/reset` | Regenerate demo data and model |
| `GET` | `/api/audit` | Read the audit trail |

## Tests

Install the requirements, then run:

```bash
python -m pytest -q
```

The test suite covers generator reproducibility and sensitivity parameters, local model explanations, policy boundaries, malformed/non-transient proposals, evaluation benchmarks, sequential and concurrent duplicate-action rejection, audit events, and simulator success/failure outcomes.

## Repository Layout

```text
app/
  main.py            FastAPI routes and workflow orchestration
  data_generator.py  Synthetic transaction generation
  model.py           Model training, loading, prediction, and metrics
  planner.py         Deterministic planner and optional LLM planner
  policy.py          Deterministic authorization rules
  tools.py           Safe local payment-action simulator
  evaluate.py        Leakage-aware model and validation experiments
  simulation.py      Action-specific synthetic policy outcomes
  seed.py            Database and model initialization
  static/            Single-page dashboard
scripts/             Evaluation runner 
tests/               Generator, model, policy, and workflow tests
architecture.svg     System architecture diagram
```

## Limitations and Honest Claims

- The dataset and labels are synthetic; results do not represent real payment performance.
- All payment-action execution is simulated. The application does not connect to a payment processor or move money.
- The optional LLM proposes structured plans but does not receive financial authority.
- Bootstrap intervals and subgroup slices quantify limited synthetic variation; they do not replace independent data, causal design, or production monitoring.
- No benchmark or policy result establishes actual payment recovery, customer behavior, or live business costs.

## Core Principle

**The AI can reason; deterministic code controls financial authority.**