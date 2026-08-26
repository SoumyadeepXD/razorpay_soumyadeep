# Razorpay AI Revenue Recovery Agent

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![Framework: LangGraph](https://img.shields.io/badge/orchestration-LangGraph-orange.svg)](https://github.com/langchain-ai/langgraph)
[![ML: XGBoost](https://img.shields.io/badge/model-XGBoost-green.svg)](https://xgboost.readthedocs.io/)
[![Explainability: SHAP](https://img.shields.io/badge/explainability-SHAP-purple.svg)](https://shap.readthedocs.io/)
[![Inference: Local Ollama](https://img.shields.io/badge/inference-Local_Ollama_Air--Gapped-black.svg)](https://ollama.com/)
[![Tests: Pytest](https://img.shields.io/badge/tests-35_passed-success.svg)](https://docs.pytest.org/)

> **Razorpay Buildathon — AI Revenue Recovery Track**  
> An autonomous, deterministic revenue recovery engine for recurring subscription payment failures. Combines **XGBoost** predictive recovery scoring, **SHAP** feature attribution, **strictly bounded business guardrails**, and **air-gapped local AI explainability (Ollama)** to recover failed subscription revenue without blind retry churn.

---

## 📑 Table of Contents

- [1. Executive Summary](#1-executive-summary)
- [2. The Business Problem (Involuntary Churn)](#2-the-business-problem-involuntary-churn)
- [3. Core Architecture & 5-Node State Graph](#3-core-architecture--5-node-state-graph)
- [4. Why the LLM Never Decides Money Actions](#4-why-the-llm-never-decides-money-actions)
- [5. Machine Learning & SHAP Explainability](#5-machine-learning--shap-explainability)
- [6. Deterministic Guardrails & Action Policies](#6-deterministic-guardrails--action-policies)
- [7. Air-Gapped Local LLM (Ollama) Diagnostics](#7-air-gapped-local-llm-ollama-diagnostics)
- [8. Razorpay Test-Mode Integration](#8-razorpay-test-mode-integration)
- [9. Auditable Ledger & Repository](#9-auditable-ledger--repository)
- [10. Streamlit Financial Operations Dashboard](#10-streamlit-financial-operations-dashboard)
- [11. Empirical Simulation Benchmarks (+276.5% Uplift)](#11-empirical-simulation-benchmarks-2765-uplift)
- [12. Live Judge Demo Fixture](#12-live-judge-demo-fixture)
- [13. Quickstart & Installation Runbook](#13-quickstart--installation-runbook)
- [14. Repository Structure](#14-repository-structure)
- [15. Verification & Test Suite](#15-verification--test-suite)

---

## 1. Executive Summary

In subscription businesses, **over 40% of customer churn is involuntary**—caused by payment failures rather than active cancellations. Traditional subscription billing systems deploy naive, static retry scripts that blindly retry failed payments at fixed intervals. 

This causes three catastrophic failures:
1. **Accumulating Gateway Fees**: Retrying dead or expired cards repeatedly incurs payment gateway bounce charges.
2. **Customer Friction & Bank Rejections**: Debiting insufficient funds accounts before salary deposits causes repeated bank bounce penalties and customer alienation.
3. **Lost High-Value Revenue**: High-value enterprise accounts are treated identically to low-tier subscriptions, leading to silent churn without account team intervention.

The **Razorpay AI Revenue Recovery Agent** transforms static billing into an **intelligent recovery workflow**:
- Predicts recovery probability using a trained **XGBoost** classifier (**ROC-AUC: `0.846`**).
- Computes mathematical feature attribution via **SHAP**.
- Enforces **strictly deterministic guardrails** (`max_retries=3`, `cooldown_hours=24`, `escalate_below_probability=0.30`).
- Translates SHAP drivers and drafts customer recovery messages using an **air-gapped local LLM (Ollama)**.
- Executes bounded actions via the **Razorpay Python SDK** and logs every event into an immutable, Postgres-portable SQL ledger.

---

## 2. The Business Problem (Involuntary Churn)

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      NAIVE BLIND RETRY HEURISTIC                        │
│                                                                         │
│  [Payment Fails] ──▶ [Retry Day 1] ──▶ [Retry Day 3] ──▶ [Retry Day 5]  │
│         │                  │                 │                 │        │
│         ▼                  ▼                 ▼                 ▼        │
│   Bank Outage /     Card Expired /     Fee Accrual /     Customer Churn │
│   No Balance         Auth Block         Gateway Cost     (14.8% Recov.) │
└─────────────────────────────────────────────────────────────────────────┘
                                     VS.
┌─────────────────────────────────────────────────────────────────────────┐
│                  AI AUTONOMOUS REVENUE RECOVERY AGENT                   │
│                                                                         │
│  [Payment Fails] ──▶ [ML Diagnosis & SHAP] ──▶ [Deterministic Guardrail]│
│         │                                              │                │
│         ▼                                              ▼                │
│   Root Cause Identified              ┌─────────────────────────────────┐│
│   (Network/Funds/Mandate)            │ Transient  ──▶ retry_now        ││
│                                      │ Low Funds  ──▶ retry_scheduled  ││
│                                      │ Dead Card  ──▶ escalate / link  ││
│                                      └─────────────────────────────────┘│
│                                                        │                │
│                                                        ▼                │
│                                            56.0% Recovery Rate          │
│                                           (+276.5% Net Uplift)          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Core Architecture & 5-Node State Graph

Built on **LangGraph**, the agent follows a strict five-node lifecycle where every state transition is typed, auditable, and isolated:

```mermaid
flowchart TD
    subgraph INGESTION ["1. Ingestion Layer"]
        A[Failed Payment Webhook / Event] --> B[detect node\nSchema Validation & Sanitization]
    end

    subgraph DIAGNOSTICS ["2. Statistical Diagnostics"]
        B --> C[diagnose node\nFeature Extraction]
        C --> D[(XGBoost Recovery Model\nROC-AUC: 0.846)]
        C --> E[SHAP TreeExplainer\nDirectional Feature Attribution]
    end

    subgraph DECISION_ENGINE ["3. Deterministic Decision Engine (Zero LLM)"]
        D --> F[decide node\nagent/guardrails.py]
        E --> F
        F -->|prior_failures >= 3 OR unrecoverable| G1[Decision: escalate]
        F -->|transient error AND prior_failures == 0| G2[Decision: retry_now]
        F -->|viable score AND insufficient funds| G3[Decision: retry_scheduled]
    end

    subgraph EXPLAINABILITY ["4. Air-Gapped Local LLM (Ollama)"]
        E -.->|On-Demand Inspection| H[llm/ollama_client.py\nqwen2.5:1.5b / 7b-instruct]
        H -.->|SHAP-to-English| I[Plain-English Audit Diagnosis]
        H -.->|Contextual Messaging| J[Customer Recovery Nudge Draft]
    end

    subgraph EXECUTION ["5. Execution & Ledger Persistence"]
        G1 --> K[act node\nintegrations/razorpay_client.py]
        G2 --> K
        G3 --> K
        K -->|retry_now / scheduled| L[Razorpay Order API\ncreate_recovery_order]
        K -->|escalate| M[Razorpay Payment Link API\ncreate_payment_link]
        L --> N[log node\nledger/store.py]
        M --> N
        N --> O[(Postgres-Portable Ledger\nrecovery_attempts table)]
    end

    classDef llmNode fill:#1E293B,stroke:#0F9D8C,stroke-width:2px;
    classDef ruleNode fill:#121A2B,stroke:#E8A33D,stroke-width:2px;
    classDef modelNode fill:#121A2B,stroke:#3B82F6,stroke-width:2px;
    
    class H,I,J llmNode;
    class F,G1,G2,G3 ruleNode;
    class D,E modelNode;
```

---

## 4. Why the LLM Never Decides Money Actions

> **Critical Safety Constraint**:  
> In a financial system moving real capital, **LLMs are strictly non-deterministic and hallucination-prone**. Allowing an LLM to decide whether to debit a customer, schedule a retry, or choose retry counts violates financial risk management and regulatory compliance.

### The Clear Authority Boundary:
1. **Mathematical & Rule Authority (Decision Engine)**:
   - **XGBoost Model**: Calculates recovery likelihood score $P(\text{recovery} \in [0, 1])$.
   - **Deterministic Guardrails ([`agent/guardrails.py`](file:///Users/soumyadeepxd/Developer/rzrpy/agent/guardrails.py))**: Evaluates hard business logic (`max_retries=3`, cooldown timers, error type routing) to make the final binding decision.
2. **Generative Authority (Local LLM)**:
   - Translates pre-calculated SHAP mathematical vectors into a **one-paragraph plain-English summary** for operations and compliance teams.
   - Drafts polite, customized **customer recovery notification text** with placeholder links.

---

## 5. Machine Learning & SHAP Explainability

### Model Specifications ([`models/train_recovery_model.py`](file:///Users/soumyadeepxd/Developer/rzrpy/models/train_recovery_model.py))
- **Target**: `recovered_within_7_days` (Binary 0 / 1).
- **Features**: `plan_amount`, `payment_method` (card, upi, netbanking), `failure_reason` (insufficient_funds, card_declined, expired_card, bank_timeout), `customer_tenure_days`, `prior_failure_count`, `prior_recovery_count`, `days_since_last_success`.
- **Validation**: Stratified 80/20 train/test split.

### Real Held-Out Evaluation Metrics:
| Metric | Held-Out Test Split | Minimum Bar | Status |
| :--- | :--- | :--- | :--- |
| **ROC-AUC** | **`0.8459`** | $> 0.6500$ | **PASSED** |
| **Precision** | **`0.7935`** (79.35%) | $> 0.6000$ | **PASSED** |
| **Recall** | **`0.8111`** (81.11%) | $> 0.6000$ | **PASSED** |
| **F1 Score** | **`0.8022`** (80.22%) | $> 0.6000$ | **PASSED** |
| **Accuracy** | **`0.7750`** (77.50%) | $> 0.6000$ | **PASSED** |

### Live SHAP Feature Attribution ([`models/explain.py`](file:///Users/soumyadeepxd/Developer/rzrpy/models/explain.py))
During live inference, a pre-cached `shap.TreeExplainer` decomposes the model output:
$$\text{Score} = \phi_0 + \sum_{i=1}^{M} \phi_i$$
Extracts the top-3 driving features in sub-millisecond latency for live UI waterfall charts.

---

## 6. Deterministic Guardrails & Action Policies

Implemented as a typed dataclass in [`agent/guardrails.py`](file:///Users/soumyadeepxd/Developer/rzrpy/agent/guardrails.py):

| Condition | Deterministic Decision | Scheduled Delay | Rationale |
| :--- | :--- | :--- | :--- |
| `prior_failure_count >= 3` | **`escalate`** | 0 hours | Maximum retry budget reached. Prevents continuous retry churn. |
| `recovery_probability < 0.30` | **`escalate`** | 0 hours | Recovery likelihood too low; automated retries will likely fail. |
| `failure_reason in ("card_declined", "expired_card")` | **`escalate`** | 0 hours | Unrecoverable mandate/card; requires customer payment link update. |
| `failure_reason == "bank_timeout"` & `prior_failures == 0` | **`retry_now`** | 0 hours | First-time transient bank downtime qualifies for immediate re-attempt. |
| `failure_reason == "bank_timeout"` & `prior_failures > 0` | **`retry_scheduled`** | 24 hours | Recurring bank downtime requires staggered cooldown window. |
| `failure_reason == "insufficient_funds"` & `prob >= 0.70` | **`retry_scheduled`** | 24 hours | High-probability account aligned with salary credit window. |
| `failure_reason == "insufficient_funds"` & `prob < 0.70` | **`escalate`** | 0 hours | Moderate/low balance score escalated to avoid bounce fees. |

---

## 7. Air-Gapped Local LLM (Ollama) Diagnostics

- **Zero Cloud Network Calls**: Operates strictly against local Ollama (`http://localhost:11434`, default model `qwen2.5:1.5b` or `qwen2.5:7b-instruct`). No data touches OpenAI, Anthropic, or external servers.
- **Resilient Fallback**: If Ollama is offline, [`llm/ollama_client.py`](file:///Users/soumyadeepxd/Developer/rzrpy/llm/ollama_client.py) catches connection drops and [`dashboard/app.py`](file:///Users/soumyadeepxd/Developer/rzrpy/dashboard/app.py) provides rule-based diagnostic fallbacks without crashing.
- **100% Synthetic Data**: All customer identifiers (`fake_cust_XXXX`), subscription IDs (`fake_sub_XXXXX`), test phone numbers (`+919999999999`), and emails (`@example.invalid`) are synthetic.

---

## 8. Razorpay Test-Mode Integration

[`integrations/razorpay_client.py`](file:///Users/soumyadeepxd/Developer/rzrpy/integrations/razorpay_client.py) wraps the official `razorpay` Python SDK:
- **`create_recovery_order(amount, currency, notes) -> order_id`**: Creates real test-mode orders against Razorpay APIs (e.g. `order_XXXX`).
- **`create_payment_link(amount, description, customer_id) -> url`**: Generates recovery payment links for customer-actioned escalations (e.g. `https://rzp.io/i/XXXX`).
- **Simulation Fallback**: If test keys or network are offline, seamlessly falls back to realistic synthetic responses so batch runs never halt.

---

## 9. Auditable Ledger & Repository

Stored in a Postgres-portable SQLAlchemy schema ([`ledger/schema.py`](file:///Users/soumyadeepxd/Developer/rzrpy/ledger/schema.py), [`ledger/store.py`](file:///Users/soumyadeepxd/Developer/rzrpy/ledger/store.py)):
- **`recovery_attempts` table**: Tracks `id`, `customer_id`, `subscription_id`, `plan_amount`, `payment_method`, `failure_reason`, `customer_tenure_days`, `prior_failure_count`, `prior_recovery_count`, `recovery_probability`, `shap_features` (JSON), `decision`, `action_taken`, `razorpay_order_id`, `outcome`, `recovered_amount`, and lazy-loaded `explanation`.
- **Auditing**: Every run is completely reproducible and queryable for compliance.

---

## 10. Streamlit Financial Operations Dashboard

Built in [`dashboard/app.py`](file:///Users/soumyadeepxd/Developer/rzrpy/dashboard/app.py) with a bespoke, institutional dark financial design:

### Design Tokens & Typography
- **Theme**: `--ink: #0B1220` (background), `--surface: #121A2B` (cards), `--recover: #0F9D8C` (teal), `--pending: #E8A33D` (amber), `--escalate: #C4453A` (muted red).
- **Fonts**: Space Grotesk (headers), IBM Plex Sans (body), **IBM Plex Mono** (all financial data, amounts, and dates).

### Core UI Modules
1. **Horizontal Ledger Strip**: Top KPI row with hairline dividers (`Amount at Risk`, `Amount Attempted`, `Amount Recovered`, `Recovery Rate`, `Uplift vs Baseline`, `Escalation Rate`).
2. **Plotly Recovery Funnel Waterfall**: Visual progression from total failed volume $\rightarrow$ automated retries $\rightarrow$ recovered capital $\rightarrow$ escalated links.
3. **Attempts Table**: Searchable, filterable list of all payment failure events.
4. **Audit Diagnostic Receipt Panel**: Monospace left-aligned receipt with top-3 SHAP horizontal impact bars and on-demand local Ollama generative diagnostics.

---

## 11. Empirical Simulation Benchmarks (+276.5% Uplift)

Batch evaluation across all **800 invoices** in [`data/failed_payments.csv`](file:///Users/soumyadeepxd/Developer/rzrpy/data/failed_payments.csv) comparing the autonomous agent policy against the standard naive baseline (blind immediate retry on all failures):

```text
================================================================
       AI REVENUE RECOVERY AGENT — BATCH SIMULATION RUN       
================================================================
Total Failed Invoices Processed : 800
Total Revenue at Risk           : INR 945,800.00
----------------------------------------------------------------
RECOVERY PERFORMANCE COMPARISON:
  Naive Baseline Recovery Rate  : 14.88% (INR 133,981.00)
  AI Agent Recovery Rate        : 56.00% (INR 519,352.00)
  Absolute Recovery Uplift      : +276.47%
  Net Recovered Value Added     : +INR 385,371.00
----------------------------------------------------------------
DECISION BREAKDOWN:
  - retry_now            :   20 (  2.5%)
  - retry_scheduled      :  117 ( 14.6%)
  - escalate             :  663 ( 82.9%)
================================================================
```

---

## 12. Live Judge Demo Fixture

To demonstrate deterministic guardrail safety live for judges:
1. In the Dashboard under **"Select an Attempt Record to Audit"**, pick the highlighted demo record:  
   `★ [GUARDRAIL DEMO] att_... | fake_cust_max_fail_demo | bank_timeout | escalate`
2. **Scenario**: The customer experienced a transient `bank_timeout`, but has `prior_failure_count = 3` (at the maximum retry limit).
3. **Deterministic Enforcement**: Even though a transient bank timeout normally triggers an immediate retry, the guardrail strictly overrides it and forces **`escalate`** (`action_taken: razorpay_payment_link_escalation`).
4. Click **"Generate Plain-English Explanation & Recovery Message"** to see local Ollama translate the SHAP drivers in real-time.

---

## 13. Quickstart & Installation Runbook

### Step 1: Clone and Setup Environment
```bash
# Clone the repository
git clone https://github.com/SoumyadeepXD/razorpay_soumyadeep.git
cd razorpay_soumyadeep

# Create and activate virtual environment
uv venv
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt

# Copy environment configuration
cp .env.example .env
```

### Step 2: Start Local Ollama Server
In a separate terminal tab:
```bash
ollama run qwen2.5:1.5b
```

### Step 3: Run the 4 Pipeline Commands
```bash
# 1. Generate synthetic failure dataset (800 rows)
python data/generate_synthetic_data.py

# 2. Train XGBoost recovery model & fit SHAP explainer
python -m models.train_recovery_model

# 3. Execute batch simulation & populate ledger
python agent/simulate.py

# 4. Launch the Streamlit Operations Dashboard
streamlit run dashboard/app.py
```
Open your browser at `http://localhost:8501`.

---

## 14. Repository Structure

```
├── .gitignore                   # Comprehensive secret & bytecode filters
├── .env.example                 # Environment variables template
├── requirements.txt             # Pinned project dependencies
├── README.md                    # Project overview & quickstart runbook
├── ARCHITECTURE.md              # Detailed technical specification
├── config.py                    # Central application configuration
│
├── data/
│   ├── generate_synthetic_data.py   # Synthetic payment failure generator
│   └── failed_payments.csv          # 800 synthetic failed invoice records
│
├── models/
│   ├── train_recovery_model.py      # XGBoost training pipeline + metrics
│   ├── explain.py                   # Live cached SHAP feature explainer
│   └── artifacts/                   # Serialized model bundles (.joblib, .json)
│
├── agent/
│   ├── guardrails.py                # Pure deterministic business rules
│   ├── state.py                     # LangGraph typed state schema
│   ├── graph.py                     # 5-node StateGraph workflow
│   └── simulate.py                  # Batch simulation & naive baseline benchmark
│
├── llm/
│   ├── ollama_client.py             # Air-gapped Ollama HTTP client wrapper
│   └── prompts.py                   # SHAP translation & message prompt templates
│
├── integrations/
│   └── razorpay_client.py           # Razorpay SDK test-mode client wrapper
│
├── ledger/
│   ├── schema.py                    # SQLAlchemy Postgres-portable schema
│   └── store.py                     # Auditable CRUD repository & metrics
│
├── dashboard/
│   └── app.py                       # Streamlit financial operations dashboard
│
└── tests/                           # 35 automated tests across 10 modules
    ├── test_agent.py
    ├── test_data_generation.py
    ├── test_guardrails_deterministic.py
    ├── test_langgraph_agent.py
    ├── test_ledger.py
    ├── test_ledger_and_audit.py
    ├── test_llm_client.py
    ├── test_model.py
    ├── test_model_and_shap.py
    └── test_razorpay_integration.py
```

---

## 15. Verification & Test Suite

Run the full automated test suite (all 35 unit and integration tests passing offline in $< 4$ seconds):
```bash
pytest -v tests/
```

```text
============================= test session starts ==============================
collected 35 items

tests/test_agent.py::test_agent_transient_error_retry_now PASSED         [  2%]
tests/test_agent.py::test_agent_max_retries_exhausted_escalate PASSED    [  5%]
tests/test_agent.py::test_judge_demo_max_failure_fixture_end_to_end PASSED [  8%]
tests/test_agent.py::test_ollama_down_raises_clean_unavailable_error PASSED [ 11%]
tests/test_agent.py::test_agent_expired_card_escalate PASSED             [ 14%]
tests/test_agent.py::test_agent_insufficient_funds_high_score_retry_scheduled PASSED [ 17%]
tests/test_agent.py::test_detect_node_missing_required_fields PASSED     [ 20%]
tests/test_data_generation.py::test_dataset_column_names_and_categories PASSED [ 22%]
tests/test_data_generation.py::test_no_unexpected_nulls PASSED           [ 25%]
tests/test_data_generation.py::test_prior_recovery_count_groupby_mean_correlation PASSED [ 28%]
tests/test_data_generation.py::test_customer_tenure_correlation PASSED   [ 31%]
tests/test_data_generation.py::test_synthetic_csv_file_on_disk PASSED    [ 34%]
tests/test_guardrails_deterministic.py::test_guardrail_retry_now_on_first_bank_timeout PASSED [ 37%]
tests/test_guardrails_deterministic.py::test_guardrail_retry_scheduled_on_second_bank_timeout PASSED [ 40%]
tests/test_guardrails_deterministic.py::test_guardrail_escalate_on_max_retries PASSED [ 42%]
tests/test_guardrails_deterministic.py::test_guardrail_escalate_on_low_recovery_probability PASSED [ 45%]
tests/test_guardrails_deterministic.py::test_guardrail_escalate_on_expired_card PASSED [ 48%]
tests/test_guardrails_deterministic.py::test_guardrail_pure_determinism PASSED [ 51%]
tests/test_langgraph_agent.py::test_end_to_end_langgraph_recovery_workflow PASSED [ 54%]
tests/test_ledger.py::test_write_and_read_attempt PASSED                 [ 57%]
tests/test_ledger.py::test_summary_helpers_on_fixture PASSED             [ 60%]
tests/test_ledger.py::test_lazy_explanation_update PASSED                [ 62%]
tests/test_ledger_and_audit.py::test_ledger_records_and_audit_logging PASSED [ 65%]
tests/test_llm_client.py::test_explanation_prompt_structure PASSED       [ 68%]
tests/test_llm_client.py::test_recovery_message_prompt_structure PASSED  [ 71%]
tests/test_llm_client.py::test_ollama_client_mock_generate PASSED        [ 74%]
tests/test_model.py::test_model_held_out_roc_auc PASSED                  [ 77%]
tests/test_model.py::test_explain_prediction_top_features PASSED         [ 80%]
tests/test_model.py::test_explain_prediction_consistency_and_speed PASSED [ 82%]
tests/test_model_and_shap.py::test_model_training_and_metrics PASSED     [ 85%]
tests/test_model_and_shap.py::test_predictor_probability_range PASSED    [ 88%]
tests/test_model_and_shap.py::test_shap_explanation_structure PASSED     [ 91%]
tests/test_razorpay_integration.py::test_create_recovery_order_simulation PASSED [ 94%]
tests/test_razorpay_integration.py::test_create_payment_link_simulation PASSED [ 97%]
tests/test_razorpay_integration.py::test_razorpay_sdk_error_handling_graceful PASSED [100%]

============================== 35 passed in 3.23s ==============================
```

---

## ⚖️ License
MIT License. Built for the **Razorpay Buildathon — AI Revenue Recovery Track**.
