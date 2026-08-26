# System Architecture & Technical Specification

> **Razorpay Buildathon — AI Revenue Recovery Track**  
> Document Version: 1.0.0 | Runtime: Python 3.11 | Air-Gapped Local Inference: Ollama

---

## 1. Problem Statement

In recurring subscription businesses (SaaS, OTT, insurance, memberships), payment failures are responsible for over **40% of customer churn**—a phenomenon termed *involuntary churn*. When a recurring charge fails across payment rails (UPI Autopay, e-Mandates, Card tokenized recurring debits, NACH), standard billing systems execute naive retry scripts: retrying every invoice blindly on a static timer.

This naive approach creates three major financial failures:
1. **Unnecessary Gateway Fees**: Blindly retrying dead payment methods (`expired_card`, `card_declined`) repeatedly fails, accumulating payment gateway and network processing costs.
2. **Customer Friction & Bank Rejections**: Retrying insufficient funds accounts immediately after rejection results in repeated debit bounce penalties before the customer reaches their salary credit window.
3. **Revenue Leakage on High-Value Accounts**: Treating a ₹10,000 enterprise annual failure identically to a ₹299 monthly failure risks losing critical enterprise revenue due to lack of timely human escalation.

The goal of this system is to replace blind retry scripts with an **autonomous, deterministic revenue recovery engine** that diagnoses the root cause of failure, estimates recovery likelihood via machine learning, enforces bounded financial guardrails, triggers targeted recovery actions, and provides air-gapped local AI explainability.

---

## 2. Why an Agent, Not a Script?

A linear script combines data transformation, rule evaluation, external API calls, and database updates into a monolithic procedure. When an execution fails or produces an unexpected financial action, auditing *why* a particular retry occurred is virtually impossible.

Structuring the system as an explicit **5-node state graph** (`detect` $\rightarrow$ `diagnose` $\rightarrow$ `decide` $\rightarrow$ `act` $\rightarrow$ `log`) provides crucial engineering guarantees:

- **Strict Separation of Concerns**: Statistical inference (`diagnose`) is strictly decoupled from business authority (`decide`) and execution dispatch (`act`).
- **Immutable Step-by-Step Auditability**: Every intermediate state is validated and recorded with its own input/output payload. Operations and risk teams can inspect the exact model score, SHAP drivers, and guardrail rules that led to any specific debit attempt.
- **Fail-Safe Execution Boundaries**: If downstream integration points (e.g., payment gateway APIs or local LLM servers) degrade or timeout, the state graph intercepts the error, falls back to safe deterministic defaults, and logs the incident without halting the global processing queue.

---

## 3. Architecture & State Graph Flow

The following Mermaid diagram illustrates the five-node state flow and highlights the operational boundary between the **Machine Learning Pipeline**, the **Deterministic Decision Engine**, the **Air-Gapped Local LLM**, and the **Razorpay SDK Integration**:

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

## 4. Machine Learning & Explainability Methodology

### Model Formulation
The recovery predictor is framed as a supervised binary classification task estimating the probability $P(\text{recovered\_within\_7\_days} = 1 \mid \mathbf{x})$.

### Input Feature Vector ($\mathbf{x}$)
1. **`plan_amount`** (Continuous Float): Subscription invoice value in INR.
2. **`customer_tenure_days`** (Discrete Integer): Account age in days.
3. **`prior_failure_count`** (Discrete Integer): Historical count of failed payments on this subscription.
4. **`prior_recovery_count`** (Discrete Integer): Historical count of successfully recovered failures.
5. **`days_since_last_success`** (Discrete Integer): Days elapsed since the previous successful billing cycle.
6. **`payment_method`** (Categorical One-Hot): `card`, `upi`, `netbanking`.
7. **`failure_reason`** (Categorical One-Hot): `insufficient_funds`, `card_declined`, `expired_card`, `bank_timeout`.

### Model Architecture & Real Evaluation Metrics
- **Algorithm**: `XGBClassifier` (`n_estimators=100`, `max_depth=3`, `learning_rate=0.08`, `subsample=0.85`, `colsample_bytree=0.85`, `eval_metric='logloss'`).
- **Validation**: Stratified 80/20 train/test split on held-out test data.

**Actual Held-Out Evaluation Results ([`models/train_recovery_model.py`](file:///Users/soumyadeepxd/Developer/rzrpy/models/train_recovery_model.py)):**
| Metric | Held-Out Test Value | Benchmark / Baseline |
| :--- | :--- | :--- |
| **ROC-AUC** | **`0.8459`** | $> 0.65$ required threshold |
| **Precision** | **`0.7935`** (79.35%) | Baseline: 0.50 |
| **Recall** | **`0.8111`** (81.11%) | Baseline: 0.50 |
| **F1-Score** | **`0.8022`** (80.22%) | Baseline: 0.50 |
| **Accuracy** | **`0.7750`** (77.50%) | Baseline: 0.50 |

### SHAP Feature Attribution ([`models/explain.py`](file:///Users/soumyadeepxd/Developer/rzrpy/models/explain.py))
During live inference, a pre-computed `shap.TreeExplainer` calculates additive feature attribution values:
$$\hat{f}(\mathbf{x}) = \phi_0 + \sum_{i=1}^{M} \phi_i(\mathbf{x})$$
The top-3 features ranked by $|\phi_i|$ are extracted in sub-millisecond latency and formatted into structured JSON vectors for on-demand explanation.

---

## 5. Why the LLM Never Makes Money Decisions

In financial infrastructure, generative models (LLMs) are strictly non-deterministic and susceptible to prompt injection, hallucination, and probabilistic variance. 

Allowing an LLM to decide whether to debit a bank account or approve a retry schedule creates catastrophic systemic risks:
- Unbounded retry loops charging customer accounts repeatedly.
- Hallucinated payment confirmation or fee waivers.
- Inability to provide mathematically auditable compliance logs to regulators.

**The Authority Boundary:**
- **The LLM is strictly confined to:**
  1. Translating pre-computed SHAP numerical values into a concise plain-English audit paragraph ([`explanation_prompt`](file:///Users/soumyadeepxd/Developer/rzrpy/llm/prompts.py#L4-L24)).
  2. Drafting personalized, polite customer recovery notifications ([`recovery_message_prompt`](file:///Users/soumyadeepxd/Developer/rzrpy/llm/prompts.py#L27-L49)).
- **All money and action decisions are governed by deterministic guardrails ([`agent/guardrails.py`](file:///Users/soumyadeepxd/Developer/rzrpy/agent/guardrails.py)):**
  1. **Maximum Retry Cap**: If `prior_failure_count >= 3`, retrying is strictly prohibited $\rightarrow$ `decision = escalate`.
  2. **Minimal Viability Threshold**: If `recovery_probability < 0.30`, retrying is prohibited $\rightarrow$ `decision = escalate`.
  3. **Unrecoverable Credential Errors**: If `failure_reason in ("card_declined", "expired_card")`, automatic retries are blocked $\rightarrow$ `decision = escalate` (triggers payment link generation).
  4. **Transient Error Policy**: If `failure_reason == "bank_timeout"`:
     - `prior_failure_count == 0` $\rightarrow$ `decision = retry_now` (immediate retry).
     - `prior_failure_count > 0` $\rightarrow$ `decision = retry_scheduled` (`delay_hours = 24`).
  5. **Insufficient Funds Policy**: If `failure_reason == "insufficient_funds"`:
     - `recovery_probability >= 0.70` $\rightarrow$ `decision = retry_scheduled` (`delay_hours = 24`).
     - `recovery_probability < 0.70` $\rightarrow$ `decision = escalate`.

---

## 6. Batch Simulation & Naive Baseline Results

The system was evaluated in batch mode across all **800 invoices** in [`data/failed_payments.csv`](file:///Users/soumyadeepxd/Developer/rzrpy/data/failed_payments.csv), comparing the autonomous agent policy against a standard naive baseline (blind immediate retry on all failures without diagnosis or cooldown).

### Empirical Performance Comparison ([`agent/simulate.py`](file:///Users/soumyadeepxd/Developer/rzrpy/agent/simulate.py)):
| Metric | Naive Baseline Policy | Autonomous AI Recovery Agent | Net Value Added / Uplift |
| :--- | :--- | :--- | :--- |
| **Total Invoices Evaluated** | 800 | 800 | — |
| **Total Volume at Risk** | INR 945,800.00 | INR 945,800.00 | — |
| **Recovered Invoice Count** | 119 invoices | **448 invoices** | **+329 recovered invoices** |
| **Total Recovered Revenue** | INR 133,981.00 | **INR 519,352.00** | **+INR 385,371.00** |
| **Gross Recovery Rate** | 14.88% | **56.00%** | **+41.12% points** |
| **Relative Recovery Uplift** | Baseline ($0\%$) | **+276.47%** | **+276.47% relative gain** |

### Decision Strategy Distribution
- **`retry_now`**: 20 attempts (2.5%) — First-time transient bank timeouts.
- **`retry_scheduled`**: 117 attempts (14.6%) — High-probability insufficient funds & repeat bank timeouts with 24h cooldown.
- **`escalate`**: 663 attempts (82.9%) — Exhausted retries, low probability cases, expired cards, and card declines routed to dedicated payment links.

---

## 7. System Limitations & Production Roadmap

### Honest Engineering Limitations of Current MVP
1. **Synthetic Training Distribution**: Data was generated using structured probability logits. While realistic, production deployments will exhibit higher covariance between specific issuer banks, regional holiday salary delays, and temporal UPI gateway maintenance spikes.
2. **Synchronous Gateway Ingestion**: The batch simulator processes records in a loop. In a production enterprise setting, incoming webhook events from Razorpay would be ingested via an asynchronous message broker (e.g. Apache Kafka or AWS SQS) with a distributed worker pool (Celery / Temporal).
3. **Static Cooldown Windows**: Cooldown windows are currently discrete (24 hours). A production iteration would dynamically incorporate bank settlement calendar schedules and customer salary date heuristics.

---

## 8. Mapping to Buildathon Judging Criteria

| Track Judging Criterion | How & Where Satisfied in this Codebase | Evidence / File Reference |
| :--- | :--- | :--- |
| **Real Money Safety & Determinism** | Decisions are strictly governed by bounded dataclass rules. The LLM has zero execution authority over retries or amounts. | [`agent/guardrails.py`](file:///Users/soumyadeepxd/Developer/rzrpy/agent/guardrails.py)<br>[`tests/test_guardrails_deterministic.py`](file:///Users/soumyadeepxd/Developer/rzrpy/tests/test_guardrails_deterministic.py) |
| **Graceful Failure Handling** | Customers with `prior_failure_count = 3` are strictly escalated rather than retried. System handles Ollama offline and Razorpay timeouts without crashing. | [`tests/test_agent.py#L52-L95`](file:///Users/soumyadeepxd/Developer/rzrpy/tests/test_agent.py#L52-L95)<br>[`fake_cust_max_fail_demo`](file:///Users/soumyadeepxd/Developer/rzrpy/data/generate_synthetic_data.py#L70-L80) |
| **Explainability & Auditability** | Every attempt calculates SHAP feature attributions and logs a comprehensive audit receipt. On-demand Ollama plain-English translations. | [`models/explain.py`](file:///Users/soumyadeepxd/Developer/rzrpy/models/explain.py)<br>[`dashboard/app.py`](file:///Users/soumyadeepxd/Developer/rzrpy/dashboard/app.py) |
| **Quantifiable Revenue Uplift** | Built-in benchmark comparing agent performance against naive baseline with real numerical proof (+276.5% uplift). | [`agent/simulate.py`](file:///Users/soumyadeepxd/Developer/rzrpy/agent/simulate.py)<br>[`ledger/store.py`](file:///Users/soumyadeepxd/Developer/rzrpy/ledger/store.py) |
| **Air-Gapped Privacy & Security** | Zero external LLM network calls. All generative tasks run through local Ollama (`http://localhost:11434`). 100% synthetic PII. | [`llm/ollama_client.py`](file:///Users/soumyadeepxd/Developer/rzrpy/llm/ollama_client.py)<br>[`data/generate_synthetic_data.py`](file:///Users/soumyadeepxd/Developer/rzrpy/data/generate_synthetic_data.py) |
| **Test Quality & Coverage** | Comprehensive suite of 35 unit and integration tests passing in $< 4$ seconds with zero mock network leaks. | [`tests/`](file:///Users/soumyadeepxd/Developer/rzrpy/tests/) |
