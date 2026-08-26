import sys
from pathlib import Path

# Ensure project root is on sys.path for direct streamlit execution
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import config
from ledger.store import (
    init_db,
    get_all_attempts,
    get_summary_metrics,
    get_total_at_risk,
    get_total_recovered,
    get_by_decision_type,
    update_explanation,
)
from llm.ollama_client import generate, OllamaUnavailableError
from llm.prompts import explanation_prompt, recovery_message_prompt

st.set_page_config(
    page_title="Revenue Recovery Ledger",
    page_icon="▪",
    layout="wide",
    initial_sidebar_state="collapsed",
)

init_db()

# Custom typography and color token enforcement
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:ital,wght@0,400;0,500;0,600;0,700;1,400&family=IBM+Plex+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --ink: #0B1220;
        --surface: #121A2B;
        --paper: #F7F8FA;
        --recover: #0F9D8C;
        --pending: #E8A33D;
        --escalate: #C4453A;
        --text: #E7EAF0;
        --muted: #8B93A7;
    }

    html, body, [class*="css"], .stMarkdown, p, div, span {
        font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text);
    }

    h1, h2, h3, h4, .section-title {
        font-family: 'Space Grotesk', sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
        color: var(--text) !important;
    }

    .data-mono {
        font-family: 'IBM Plex Mono', monospace !important;
    }

    /* Continuous Ledger Strip Header */
    .ledger-strip {
        display: flex;
        background-color: var(--surface);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 4px;
        margin-bottom: 24px;
        overflow: hidden;
    }
    .ledger-cell {
        flex: 1;
        padding: 16px 20px;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    .ledger-cell:last-child {
        border-right: none;
    }
    .ledger-label {
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--muted);
        margin-bottom: 6px;
    }
    .ledger-value {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.55rem;
        font-weight: 600;
        color: var(--text);
    }
    .ledger-subvalue {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.80rem;
        color: var(--muted);
        margin-top: 4px;
    }
    .val-recover { color: var(--recover) !important; }
    .val-pending { color: var(--pending) !important; }
    .val-escalate { color: var(--escalate) !important; }

    /* Audit Receipt Card */
    .audit-receipt {
        background-color: #0E1626;
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-top: 2px dashed rgba(255, 255, 255, 0.25);
        border-bottom: 2px dashed rgba(255, 255, 255, 0.25);
        border-radius: 2px;
        padding: 20px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.88rem;
        line-height: 1.6;
    }
    .audit-header {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--muted);
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        padding-bottom: 8px;
        margin-bottom: 14px;
    }
    .audit-line {
        display: flex;
        justify-content: space-between;
        margin-bottom: 6px;
    }
    .audit-line-key {
        color: var(--muted);
    }
    .audit-line-val {
        color: var(--text);
        font-weight: 500;
    }

    /* Pill Badges */
    .pill {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 3px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .pill-recover { background-color: rgba(15, 157, 140, 0.18); color: #0F9D8C; border: 1px solid rgba(15, 157, 140, 0.4); }
    .pill-pending { background-color: rgba(232, 163, 61, 0.18); color: #E8A33D; border: 1px solid rgba(232, 163, 61, 0.4); }
    .pill-escalate { background-color: rgba(196, 69, 58, 0.18); color: #C4453A; border: 1px solid rgba(196, 69, 58, 0.4); }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header Section
st.title("AI Revenue Recovery Ledger")
st.caption("Autonomous Payment Failure Diagnostics & Deterministic Money Recovery Engine")

# Fetch Live Metrics from Ledger
all_records = get_all_attempts(limit=1000)
summary = get_summary_metrics()

total_attempts = summary.get("total_attempts", 0)
total_at_risk = get_total_at_risk()
total_recovered = get_total_recovered()
recovery_rate = summary.get("recovery_rate_pct", 0.0)

decision_counts = get_by_decision_type()
escalated_count = decision_counts.get("escalate", 0)
escalation_rate = (escalated_count / total_attempts * 100) if total_attempts > 0 else 0.0

naive_baseline_rate = 14.88
if naive_baseline_rate > 0 and recovery_rate > 0:
    recovery_uplift = ((recovery_rate - naive_baseline_rate) / naive_baseline_rate) * 100.0
else:
    recovery_uplift = 0.0

# 1. Top Horizontal Ledger Strip
st.markdown(
    f"""
    <div class="ledger-strip">
        <div class="ledger-cell">
            <div class="ledger-label">Amount at Risk</div>
            <div class="ledger-value">INR {total_at_risk:,.0f}</div>
            <div class="ledger-subvalue">{total_attempts:,} failed invoices</div>
        </div>
        <div class="ledger-cell">
            <div class="ledger-label">Amount Attempted</div>
            <div class="ledger-value">INR {total_at_risk:,.0f}</div>
            <div class="ledger-subvalue">100.0% coverage</div>
        </div>
        <div class="ledger-cell">
            <div class="ledger-label">Amount Recovered</div>
            <div class="ledger-value val-recover">INR {total_recovered:,.0f}</div>
            <div class="ledger-subvalue">{summary.get('recovered_count', 0):,} recovered</div>
        </div>
        <div class="ledger-cell">
            <div class="ledger-label">Recovery Rate</div>
            <div class="ledger-value val-recover">{recovery_rate:.1f}%</div>
            <div class="ledger-subvalue">vs. {naive_baseline_rate:.1f}% baseline</div>
        </div>
        <div class="ledger-cell">
            <div class="ledger-label">Uplift vs Baseline</div>
            <div class="ledger-value val-recover">+{recovery_uplift:.1f}%</div>
            <div class="ledger-subvalue">+{recovery_rate - naive_baseline_rate:.1f}% pts delta</div>
        </div>
        <div class="ledger-cell">
            <div class="ledger-label">Escalation Rate</div>
            <div class="ledger-value val-escalate">{escalation_rate:.1f}%</div>
            <div class="ledger-subvalue">{escalated_count:,} human / links</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not all_records:
    st.info("No records found in ledger. Click 'Execute Batch Simulation' in the sidebar or run 'python agent/simulate.py'.")
    if st.sidebar.button("Run Simulation Now"):
        from agent.simulate import run_batch_simulation
        run_batch_simulation()
        st.rerun()
    st.stop()

df_attempts = pd.DataFrame(all_records)

# 2. Signature Visual Element: Recovery Funnel / Waterfall (Plotly)
st.markdown("### Recovery Funnel & Capital Distribution")

retried_now_count = decision_counts.get("retry_now", 0)
retried_sched_count = decision_counts.get("retry_scheduled", 0)
retried_total_count = retried_now_count + retried_sched_count
recovered_count = summary.get("recovered_count", 0)

funnel_fig = go.Figure()

funnel_fig.add_trace(
    go.Funnel(
        y=[
            "1. Total Failed Volume",
            "2. Automated Retries (Immediate & Cooldown)",
            "3. Successfully Recovered Revenue",
            "4. Escalated / Dedicated Link Interventions",
        ],
        x=[total_attempts, retried_total_count, recovered_count, escalated_count],
        textinfo="value+percent initial",
        textfont=dict(family="IBM Plex Mono", size=13, color="#E7EAF0"),
        marker=dict(
            color=[
                "#8B93A7",
                "#E8A33D",
                "#0F9D8C",
                "#C4453A",
            ]
        ),
        connector=dict(line=dict(color="rgba(255,255,255,0.1)", width=1)),
    )
)

funnel_fig.update_layout(
    paper_bgcolor="#0B1220",
    plot_bgcolor="#0B1220",
    margin=dict(l=20, r=20, t=10, b=10),
    height=240,
    font=dict(family="IBM Plex Sans", color="#E7EAF0"),
)

st.plotly_chart(funnel_fig, use_container_width=True, config={"displayModeBar": False})

st.divider()

# Layout split: Attempts Ledger on Left, Explain Receipt Panel on Right
c_table, c_explain = st.columns([6, 5], gap="large")

# 3. Table of Recent Recovery Attempts
with c_table:
    st.markdown("### Attempts Ledger")

    f_col1, f_col2 = st.columns([1, 2])
    with f_col1:
        selected_decision = st.selectbox(
            "Filter Strategy:",
            ["All", "retry_now", "retry_scheduled", "escalate"],
            label_visibility="collapsed",
        )
    with f_col2:
        search_kw = st.text_input(
            "Search Customer / Subscription:",
            placeholder="Search by ID or customer (e.g. fake_cust_max_fail_demo)...",
            label_visibility="collapsed",
        )

    filtered_df = df_attempts.copy()
    if selected_decision != "All":
        filtered_df = filtered_df[filtered_df["decision"] == selected_decision]

    if search_kw:
        mask = (
            filtered_df["customer_id"].str.contains(search_kw, case=False, na=False)
            | filtered_df["subscription_id"].str.contains(search_kw, case=False, na=False)
            | filtered_df["id"].str.contains(search_kw, case=False, na=False)
        )
        filtered_df = filtered_df[mask]

    # Format table for display
    display_df = filtered_df[
        [
            "id",
            "customer_id",
            "plan_amount",
            "failure_reason",
            "recovery_probability",
            "decision",
            "outcome",
        ]
    ].copy()

    display_df["plan_amount"] = display_df["plan_amount"].apply(lambda v: f"INR {v:,.0f}")
    display_df["recovery_probability"] = display_df["recovery_probability"].apply(lambda v: f"{v:.1%}")

    st.dataframe(
        display_df.head(40),
        use_container_width=True,
        hide_index=True,
        height=480,
    )

# 4. "Explain This Case" Audit Receipt Panel
with c_explain:
    st.markdown("### Audit Diagnostic Receipt")

    def format_row_label(r: pd.Series) -> str:
        is_demo = "fake_cust_max_fail_demo" in str(r["customer_id"])
        prefix = "★ [GUARDRAIL DEMO] " if is_demo else ""
        return f"{prefix}{r['id']} | {r['customer_id']} | {r['failure_reason']} | {r['decision']}"

    attempt_options = {format_row_label(r): r["id"] for _, r in filtered_df.iterrows()}

    if not attempt_options:
        st.info("No matching records found.")
        st.stop()

    selected_label = st.selectbox(
        "Select an Attempt Record to Audit:",
        options=list(attempt_options.keys()),
    )

    selected_id = attempt_options[selected_label]
    sel_row = filtered_df[filtered_df["id"] == selected_id].iloc[0]

    # Display receipt box
    is_max_fail = int(sel_row.get("prior_failure_count", 0)) >= 3
    guardrail_note = "MAX RETRIES REACHED (3/3) — FORCED ESCALATION" if is_max_fail else "STANDARD POLICY EVALUATION"

    st.markdown(
        f"""
        <div class="audit-receipt">
            <div class="audit-header">
                TRANSACTION AUDIT RECEIPT // REF: {sel_row['id']}
            </div>
            <div class="audit-line"><span class="audit-line-key">CUSTOMER ID</span><span class="audit-line-val">{sel_row['customer_id']}</span></div>
            <div class="audit-line"><span class="audit-line-key">SUBSCRIPTION REF</span><span class="audit-line-val">{sel_row['subscription_id']}</span></div>
            <div class="audit-line"><span class="audit-line-key">PLAN AMOUNT</span><span class="audit-line-val">INR {sel_row['plan_amount']:,.2f}</span></div>
            <div class="audit-line"><span class="audit-line-key">PAYMENT METHOD</span><span class="audit-line-val">{sel_row['payment_method']}</span></div>
            <div class="audit-line"><span class="audit-line-key">FAILURE REASON</span><span class="audit-line-val">{sel_row['failure_reason']}</span></div>
            <div class="audit-line"><span class="audit-line-key">CUSTOMER TENURE</span><span class="audit-line-val">{sel_row['customer_tenure_days']} DAYS</span></div>
            <div class="audit-line"><span class="audit-line-key">FAILURE HISTORY</span><span class="audit-line-val">{sel_row['prior_recovery_count']} REC / {sel_row['prior_failure_count']} FAILS</span></div>
            <div class="audit-line"><span class="audit-line-key">ML RECOVERY SCORE</span><span class="audit-line-val data-mono" style="color: {'#0F9D8C' if sel_row['recovery_probability'] >= 0.5 else '#C4453A'}">{sel_row['recovery_probability']:.1%}</span></div>
            <div class="audit-line"><span class="audit-line-key">DETERMINISTIC ACTION</span><span class="audit-line-val data-mono" style="color: #E7EAF0">{sel_row['decision']}</span></div>
            <div class="audit-line"><span class="audit-line-key">ACTION DISPATCH</span><span class="audit-line-val">{sel_row['action_taken']}</span></div>
            <div class="audit-line" style="margin-top: 8px; padding-top: 6px; border-top: 1px dashed rgba(255,255,255,0.1);"><span class="audit-line-key">GUARDRAIL STATUS</span><span class="audit-line-val data-mono" style="color: {'#E8A33D' if is_max_fail else '#8B93A7'}">{guardrail_note}</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # SHAP Top-3 Contributing Features
    st.markdown("#### Top-3 SHAP Contributing Features")
    shap_data = sel_row.get("shap_features", {})
    top_features = shap_data.get("top_features", [])

    if top_features:
        shap_df = pd.DataFrame(top_features)
        shap_fig = go.Figure()

        colors = ["#0F9D8C" if item.get("direction") == "positive" else "#C4453A" for item in top_features]

        shap_fig.add_trace(
            go.Bar(
                x=[item.get("shap_value", 0.0) for item in top_features],
                y=[item.get("feature", "feat") for item in top_features],
                orientation="h",
                marker=dict(color=colors),
                text=[f"{item.get('shap_value', 0.0):+.3f}" for item in top_features],
                textposition="auto",
                textfont=dict(family="IBM Plex Mono", size=11, color="#E7EAF0"),
            )
        )

        shap_fig.update_layout(
            paper_bgcolor="#0B1220",
            plot_bgcolor="#0B1220",
            margin=dict(l=10, r=10, t=10, b=10),
            height=140,
            xaxis=dict(
                showgrid=True,
                gridcolor="rgba(255,255,255,0.06)",
                zeroline=True,
                zerolinecolor="rgba(255,255,255,0.2)",
                tickfont=dict(family="IBM Plex Mono", size=10, color="#8B93A7"),
            ),
            yaxis=dict(
                autorange="reversed",
                tickfont=dict(family="IBM Plex Mono", size=11, color="#E7EAF0"),
            ),
        )

        st.plotly_chart(shap_fig, use_container_width=True, config={"displayModeBar": False})

    # On-Demand Local LLM Generation
    st.markdown("#### On-Demand AI Diagnostics (Ollama)")

    raw_explanation = sel_row.get("explanation")
    has_cached = bool(isinstance(raw_explanation, str) and len(raw_explanation.strip()) > 0)
    existing_explanation = raw_explanation if has_cached else ""

    btn_clicked = st.button("Generate Plain-English Explanation & Recovery Message", use_container_width=True)

    if btn_clicked or has_cached:
        if not has_cached or btn_clicked:
            with st.spinner("Generating local explanation via Ollama..."):
                shap_payload = {
                    "recovery_probability": sel_row["recovery_probability"],
                    "top_features": top_features,
                }
                prompt = explanation_prompt(shap_payload)

                try:
                    fresh_explanation = generate(prompt)
                    update_explanation(selected_id, fresh_explanation)
                    existing_explanation = fresh_explanation
                except (OllamaUnavailableError, Exception) as err:
                    st.warning(f"Local Ollama model unavailable ({config.OLLAMA_BASE_URL}). Ensure Ollama is running ('ollama run {config.OLLAMA_MODEL}'). Falling back to deterministic diagnostics.")
                    existing_explanation = (
                        f"Payment failed due to {sel_row['failure_reason']}. The model estimated a "
                        f"{sel_row['recovery_probability']:.1%} recovery probability. Guardrails decided "
                        f"'{sel_row['decision']}' because prior failure count ({sel_row['prior_failure_count']}) "
                        f"and customer tenure govern policy."
                    )

                cust_context = {
                    "customer_id": sel_row["customer_id"],
                    "subscription_id": sel_row["subscription_id"],
                    "plan_amount": sel_row["plan_amount"],
                    "payment_method": sel_row["payment_method"],
                }
                msg_prompt = recovery_message_prompt(cust_context, failure_reason=sel_row["failure_reason"])
                try:
                    msg_draft = generate(msg_prompt)
                except (OllamaUnavailableError, Exception):
                    msg_draft = (
                        f"Your recurring subscription payment of INR {sel_row['plan_amount']:,.2f} could not be processed "
                        f"due to {sel_row['failure_reason']}. Please update your payment details or complete payment: [Payment Recovery Link]"
                    )
        else:
            cust_context = {
                "customer_id": sel_row["customer_id"],
                "subscription_id": sel_row["subscription_id"],
                "plan_amount": sel_row["plan_amount"],
                "payment_method": sel_row["payment_method"],
            }
            msg_prompt = recovery_message_prompt(cust_context, failure_reason=sel_row["failure_reason"])
            try:
                msg_draft = generate(msg_prompt)
            except (OllamaUnavailableError, Exception):
                msg_draft = (
                    f"Your recurring subscription payment of INR {sel_row['plan_amount']:,.2f} could not be processed "
                    f"due to {sel_row['failure_reason']}. Please update your payment details or complete payment: [Payment Recovery Link]"
                )

        st.markdown(
            f"""
            <div style="background-color: #121A2B; border: 1px solid rgba(255,255,255,0.08); border-radius: 4px; padding: 14px; margin-bottom: 12px; font-size: 0.88rem; line-height: 1.5;">
                <div style="font-family: 'IBM Plex Sans'; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: #8B93A7; margin-bottom: 6px;">Audit Log Explanation</div>
                <div>{existing_explanation}</div>
            </div>
            <div style="background-color: #121A2B; border: 1px solid rgba(255,255,255,0.08); border-radius: 4px; padding: 14px; font-family: 'IBM Plex Mono', monospace; font-size: 0.84rem; line-height: 1.5;">
                <div style="font-family: 'IBM Plex Sans'; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; color: #8B93A7; margin-bottom: 6px;">Draft Customer Nudge</div>
                <div style="color: #0F9D8C;">{msg_draft}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("Select record and click the button above to generate a plain-English audit explanation and recovery notification on-demand via local Ollama.")
