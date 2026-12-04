import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="Sentinel | Personalised Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- Theme --------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #07111f; color: #e8eef8; }
[data-testid="stSidebar"] { background: #0b1728; border-right: 1px solid #1d2c42; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1500px; }
h1,h2,h3 { font-family: 'Space Grotesk', sans-serif !important; color: #f4f7fc; }
p, label, span { color: #c4d0e0; }
.hero { background: linear-gradient(115deg,#10243c,#102d43 60%,#123a4a); border: 1px solid #25445e; padding: 24px 28px; border-radius: 18px; margin-bottom: 18px; }
.eyebrow { color:#58d5d0; font-size:11px; font-weight:700; letter-spacing:2px; text-transform:uppercase; }
.hero-title { font-family:'Space Grotesk'; font-size:30px; font-weight:700; color:#f5f8ff; margin:4px 0; }
.hero-sub { color:#b7c8da; font-size:14px; margin-top:5px; }
.metric { background:#101f32; border:1px solid #20334a; padding:16px 18px; border-radius:14px; min-height:108px; }
.metric-label { color:#91a5bc; font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:.8px; }
.metric-value { color:#f4f8ff; font-family:'Space Grotesk'; font-size:27px; font-weight:700; margin-top:8px; }
.metric-note { color:#6fd8c9; font-size:11px; margin-top:3px; }
.panel { background:#0d1a2b; border:1px solid #1d3047; border-radius:15px; padding:17px 18px; }
.section-note { color:#8fa5bc; font-size:12px; }
.pill { display:inline-block; padding:4px 9px; border-radius:20px; font-size:11px; font-weight:700; background:#18374a; color:#66ded3; }
div[data-testid="stDataFrame"] { border:1px solid #20334a; border-radius:12px; }
.stTabs [data-baseweb="tab-list"] { gap:8px; }
.stTabs [data-baseweb="tab"] { background:#102035; border-radius:9px 9px 0 0; padding:10px 16px; }
.stTabs [aria-selected="true"] { background:#173b4d !important; }
div.stButton > button { background:#16b8ad; color:#04131d; border:0; border-radius:9px; font-weight:700; }
div.stButton > button:hover { background:#54d9ce; color:#04131d; }
</style>
""", unsafe_allow_html=True)

# -------------------- Data helpers --------------------
REQUIRED = {"step", "type", "amount", "nameOrig", "nameDest",
            "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"}

@st.cache_data(show_spinner=False)
def load_csv(file):
    return pd.read_csv(file)

def demo_data(n=1200, seed=17):
    rng = np.random.default_rng(seed)
    customers = [f"CUST-{i:04d}" for i in range(1, 81)]
    normal = {c: rng.choice([700, 1800, 4500, 12000, 30000],
                            p=[.20,.30,.25,.18,.07]) for c in customers}
    rows = []
    types = ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
    for i in range(n):
        cust = rng.choice(customers)
        base = normal[cust]
        fraud = rng.random() < .035
        amount = float(rng.lognormal(np.log(max(base, 100)), .42))
        typ = rng.choice(types, p=[.42,.22,.18,.12,.06])
        if fraud:
            amount *= rng.uniform(4, 10)
            typ = rng.choice(["TRANSFER", "CASH_OUT"])
        step = int(rng.integers(1, 744))
        dest = f"ACCT-{int(rng.integers(1, 160)):04d}"
        rows.append([step, typ, amount, cust, dest,
                     amount*rng.uniform(1.2,3.0), max(0, amount*rng.uniform(.0,.4)),
                     amount*rng.uniform(.0,2.0), amount*rng.uniform(.0,2.0),
                     int(fraud)])
    return pd.DataFrame(rows, columns=["step","type","amount","nameOrig","nameDest",
        "oldbalanceOrg","newbalanceOrig","oldbalanceDest","newbalanceDest","isFraud"])

def prepare(df):
    df = df.copy()
    for c in ["step","amount","oldbalanceOrg","newbalanceOrig","oldbalanceDest","newbalanceDest"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["amount"])
    if "nameOrig" not in df: df["nameOrig"] = "Unknown"
    if "nameDest" not in df: df["nameDest"] = "Unknown"
    if "type" not in df: df["type"] = "Unknown"
    return df

def add_transparent_demo_scores(df):
    """Illustrative baseline-deviation score; not a trained fraud model."""
    out = df.copy()
    if "nameOrig" not in out:
        out["nameOrig"] = "Unknown"
    cust_median = out.groupby("nameOrig")["amount"].transform("median").replace(0, np.nan)
    ratio = (out["amount"] / cust_median).replace([np.inf, -np.inf], np.nan).fillna(1)
    # Robustly bounded visual score for demonstration only.
    out["personal_deviation_score"] = np.clip((np.log1p(ratio) / np.log(11)) * 100, 0, 100)
    freq = out.groupby("nameOrig")["amount"].transform("count")
    out["velocity_signal"] = np.clip((freq / max(float(freq.quantile(.95)), 1))*100, 0, 100)
    out["risk_score_demo"] = np.clip(.75*out["personal_deviation_score"] + .25*out["velocity_signal"], 0, 100)
    out["risk_level_demo"] = pd.cut(out["risk_score_demo"], [-1, 39, 69, 100],
                                    labels=["Low","Medium","High"])
    return out

def money(x):
    return f"₹{x:,.0f}"

# -------------------- Sidebar --------------------
st.sidebar.markdown("## 🛡️ SENTINEL")
st.sidebar.caption("PERSONALISED FRAUD INTELLIGENCE")
st.sidebar.markdown("---")
mode = st.sidebar.radio("Data source", ["Illustrative demo", "Upload PaySim CSV"])
st.sidebar.markdown("---")
st.sidebar.markdown("**Project workflow**")
for item in ["01  Transaction data", "02  Preprocessing", "03  Customer profiles",
             "04  Dynamic baseline", "05  Adaptive detection", "06  Network analysis",
             "07  Risk engine", "08  Alert prioritisation"]:
    st.sidebar.caption(item)
st.sidebar.markdown("---")
st.sidebar.caption("Prototype interface • Not connected to a live bank")

# -------------------- Load data --------------------
if mode == "Upload PaySim CSV":
    uploaded = st.sidebar.file_uploader("Upload paysim.csv", type=["csv"])
    if uploaded is None:
        st.markdown('<div class="hero"><div class="eyebrow">PERSONALISED • ADAPTIVE • EXPLAINABLE</div><div class="hero-title">Financial Fraud Intelligence</div><div class="hero-sub">Upload your PaySim CSV to explore the dashboard with your dataset. No sample metrics are presented as real results.</div></div>', unsafe_allow_html=True)
        st.info("Upload the PaySim CSV in the left panel. The dashboard will inspect the available columns.")
        st.stop()
    raw = load_csv(uploaded)
    missing = REQUIRED - set(raw.columns)
    if missing:
        st.error("This file is missing expected PaySim columns: " + ", ".join(sorted(missing)))
        st.caption("You can still use the illustrative demo mode to explore the interface.")
        st.stop()
    df = prepare(raw)
    demo_mode = False
else:
    df = demo_data()
    demo_mode = True

# Label is evaluation-only; never included in demo scoring formula.
df = prepare(df)
has_label = "isFraud" in df.columns
if has_label:
    df["isFraud"] = pd.to_numeric(df["isFraud"], errors="coerce").fillna(0).astype(int)
scored = add_transparent_demo_scores(df)

# -------------------- Header --------------------
st.markdown("""
<div class="hero">
  <div class="eyebrow">PERSONALISED • ADAPTIVE • EXPLAINABLE</div>
  <div class="hero-title">Financial Fraud Intelligence</div>
  <div class="hero-sub">Understand each customer's normal behaviour. Detect unusual activity. Prioritise the cases that need attention.</div>
</div>
""", unsafe_allow_html=True)

if demo_mode:
    st.warning("ILLUSTRATIVE DEMO DATA — figures and risk scores on this screen are synthetic examples, not model results.")
else:
    st.success("PaySim dataset loaded. The behavioural scores shown are transparent prototype indicators, not a trained or validated fraud model.")

# -------------------- Filters --------------------
f1, f2, f3 = st.columns([1.2,1,1])
with f1:
    types = sorted(scored["type"].dropna().astype(str).unique())
    chosen_types = st.multiselect("Transaction type", types, default=types)
with f2:
    min_amount = float(scored["amount"].min()) if len(scored) else 0
    max_amount = float(scored["amount"].max()) if len(scored) else 0
    amount_range = st.slider("Amount range", min_value=min_amount, max_value=max_amount if max_amount>min_amount else min_amount+1,
                             value=(min_amount, max_amount if max_amount>min_amount else min_amount+1))
with f3:
    customer_options = sorted(scored["nameOrig"].astype(str).unique())
    selected_customer = st.selectbox("Customer", ["All customers"] + customer_options)

filtered = scored[
    scored["type"].astype(str).isin(chosen_types) &
    scored["amount"].between(amount_range[0], amount_range[1])
].copy()
if selected_customer != "All customers":
    filtered = filtered[filtered["nameOrig"].astype(str) == selected_customer]

# -------------------- KPI cards --------------------
total = len(filtered)
customers_n = filtered["nameOrig"].nunique()
avg_amt = filtered["amount"].mean() if total else 0
high_n = int((filtered["risk_level_demo"].astype(str)=="High").sum()) if total else 0
kpis = st.columns(4)
cards = [
    ("TRANSACTIONS ANALYSED", f"{total:,}", "Records in current selection"),
    ("CUSTOMERS OBSERVED", f"{customers_n:,}", "Unique originating accounts"),
    ("AVERAGE TRANSACTION", money(avg_amt), "Within current selection"),
    ("HIGH-RISK INDICATORS", f"{high_n:,}", "Prototype heuristic only")
]
for col,(label,value,note) in zip(kpis,cards):
    with col:
        st.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

st.markdown("")
tab_overview, tab_customer, tab_network, tab_alerts, tab_method = st.tabs([
    "Overview", "Customer Behaviour", "Network Analysis", "Risk & Alerts", "How it works"
])

# -------------------- Overview --------------------
with tab_overview:
    left, right = st.columns([1.45,1])
    with left:
        st.markdown("### Transaction activity")
        if total:
            by_type = filtered.groupby("type", as_index=False).agg(transactions=("amount","size"), total_amount=("amount","sum"))
            fig = px.bar(by_type, x="type", y="transactions", color="type",
                         color_discrete_sequence=["#21c7bd","#4c8de5","#9b83ed","#e4ad55","#e16c78"])
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              showlegend=False, margin=dict(l=5,r=5,t=15,b=5), xaxis_title="", yaxis_title="Transactions")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No transactions match the selected filters.")
    with right:
        st.markdown("### Transaction value mix")
        if total:
            mix = filtered.groupby("type", as_index=False)["amount"].sum()
            fig2 = px.pie(mix, names="type", values="amount", hole=.62,
                          color_discrete_sequence=["#21c7bd","#4c8de5","#9b83ed","#e4ad55","#e16c78"])
            fig2.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=5,r=5,t=15,b=5),
                               legend_title_text="")
            st.plotly_chart(fig2, use_container_width=True)
    st.markdown("### Detection pipeline")
    stages = st.columns(7)
    labels = ["Data","Profiles","Dynamic\nbaseline","Adaptive\ndetection","Network","Risk\nengine","Alerts"]
    for i,(c,label) in enumerate(zip(stages,labels)):
        with c:
            st.markdown(f'<div class="panel" style="text-align:center;min-height:78px"><div style="color:#56d5cd;font-size:11px;font-weight:700">0{i+1}</div><div style="font-size:12px;color:#e8eef8;font-weight:600;margin-top:7px">{label}</div></div>', unsafe_allow_html=True)
    st.caption("The dashboard represents the intended end-to-end workflow. Individual detection modules must be connected to validated outputs before operational use.")

# -------------------- Customer Behaviour --------------------
with tab_customer:
    st.markdown("### Individual customer profile")
    if selected_customer == "All customers":
        cust = st.selectbox("Choose a customer to inspect", customer_options, key="customer_tab")
    else:
        cust = selected_customer
    cdf = scored[scored["nameOrig"].astype(str)==str(cust)].copy()
    if len(cdf):
        c1,c2,c3 = st.columns(3)
        c1.metric("Transactions", f"{len(cdf):,}")
        c2.metric("Median amount", money(cdf["amount"].median()))
        c3.metric("Maximum amount", money(cdf["amount"].max()))
        a,b = st.columns([1.3,1])
        with a:
            fig = px.scatter(cdf.sort_values("step") if "step" in cdf else cdf,
                             x="step" if "step" in cdf else cdf.index, y="amount",
                             color="type", hover_data=["nameDest","personal_deviation_score"],
                             color_discrete_sequence=["#21c7bd","#4c8de5","#9b83ed","#e4ad55","#e16c78"])
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              margin=dict(l=5,r=5,t=15,b=5), xaxis_title="Time step", yaxis_title="Amount")
            st.plotly_chart(fig, use_container_width=True)
        with b:
            st.markdown('<div class="panel"><b>Behavioural profile</b><br><br><span class="section-note">Observed transaction patterns in the selected dataset</span></div>', unsafe_allow_html=True)
            st.write("**Most common transaction type**")
            st.write(str(cdf["type"].mode().iloc[0]) if not cdf["type"].mode().empty else "Not available")
            st.write("**Average transaction amount**")
            st.write(money(cdf["amount"].mean()))
            st.write("**Observed transaction frequency**")
            st.write(f"{len(cdf)} records in the loaded dataset")
            st.caption("This is a descriptive profile. A production baseline should be time-aware and exclude untrusted/suspicious transactions from updates.")
    else:
        st.info("No customer records found.")

# -------------------- Network Analysis --------------------
with tab_network:
    st.markdown("### Account relationship explorer")
    st.caption("A transaction connects an originating account to a destination account. This view displays the most frequent connections in the selected data.")
    if total:
        edges = filtered.groupby(["nameOrig","nameDest"], as_index=False).agg(
            transactions=("amount","size"), total_amount=("amount","sum"))
        edges = edges.sort_values(["transactions","total_amount"], ascending=False).head(25)
        st.dataframe(edges.rename(columns={"nameOrig":"Origin account","nameDest":"Destination account",
            "transactions":"Transaction count","total_amount":"Total amount"}),
            use_container_width=True, hide_index=True)
        st.caption("This is a transaction-link table, not a graph-based fraud verdict. Organised-network detection requires additional graph features and validation.")
    else:
        st.info("No account connections match the current filters.")

# -------------------- Risk & Alerts --------------------
with tab_alerts:
    st.markdown("### Prioritised review queue")
    st.caption("Prototype indicator only: a transparent amount-to-customer-median comparison plus a simple frequency signal. It is not a trained model.")
    if total:
        alerts = filtered.sort_values("risk_score_demo", ascending=False).head(100).copy()
        alerts["Amount"] = alerts["amount"].map(money)
        alerts["Risk score (demo)"] = alerts["risk_score_demo"].round(1)
        alerts["Risk level"] = alerts["risk_level_demo"].astype(str)
        alerts["Personal deviation"] = alerts["personal_deviation_score"].round(1)
        view = alerts[["nameOrig","nameDest","type","Amount","Risk score (demo)","Risk level","Personal deviation"]]
        st.dataframe(view.rename(columns={"nameOrig":"Origin account","nameDest":"Destination account","type":"Type"}),
                     use_container_width=True, hide_index=True)
        st.download_button("Download displayed alerts as CSV", data=view.to_csv(index=False).encode("utf-8"),
                           file_name="prototype_alerts.csv", mime="text/csv")
        st.info("Before using this as a real alert queue, replace the demo scoring formula with your validated personalised, adaptive and network detection outputs.")
    else:
        st.info("No transactions match the selected filters.")

# -------------------- Method & evaluation --------------------
with tab_method:
    st.markdown("### End-to-end system workflow")
    workflow = [
        ("01 · Transaction data","Load PaySim transaction records and identify the available fields."),
        ("02 · Preprocessing","Clean records and prepare transaction features."),
        ("03 · Personalised profile","Summarise each customer's historical amount, frequency, type and timing patterns."),
        ("04 · Dynamic baseline","Update normal behaviour carefully as legitimate patterns change."),
        ("05 · Adaptive detection","Adjust sensitivity using behavioural deviation and confidence."),
        ("06 · Network analysis","Study origin–destination account relationships and suspicious structures."),
        ("07 · Risk engine","Combine validated signals into an explainable risk score."),
        ("08 · Alert prioritisation","Rank cases for review and show the reasons behind each alert."),
        ("09 · Dashboard","Present monitoring, customer insights, account links and investigation queues.")
    ]
    for title,desc in workflow:
        st.markdown(f'<div class="panel" style="margin-bottom:9px"><b style="color:#65d9d0">{title}</b><br><span class="section-note">{desc}</span></div>', unsafe_allow_html=True)
    st.markdown("### Evaluation discipline")
    st.write("- Keep `isFraud` out of the model input features.")
    st.write("- Use `isFraud` only as the ground-truth label when evaluating predictions.")
    st.write("- Evaluate with precision, recall, F1-score and a confusion matrix; accuracy alone can be misleading when fraud is rare.")
    st.write("- Compare the personalised approach against a clearly defined baseline.")
    if has_label and not demo_mode:
        st.markdown("### Dataset label distribution")
        label_counts = df["isFraud"].value_counts().rename(index={0:"Non-fraud label",1:"Fraud label"}).reset_index()
        label_counts.columns = ["Ground-truth class","Records"]
        st.dataframe(label_counts, use_container_width=True, hide_index=True)
        st.caption("Ground-truth labels are shown for evaluation context only; they are not used in the prototype score calculation.")

st.markdown("---")
st.caption("SENTINEL • Student prototype concept • Synthetic data / uploaded dataset only • Not a live financial monitoring service")
