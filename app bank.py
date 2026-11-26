"""Customer Engagement & Product Utilization Analytics - Streamlit dashboard.
Run:  streamlit run app.py   (keep European_Bank.csv and engine.py in the same folder)
"""
import os
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
from engine import load, add_features, kpis, segment_table, validate, SEG_ORDER

st.set_page_config(page_title="Engagement & Retention Analytics", page_icon="🏦", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))
TEAL, RED, AMBER, GREY, NAVY = "#2A9D8F", "#D1495B", "#E9A23B", "#8D99AE", "#1F3A5F"
SEG_COL = dict(zip(SEG_ORDER, [TEAL, AMBER, GREY, RED]))


@st.cache_data
def get_data():
    return load(os.path.join(HERE, "European_Bank.csv"))


raw = get_data()
st.title("🏦 Customer Engagement & Product Utilization Analytics")
st.caption("Retention strategy dashboard - European bank, 10,000 customers. Churn = Exited. All figures update with the sidebar filters.")

# ---------------- Sidebar filters ----------------
st.sidebar.header("Filters")
w_active = st.sidebar.slider("RSI weight on activity (rest goes to product mix)", 0, 50, 15, 5,
                             help="Relationship Strength Index = activity points + product-mix points. Default 15/85.")
d_all, HB = add_features(raw, w_active=w_active)
act = st.sidebar.radio("Engagement status", ["All", "Active only", "Inactive only"])
prod = st.sidebar.slider("Number of products", 1, 4, (1, 4))
card = st.sidebar.radio("Credit card", ["All", "Has card", "No card"], horizontal=True)
geo = st.sidebar.multiselect("Geography", sorted(raw.Geography.unique()), default=sorted(raw.Geography.unique()))
bmax, smax = float(raw.Balance.max()), float(raw.EstimatedSalary.max())
bal = st.sidebar.slider("Balance range", 0.0, bmax, (0.0, bmax), step=5000.0, format="%.0f")
sal = st.sidebar.slider("Estimated salary range", 0.0, smax, (0.0, smax), step=5000.0, format="%.0f")

d = d_all[d_all.NumOfProducts.between(*prod) & d_all.Balance.between(*bal) & d_all.EstimatedSalary.between(*sal) & d_all.Geography.isin(geo)]
if act != "All": d = d[d.IsActiveMember == (1 if act == "Active only" else 0)]
if card != "All": d = d[d.HasCrCard == (1 if card == "Has card" else 0)]
st.sidebar.metric("Customers in view", f"{len(d):,} / {len(raw):,}")
if len(d) < 30:
    st.warning("Fewer than 30 customers match these filters - widen them to get reliable numbers."); st.stop()

K = kpis(d) if d.IsActiveMember.nunique() == 2 and d.HighBalance.nunique() == 2 and d.HasCrCard.nunique() == 2 else None


def safe(x, f="{:.1f}"):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f.format(x)


def rate(s): return s.mean() * 100 if len(s) else np.nan


tab1, tab2, tab3, tab4, tab5 = st.tabs(["1. Engagement vs churn", "2. Product utilization", "3. High-value disengaged detector", "4. Retention strength", "5. Data & method"])

# ---------------- Tab 1 ----------------
with tab1:
    c = st.columns(4)
    c[0].metric("Churn rate (view)", f"{rate(d.Exited):.1f}%", f"{rate(d.Exited) - rate(d_all.Exited):+.1f} pts vs all customers", delta_color="inverse")
    ca, ci = rate(d[d.IsActiveMember == 1].Exited), rate(d[d.IsActiveMember == 0].Exited)
    c[1].metric("Active churn", "n/a" if np.isnan(ca) else f"{ca:.1f}%"); c[2].metric("Inactive churn", "n/a" if np.isnan(ci) else f"{ci:.1f}%")
    c[3].metric("Engagement Retention Ratio", safe(ci / ca, "{:.2f}x") if ca and not np.isnan(ca) and not np.isnan(ci) else "n/a", help="Inactive churn rate / active churn rate")
    l, r = st.columns(2)
    g = d.groupby("IsActiveMember").Exited.mean().mul(100).rename({0: "Inactive", 1: "Active"}).reset_index()
    l.plotly_chart(px.bar(g, x="IsActiveMember", y="Exited", text=g.Exited.round(1).astype(str) + "%", color="IsActiveMember",
                          color_discrete_map={"Active": TEAL, "Inactive": RED}, labels={"IsActiveMember": "", "Exited": "Churn rate (%)"}, title="Churn by activity").update_layout(showlegend=False), width="stretch")
    s = segment_table(d.assign(Segment=d.Segment)).dropna(subset=["Customers"]).reset_index()
    r.plotly_chart(px.bar(s, x="Segment", y="ChurnRate", text=s.ChurnRate.round(1).astype(str) + "%", color="Segment", color_discrete_map=SEG_COL,
                          labels={"ChurnRate": "Churn rate (%)"}, title="Churn by engagement profile").update_layout(showlegend=False), width="stretch")
    st.subheader("Engagement profiles")
    st.dataframe(s.rename(columns={"ChurnRate": "Churn %", "AvgBalance": "Avg balance", "AvgProducts": "Avg products", "ShareOfChurn": "Share of churners %"}).round(1), hide_index=True, width="stretch")
    st.caption(f"Profiles are mutually exclusive: Inactive High-Balance = inactive and balance >= {HB:,.0f} (top 25%); Inactive Disengaged = other inactive; Active Low-Product = active with 1 product; Active Engaged = active with 2+ products.")

# ---------------- Tab 2 ----------------
with tab2:
    pc = d.groupby("NumOfProducts").Exited.agg(["mean", "size"]).reset_index(); pc["mean"] *= 100
    overall_ret = 1 - d.Exited.mean()
    pc["PDI"] = (1 - pc["mean"] / 100) / overall_ret * 100
    l, r = st.columns(2)
    l.plotly_chart(px.bar(pc, x="NumOfProducts", y="mean", text=pc["mean"].round(1).astype(str) + "%", hover_data=["size"], labels={"mean": "Churn rate (%)", "NumOfProducts": "Products"},
                          title="Churn rate by number of products").update_traces(marker_color=NAVY).update_layout(xaxis=dict(dtick=1)), width="stretch")
    ap = d.groupby(["NumOfProducts", "IsActiveMember"]).Exited.mean().mul(100).reset_index(); ap["Status"] = ap.IsActiveMember.map({1: "Active", 0: "Inactive"})
    r.plotly_chart(px.bar(ap, x="NumOfProducts", y="Exited", color="Status", barmode="group", color_discrete_map={"Active": TEAL, "Inactive": RED},
                          labels={"Exited": "Churn rate (%)", "NumOfProducts": "Products"}, title="Product count x activity").update_layout(xaxis=dict(dtick=1)), width="stretch")
    d["Depth"] = np.where(d.NumOfProducts == 1, "Single-product", "Multi-product")
    m = d.groupby("Depth").Exited.agg(["mean", "size"]); m["mean"] *= 100
    st.subheader("Single-product vs multi-product")
    st.dataframe(m.rename(columns={"mean": "Churn %", "size": "Customers"}).round(1), width="stretch")
    st.subheader("Product Depth Index (100 = average retention in the current view)")
    st.dataframe(pc.rename(columns={"NumOfProducts": "Products", "mean": "Churn %", "size": "Customers"}).round(1), hide_index=True, width="stretch")
    cc = d.groupby("HasCrCard").Exited.mean().mul(100)
    if len(cc) == 2:
        st.metric("Credit Card Stickiness Score", f"{(1 - cc[1] / 100) / (1 - cc[0] / 100):.3f}", help="Retention with card / retention without card. 1.00 = no stickiness effect.")
    st.info("Reading guide: 2 products is the retention sweet spot; 3-4 products show extreme churn - treat as a product/service-quality or mis-selling signal to investigate, not as a reason to cross-sell more.")

# ---------------- Tab 3 ----------------
with tab3:
    st.subheader("Find disengaged, high-value customers")
    a, b, c3 = st.columns(3)
    thr = a.slider("Minimum balance", 0, int(bmax), int(HB), step=5000)
    min_sal = b.slider("Minimum estimated salary", 0, int(smax), 0, step=5000)
    only_inactive = c3.checkbox("Inactive members only", value=True)
    base = d_all[(d_all.Balance >= thr) & (d_all.EstimatedSalary >= min_sal) & d_all.NumOfProducts.between(*prod) & d_all.Geography.isin(geo)]
    if only_inactive: base = base[base.IsActiveMember == 0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Customers flagged", f"{len(base):,}"); m2.metric("Churn rate of this group", f"{rate(base.Exited):.1f}%" if len(base) else "n/a")
    stay = base[base.Exited == 0]
    m3.metric("Still-retained customers", f"{len(stay):,}"); m4.metric("Balance they hold", f"{stay.Balance.sum():,.0f}")
    if len(base):
        sc = px.scatter(base.sample(min(len(base), 3000), random_state=1), x="EstimatedSalary", y="Balance", color=base.sample(min(len(base), 3000), random_state=1).Exited.map({0: "Retained", 1: "Churned"}),
                        color_discrete_map={"Retained": TEAL, "Churned": RED}, opacity=.6, title="Flagged customers: salary vs balance", labels={"color": ""})
        st.plotly_chart(sc, width="stretch")
        st.markdown("**Priority outreach list** - still-retained customers, ranked by balance (low RSI = weaker relationship)")
        lst = stay.sort_values("Balance", ascending=False)[["CustomerId", "Surname", "Geography", "Age", "Balance", "EstimatedSalary", "NumOfProducts", "IsActiveMember", "HasCrCard", "RSI"]].round(1)
        st.dataframe(lst.head(200), hide_index=True, width="stretch")
        st.download_button("Download full list (CSV)", lst.to_csv(index=False).encode(), "at_risk_premium_customers.csv", "text/csv")
    st.subheader("Salary-balance mismatch")
    sf = d.groupby("SalaryBalanceFlag").Exited.agg(["mean", "size"]).reset_index(); sf["mean"] *= 100
    st.dataframe(sf.rename(columns={"SalaryBalanceFlag": "Group", "mean": "Churn %", "size": "Customers"}).round(1), hide_index=True, width="stretch")
    st.caption("High salary, zero balance = top-25% salary with no balance (under-used relationship). High balance, low salary = top-25% balance with bottom-25% salary.")

# ---------------- Tab 4 ----------------
with tab4:
    st.subheader("Relationship Strength Index (RSI)")
    st.caption(f"RSI = {w_active} pts for being an active member + {100 - w_active} pts for product mix (calibrated on observed retention by product count). 0 = weakest, 100 = strongest.")
    l, r = st.columns(2)
    bd = d.groupby("RSI_Band", observed=True).Exited.agg(["mean", "size"]).reset_index(); bd["mean"] *= 100
    l.plotly_chart(px.bar(bd, x="RSI_Band", y="mean", text=bd["mean"].round(1).astype(str) + "%", labels={"mean": "Churn rate (%)", "RSI_Band": ""}, title="Churn by RSI band").update_traces(marker_color=NAVY), width="stretch")
    r.plotly_chart(px.histogram(d, x="RSI", nbins=40, color=d.Exited.map({0: "Retained", 1: "Churned"}), color_discrete_map={"Retained": TEAL, "Churned": RED}, barmode="stack", title="RSI distribution", labels={"color": ""}), width="stretch")
    st.metric("Correlation of RSI with churn", f"{d.RSI.corr(d.Exited):.2f}", help="Negative = higher RSI, lower churn")
    cells = d.groupby("RSI").Exited.agg(["mean", "size"]).reset_index(); cells["mean"] *= 100
    st.dataframe(cells.rename(columns={"mean": "Churn %", "size": "Customers"}).round(1), hide_index=True, width="stretch")
    st.markdown("**Look up a customer**")
    cid = st.selectbox("CustomerId", d.sort_values("RSI").CustomerId.head(500).tolist())
    row = d_all[d_all.CustomerId == cid].iloc[0]
    st.plotly_chart(go.Figure(go.Indicator(mode="gauge+number", value=row.RSI, title={"text": f"RSI - {row.Surname}"}, gauge={"axis": {"range": [0, 100]}, "bar": {"color": NAVY},
                    "steps": [{"range": [0, 60], "color": "#f4c7cd"}, {"range": [60, 85], "color": "#fbe5bf"}, {"range": [85, 100], "color": "#c6e8e3"}]})).update_layout(height=260), width="stretch")
    st.write(f"Segment: **{row.Segment}** | Products: {row.NumOfProducts} | Active: {'Yes' if row.IsActiveMember else 'No'} | Balance: {row.Balance:,.0f} | Actual churn: {'Yes' if row.Exited else 'No'} (RSI band: {row.RSI_Band})")

# ---------------- Tab 5 ----------------
with tab5:
    st.subheader("Data validation")
    v = pd.DataFrame(validate(raw), columns=["Check", "Result", "Passed"]); v["Result"] = v.Result.astype(str); st.dataframe(v, hide_index=True, width="stretch")
    st.subheader("Definitions")
    st.markdown("""
- **Engagement Retention Ratio (ERR)** = churn rate of inactive members / churn rate of active members.
- **Product Depth Index (PDI)** = retention rate at a product count / overall retention rate x 100 (100 = average).
- **High-Balance Disengagement Rate (HBDR)** = churn rate among inactive customers with balance in the top 25%.
- **Credit Card Stickiness Score (CCSS)** = retention of card holders / retention of non-holders (1.00 = no effect).
- **Relationship Strength Index (RSI)** = activity points + product-mix points, scaled 0-100.
- **At-risk premium customer** = inactive customer with balance in the top 25%.
""")
    st.warning("These are associations, not proven causes. Age and country (Germany) also drive churn strongly; see the research paper for the controlled analysis.")
