"""Shared analytics engine used by the report builder and the Streamlit dashboard."""
import pandas as pd, numpy as np

SEG_ORDER = ["Active Engaged", "Active Low-Product", "Inactive Disengaged", "Inactive High-Balance"]


def load(path="European_Bank.csv"):
    return pd.read_csv(path)


def validate(df):
    """Data ingestion & validation checks. Returns list of (check, result, passed)."""
    out = []
    out.append(("Rows x columns", f"{df.shape[0]:,} x {df.shape[1]}", True))
    out.append(("Missing values (total)", int(df.isna().sum().sum()), df.isna().sum().sum() == 0))
    out.append(("Duplicate CustomerId", int(df.CustomerId.duplicated().sum()), df.CustomerId.duplicated().sum() == 0))
    for c in ["HasCrCard", "IsActiveMember", "Exited"]:
        ok = set(df[c].unique()) <= {0, 1}
        out.append((f"{c} strictly binary (0/1)", sorted(df[c].unique().tolist()), ok))
    out.append(("NumOfProducts range", f"{df.NumOfProducts.min()}-{df.NumOfProducts.max()}", df.NumOfProducts.between(1, 4).all()))
    out.append(("Negative balances", int((df.Balance < 0).sum()), (df.Balance >= 0).all()))
    out.append(("Tenure range (years)", f"{df.Tenure.min()}-{df.Tenure.max()}", df.Tenure.between(0, 10).all()))
    out.append(("Geography values", sorted(df.Geography.unique().tolist()), set(df.Geography) == {"France", "Spain", "Germany"}))
    out.append(("Churn rate (Exited=1)", f"{df.Exited.mean()*100:.2f}%", True))
    out.append(("Zero-balance customers", f"{(df.Balance==0).mean()*100:.1f}%", True))
    return out


def hb_threshold(df, q=0.75):
    return float(df.Balance.quantile(q))


def add_features(df, hb=None, w_active=15):
    d = df.copy()
    hb = hb_threshold(d) if hb is None else hb
    d["HighBalance"] = (d.Balance >= hb).astype(int)

    def seg(r):
        if r.IsActiveMember == 0:
            return "Inactive High-Balance" if r.Balance >= hb else "Inactive Disengaged"
        return "Active Engaged" if r.NumOfProducts >= 2 else "Active Low-Product"

    d["Segment"] = d.apply(seg, axis=1)
    # Relationship Strength Index (0-100) = activity points + product-mix points.
    # Product-mix points are calibrated on observed retention per product count (min-max scaled).
    # Default weights 15 / 85 are the largest activity weight that keeps the ordering of the 8
    # activity x product cells consistent with their observed churn ordering.
    ret = 1 - d.groupby("NumOfProducts").Exited.mean()
    pts = (100 - w_active) * (ret - ret.min()) / (ret.max() - ret.min())
    d["RSI"] = w_active * d.IsActiveMember + d.NumOfProducts.map(pts)
    d["RSI_Band"] = pd.cut(d.RSI, [-1, 59.99, 84.99, 101], labels=["Weak (<60)", "Moderate (60-85)", "Strong (85+)"])
    sal_hi, sal_lo = d.EstimatedSalary.quantile(.75), d.EstimatedSalary.quantile(.25)
    d["SalaryBalanceFlag"] = np.select(
        [(d.EstimatedSalary >= sal_hi) & (d.Balance == 0),
         (d.Balance >= hb) & (d.EstimatedSalary <= sal_lo)],
        ["High salary, zero balance", "High balance, low salary"], default="Aligned")
    d["BalanceToSalary"] = d.Balance / d.EstimatedSalary
    d["AtRiskPremium"] = ((d.HighBalance == 1) & (d.IsActiveMember == 0)).astype(int)
    return d, hb


def rate(g):
    return g.Exited.mean() * 100


def kpis(d):
    k = {}
    act, ina = d[d.IsActiveMember == 1], d[d.IsActiveMember == 0]
    k["churn_overall"] = rate(d)
    k["churn_active"], k["churn_inactive"] = rate(act), rate(ina)
    k["ERR"] = k["churn_inactive"] / k["churn_active"]
    pr = d.groupby("NumOfProducts").Exited.mean()
    k["PDI"] = ((1 - pr) / (1 - d.Exited.mean()) * 100).round(1).to_dict()
    k["churn_by_products"] = (pr * 100).round(2).to_dict()
    hb = d[d.HighBalance == 1]
    k["HBDR"] = rate(hb[hb.IsActiveMember == 0])
    k["HBDR_n"] = int(((d.HighBalance == 1) & (d.IsActiveMember == 0)).sum())
    k["HBDR_churners"] = int(hb[hb.IsActiveMember == 0].Exited.sum())
    k["HBDR_share_of_churn"] = k["HBDR_churners"] / d.Exited.sum() * 100
    k["churn_highbal_active"] = rate(hb[hb.IsActiveMember == 1])
    cc, nc = d[d.HasCrCard == 1], d[d.HasCrCard == 0]
    k["churn_card"], k["churn_nocard"] = rate(cc), rate(nc)
    k["CCSS"] = (1 - cc.Exited.mean()) / (1 - nc.Exited.mean())
    k["RSI_by_band"] = (d.groupby("RSI_Band", observed=True).Exited.mean() * 100).round(2).to_dict()
    k["RSI_corr"] = float(d.RSI.corr(d.Exited))
    return k


def segment_table(d):
    t = d.groupby("Segment").agg(Customers=("Exited", "size"), Churned=("Exited", "sum"),
                                 ChurnRate=("Exited", lambda s: s.mean() * 100),
                                 AvgBalance=("Balance", "mean"), AvgProducts=("NumOfProducts", "mean")).reindex(SEG_ORDER)
    t["ShareOfChurn"] = t.Churned / d.Exited.sum() * 100
    return t
