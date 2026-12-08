"""
app.py - Data Mining-Based Farmer Profiling and Agricultural Assistance Analysis
System in Bunawan, Agusan del Sur  (Streamlit + Plotly)

Run:  streamlit run app.py
"""
import io
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from generate_data import generate_synthetic_data

st.set_page_config(page_title="Bunawan Farmer Profiling DSS", page_icon="🌾", layout="wide")

# ----------------------------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------------------------
DATA_FILE = Path(__file__).with_name("bunawan_farmers.csv")
REQUIRED = ["barangay", "age_group", "sex", "farm_size_ha", "crop_type", "land_tenure",
            "years_farming", "assistance_type", "assistance_year", "assistance_count"]
NUM_COLS = ["farm_size_ha", "years_farming", "assistance_year", "assistance_count"]
CAT_COLS = ["barangay", "age_group", "sex", "crop_type", "land_tenure", "assistance_type"]
AGE_ORDER = ["18-29", "30-39", "40-49", "50-59", "60+"]
LEVELS = ["Low", "Medium", "High"]
PRIORITY_COLORS = {"Low": "#2e9e5b", "Medium": "#f0a202", "High": "#d1495b"}
TENURE_SCORE = {"Owner": 0, "Lessee": 1, "Tenant": 2}
SIZE_LABELS = ["Small (<=1 ha)", "Medium (1-3 ha)", "Large (>3 ha)"]
NA_VALUES = ["", "NA", "N/A", "NaN", "nan", "NULL", "null"]      # note: "None" is a real value here

# Model features. priority_level itself is derived from these (see the rule box).
F_NUM = ["farm_size_ha", "years_farming", "assistance_count"]
F_ORD = ["age_group"]
F_CAT = ["barangay", "sex", "crop_type", "land_tenure", "assistance_type"]
FEATURES = F_NUM + F_ORD + F_CAT

# Default starting package per crop (a planning default - adjust with MAO knowledge)
CROP_PACKAGE = {"Rice": "Seeds + Fertilizer", "Corn": "Seeds + Fertilizer",
                "Banana": "Training + Equipment", "Coconut": "Training + Fertilizer",
                "Vegetables": "Seeds + Training"}


# ----------------------------------------------------------------------------
# UI HELPERS
# ----------------------------------------------------------------------------
def show(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def table(df: pd.DataFrame):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# DATA LOADING & PREPROCESSING
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(file_bytes: Optional[bytes]) -> pd.DataFrame:
    """Uploaded CSV > local CSV > freshly generated synthetic data."""
    if file_bytes is not None:
        return pd.read_csv(io.BytesIO(file_bytes), keep_default_na=False, na_values=NA_VALUES)
    if DATA_FILE.exists():
        return pd.read_csv(DATA_FILE, keep_default_na=False, na_values=NA_VALUES)
    return generate_synthetic_data()


def clean_text(raw: pd.DataFrame) -> pd.DataFrame:
    """Trim text, unify case, turn blanks into NaN (no imputation yet)."""
    df = raw.copy()
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CAT_COLS:
        s = df[c].astype("object").where(df[c].notna(), np.nan)
        s = s.map(lambda v: str(v).strip() if isinstance(v, str) else v)
        df[c] = s.replace({"": np.nan})
        if c != "age_group":
            df[c] = df[c].str.title()
    df["age_group"] = df["age_group"].str.replace("–", "-", regex=False)
    return df


def missing_report(raw: pd.DataFrame) -> pd.DataFrame:
    """Missing counts. assistance_year is only 'missing' if the farmer actually received assistance."""
    d = clean_text(raw)
    miss = d.isna().sum().astype(int)
    expected_blank = ((d["assistance_type"] == "None") & d["assistance_year"].isna()).sum()
    miss["assistance_year"] = max(0, miss["assistance_year"] - int(expected_blank))
    out = miss.rename("missing").to_frame()
    out["percent"] = (out["missing"] / len(d) * 100).round(2)
    return out.reset_index().rename(columns={"index": "column"})


def priority_points(df: pd.DataFrame) -> pd.Series:
    """RULE-BASED priority score (0-8). Higher = needs assistance sooner."""
    pts = np.select([df["farm_size_ha"] <= 1.0, df["farm_size_ha"] <= 2.0], [2, 1], 0)
    pts = pts + df["land_tenure"].map({"Tenant": 2, "Lessee": 1, "Owner": 0}).fillna(0).values
    pts = pts + np.select([df["assistance_count"] == 0, df["assistance_count"] == 1], [3, 1], 0)
    pts = pts + (df["age_group"] == "60+").astype(int).values
    return pd.Series(pts, index=df.index)


@st.cache_data(show_spinner=False)
def preprocess(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean, impute, derive features and the priority_level target."""
    df = clean_text(raw)
    for c in ["barangay", "age_group", "sex", "crop_type", "land_tenure", "assistance_type"]:
        df[c] = df[c].fillna(df[c].mode().iloc[0] if df[c].notna().any() else "Unknown")
    df["farm_size_ha"] = df["farm_size_ha"].fillna(df.groupby("barangay")["farm_size_ha"].transform("median")) \
        .fillna(df["farm_size_ha"].median())
    df["years_farming"] = df["years_farming"].fillna(df.groupby("age_group")["years_farming"].transform("median")) \
        .fillna(df["years_farming"].median())

    none = df["assistance_type"] == "None"
    df["assisted"] = (~none).astype(int)
    # Business rule: "None" assistance always means count 0 and no year
    df.loc[none, "assistance_count"] = 0
    df.loc[none, "assistance_year"] = np.nan
    med_count = df.loc[~none, "assistance_count"].median()
    med_year = df.loc[~none, "assistance_year"].median()
    df.loc[~none, "assistance_count"] = df.loc[~none, "assistance_count"].fillna(med_count if pd.notna(med_count) else 1)
    df.loc[~none, "assistance_year"] = df.loc[~none, "assistance_year"].fillna(med_year)
    df["assistance_count"] = df["assistance_count"].fillna(0).clip(lower=0).round().astype(int)
    df.loc[(~none) & (df["assistance_count"] == 0), "assistance_count"] = 1   # assisted must be >= 1

    # Derived fields
    df["age_rank"] = df["age_group"].map({a: i for i, a in enumerate(AGE_ORDER)}).fillna(2).astype(float)
    df["tenure_score"] = df["land_tenure"].map(TENURE_SCORE).fillna(0).astype(float)
    df["size_class"] = pd.cut(df["farm_size_ha"], [-1, 1, 3, 1e9], labels=SIZE_LABELS).astype(str)
    df["priority_points"] = priority_points(df)
    df["priority_level"] = np.select([df["priority_points"] >= 6, df["priority_points"] >= 3],
                                     ["High", "Medium"], "Low")
    df.insert(0, "record_no", np.arange(1, len(df) + 1))        # anonymous row number, not an ID
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------
# DATA MINING: CLASSIFICATION
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Training Decision Tree and Random Forest...")
def train_models(df: pd.DataFrame) -> dict:
    X, y = df[FEATURES], df["priority_level"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    def make_pre():
        return ColumnTransformer([
            ("num", "passthrough", F_NUM),
            ("ord", OrdinalEncoder(categories=[AGE_ORDER], handle_unknown="use_encoded_value",
                                   unknown_value=-1), F_ORD),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), F_CAT),
        ])

    models = {"Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
              "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)}
    out = {"metrics": [], "cm": {}, "importance": {}, "split": (len(X_tr), len(X_te)), "rules": ""}
    for name, clf in models.items():
        pipe = Pipeline([("pre", make_pre()), ("clf", clf)]).fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        out["metrics"].append({
            "Model": name,
            "Accuracy": accuracy_score(y_te, pred),
            "Precision": precision_score(y_te, pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_te, pred, average="weighted", zero_division=0),
            "F1-score": f1_score(y_te, pred, average="weighted", zero_division=0)})
        out["cm"][name] = confusion_matrix(y_te, pred, labels=LEVELS)

        names = [n.split("__", 1)[1] for n in pipe.named_steps["pre"].get_feature_names_out()]
        imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=names)
        agg = {}
        for n, v in imp.items():                          # sum one-hot columns back to the original feature
            base = next((c for c in F_CAT if n.startswith(c + "_")), n)
            agg[base] = agg.get(base, 0) + v
        out["importance"][name] = (pd.Series(agg).sort_values(ascending=False).rename("importance")
                                   .reset_index().rename(columns={"index": "feature"}))
        if name == "Decision Tree":
            out["rules"] = export_text(pipe.named_steps["clf"], feature_names=names, decimals=2)
    out["metrics"] = pd.DataFrame(out["metrics"]).round(3)
    return out


# ----------------------------------------------------------------------------
# DATA MINING: CLUSTERING (farmer profiles)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Clustering farmer profiles...")
def run_kmeans(df: pd.DataFrame) -> dict:
    X = df[["age_rank", "farm_size_ha", "years_farming", "assistance_count", "tenure_score"]].copy()
    X = X.join(pd.get_dummies(df["crop_type"], prefix="crop").astype(float))
    Xs = StandardScaler().fit_transform(X)                # scaling is required for K-Means
    ks = list(range(2, 9))
    inertia, sil = [], []
    for k in ks:
        m = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
        inertia.append(m.inertia_)
        sil.append(silhouette_score(Xs, m.labels_))
    best_k = ks[int(np.argmax(sil))]                       # highest Silhouette Score
    d = df.copy()
    d["cluster"] = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit_predict(Xs)

    # Most underserved = highest average priority points
    order = d.groupby("cluster")["priority_points"].mean().sort_values(ascending=False).index.tolist()
    tags = {}
    for rank, c in enumerate(order):
        suffix = "Most Underserved" if rank == 0 else ("Best Served" if rank == len(order) - 1 else "Partly Served")
        tags[c] = f"Cluster {c} - {suffix}"
    d["cluster_label"] = d["cluster"].map(tags)

    prof = (d.groupby("cluster_label")
            .agg(farmers=("barangay", "size"), avg_farm_ha=("farm_size_ha", "mean"),
                 avg_years=("years_farming", "mean"), avg_assist=("assistance_count", "mean"),
                 pct_assisted=("assisted", "mean"), avg_priority_pts=("priority_points", "mean"),
                 pct_tenant_lessee=("tenure_score", lambda s: (s > 0).mean()),
                 top_crop=("crop_type", lambda s: s.mode().iloc[0]),
                 top_age_group=("age_group", lambda s: s.mode().iloc[0]))
            .reset_index())
    for c in ["pct_assisted", "pct_tenant_lessee"]:
        prof[c] = prof[c] * 100
    prof = prof.round(2).sort_values("avg_priority_pts", ascending=False)

    xy = PCA(n_components=2, random_state=42).fit_transform(Xs)
    d["pc1"], d["pc2"] = xy[:, 0], xy[:, 1]
    return {"ks": ks, "inertia": inertia, "sil": sil, "best_k": best_k,
            "data": d[["record_no", "cluster_label", "pc1", "pc2"]], "prof": prof, "worst": tags[order[0]]}


# ----------------------------------------------------------------------------
# DECISION SUPPORT
# ----------------------------------------------------------------------------
def _norm(s: pd.Series) -> pd.Series:
    return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0


def barangay_priority(df: pd.DataFrame) -> pd.DataFrame:
    d = df.assign(high=(df["priority_level"] == "High").astype(int),
                  tenant=(df["land_tenure"] == "Tenant").astype(int),
                  high_unassisted=((df["priority_level"] == "High") & (df["assisted"] == 0)).astype(int))
    s = d.groupby("barangay").agg(farmers=("barangay", "size"), pct_assisted=("assisted", "mean"),
                                  avg_assist=("assistance_count", "mean"), avg_farm_ha=("farm_size_ha", "mean"),
                                  pct_high=("high", "mean"), pct_tenant=("tenant", "mean"),
                                  high_priority=("high", "sum"),
                                  high_unassisted=("high_unassisted", "sum")).reset_index()
    for c in ["pct_assisted", "pct_high", "pct_tenant"]:
        s[c] *= 100
    # Underserved index (0-100): share of high-priority farmers, share unassisted, low avg assistance
    s["underserved_index"] = 100 * (0.5 * _norm(s["pct_high"]) + 0.3 * _norm(100 - s["pct_assisted"])
                                    + 0.2 * _norm(-s["avg_assist"]))
    s = s.sort_values("underserved_index", ascending=False).reset_index(drop=True)
    s.insert(0, "rank", s.index + 1)
    s["tier"] = pd.cut(s["underserved_index"], [-1, 33, 66, 101],
                       labels=["Priority 3 (Monitor)", "Priority 2 (High)", "Priority 1 (Critical)"]).astype(str)
    return s


def recommend(row, df: pd.DataFrame) -> str:
    sub = df[(df["barangay"] == row["barangay"]) & (df["priority_level"] == "High")]
    crop = sub["crop_type"].mode().iloc[0] if len(sub) else df[df["barangay"] == row["barangay"]]["crop_type"].mode().iloc[0]
    acts = [f"Assistance: prioritise {CROP_PACKAGE.get(crop, 'Training')} for {crop.lower()} farmers"]
    if row["pct_tenant"] >= 30:
        acts.append("Tenure: many tenants - coordinate with DAR/LGU on tenure and leasing support")
    if row["high_unassisted"] > 0:
        acts.append(f"Follow-up: field-verify and enrol {int(row['high_unassisted'])} unassisted high-priority farmers")
    else:
        acts.append("Follow-up: monitor; no unassisted high-priority farmers")
    return " | ".join(acts)


# ----------------------------------------------------------------------------
# SIDEBAR: DATA SOURCE + FILTERS
# ----------------------------------------------------------------------------
st.sidebar.title("🌾 Farmer Profiling DSS")
upload = st.sidebar.file_uploader("Upload your real CSV (optional)", type="csv")
st.sidebar.caption("Required columns: " + ", ".join(REQUIRED))

raw = load_data(upload.getvalue() if upload else None)
bad = [c for c in REQUIRED if c not in raw.columns]
if bad:
    st.error(f"Your CSV is missing required columns: {bad}")
    st.stop()
if upload is None:
    st.sidebar.info("Using SYNTHETIC demo data (not real records).")

df = preprocess(raw[REQUIRED])
if len(df) < 40:
    st.error("Not enough rows after cleaning (need at least 40).")
    st.stop()

st.sidebar.header("Filters")
f_brgy = st.sidebar.multiselect("Barangay", sorted(df["barangay"].unique()))
f_age = st.sidebar.multiselect("Age group", [a for a in AGE_ORDER if a in set(df["age_group"])])
f_crop = st.sidebar.multiselect("Crop type", sorted(df["crop_type"].unique()))
f_ten = st.sidebar.multiselect("Land tenure", sorted(df["land_tenure"].unique()))
f_asst = st.sidebar.multiselect("Assistance type", sorted(df["assistance_type"].unique()))
st.sidebar.caption("Empty filter = all values. Models are trained on all cleaned records.")

dff = df.copy()
for col, sel in [("barangay", f_brgy), ("age_group", f_age), ("crop_type", f_crop),
                 ("land_tenure", f_ten), ("assistance_type", f_asst)]:
    if sel:
        dff = dff[dff[col].isin(sel)]
if dff.empty:
    st.warning("No records match the selected filters.")
    st.stop()

res = train_models(df)
best = res["metrics"].sort_values("Accuracy", ascending=False).iloc[0]
km = run_kmeans(df)
bprio = barangay_priority(dff)
bprio["recommended_action"] = bprio.apply(lambda r: recommend(r, dff), axis=1)

# ----------------------------------------------------------------------------
# HEADER + KPI CARDS
# ----------------------------------------------------------------------------
st.title("Farmer Profiling & Agricultural Assistance Analysis - Bunawan, Agusan del Sur")
st.caption("Data mining-based decision support for the Municipal Agriculture Office (MAO)")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total farmers", f"{len(dff):,}")
k2.metric("% assisted", f"{dff['assisted'].mean() * 100:.1f}%")
k3.metric("High-priority farmers", f"{int((dff['priority_level'] == 'High').sum()):,}")
k4.metric(f"Best model accuracy ({best['Model']})", f"{best['Accuracy'] * 100:.1f}%")

tabs = st.tabs(["1 Data Exploration", "2 Data Mining Analysis", "3 Interactive Visualization",
                "4 Interpretation & Insights", "5 Decision Support", "6 Reporting",
                "7 Capstone Deliverables"])

# ----------------------------------------------------------------------------
# TAB 1: DATA EXPLORATION
# ----------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Dataset overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (raw)", len(raw))
    c2.metric("Rows used", len(df))
    c3.metric("Barangays", df["barangay"].nunique())
    c4.metric("Columns", len(REQUIRED))
    st.dataframe(dff.drop(columns=["age_rank", "tenure_score"]).head(20), hide_index=True)
    st.subheader("Summary statistics")
    st.dataframe(dff[["farm_size_ha", "years_farming", "assistance_count", "priority_points"]].describe().T.round(2))

    st.subheader("Distributions")
    a, b = st.columns(2)
    with a:
        show(px.histogram(dff, x="farm_size_ha", nbins=30, title="Farm size (ha)"))
        show(px.histogram(dff, x="age_group", category_orders={"age_group": AGE_ORDER}, color="sex",
                          title="Farmers by age group and sex"))
        show(px.histogram(dff, x="land_tenure", color="land_tenure", title="Land tenure"))
    with b:
        show(px.histogram(dff, x="years_farming", nbins=25, title="Years of farming"))
        show(px.histogram(dff, x="crop_type", color="crop_type", title="Crop type"))
        show(px.histogram(dff, x="priority_level", color="priority_level", color_discrete_map=PRIORITY_COLORS,
                          category_orders={"priority_level": LEVELS}, title="Priority level (rule-based)"))

    st.subheader("Missing-value analysis (raw data, before imputation)")
    mr = missing_report(raw[REQUIRED])
    a, b = st.columns([1, 2])
    with a:
        table(mr)
    with b:
        show(px.bar(mr, x="column", y="percent", title="% missing per column"))
    st.caption("assistance_year is blank by design when assistance_type = none, so those blanks are not counted. "
               "Handling: numeric -> median (farm size by barangay, years by age group); categorical -> most "
               "frequent value; 'none' assistance forces count 0.")

# ----------------------------------------------------------------------------
# TAB 2: DATA MINING ANALYSIS
# ----------------------------------------------------------------------------
with tabs[1]:
    with st.expander("How priority_level is defined (rule-based points, 0-8)", expanded=True):
        st.markdown(
            "- **Farm size**: <= 1 ha = 2 pts; 1-2 ha = 1 pt\n"
            "- **Land tenure**: Tenant = 2 pts; Lessee = 1 pt; Owner = 0\n"
            "- **Assistance received**: none = 3 pts; one time = 1 pt; 2+ = 0\n"
            "- **Age 60+**: 1 pt\n\n"
            "**High** = 6+ points, **Medium** = 3-5, **Low** = 0-2. Example: small farm + tenant + no assistance "
            "= 2+2+3 = 7 -> High Priority.")
    st.subheader("Classification: predicting priority_level")
    st.caption(f"80/20 stratified split (train={res['split'][0]}, test={res['split'][1]}), random_state=42. "
               "Weighted Precision / Recall / F1.")
    st.warning("priority_level is computed from the same attributes the models receive, so high accuracy mostly shows "
               "that the models can rediscover the rules (useful for validating and explaining them). It is NOT "
               "proof of prediction of an independent outcome. With real data, use MAO-validated priority labels if available.")
    table(res["metrics"])
    mm = res["metrics"].melt(id_vars="Model", var_name="Metric", value_name="Score")
    show(px.bar(mm, x="Metric", y="Score", color="Model", barmode="group", range_y=[0, 1]))

    pick = st.radio("Show details for", list(res["cm"]), horizontal=True)
    a, b = st.columns(2)
    with a:
        cm = pd.DataFrame(res["cm"][pick], index=LEVELS, columns=LEVELS)
        show(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                       labels=dict(x="Predicted", y="Actual", color="Count"), title=f"Confusion matrix - {pick}"))
    with b:
        imp = res["importance"][pick].sort_values("importance")
        show(px.bar(imp, x="importance", y="feature", orientation="h", title=f"Feature importance - {pick}"))

    st.subheader("Decision Tree rules (max depth 4)")
    st.code(res["rules"], language="text")
    st.caption("Read top-down: each line is a yes/no test; the 'class' at the end is the predicted priority level.")

    st.divider()
    st.subheader("Clustering: K-Means on farmer profiles")
    st.caption("Features: age, farm size, years farming, assistance count, tenure, crop type (one-hot) - all standardized. "
               "k = highest Silhouette Score (Elbow curve shown as supporting evidence).")
    a, b = st.columns(2)
    with a:
        show(px.line(x=km["ks"], y=km["inertia"], markers=True, labels=dict(x="k", y="Inertia (WCSS)"),
                     title="Elbow Method"))
    with b:
        f2 = px.line(x=km["ks"], y=km["sil"], markers=True, labels=dict(x="k", y="Silhouette score"),
                     title="Silhouette Score")
        f2.add_vline(x=km["best_k"], line_dash="dash", line_color="red")
        show(f2)
    st.success(f"Selected k = {km['best_k']}  |  Most underserved group: **{km['worst']}**")
    st.markdown("**Cluster profiles**")
    table(km["prof"])
    show(px.scatter(km["data"], x="pc1", y="pc2", color="cluster_label",
                    title="Farmer clusters (2-D PCA view)", labels=dict(pc1="Component 1", pc2="Component 2")))

# ----------------------------------------------------------------------------
# TAB 3: INTERACTIVE VISUALIZATION
# ----------------------------------------------------------------------------
with tabs[2]:
    cnt = dff.groupby(["barangay", "assistance_type"]).size().reset_index(name="farmers")
    show(px.bar(cnt, x="barangay", y="farmers", color="assistance_type", barmode="stack",
                title="Assistance by barangay and type (None = unassisted)"))
    a, b = st.columns(2)
    with a:
        jit = dff.assign(count_jitter=dff["assistance_count"] + np.random.default_rng(1).uniform(-0.15, 0.15, len(dff)))
        show(px.scatter(jit, x="farm_size_ha", y="count_jitter", color="land_tenure",
                        hover_data=["barangay", "crop_type", "assistance_type"],
                        title="Farm size vs assistance count (slightly jittered)",
                        labels=dict(count_jitter="assistance_count")))
        yr = dff[dff["assisted"] == 1].groupby(["assistance_year", "assistance_type"]).size().reset_index(name="farmers")
        show(px.bar(yr, x="assistance_year", y="farmers", color="assistance_type",
                    title="Assistance given per year"))
    with b:
        show(px.box(dff, x="assistance_type", y="farm_size_ha", color="assistance_type",
                    title="Farm size by assistance type"))
        un = dff.groupby(["crop_type", "land_tenure"])["assisted"].mean().mul(100).round(1).reset_index()
        show(px.density_heatmap(un, x="land_tenure", y="crop_type", z="assisted", text_auto=True,
                                color_continuous_scale="Greens", histfunc="avg",
                                title="% assisted by crop and tenure"))

    st.subheader("Drill-down by barangay")
    sel = st.selectbox("Choose a barangay", sorted(dff["barangay"].unique()))
    d = dff[dff["barangay"] == sel]
    x1, x2, x3 = st.columns(3)
    with x1:
        show(px.pie(d, names="crop_type", title=f"{sel}: crops"))
    with x2:
        show(px.histogram(d, x="age_group", color="assistance_type", category_orders={"age_group": AGE_ORDER},
                          title=f"{sel}: assistance by age group"))
    with x3:
        show(px.histogram(d, x="land_tenure", color="priority_level", color_discrete_map=PRIORITY_COLORS,
                          title=f"{sel}: priority by tenure"))
    st.dataframe(d.drop(columns=["age_rank", "tenure_score"]).sort_values("priority_points", ascending=False),
                 hide_index=True)

# ----------------------------------------------------------------------------
# TAB 4: INTERPRETATION & INSIGHTS
# ----------------------------------------------------------------------------
insights = []
ten = dff.groupby("land_tenure")["assisted"].mean().mul(100)
if {"Owner", "Tenant"} <= set(ten.index):
    insights.append(f"Tenure gap: {ten['Owner']:.0f}% of owners received assistance versus {ten['Tenant']:.0f}% of tenants.")
sz = dff.groupby("size_class")["assisted"].mean().mul(100)
if len(sz) > 1:
    insights.append("Farm-size gap: " + ", ".join(f"{k} = {v:.0f}% assisted" for k, v in sz.items()) + ".")
bp = bprio.iloc[0]
insights.append(f"Most underserved barangay in the current selection: **{bp['barangay']}** "
                f"({bp['pct_assisted']:.0f}% assisted, {bp['pct_high']:.0f}% of farmers are high priority).")
high_un = int(((dff["priority_level"] == "High") & (dff["assisted"] == 0)).sum())
insights.append(f"{high_un} high-priority farmers have received no assistance at all.")
insights.append(f"K-Means found {km['best_k']} farmer profiles. The most underserved is {km['worst']}: "
                f"typically {km['prof'].iloc[0]['top_crop'].lower()} farmers, mostly age {km['prof'].iloc[0]['top_age_group']}, "
                f"averaging {km['prof'].iloc[0]['avg_farm_ha']:.1f} ha and {km['prof'].iloc[0]['avg_assist']:.1f} assistance record(s).")
topf = res["importance"][best["Model"]].iloc[0]
insights.append(f"{best['Model']} reached {best['Accuracy'] * 100:.1f}% accuracy; its top factor is "
                f"'{topf['feature']}' - consistent with the rule definition of priority.")
type_counts = dff[dff["assisted"] == 1]["assistance_type"].value_counts()
if len(type_counts):
    insights.append(f"Most common assistance: {type_counts.index[0]} ({type_counts.iloc[0]} farmers); least common: "
                    f"{type_counts.index[-1]} ({type_counts.iloc[-1]}).")

with tabs[3]:
    st.subheader("What the patterns mean (plain language)")
    for t in insights:
        st.markdown(f"- {t}")
    st.info("Insights are computed from the data currently loaded. With synthetic data they only demonstrate the method; "
            "re-read them after loading real MAO records. Associations are not proof of cause.")
    with st.expander("How to read the model outputs"):
        st.markdown("- **Accuracy**: share of test farmers given the correct priority level.\n"
                    "- **Precision / Recall / F1**: quality per class, averaged (weighted).\n"
                    "- **Confusion matrix**: rows = actual, columns = predicted.\n"
                    "- **Feature importance**: which attributes drive the decisions.\n"
                    "- **Clusters**: groups of farmers with similar profiles; the one with the highest average priority "
                    "points is labelled most underserved.")

# ----------------------------------------------------------------------------
# TAB 5: DECISION SUPPORT
# ----------------------------------------------------------------------------
with tabs[4]:
    st.subheader("Priority barangays")
    st.caption("Underserved index (0-100) = 50% share of high-priority farmers + 30% share unassisted + 20% low average "
               "assistance. Relative to the selected data.")
    table(bprio[["rank", "barangay", "tier", "underserved_index", "farmers", "pct_assisted", "pct_high",
                 "high_priority", "high_unassisted"]].round(1))
    show(px.bar(bprio, x="barangay", y="underserved_index", color="tier", title="Underserved index by barangay"))

    st.subheader("Priority farmer groups (high priority only)")
    hp = dff[dff["priority_level"] == "High"]
    if hp.empty:
        st.info("No high-priority farmers in the current selection.")
    else:
        grp = (hp.groupby(["land_tenure", "size_class", "crop_type"])
               .agg(farmers=("record_no", "size"), unassisted=("assisted", lambda s: int((s == 0).sum())))
               .reset_index().sort_values("farmers", ascending=False).head(10))
        table(grp)

    st.subheader("Recommended assistance and follow-up actions")
    table(bprio[["rank", "barangay", "recommended_action"]])

    st.subheader("Assistance allocation planner")
    slots = st.number_input("Assistance packages available in the next round", min_value=0, value=100, step=10)
    w = bprio["high_unassisted"] + 0.001
    plan = bprio[["barangay", "high_unassisted"]].copy()
    plan["suggested_packages"] = (slots * w / w.sum()).round(0).astype(int)
    table(plan)
    st.caption("Packages are shared in proportion to unassisted high-priority farmers. Adjust with MAO field knowledge.")

    st.subheader("Follow-up lists")
    last_year = dff["assistance_year"].max()
    stale = dff[(dff["assisted"] == 1) & (dff["assistance_year"] <= last_year - 3)] if pd.notna(last_year) else dff.iloc[0:0]
    c1, c2 = st.columns(2)
    c1.metric("High priority, never assisted", high_un)
    c2.metric("Last assisted 3+ years ago", len(stale))
    todo = dff[(dff["priority_level"] == "High") & (dff["assisted"] == 0)][
        ["record_no", "barangay", "age_group", "sex", "crop_type", "land_tenure", "farm_size_ha", "priority_points"]]
    st.download_button("⬇ Download follow-up list (CSV)", todo.to_csv(index=False).encode(),
                       "followup_high_priority_unassisted.csv", "text/csv")

# ----------------------------------------------------------------------------
# TAB 6: REPORTING
# ----------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Download reports")
    summary = bprio[["rank", "barangay", "tier", "underserved_index", "farmers", "pct_assisted", "pct_high",
                     "high_unassisted", "recommended_action"]].round(2)
    lines = ["# Bunawan Farmer Profiling and Assistance Report", "",
             f"Farmers analysed: {len(dff)} (of {len(df)} cleaned records)",
             f"Assisted: {dff['assisted'].mean() * 100:.1f}%",
             f"High-priority farmers: {int((dff['priority_level'] == 'High').sum())}",
             "", "## Model performance (80/20 split)", df_to_md(res["metrics"]),
             "", "Note: priority_level is rule-based from the model inputs, so accuracy mainly reflects rule recovery.",
             "", "## Key insights"] + [f"- {t.replace('**', '')}" for t in insights]
    lines += ["", f"## Farmer clusters (k={km['best_k']})", df_to_md(km["prof"]),
              "", "## Priority barangays", df_to_md(summary[["rank", "barangay", "tier", "underserved_index",
                                                              "pct_assisted", "high_unassisted"]]),
              "", "## Recommended actions"] + [f"- {r.barangay}: {r.recommended_action}" for r in summary.itertuples()]
    if upload is None:
        lines += ["", "NOTE: generated from SYNTHETIC demo data."]
    report_md = "\n".join(lines)

    a, b, c = st.columns(3)
    a.download_button("⬇ Barangay summary (CSV)", summary.to_csv(index=False).encode(),
                      "bunawan_barangay_summary.csv", "text/csv")
    b.download_button("⬇ Filtered data (CSV)", dff.drop(columns=["age_rank", "tenure_score"]).to_csv(index=False).encode(),
                      "bunawan_filtered_farmers.csv", "text/csv")
    c.download_button("⬇ Full report (Markdown)", report_md.encode(), "bunawan_farmer_report.md", "text/markdown")
    with st.expander("Preview report"):
        st.markdown(report_md)

# ----------------------------------------------------------------------------
# TAB 7: CAPSTONE DELIVERABLES
# ----------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Capstone deliverables checklist")
    table(pd.DataFrame({
        "Deliverable": ["Research title proposal", "Problem justification", "Dataset feasibility",
                        "Related literature", "Methodology", "System design",
                        "Expected decision-support outputs", "Research presentation"],
        "Where covered": ["Section 1 below", "Section 2 below", "Section 3 below + Tab 1",
                          "Section 4 below (fill in)", "Section 5 below + Tab 2",
                          "Section 6 below + whole dashboard", "Section 7 below + Tabs 4-5", "Section 8 below"]}))

    with st.expander("1. Research title proposal (three titles, domains, beneficiaries)", expanded=True):
        table(pd.DataFrame({
            "Proposed title": [
                "Data Mining-Based Analysis of Flood Vulnerability, Fertilizer Usage, and Rice Yield Prediction in Bunawan",
                "Development of a Data Mining-Based Farmer Profiling and Agricultural Assistance Analysis System in Bunawan, Agusan del Sur",
                "Development of a Data Mining-Based Agricultural Post-Harvest Loss Prediction and Storage Monitoring System in Bunawan, Agusan del Sur"],
            "Domain": ["Agriculture + disaster risk", "Agriculture / social services", "Agriculture / post-harvest"],
            "Beneficiaries": ["Municipal Agriculture Office, MDRRMO, rice farmers",
                              "Municipal Agriculture Office, farmers, farmers' associations, LGU",
                              "Farmers, cooperatives, Municipal Agriculture Office"]}))
        st.caption("This dashboard implements Title 2.")

    with st.expander("2. Problem justification"):
        st.markdown(
            "The Municipal Agriculture Office keeps farmer records and assistance records as separate lists. "
            "Officers cannot easily see (1) which farmers or barangays are underserved, (2) which types of farmers share "
            "similar needs, and (3) where the next round of assistance should go first. This study profiles farmers "
            "with data mining so assistance can be targeted and fairly distributed.")

    with st.expander("3. Dataset feasibility (source, sample records, attributes, access plan)"):
        st.markdown("**Planned source:** MAO farmer registry (e.g., RSBSA-based records) and assistance distribution logs.")
        table(pd.DataFrame({"Attribute": REQUIRED,
                            "Type": ["Categorical", "Ordinal", "Categorical", "Numeric", "Categorical", "Categorical",
                                     "Numeric", "Categorical", "Numeric (year)", "Numeric (count)"]}))
        st.markdown("**Sample records** (current data)")
        st.dataframe(raw[REQUIRED].head(5), hide_index=True)
        st.markdown(
            "**Access plan:** (1) request letter / data-sharing agreement with the MAO; (2) request an anonymised "
            "extract - **remove names, contact details and ID numbers before sharing**; (3) comply with the Data "
            "Privacy Act and the school's ethics process; (4) validate coding of assistance types with MAO staff; "
            "(5) use the synthetic CSV only for testing until real data arrives.")

    with st.expander("4. Related literature (to complete)"):
        st.markdown(
            "Add 8-15 peer-reviewed or official sources (APA 7). Suggested search topics:\n"
            "- clustering / segmentation of farmers (K-Means) for targeting agricultural services\n"
            "- decision tree and random forest classification for beneficiary targeting\n"
            "- agricultural extension and subsidy distribution equity in the Philippines\n"
            "- farmer registry systems (RSBSA) and LGU agricultural information systems\n\n"
            "Existing systems to compare: RSBSA / DA farmer registry, LGU manual beneficiary lists. "
            "Verify every citation yourself before submitting.")

    with st.expander("5. Methodology (data mining techniques and evaluation metrics)"):
        table(pd.DataFrame({
            "Step": ["Preprocessing", "Priority labelling", "Classification", "Clustering", "Evaluation"],
            "Technique": ["Median/mode imputation; one-hot + ordinal encoding; scaling for K-Means",
                          "Transparent point rules (farm size, tenure, assistance, age)",
                          "Decision Tree (with rules) and Random Forest, 80/20 stratified split",
                          "K-Means on farmer profiles; k via Elbow + Silhouette",
                          "Accuracy, Precision, Recall, F1, confusion matrix, feature importance, silhouette score"]}))

    with st.expander("6. System design (wireframe, modules, architecture)"):
        st.graphviz_chart("""
        digraph G { rankdir=LR; node [shape=box, style=rounded];
          "MAO farmer registry" -> "Anonymised CSV";
          "MAO assistance logs" -> "Anonymised CSV";
          "Anonymised CSV" -> "Preprocessing";
          "Preprocessing" -> "Data mining (DT, RF, K-Means)";
          "Data mining (DT, RF, K-Means)" -> "Streamlit + Plotly dashboard";
          "Streamlit + Plotly dashboard" -> "MAO officers / LGU"; }
        """)
        table(pd.DataFrame({
            "Module": ["Upload & filters", "Data exploration", "Data mining analysis", "Interactive visualization",
                       "Interpretation & insights", "Decision support", "Reporting"],
            "Purpose": ["Load CSV; filter by barangay, age, crop, tenure, assistance", "Overview, stats, missing values",
                        "Models, rules, clusters", "Charts and drill-down", "Plain-language findings",
                        "Priority barangays/groups, actions, follow-up lists", "CSV and report downloads"]}))
        st.code("""+--------------------------------------------------------------+
| SIDEBAR: upload CSV | barangay | age | crop | tenure | assistance|
+--------------------------------------------------------------+
| KPI: total farmers | % assisted | high priority | accuracy     |
+--------------------------------------------------------------+
| TABS: Explore | Mining | Visualize | Insights | Decide | Report|
+--------------------------------------------------------------+
| RECOMMENDATION PANEL (top barangays + actions)               |
+--------------------------------------------------------------+""", language="text")

    with st.expander("7. Expected decision-support outputs"):
        table(pd.DataFrame({
            "Decision / intervention / policy": ["Which barangays receive the next assistance round first",
                                                 "Which farmer groups (tenure, size, crop) to target",
                                                 "Which assistance package fits each crop group",
                                                 "Which farmers need verification and follow-up"],
            "Supported by": ["Underserved index and tiers", "Farmer clusters + priority groups",
                             "Crop-based package recommendations", "Follow-up list (unassisted, high priority)"]}))

    with st.expander("8. Research presentation (oral defense)"):
        st.markdown(
            "**Suggested flow (10-12 min):** problem -> objectives -> dataset and privacy -> methodology -> live demo "
            "(KPIs, mining tab, decision tab) -> insights -> limitations -> recommendations.\n\n"
            "**Likely panel questions:** How are priority rules justified? Why is accuracy so high (label comes from the "
            "features)? How was k chosen? How do you protect farmer privacy? How will MAO update the data? "
            "What are the limits of synthetic data?")

# ----------------------------------------------------------------------------
# RECOMMENDATION PANEL (bottom)
# ----------------------------------------------------------------------------
st.divider()
st.subheader("📌 Recommendation panel")
top = bprio.head(3)
cols = st.columns(len(top))
for col, (_, r) in zip(cols, top.iterrows()):
    with col:
        st.markdown(f"**#{int(r['rank'])} {r['barangay']}**  \n{r['tier']} - index {r['underserved_index']:.0f}")
        st.write(r["recommended_action"])
