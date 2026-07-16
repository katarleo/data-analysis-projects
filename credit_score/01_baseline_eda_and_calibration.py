# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: kate_notebook-main
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Credit Score Classification - Baseline EDA and Model Calibration
#
# **Dataset:** [parisrohan/credit-score-classification](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) (Kaggle, CC0)
#
# **Task:** predict `Credit_Score` (Poor / Standard / Good) from ~27 bank-record features.
#
# **What this notebook does:**
# 1. Raw data overview and a data-quality audit (this dataset is deliberately dirty).
# 2. An evidence-based cleaning pipeline that exploits the panel structure (12,500 customers x 8 monthly snapshots).
# 3. Visual EDA: distributions, class separation, categorical mixes, correlations.
# 4. Baseline models (majority class, logistic regression, random forest) with a customer-level split to avoid leakage.
# 5. Probability calibration analysis: reliability curves, Brier scores, isotonic recalibration.
#
# The companion `research_plan.md` turns the findings into a research roadmap.

# %%
print(10)

# %%
import os
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

RANDOM_STATE = 42
pd.options.display.max_columns = 40
pd.options.display.width = 160
warnings.filterwarnings("ignore", category=FutureWarning)

# FAST=1 runs the whole pipeline on a customer subsample with a small forest -
# used as a sub-minute smoke test before the full run.
FAST = os.environ.get("FAST", "0") == "1"

# %% [markdown]
# ## Visual system
#
# One fixed color assignment used across the whole notebook, so a class or series
# never changes identity between charts:
#
# - **Class colors** (risk-semantic, CVD-validated as a set): Poor = red, Standard = amber, Good = green.
#   Amber is low-contrast on white, so classes are always named in text as well (never color-alone).
# - **Series colors** for non-class series come from a fixed categorical order (blue, aqua, ...).
# - **Sequential** = single blue ramp, **diverging** = blue <-> red with a neutral gray midpoint.

# %%
CLASS_ORDER = ["Poor", "Standard", "Good"]
CLASS_COLORS = {"Poor": "#e34948", "Standard": "#eda100", "Good": "#008300"}
# text color that survives on top of each class fill
CLASS_LABEL_INK = {"Poor": "#ffffff", "Standard": "#0b0b0b", "Good": "#ffffff"}

SERIES = ["#2a78d6", "#1baf7a", "#eda100", "#4a3aa7", "#e87ba4", "#eb6834"]  # fixed order, never cycled

INK = "#0b0b0b"        # primary text
INK_2 = "#52514e"      # secondary text
MUTED = "#898781"      # axis labels / ticks
GRID = "#e1e0d9"       # hairline gridlines
BASELINE = "#c3c2b7"   # axis spines
SURFACE = "#ffffff"

SEQ_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)
DIV_CMAP = LinearSegmentedColormap.from_list("div_blue_red", ["#104281", "#2a78d6", "#f0efec", "#e34948", "#8f2423"])

sns.set_theme(style="ticks")
mpl.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "figure.dpi": 110,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": BASELINE,
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.labelsize": 10,
    "axes.labelcolor": INK_2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "font.size": 10,
})


def xgrid(ax):
    """Bars drawn horizontally want vertical hairlines instead."""
    ax.grid(False)
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def class_legend(ax_or_fig, **kwargs):
    handles = [Patch(facecolor=CLASS_COLORS[c], label=c) for c in CLASS_ORDER]
    ax_or_fig.legend(handles=handles, **kwargs)

# %% [markdown]
# ## 1. Load the data

# %%
df_raw = pd.read_csv("data/train.csv", low_memory=False)

if FAST:
    keep = pd.Series(df_raw["Customer_ID"].unique()).sample(1500, random_state=RANDOM_STATE)
    df_raw = df_raw[df_raw["Customer_ID"].isin(keep)].reset_index(drop=True)
    print("FAST mode: subsampled to", df_raw.shape)

print(f"rows: {len(df_raw):,}   columns: {df_raw.shape[1]}")
df_raw.head(3)

# %% [markdown]
# ### Panel structure: 8 monthly snapshots per customer
#
# The 100k rows are **not** independent: every customer appears 8 times (January-August).
# Static attributes (age, income, number of cards, ...) repeat across a customer's rows,
# and corrupted values are injected into individual rows. Two consequences drive the
# whole notebook:
#
# 1. **Cleaning**: within a customer, the majority of the 8 values are correct, so
#    per-customer medians/modes are a reliable repair signal.
# 2. **Evaluation**: train/test splits must keep all rows of a customer on one side,
#    otherwise the model memorizes customers instead of learning credit patterns.

# %%
rows_per_customer = df_raw.groupby("Customer_ID").size()
print("customers:", df_raw["Customer_ID"].nunique())
print("rows per customer:", rows_per_customer.unique())

demo_cols = ["Customer_ID", "Month", "Age", "Annual_Income", "Num_of_Loan",
             "Credit_Mix", "Payment_Behaviour", "Credit_History_Age", "Credit_Score"]
demo_customer = df_raw.loc[df_raw["Age"].eq("-500").groupby(df_raw["Customer_ID"]).transform("any"), "Customer_ID"]
demo_id = demo_customer.iloc[0] if len(demo_customer) else df_raw["Customer_ID"].iloc[0]
df_raw.loc[df_raw["Customer_ID"] == demo_id, demo_cols]

# %% [markdown]
# One customer's 8 rows already show the corruption pattern: a stray `-500`/`8698`-style age,
# `_`-suffixed numbers, `!@9#%8` payment behaviour, `_` credit mix - all sitting next to
# perfectly valid values of the same fields in adjacent months.

# %% [markdown]
# ## 2. Data-quality audit
#
# Half of the columns arrive as strings because garbage tokens are mixed into numeric fields.
# Before cleaning anything we quantify every failure mode.

# %%
na_pct = df_raw.isna().mean().mul(100).sort_values(ascending=False)
na_pct = na_pct[na_pct > 0]

fig, ax = plt.subplots(figsize=(8, 3.2))
ax.barh(na_pct.index[::-1], na_pct.values[::-1], color=SERIES[0], edgecolor=SURFACE, linewidth=0.8)
for y, v in enumerate(na_pct.values[::-1]):
    ax.text(v + 0.25, y, f"{v:.1f}%", va="center", fontsize=9, color=INK_2)
xgrid(ax)
ax.set_xlim(0, na_pct.max() * 1.18)
ax.set_xlabel("share of rows missing")
ax.set_title("Explicit missingness is moderate and concentrated in 8 columns")
plt.tight_layout()
plt.show()

# %%
SENTINELS = {
    "Occupation": "_______",
    "Credit_Mix": "_",
    "Payment_Behaviour": "!@9#%8",
    "SSN": "#F%$D@*&8",
}
UNDERSCORE_NUMERIC = [
    "Age", "Annual_Income", "Num_of_Loan", "Num_of_Delayed_Payment",
    "Changed_Credit_Limit", "Outstanding_Debt", "Amount_invested_monthly", "Monthly_Balance",
]

audit = []
for col, tok in SENTINELS.items():
    n = df_raw[col].eq(tok).sum()
    audit.append((col, f"sentinel '{tok}'", n))
for col in UNDERSCORE_NUMERIC:
    s = df_raw[col].astype("string")
    n_underscore = s.str.contains("_", regex=False).fillna(False).sum()
    n_negative = pd.to_numeric(s.str.strip("_"), errors="coerce").lt(0).sum()
    audit.append((col, "trailing/wrapping underscores", n_underscore))
    if col in ("Age", "Num_of_Loan", "Num_of_Delayed_Payment"):
        audit.append((col, "negative values", n_negative))

audit = pd.DataFrame(audit, columns=["column", "failure mode", "n_rows"])
audit["pct"] = audit["n_rows"].div(len(df_raw)).mul(100).round(2)
audit = audit[audit["n_rows"] > 0].sort_values("n_rows", ascending=False).reset_index(drop=True)
audit

# %%
fig, ax = plt.subplots(figsize=(8.5, 4.6))
labels = audit["column"] + "  (" + audit["failure mode"] + ")"
ax.barh(labels[::-1], audit["pct"][::-1], color=SERIES[0], edgecolor=SURFACE, linewidth=0.8)
for y, v in enumerate(audit["pct"][::-1]):
    ax.text(v + 0.12, y, f"{v:.1f}%", va="center", fontsize=8.5, color=INK_2)
xgrid(ax)
ax.set_xlim(0, audit["pct"].max() * 1.15)
ax.set_xlabel("share of rows affected")
ax.set_title("Corruption audit: garbage tokens and impossible values per column")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Out-of-range values: let the quantiles show the cliff
#
# Several count-like columns contain absurd magnitudes in a small share of rows.
# The gap between p99 and the maximum motivates the bounds used below - values beyond
# the cliff are treated as corruption, not as outliers.

# %%
def numeric_view(s):
    if not pd.api.types.is_numeric_dtype(s):
        s = s.str.strip().str.strip("_").replace("", pd.NA)
    return pd.to_numeric(s, errors="coerce")

SUSPECT_COLS = ["Age", "Annual_Income", "Num_Bank_Accounts", "Num_Credit_Card", "Interest_Rate",
                "Num_of_Loan", "Num_of_Delayed_Payment", "Num_Credit_Inquiries",
                "Total_EMI_per_month", "Monthly_Balance"]

q = {c: numeric_view(df_raw[c]).quantile([0.5, 0.99, 0.999, 1.0]) for c in SUSPECT_COLS}
quantile_table = pd.DataFrame(q).T
quantile_table.columns = ["p50", "p99", "p99.9", "max"]
quantile_table.round(1)

# %% [markdown]
# ## 3. Cleaning pipeline
#
# Strategy, in order:
#
# 1. **Coerce** underscore-wrapped numbers to floats; map sentinel tokens to missing.
# 2. **Mask impossible values** using bounds placed far beyond p99.9 (see table above),
#    so only the corruption cliff is removed.
# 3. **Repair static columns** (age, income, accounts, cards, interest rate, loans) with the
#    per-customer **median** - within 8 rows the corrupted minority cannot move the median.
# 4. **Repair time-varying columns** by filling masked/missing entries with the per-customer median.
# 5. **Repair categorical sentinels** with the per-customer **mode**.
# 6. Parse `Credit_History_Age` ("22 Years and 1 Months" -> months) and **interpolate** it
#    along each customer's monthly timeline.
#
# No global imputation happens here - residual missingness is left for the model
# pipeline's imputer, which is fit on the training split only.

# %%
MONTH_ORDER = ["January", "February", "March", "April", "May", "June", "July", "August"]

BOUNDS = {
    "Age": (14, 100),
    "Num_Bank_Accounts": (0, 20),
    "Num_Credit_Card": (0, 20),
    "Interest_Rate": (0, 40),
    "Num_of_Loan": (0, 12),
    "Num_of_Delayed_Payment": (0, 40),
    "Num_Credit_Inquiries": (0, 25),
    "Total_EMI_per_month": (0, 5000),
    "Monthly_Balance": (-1e6, 1e6),
}
STATIC_NUMERIC = ["Age", "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts",
                  "Num_Credit_Card", "Interest_Rate", "Num_of_Loan"]
VARYING_NUMERIC = ["Num_of_Delayed_Payment", "Changed_Credit_Limit", "Num_Credit_Inquiries",
                   "Outstanding_Debt", "Delay_from_due_date", "Credit_Utilization_Ratio",
                   "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance"]
CATEGORICAL_REPAIR = ["Occupation", "Credit_Mix", "Payment_Behaviour"]


def clean_credit_data(raw):
    df = raw.copy()
    df["Month_Num"] = df["Month"].map({m: i + 1 for i, m in enumerate(MONTH_ORDER)})
    df = df.sort_values(["Customer_ID", "Month_Num"], kind="stable").reset_index(drop=True)
    by_cust = lambda col: df.groupby("Customer_ID")[col]

    # 1. numeric coercion + sentinel masking
    for col in STATIC_NUMERIC + VARYING_NUMERIC:
        df[col] = numeric_view(df[col])
    # '__10000__' is a wrapped placeholder, not a real investment amount
    df.loc[df["Amount_invested_monthly"].eq(10000), "Amount_invested_monthly"] = np.nan
    for col, tok in SENTINELS.items():
        df[col] = df[col].replace(tok, pd.NA)

    # 2. mask the corruption cliff
    for col, (lo, hi) in BOUNDS.items():
        df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan

    # 3./4. panel-based numeric repair
    for col in STATIC_NUMERIC:
        df[col] = by_cust(col).transform("median")
    for col in VARYING_NUMERIC:
        df[col] = df[col].fillna(by_cust(col).transform("median"))

    # 5. categorical repair with the customer's modal value
    def mode_or_na(s):
        m = s.mode()
        return m.iat[0] if len(m) else pd.NA
    for col in CATEGORICAL_REPAIR:
        df[col] = df[col].fillna(by_cust(col).transform(mode_or_na))

    # 6. credit history age -> months, linear along each customer's timeline
    parts = df["Credit_History_Age"].str.extract(r"(\d+) Years and (\d+) Months")
    df["Credit_History_Age_Months"] = parts[0].astype(float) * 12 + parts[1].astype(float)
    df["Credit_History_Age_Months"] = by_cust("Credit_History_Age_Months").transform(
        lambda s: s.interpolate(limit_direction="both")
    )

    # loan-type flags from the comma-separated Type_of_Loan field
    tol = df["Type_of_Loan"].fillna("")
    for t in ["Auto Loan", "Credit-Builder Loan", "Personal Loan", "Home Equity Loan",
              "Mortgage Loan", "Student Loan", "Debt Consolidation Loan", "Payday Loan"]:
        df["Loan_" + t.replace(" ", "_").replace("-", "_")] = tol.str.contains(t, regex=False).astype(int)

    # affordability ratios
    df["Debt_to_Income"] = df["Outstanding_Debt"] / df["Annual_Income"].clip(lower=1)
    df["EMI_Share_of_Salary"] = df["Total_EMI_per_month"] / df["Monthly_Inhand_Salary"].clip(lower=1)
    df["Invest_Share_of_Salary"] = df["Amount_invested_monthly"] / df["Monthly_Inhand_Salary"].clip(lower=1)
    return df


clean = clean_credit_data(df_raw)
print("cleaned shape:", clean.shape)

# %% [markdown]
# ### Did it work? Before/after on the worst offender, and residual missingness

# %%
age_raw = numeric_view(df_raw["Age"])
fig, axes = plt.subplots(1, 2, figsize=(10, 3.1))
axes[0].hist(age_raw, bins=60, color=SERIES[0], edgecolor=SURFACE, linewidth=0.4)
axes[0].set_title("Age, raw: values up to 8,698 and down to -500")
axes[0].set_yscale("log")
axes[0].set_ylabel("rows (log scale)")
axes[1].hist(clean["Age"], bins=np.arange(13.5, 60.5, 1), color=SERIES[1], edgecolor=SURFACE, linewidth=0.4)
axes[1].set_title("Age, cleaned: repaired from each customer's panel")
for ax in axes:
    ax.set_xlabel("Age")
plt.tight_layout()
plt.show()

# %%
post = pd.DataFrame({
    "residual NaN %": clean[STATIC_NUMERIC + VARYING_NUMERIC + ["Credit_History_Age_Months"]]
        .isna().mean().mul(100).round(2),
    "min": clean[STATIC_NUMERIC + VARYING_NUMERIC + ["Credit_History_Age_Months"]].min().round(1),
    "p99": clean[STATIC_NUMERIC + VARYING_NUMERIC + ["Credit_History_Age_Months"]].quantile(0.99).round(1),
    "max": clean[STATIC_NUMERIC + VARYING_NUMERIC + ["Credit_History_Age_Months"]].max().round(1),
})
post.sort_values("residual NaN %", ascending=False)

# %% [markdown]
# All numeric ranges are physically plausible after repair, and **not a single missing
# value remains** in the numeric block - every gap was recoverable from the customer's
# own panel. The model pipeline still carries an imputer as a guard for genuinely
# unseen data (e.g. the Kaggle test file).

# %% [markdown]
# ## 4. Target: three imbalanced, *ordered* classes

# %%
counts = clean["Credit_Score"].value_counts().reindex(CLASS_ORDER)
fig, ax = plt.subplots(figsize=(6.6, 3))
bars = ax.bar(counts.index, counts.values, width=0.62,
              color=[CLASS_COLORS[c] for c in counts.index], edgecolor=SURFACE, linewidth=1.2)
for rect, v in zip(bars, counts.values):
    ax.text(rect.get_x() + rect.get_width() / 2, v + len(clean) * 0.008,
            f"{v:,}\n({v / len(clean):.0%})", ha="center", va="bottom", fontsize=9.5, color=INK_2)
ax.set_ylim(0, counts.max() * 1.22)
ax.set_ylabel("rows")
ax.set_title("Standard dominates; Good is the rarest class")
plt.tight_layout()
plt.show()

# %%
by_month = pd.crosstab(clean["Month"], clean["Credit_Score"], normalize="index").reindex(MONTH_ORDER)[CLASS_ORDER]
fig, ax = plt.subplots(figsize=(8.2, 3.4))
left = np.zeros(len(by_month))
for cls in CLASS_ORDER:
    vals = by_month[cls].values
    ax.barh(by_month.index[::-1], vals[::-1], left=left[::-1], color=CLASS_COLORS[cls],
            edgecolor=SURFACE, linewidth=1.2)
    for y, (v, l) in enumerate(zip(vals[::-1], left[::-1])):
        if v > 0.07:
            ax.text(l + v / 2, y, f"{v:.0%}", ha="center", va="center",
                    fontsize=8.5, color=CLASS_LABEL_INK[cls])
    left += vals
ax.set_xlim(0, 1)
ax.grid(False)
ax.set_xticks([])
class_legend(ax, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=3)
ax.set_title("Class mix is stable across the 8 months", pad=14)
plt.tight_layout()
plt.show()

# %% [markdown]
# The mix barely moves month to month, so months can be pooled for a baseline model.
# Note the classes are **ordinal** (Poor < Standard < Good) - baseline models below ignore
# this, which is one of the improvement levers in the research plan.

# %% [markdown]
# ## 5. Univariate distributions after cleaning
#
# Heavy-tailed money columns use log-scaled bins; count-like columns get integer bins.

# %%
HIST_COLS = ["Age", "Annual_Income", "Monthly_Inhand_Salary", "Num_Bank_Accounts",
             "Num_Credit_Card", "Interest_Rate", "Num_of_Loan", "Delay_from_due_date",
             "Num_of_Delayed_Payment", "Changed_Credit_Limit", "Num_Credit_Inquiries",
             "Outstanding_Debt", "Credit_Utilization_Ratio", "Credit_History_Age_Months",
             "Total_EMI_per_month", "Amount_invested_monthly", "Monthly_Balance",
             "Debt_to_Income", "EMI_Share_of_Salary", "Invest_Share_of_Salary"]
LOG_X = {"Annual_Income", "Monthly_Inhand_Salary", "Total_EMI_per_month", "Amount_invested_monthly"}
CLIP_P99 = {"Debt_to_Income", "EMI_Share_of_Salary", "Invest_Share_of_Salary"}

fig, axes = plt.subplots(5, 4, figsize=(13, 13.5))
for ax, col in zip(axes.ravel(), HIST_COLS):
    s = clean[col].dropna()
    if col in CLIP_P99:
        s = s.clip(upper=s.quantile(0.99))
    if col in LOG_X:
        pos = s[s > 0]
        bins = np.geomspace(pos.min(), pos.max(), 40)
        ax.hist(pos, bins=bins, color=SERIES[0], edgecolor=SURFACE, linewidth=0.3)
        ax.set_xscale("log")
    elif s.nunique() <= 25:
        lo, hi = int(s.min()), int(s.max())
        ax.hist(s, bins=np.arange(lo, hi + 2) - 0.5, color=SERIES[0], edgecolor=SURFACE, linewidth=0.5)
    else:
        ax.hist(s, bins=40, color=SERIES[0], edgecolor=SURFACE, linewidth=0.3)
    ax.set_title(col, fontsize=9.5, loc="left")
    ax.tick_params(labelsize=8)
fig.suptitle("Cleaned numeric features (log x on money columns; engineered ratios clipped at p99)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
plt.tight_layout(rect=(0, 0, 1, 0.98))
plt.show()

# %% [markdown]
# Takeaways:
#
# - Count features (`Num_Bank_Accounts`, `Num_Credit_Card`, `Num_of_Loan`, `Interest_Rate`)
#   live on small integer ranges - the population is retail customers with 0-11 products.
# - Money columns are right-skewed even after cleaning; models that assume symmetry
#   (or distance-based methods) will want log transforms.
# - `Credit_History_Age_Months` is broad and smooth - a promising continuous signal.
# - The engineered ratios concentrate near 0 with long tails (shown clipped at their 99th
#   percentile) - winsorizing them is advisable for modeling as well.

# %% [markdown]
# ## 6. How well do numeric features separate the classes?

# %%
VS_TARGET = ["Interest_Rate", "Delay_from_due_date", "Num_of_Delayed_Payment",
             "Outstanding_Debt", "Credit_History_Age_Months", "Num_Credit_Inquiries",
             "Credit_Utilization_Ratio", "Changed_Credit_Limit"]

fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
for ax, col in zip(axes.ravel(), VS_TARGET):
    sns.violinplot(data=clean, x="Credit_Score", y=col, hue="Credit_Score",
                   order=CLASS_ORDER, hue_order=CLASS_ORDER, palette=CLASS_COLORS,
                   legend=False, cut=0, inner="quartile", linewidth=0.9, ax=ax)
    ax.set_title(col, fontsize=9.5, loc="left")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(labelsize=8)
fig.suptitle("Interest rate, delays, debt and inquiries fall sharply from Poor to Good",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
plt.tight_layout(rect=(0, 0, 1, 0.97))
plt.show()

# %% [markdown]
# Six of the eight panels shift monotonically along the Poor -> Standard -> Good order;
# the exceptions are `Credit_Utilization_Ratio` (essentially flat: class means 32.0 / 32.3 / 32.7)
# and `Changed_Credit_Limit` (Poor and Standard tie, Good sits lower). Monotone, threshold-like
# relations are exactly what tree ensembles exploit well.

# %%
fig, ax = plt.subplots(figsize=(8.6, 3.4))
sns.kdeplot(data=clean, x="Credit_History_Age_Months", hue="Credit_Score",
            hue_order=CLASS_ORDER, palette=CLASS_COLORS, common_norm=False,
            fill=True, alpha=0.14, linewidth=2, ax=ax)
ax.set_title("Credit history length is a clean separator: Good skews old, Poor skews young")
ax.set_xlabel("credit history age, months")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Categorical features vs the target

# %%
def stacked_share(ax, col, min_label=0.07, sort_by_poor=True):
    ct = pd.crosstab(clean[col], clean["Credit_Score"], normalize="index")[CLASS_ORDER]
    if sort_by_poor:
        ct = ct.sort_values("Poor")
    left = np.zeros(len(ct))
    for cls in CLASS_ORDER:
        vals = ct[cls].values
        ax.barh(ct.index.astype(str), vals, left=left, color=CLASS_COLORS[cls],
                edgecolor=SURFACE, linewidth=1.1)
        for y, (v, l) in enumerate(zip(vals, left)):
            if v > min_label:
                ax.text(l + v / 2, y, f"{v:.0%}", ha="center", va="center",
                        fontsize=8, color=CLASS_LABEL_INK[cls])
        left += vals
    ax.set_xlim(0, 1)
    ax.grid(False)
    ax.set_xticks([])
    ax.tick_params(labelsize=9)


fig, axes = plt.subplots(1, 3, figsize=(13, 2.9), width_ratios=[1, 1, 1.35])
for ax, col in zip(axes, ["Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour"]):
    stacked_share(ax, col)
    ax.set_title(col, fontsize=10.5)
class_legend(fig, loc="upper right", bbox_to_anchor=(0.99, 1.13), ncols=3)
fig.suptitle("Credit mix and minimum-payment flag carry strong signal; spending behaviour is mild",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=1.06)
plt.tight_layout()
plt.show()

# %%
fig, ax = plt.subplots(figsize=(9, 4.6))
stacked_share(ax, "Occupation")
class_legend(ax, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=3)
ax.set_title("Occupation is nearly uninformative", pad=14)
plt.tight_layout()
plt.show()

# %% [markdown]
# `Credit_Mix` and `Payment_of_Min_Amount` (with its odd `NM` = "not mentioned" level) split the
# classes sharply: a Bad mix means 60% Poor and only 1.5% Good, and paying just the minimum
# (`Yes`) nearly rules out Good. `Payment_Behaviour` orders cleanly along the spend/value
# gradient but with a much smaller spread (Poor share 22% -> 36%). Occupation is visibly
# flat - a candidate for dropping.

# %%
loan_flags = [c for c in clean.columns if c.startswith("Loan_")]
share_poor = {c.removeprefix("Loan_").replace("_", " "): clean.loc[clean[c] == 1, "Credit_Score"].eq("Poor").mean()
              for c in loan_flags}
share_poor = pd.Series(share_poor).sort_values()
base_rate = clean["Credit_Score"].eq("Poor").mean()

fig, ax = plt.subplots(figsize=(8.4, 3.6))
ax.hlines(share_poor.index, base_rate, share_poor.values, color=GRID, linewidth=1.6, zorder=1)
ax.scatter(share_poor.values, share_poor.index, s=52, color=CLASS_COLORS["Poor"], zorder=2)
ax.axvline(base_rate, color=MUTED, linewidth=1, linestyle="--")
ax.text(base_rate + 0.001, 6.5, f"dataset base rate {base_rate:.0%}", fontsize=8.5,
        color=MUTED, ha="left", va="center")
for y, (name, v) in enumerate(share_poor.items()):
    ax.text(v + 0.004, y, f"{v:.1%}", va="center", fontsize=8.5, color=INK_2)
xgrid(ax)
ax.set_xlabel("share of Poor among rows holding this loan type")
ax.set_title("Holding any loan type lifts the Poor share ~9pp above base rate; the type barely matters")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 8. Correlation structure

# %%
corr_df = clean[HIST_COLS].copy()
corr_df["target_ordinal"] = clean["Credit_Score"].map({c: i for i, c in enumerate(CLASS_ORDER)})
corr = corr_df.corr(method="spearman")

fig, ax = plt.subplots(figsize=(10.5, 9))
im = ax.imshow(corr.values, cmap=DIV_CMAP, vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=8)
ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
ax.grid(False)
for spine in ax.spines.values():
    spine.set_visible(False)
cb = fig.colorbar(im, ax=ax, shrink=0.7, label="Spearman correlation")
cb.outline.set_visible(False)
ax.set_title("Spearman correlations (last row/column: ordinal-encoded target)", pad=12)
plt.tight_layout()
plt.show()

# %%
target_corr = corr["target_ordinal"].drop("target_ordinal").sort_values()
fig, ax = plt.subplots(figsize=(8.6, 5.6))
colors = [SERIES[0] if v > 0 else "#e34948" for v in target_corr.values]
ax.barh(target_corr.index, target_corr.values, color=colors, edgecolor=SURFACE, linewidth=0.8)
for y, v in enumerate(target_corr.values):
    ax.text(v + (0.012 if v > 0 else -0.012), y, f"{v:+.2f}", va="center",
            ha="left" if v > 0 else "right", fontsize=8, color=INK_2)
ax.axvline(0, color=BASELINE, linewidth=1)
xgrid(ax)
ax.set_xlim(target_corr.min() - 0.12, target_corr.max() + 0.12)
ax.set_xlabel("Spearman correlation with target (Poor=0 -> Good=2)")
ax.set_title("Delinquency, price of credit and debt load push down; history length pushes up")
plt.tight_layout()
plt.show()

# %% [markdown]
# The delinquency block (`Delay_from_due_date`, `Num_of_Delayed_Payment`), the price/burden block
# (`Interest_Rate`, `Outstanding_Debt`, `Num_Credit_Inquiries`) and `Credit_History_Age_Months`
# dominate (|rho| in the 0.40-0.48 range). Income-related columns are far weaker (rho around +0.2) -
# consistent with real credit scoring, where behaviour beats income. The product-count features
# are strongly inter-correlated, so linear models will share weight across them.

# %%
plot_df = clean[["Outstanding_Debt", "Interest_Rate", "Credit_Score"]].dropna()
plot_df = plot_df.sample(min(9000, len(plot_df)), random_state=RANDOM_STATE)
fig, ax = plt.subplots(figsize=(8.6, 4.6))
for cls in CLASS_ORDER:
    d = plot_df[plot_df["Credit_Score"] == cls]
    ax.scatter(d["Outstanding_Debt"], d["Interest_Rate"], s=7, alpha=0.35,
               color=CLASS_COLORS[cls], label=cls, edgecolors="none")
leg = ax.legend(loc="lower right", markerscale=2.6)
for lh in leg.legend_handles:
    lh.set_alpha(1)
ax.set_xlabel("Outstanding_Debt")
ax.set_ylabel("Interest_Rate")
ax.set_title("Debt x interest-rate plane: Good confined to the low-debt, low-rate corner")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 9. Modeling setup: features, target, customer-level split
#
# **Leakage guard:** all 8 rows of a customer go to the same side of the split
# (`GroupShuffleSplit` on `Customer_ID`). Identity-like columns (`ID`, `Name`, `SSN`),
# the raw text loan list, and the raw `Credit_History_Age` string are excluded.

# %%
from sklearn.model_selection import GroupShuffleSplit

NUM_FEATURES = HIST_COLS + ["Month_Num"]
CAT_FEATURES = ["Occupation", "Credit_Mix", "Payment_of_Min_Amount", "Payment_Behaviour"]
FLAG_FEATURES = loan_flags
FEATURES = NUM_FEATURES + CAT_FEATURES + FLAG_FEATURES

X = clean[FEATURES]
y = clean["Credit_Score"]
groups = clean["Customer_ID"]

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
idx_train, idx_test = next(gss.split(X, y, groups))
X_train, X_test = X.iloc[idx_train], X.iloc[idx_test]
y_train, y_test = y.iloc[idx_train], y.iloc[idx_test]
groups_train = groups.iloc[idx_train]

split_check = pd.DataFrame({
    "train": y_train.value_counts(normalize=True).reindex(CLASS_ORDER),
    "test": y_test.value_counts(normalize=True).reindex(CLASS_ORDER),
}).round(3)
print(f"train rows: {len(X_train):,}   test rows: {len(X_test):,}")
print(f"customer overlap between splits: {len(set(groups_train) & set(groups.iloc[idx_test]))}")
split_check

# %% [markdown]
# ## 10. Baseline models
#
# Three baselines, deliberately simple:
#
# - **Majority class** - the floor every model must beat.
# - **Multinomial logistic regression** - linear benchmark on imputed + scaled numerics and one-hot categoricals.
# - **Random forest** - captures the non-linear thresholds visible in the violins, with near-zero tuning.

# %%
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, log_loss, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def preprocessor(scale):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM_FEATURES + FLAG_FEATURES),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CAT_FEATURES),
    ])


models = {
    "Majority class": Pipeline([("pre", preprocessor(False)),
                                ("clf", DummyClassifier(strategy="most_frequent"))]),
    "Logistic regression": Pipeline([("pre", preprocessor(True)),
                                     ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))]),
    "Random forest": Pipeline([("pre", preprocessor(False)),
                               ("clf", RandomForestClassifier(
                                   n_estimators=60 if FAST else 300, min_samples_leaf=4,
                                   n_jobs=-1, random_state=RANDOM_STATE))]),
}

rows = []
fitted = {}
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    proba = pipe.predict_proba(X_test)
    pred = pipe.predict(X_test)
    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "balanced_acc": balanced_accuracy_score(y_test, pred),
        "f1_macro": f1_score(y_test, pred, average="macro"),
        "log_loss": log_loss(y_test, proba, labels=pipe.classes_),
        "roc_auc_ovr": roc_auc_score(y_test, proba, multi_class="ovr",
                                     average="macro", labels=pipe.classes_),
    })
metrics = pd.DataFrame(rows).set_index("model").round(3)
metrics

# %%
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4))
for ax, name in zip(axes, ["Logistic regression", "Random forest"]):
    cm = confusion_matrix(y_test, fitted[name].predict(X_test), labels=CLASS_ORDER, normalize="true")
    ax.imshow(cm, cmap=SEQ_CMAP, vmin=0, vmax=1)
    ax.set_xticks(range(3), CLASS_ORDER)
    ax.set_yticks(range(3), CLASS_ORDER)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center", fontsize=11,
                    color="#ffffff" if cm[i, j] > 0.5 else INK)
    ax.set_title(name)
    ax.set_xlabel("predicted")
axes[0].set_ylabel("true")
fig.suptitle("Row-normalized confusion: most errors stay within one ordinal step",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()

# %%
best_name = metrics["f1_macro"].idxmax()
best = fitted[best_name]
proba_best = best.predict_proba(X_test)

fig, ax = plt.subplots(figsize=(6.4, 4.6))
for cls in CLASS_ORDER:
    j = list(best.classes_).index(cls)
    y_bin = (y_test == cls).astype(int)
    fpr, tpr, _ = roc_curve(y_bin, proba_best[:, j])
    auc = roc_auc_score(y_bin, proba_best[:, j])
    ax.plot(fpr, tpr, color=CLASS_COLORS[cls], linewidth=2, label=f"{cls}  (AUC {auc:.3f})")
ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
ax.legend(loc="lower right")
ax.set_xlabel("false positive rate")
ax.set_ylabel("true positive rate")
ax.set_title(f"One-vs-rest ROC - {best_name.lower()}")
plt.tight_layout()
plt.show()

# %%
rf = fitted["Random forest"]
feat_names = [n.split("__")[-1] for n in rf[:-1].get_feature_names_out()]
imp = pd.Series(rf[-1].feature_importances_, index=feat_names).nlargest(20)[::-1]

fig, ax = plt.subplots(figsize=(8.4, 5.6))
ax.barh(imp.index, imp.values, color=SERIES[0], edgecolor=SURFACE, linewidth=0.8)
xgrid(ax)
ax.set_xlabel("impurity importance (random forest)")
ax.set_title("Top 20 features: debt level, interest rate and credit mix lead")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 11. Probability calibration
#
# For credit decisions the *probabilities* matter, not just the argmax - pricing,
# cutoffs and expected-loss math all consume P(class). A model can rank well and still
# be miscalibrated. We check per-class reliability (one-vs-rest), then recalibrate the
# random forest with **isotonic regression** on a held-out calibration split
# (split again by customer, so no panel leakage into the calibrator).

# %%
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.frozen import FrozenEstimator
from sklearn.base import clone


def reliability(ax, y_true, proba, classes, cls, color, label, n_bins=10):
    j = list(classes).index(cls)
    y_bin = (y_true == cls).astype(int)
    frac_pos, mean_pred = calibration_curve(y_bin, proba[:, j], n_bins=n_bins, strategy="quantile")
    ax.plot(mean_pred, frac_pos, marker="o", markersize=4.5, linewidth=1.8, color=color, label=label)


fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))
for ax, cls in zip(axes, CLASS_ORDER):
    reliability(ax, y_test, fitted["Logistic regression"].predict_proba(X_test),
                fitted["Logistic regression"].classes_, cls, SERIES[0], "logistic regression")
    reliability(ax, y_test, fitted["Random forest"].predict_proba(X_test),
                fitted["Random forest"].classes_, cls, SERIES[1], "random forest")
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    ax.set_title(f"P({cls}) vs observed", fontsize=10.5)
    ax.set_xlabel("mean predicted probability")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
axes[0].set_ylabel("observed frequency")
axes[0].legend(loc="upper left")
fig.suptitle("Reliability before recalibration (test set, quantile bins)",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()

# %%
gss_cal = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=7)
idx_fit, idx_cal = next(gss_cal.split(X_train, y_train, groups_train))
X_fit, y_fit = X_train.iloc[idx_fit], y_train.iloc[idx_fit]
X_cal, y_cal = X_train.iloc[idx_cal], y_train.iloc[idx_cal]

rf_fit = clone(models["Random forest"]).fit(X_fit, y_fit)
rf_iso = CalibratedClassifierCV(FrozenEstimator(rf_fit), method="isotonic").fit(X_cal, y_cal)

proba_raw = rf_fit.predict_proba(X_test)
proba_iso = rf_iso.predict_proba(X_test)
print(f"fit rows: {len(X_fit):,}   calibration rows: {len(X_cal):,}   test rows: {len(X_test):,}")

# %%
fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))
for ax, cls in zip(axes, CLASS_ORDER):
    reliability(ax, y_test, proba_raw, rf_fit.classes_, cls, SERIES[0], "random forest, raw")
    reliability(ax, y_test, proba_iso, rf_iso.classes_, cls, SERIES[1], "isotonic-calibrated")
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    ax.set_title(f"P({cls}) vs observed", fontsize=10.5)
    ax.set_xlabel("mean predicted probability")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
axes[0].set_ylabel("observed frequency")
axes[0].legend(loc="upper left")
fig.suptitle("Isotonic recalibration nudges the already-decent forest closer to the diagonal",
             x=0.01, ha="left", fontsize=12.5, fontweight="bold")
plt.tight_layout()
plt.show()

# %%
from sklearn.metrics import brier_score_loss


def top_label_ece(y_true, proba, classes, n_bins=10):
    conf = proba.max(axis=1)
    pred = np.asarray(classes)[proba.argmax(axis=1)]
    correct = (pred == np.asarray(y_true)).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return ece


briers = {}
for label, proba, classes in [("raw", proba_raw, rf_fit.classes_), ("isotonic", proba_iso, rf_iso.classes_)]:
    briers[label] = {cls: brier_score_loss((y_test == cls).astype(int),
                                           proba[:, list(classes).index(cls)]) for cls in CLASS_ORDER}

cal_table = pd.DataFrame({
    "log_loss": [log_loss(y_test, proba_raw, labels=rf_fit.classes_),
                 log_loss(y_test, proba_iso, labels=rf_iso.classes_)],
    "top-label ECE": [top_label_ece(y_test, proba_raw, rf_fit.classes_),
                      top_label_ece(y_test, proba_iso, rf_iso.classes_)],
    "mean Brier": [np.mean(list(briers["raw"].values())), np.mean(list(briers["isotonic"].values()))],
    "accuracy": [accuracy_score(y_test, rf_fit.predict(X_test)),
                 accuracy_score(y_test, rf_iso.predict(X_test))],
}, index=["random forest, raw", "isotonic-calibrated"]).round(4)
cal_table

# %%
x = np.arange(3)
w = 0.36
fig, ax = plt.subplots(figsize=(7, 3.4))
b1 = ax.bar(x - w / 2, [briers["raw"][c] for c in CLASS_ORDER], w, label="raw",
            color=SERIES[0], edgecolor=SURFACE, linewidth=1)
b2 = ax.bar(x + w / 2, [briers["isotonic"][c] for c in CLASS_ORDER], w, label="isotonic",
            color=SERIES[1], edgecolor=SURFACE, linewidth=1)
for bars in (b1, b2):
    for rect in bars:
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.002,
                f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=8.5, color=INK_2)
ax.set_xticks(x, CLASS_ORDER)
ax.set_ylim(0, max(briers["raw"].values()) * 1.25)
ax.legend(loc="upper right")
ax.set_ylabel("Brier score (lower is better)")
ax.set_title("Per-class Brier score, before vs after isotonic calibration")
plt.tight_layout()
plt.show()

# %%
fig, ax = plt.subplots(figsize=(7.6, 3.2))
bins = np.linspace(1 / 3, 1, 33)
ax.hist(proba_raw.max(axis=1), bins=bins, histtype="step", linewidth=2,
        color=SERIES[0], label="raw", density=True)
ax.hist(proba_iso.max(axis=1), bins=bins, histtype="step", linewidth=2,
        color=SERIES[1], label="isotonic", density=True)
ax.legend(loc="upper left")
ax.set_xlabel("confidence of the predicted class")
ax.set_ylabel("density")
ax.set_title("Confidence profile: calibration reshapes how bold the forest is allowed to be")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 12. Conclusions
#
# **Data.** The dataset is a panel (12,500 customers x 8 months) with synthetic corruption
# injected row-wise. Per-customer medians/modes repair virtually all of it; residual
# missingness after repair is negligible. Any honest evaluation must split by customer -
# a row-wise split would leak the 7 sibling rows of every test customer into training.
#
# **Signal.** Delinquency (delays, delayed-payment counts), price/burden of credit
# (interest rate, outstanding debt, inquiries; Spearman |rho| 0.40-0.48) and credit-history
# length (+0.40) carry most of the signal; income sits around +0.2 and occupation is
# nearly flat (Poor share spans only ~4pp across professions). Feature-target relations
# are mostly monotone, so tree ensembles have the right inductive bias, and the ordinal
# class structure (Poor < Standard < Good) is currently unexploited.
#
# **Models** (customer-level 80/20 split, seed 42): majority floor 0.53 accuracy /
# 0.23 macro-F1; logistic regression 0.66 / 0.64 (OvR AUC 0.82); random forest
# 0.71 / 0.69 (OvR AUC 0.87). Confusion stays mostly within one ordinal step -
# Poor is mistaken for Good in under 7% of Poor rows, and Good for Poor in ~2%.
#
# **Calibration.** The raw forest is already close to honest (top-label ECE 0.024).
# Isotonic recalibration on a customer-held-out split still helps at full data size:
# ECE drops to 0.009 and log loss / Brier tick down with no accuracy cost. A caution
# from the FAST smoke run: on a 1,500-customer subsample the same isotonic step *hurts*
# (the calibrator overfits its 2,400-row split) - calibration needs data. The machinery
# matters more going forward: gradient-boosted models are typically less calibrated
# than bagged forests.
#
# Next steps live in [`research_plan.md`](research_plan.md).
