"""Step 1: Exploratory Data Analysis (EDA) for ApacheJIT (apachejit_total.csv).
Run:
    uv run python src/01_eda.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend so charts save cleanly in scripts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = Path("dataset/apachejit_total.csv")
FIG_DIR = Path("outputs/figures")

# The 12 commit-time features matching our JIT defect prediction goal
SIZE_AND_SPREAD_FEATURES = ["la", "ld", "nf", "nd", "ns", "ent"]
FILE_HISTORY_FEATURES = ["ndev", "age", "nuc"]
AUTHOR_EXP_FEATURES = ["aexp", "arexp", "asexp"]
CORE_FEATURES = SIZE_AND_SPREAD_FEATURES + FILE_HISTORY_FEATURES + AUTHOR_EXP_FEATURES

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)

plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fafafa",
        "axes.edgecolor": "#cccccc",
        "grid.color": "#e5e7eb",
        "grid.linestyle": "--",
        "font.size": 10,
    }
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load raw CSV and add UTC timestamp columns derived from author_date."""
    df = pd.read_csv(path)
    df["dt_utc"] = pd.to_datetime(df["author_date"], unit="s", utc=True)
    df["utc_year"] = df["dt_utc"].dt.year
    return df


# ---------------------------------------------------------------------------
# Terminal summaries
# ---------------------------------------------------------------------------
def print_schema_and_integrity(df: pd.DataFrame) -> None:
    raw_cols = [c for c in df.columns if c not in ("dt_utc", "utc_year")]
    print("=" * 72)
    print("1. SCHEMA, INTEGRITY & TARGET BALANCE")
    print("=" * 72)
    print(f"Rows: {len(df):,} | Raw columns: {len(raw_cols)}")
    print(f"Memory usage (raw): {df[raw_cols].memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print(f"Exact duplicate rows: {df[raw_cols].duplicated().sum()}")
    print(f"Duplicate commit_id:  {df['commit_id'].duplicated().sum()}")

    print("\nColumns:")
    for col in raw_cols:
        n_null = int(df[col].isna().sum())
        n_uniq = int(df[col].nunique(dropna=True))
        print(f"  {col:<14} dtype={str(df[col].dtype):<10} nulls={n_null:<5} nunique={n_uniq}")

    print("\nTarget (buggy) balance:")
    for val, cnt in df["buggy"].value_counts().items():
        print(f"  buggy={str(val):<5}  {cnt:>7,} ({cnt / len(df) * 100:>5.2f}%)")

    print("\nBug-fix flag (fix) balance:")
    for val, cnt in df["fix"].value_counts().items():
        print(f"  fix={str(val):<5}    {cnt:>7,} ({cnt / len(df) * 100:>5.2f}%)")


def print_numeric_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 72)
    print("2. NUMERIC FEATURE DISTRIBUTIONS (12 CORE FEATURES)")
    print("=" * 72)
    desc = df[CORE_FEATURES].describe(percentiles=[0.25, 0.50, 0.75, 0.95, 0.99]).T
    desc["zeros_pct"] = (df[CORE_FEATURES] == 0).mean() * 100
    desc["negatives"] = (df[CORE_FEATURES] < 0).sum()
    desc["skew"] = df[CORE_FEATURES].skew()
    cols = ["mean", "std", "min", "50%", "95%", "99%", "max", "zeros_pct", "negatives", "skew"]
    print(desc[cols].round(2).to_string())


def print_project_and_year_breakdowns(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n" + "=" * 72)
    print("3. PROJECT & TEMPORAL BREAKDOWNS")
    print("=" * 72)

    proj = (
        df.groupby("project")
        .agg(
            commits=("commit_id", "count"),
            buggy_cnt=("buggy", "sum"),
            buggy_pct=("buggy", lambda s: s.mean() * 100),
            fix_pct=("fix", lambda s: s.mean() * 100),
            min_year=("utc_year", "min"),
            max_year=("utc_year", "max"),
            med_la=("la", "median"),
            med_nf=("nf", "median"),
            med_aexp=("aexp", "median"),
        )
        .sort_values("commits", ascending=False)
    )
    proj["share_pct"] = proj["commits"] / len(df) * 100
    print("\nBy project:")
    print(proj.round(2).to_string())

    yr = df.groupby("utc_year").agg(
        commits=("commit_id", "count"),
        buggy_cnt=("buggy", "sum"),
        buggy_pct=("buggy", lambda s: s.mean() * 100),
        fix_pct=("fix", lambda s: s.mean() * 100),
        n_projects=("project", "nunique"),
    )
    print("\nBy UTC author_date year:")
    print(yr.round(2).to_string())

    print("\nCrosstab: fix vs buggy")
    print(pd.crosstab(df["fix"], df["buggy"], margins=True).to_string())
    fix_rate = df.groupby("fix")["buggy"].agg(
        count="count", buggy_cnt="sum", buggy_pct=lambda s: s.mean() * 100
    )
    print("\nBuggy rate by fix flag:")
    print(fix_rate.round(2).to_string())

    return proj, yr


def print_correlations_and_signal(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n" + "=" * 72)
    print("4. CORRELATIONS, MULTICOLLINEARITY & UNIVARIATE SIGNAL")
    print("=" * 72)

    corr_cols = CORE_FEATURES + ["fix", "utc_year", "buggy"]
    spearman = df[corr_cols].astype(float).corr(method="spearman")

    print("\nSpearman correlation with buggy (sorted by |rho|):")
    target_corr = spearman[["buggy", "fix"]].drop("buggy")
    target_corr = target_corr.reindex(target_corr["buggy"].abs().sort_values(ascending=False).index)
    print(target_corr.round(4).to_string())

    print("\nStrongly correlated feature pairs (|Spearman rho| >= 0.50):")
    pairs = []
    fcols = CORE_FEATURES + ["utc_year"]
    for i in range(len(fcols)):
        for j in range(i + 1, len(fcols)):
            r = spearman.loc[fcols[i], fcols[j]]
            if abs(r) >= 0.50:
                pairs.append((fcols[i], fcols[j], r))
    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    for a, b, r in pairs:
        print(f"  {a:<10} <-> {b:<10}  rho={r:+.4f}")

    # Buggy vs clean medians and single-feature ROC-AUC
    y = df["buggy"].astype(int)
    clean_med = df.loc[~df["buggy"], CORE_FEATURES].median()
    buggy_med = df.loc[df["buggy"], CORE_FEATURES].median()
    signal = pd.DataFrame(
        {
            "clean_med": clean_med,
            "buggy_med": buggy_med,
            "med_ratio": buggy_med / clean_med.replace(0, np.nan),
            "auc": [roc_auc_score(y, df[col]) for col in CORE_FEATURES],
        }
    ).sort_values("auc", ascending=False)

    print("\nUnivariate predictive signal (buggy vs clean):")
    print(signal.round(3).to_string())

    return spearman, signal


def print_anomaly_audit(df: pd.DataFrame) -> None:
    print("\n" + "=" * 72)
    print("5. DATA QUALITY & ANOMALY AUDIT")
    print("=" * 72)

    checks = [
        ("la == 0 and ld == 0", ((df["la"] == 0) & (df["ld"] == 0)).sum()),
        ("la + ld >= 10,000", ((df["la"] + df["ld"]) >= 10_000).sum()),
        ("nf == 100 (cap)", (df["nf"] == 100).sum()),
        ("nd > nf", (df["nd"] > df["nf"]).sum()),
        ("ns > nd", (df["ns"] > df["nd"]).sum()),
        ("ns > nf", (df["ns"] > df["nf"]).sum()),
        ("ent == 0 and nf == 1", ((df["ent"] == 0) & (df["nf"] == 1)).sum()),
        ("ent == 0 and nf > 1", ((df["ent"] == 0) & (df["nf"] > 1)).sum()),
        ("arexp > aexp", (df["arexp"] > df["aexp"] + 1e-6).sum()),
        ("asexp > aexp", (df["asexp"] > df["aexp"] + 1e-6).sum()),
        ("year != UTC author_date year", (df["year"] != df["utc_year"]).sum()),
        ("Duplicate (project, author_date)", df.duplicated(subset=["project", "author_date"]).sum()),
    ]
    for label, count in checks:
        print(f"  {label:<34} {count:>7,}")

    print(f"\n  Max (la + ld): {(df['la'] + df['ld']).max():,}")
    print(f"  Max nf:        {df['nf'].max()}")
    print(f"  Date range:    {df['dt_utc'].min()}  ->  {df['dt_utc'].max()}")
    print(f"  Sorted by author_date globally? {df['author_date'].is_monotonic_increasing}")

    # Year mismatch breakdown
    diff = (df["year"] - df["utc_year"]).value_counts().sort_index().to_dict()
    print(f"  (year - utc_year) counts: {diff}")

    # Hadoop family inspection
    print("\nHadoop family check:")
    for proj_name in ["apache/hadoop", "apache/hadoop-hdfs", "apache/hadoop-mapreduce"]:
        sub = df[df["project"] == proj_name]
        print(
            f"  {proj_name:<24} n={len(sub):>6,}  "
            f"buggy={sub['buggy'].mean() * 100:>5.2f}%  "
            f"fix={sub['fix'].mean() * 100:>5.2f}%  "
            f"({sub['dt_utc'].min().date()} -> {sub['dt_utc'].max().date()})"
        )

    # Late-year right-censoring check (2019 monthly)
    print("\n2019 monthly buggy rate (SZZ labeling-lag check):")
    sub19 = df[df["utc_year"] == 2019].copy()
    sub19["ym"] = sub19["dt_utc"].dt.strftime("%Y-%m")
    monthly = sub19.groupby("ym")["buggy"].agg(
        commits="count", buggy_pct=lambda s: s.mean() * 100
    )
    print(monthly.round(2).to_string())


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def plot_project_and_year(proj: pd.DataFrame, yr: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    p_plot = proj.sort_values("commits", ascending=True)
    y_pos = np.arange(len(p_plot))
    axes[0].barh(y_pos, p_plot["commits"], color="#4f46e5", alpha=0.85, label="Total commits")
    axes[0].barh(y_pos, p_plot["buggy_cnt"], color="#e11d48", alpha=0.90, label="Buggy commits")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([p.replace("apache/", "") for p in p_plot.index], fontsize=9)
    axes[0].set_xlabel("Number of commits")
    axes[0].set_title("Commits & Buggy Rate by Project", fontweight="bold")
    axes[0].grid(axis="x", zorder=0)
    axes[0].set_axisbelow(True)
    axes[0].legend(loc="lower right", fontsize=8.5)
    for i, (tot, pct) in enumerate(zip(p_plot["commits"], p_plot["buggy_pct"])):
        axes[0].text(tot + 300, i, f"{pct:.1f}%", va="center", fontsize=8, color="#374151")
    axes[0].set_xlim(0, p_plot["commits"].max() * 1.15)

    ax2 = axes[1]
    ax2.bar(yr.index, yr["commits"], color="#6366f1", alpha=0.35, label="Commit count")
    ax2.set_xlabel("UTC Author Year")
    ax2.set_ylabel("Commits", color="#4338ca")
    ax2.tick_params(axis="y", labelcolor="#4338ca")
    ax2.set_title("Commits & Buggy Rate by Year (2003-2019)", fontweight="bold")
    ax2.grid(axis="y", zorder=0)
    ax2.set_axisbelow(True)

    ax2r = ax2.twinx()
    ax2r.plot(yr.index, yr["buggy_pct"], color="#e11d48", marker="o", linewidth=2.2, label="Buggy %")
    ax2r.set_ylabel("Buggy rate (%)", color="#be123c")
    ax2r.tick_params(axis="y", labelcolor="#be123c")
    ax2r.set_ylim(0, yr["buggy_pct"].max() * 1.25)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_raw_vs_log_distributions(df: pd.DataFrame, out_path: Path) -> None:
    """Compare raw vs log1p distributions to illustrate skewness for Logistic Regression."""
    fig, axes = plt.subplots(4, 6, figsize=(16, 10))
    for i, col in enumerate(CORE_FEATURES):
        row = i // 3
        c_raw = (i % 3) * 2
        c_log = c_raw + 1

        vals = df[col].to_numpy()
        ax_raw = axes[row, c_raw]
        ax_raw.hist(vals, bins=40, color="#6366f1", alpha=0.85)
        ax_raw.set_title(f"{col} (raw, skew={df[col].skew():.1f})", fontsize=9, fontweight="bold")
        ax_raw.tick_params(labelsize=7)
        ax_raw.grid(axis="y", alpha=0.5)

        ax_log = axes[row, c_log]
        ax_log.hist(np.log1p(vals), bins=40, color="#10b981", alpha=0.85)
        ax_log.set_title(
            f"log1p({col}) (skew={pd.Series(np.log1p(vals)).skew():.1f})",
            fontsize=9,
            fontweight="bold",
        )
        ax_log.tick_params(labelsize=7)
        ax_log.grid(axis="y", alpha=0.5)

    fig.suptitle(
        "Raw vs log1p-Transformed Feature Distributions (12 Core Features)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_spearman_heatmap(spearman: pd.DataFrame, out_path: Path) -> None:
    hm = spearman.values
    labels = list(spearman.columns)

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    im = ax.imshow(hm, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)

    for i in range(len(labels)):
        for j in range(len(labels)):
            val = hm[i, j]
            text_color = "white" if abs(val) > 0.55 else "#1f2937"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color=text_color)

    fig.colorbar(im, ax=ax, shrink=0.82, label="Spearman rho")
    ax.set_title("Spearman Rank Correlation Matrix (Features, fix, utc_year, buggy)", fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_feature_signal(signal: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    s_plot = signal.sort_values("auc", ascending=True)
    auc_colors = ["#e11d48" if a >= 0.5 else "#2563eb" for a in s_plot["auc"]]
    axes[0].barh(s_plot.index, s_plot["auc"], color=auc_colors, alpha=0.85)
    axes[0].axvline(0.5, color="#111827", linestyle="--", linewidth=1)
    axes[0].set_xlim(0.34, 0.81)
    axes[0].set_xlabel("Univariate ROC-AUC (predicting buggy)")
    axes[0].set_title("Single-Feature Predictive Power (ROC-AUC)", fontweight="bold")
    axes[0].grid(axis="x")
    for i, v in enumerate(s_plot["auc"]):
        offset = 0.005 if v >= 0.5 else -0.005
        ha = "left" if v >= 0.5 else "right"
        text_color = "#111827" if v >= 0.5 else "#ffffff"
        axes[0].text(v + offset, i, f"{v:.3f}", va="center", ha=ha, fontsize=8.5, color=text_color)

    ratios = s_plot["med_ratio"].fillna(1.0)
    r_colors = ["#e11d48" if r >= 1.0 else "#2563eb" for r in ratios]
    axes[1].barh(ratios.index, ratios.values, color=r_colors, alpha=0.85)
    axes[1].axvline(1.0, color="#111827", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Median Ratio (Buggy / Clean)")
    axes[1].set_title("Feature Magnitude Ratio: Buggy vs Clean Commits", fontweight="bold")
    axes[1].grid(axis="x")
    for i, v in enumerate(ratios.values):
        axes[1].text(v + 0.06, i, f"{v:.2f}x", va="center", fontsize=8.5)
    axes[1].set_xlim(0, ratios.max() * 1.18)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    print_schema_and_integrity(df)
    print_numeric_summary(df)
    proj, yr = print_project_and_year_breakdowns(df)
    spearman, signal = print_correlations_and_signal(df)
    print_anomaly_audit(df)

    plot_project_and_year(proj, yr, FIG_DIR / "01_project_and_year.png")
    plot_raw_vs_log_distributions(df, FIG_DIR / "02_feature_distributions.png")
    plot_spearman_heatmap(spearman, FIG_DIR / "03_spearman_heatmap.png")
    plot_feature_signal(signal, FIG_DIR / "04_feature_signal.png")

    print("\n" + "=" * 72)
    print(f"Saved 4 figures to {FIG_DIR.resolve()}")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  - {p.name}")
    print("=" * 72)


if __name__ == "__main__":
    main()
