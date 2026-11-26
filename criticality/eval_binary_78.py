#!/usr/bin/env python
"""
eval_binary_cut78.py
Dedicated binary classification analysis for:
    3MS < 78 (Dementia, n = 35) vs. 3MS >= 78 (Non-Dementia, n = 258)
using the finalized cohort (min_epochs = 5, n = 293).

Reads:
    ~/pl1358-01/project_data/worksof/criticality/high0.5/final_model_ep5_cut78/participants_ep5_cut78.csv

Writes to the same folder:
    - binary_cut78_model.png  (300 DPI 3-panel publication figure)
    - binary_cut78_model.pdf  (vector format)
    - binary_cut78_summary.txt
    - binary_cut78_cv.csv
    - binary_cut78_odds_ratios.csv
    - binary_cut78_operating_points.csv

Usage:
    cd ~/pl1358-01/project_data/code
    uv run --frozen python eval_binary_cut78.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path("~/pl1358-01/project_data").expanduser()
DEFAULT_DIR = PROJECT / "worksof/criticality/high0.5/final_model_ep5_cut78"


def epoch_auc(pos, neg):
    n1, n0 = len(pos), len(neg)
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def corrected_resampled_ttest(diffs, n_splits=5):
    diffs = np.asarray(diffs, float)
    m = len(diffs)
    mean_d = float(np.mean(diffs))
    var_d = float(np.var(diffs, ddof=1))
    if var_d <= 1e-16:
        return mean_d, np.nan
    se = np.sqrt((1.0 / m + 1.0 / (n_splits - 1)) * var_d)
    t_stat = mean_d / se
    return mean_d, float(2 * stats.t.sf(abs(t_stat), df=m - 1))


def fit_binary_or(df, y_col, feature_specs):
    cols = [f[0] for f in feature_specs]
    sub = df[[y_col] + cols].dropna().copy()
    y = sub[y_col].to_numpy(float)
    X_raw = sub[cols].to_numpy(float)

    means = X_raw.mean(axis=0)
    sds = X_raw.std(axis=0, ddof=1)
    Z = (X_raw - means) / sds
    Z_design = np.column_stack([np.ones(len(Z)), Z])

    lr = LogisticRegression(C=1e9, max_iter=2000, solver="lbfgs").fit(Z, y)
    beta_std = np.concatenate([[lr.intercept_[0]], lr.coef_[0]])
    probs = lr.predict_proba(Z)[:, 1]
    W = probs * (1.0 - probs)
    cov_std = np.linalg.inv((Z_design.T * W) @ Z_design)
    se_std = np.sqrt(np.diag(cov_std))

    out = []
    for j, (col, unit_step, unit_label) in enumerate(feature_specs, start=1):
        b_s, se_s = beta_std[j], se_std[j]
        z_val = b_s / se_s
        p_val = float(2 * stats.norm.sf(abs(z_val)))
        scale_factor = unit_step / sds[j - 1]
        b_c = b_s * scale_factor
        se_c = se_s * abs(scale_factor)
        out.append({
            "feature": col,
            "std_OR": float(np.exp(b_s)),
            "std_OR_lo": float(np.exp(b_s - 1.96 * se_s)),
            "std_OR_hi": float(np.exp(b_s + 1.96 * se_s)),
            "clinical_step": unit_label,
            "clin_OR": float(np.exp(b_c)),
            "clin_OR_lo": float(np.exp(b_c - 1.96 * se_c)),
            "clin_OR_hi": float(np.exp(b_c + 1.96 * se_c)),
            "p_value": p_val,
        })
    return pd.DataFrame(out)


def evaluate_operating_points(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    spec = 1.0 - fpr
    youden = tpr + spec - 1.0

    idx_youden = int(np.argmax(youden))
    sens_cand = np.where(tpr >= 0.80)[0]
    idx_sens80 = int(sens_cand[np.argmax(spec[sens_cand])]) if len(sens_cand) else idx_youden
    spec_cand = np.where(spec >= 0.80)[0]
    idx_spec80 = int(spec_cand[np.argmax(tpr[spec_cand])]) if len(spec_cand) else idx_youden

    rows = []
    for name, idx in [
        ("Youden Optimal (max Sens+Spec-1)", idx_youden),
        ("High-Sensitivity Screen (Sens >= 80%)", idx_sens80),
        ("High-Specificity Rule-In (Spec >= 80%)", idx_spec80),
    ]:
        th = float(thresholds[idx])
        y_pred = (y_prob >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        se = tp / max(1, tp + fn)
        sp = tn / max(1, tn + fp)
        ppv = tp / max(1, tp + fp)
        npv = tn / max(1, tn + fn)
        rows.append({
            "operating_point": name,
            "prob_threshold": th,
            "sensitivity": float(se),
            "specificity": float(sp),
            "ppv": float(ppv),
            "npv": float(npv),
            "balanced_acc": float(0.5 * (se + sp)),
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ex = lambda s: Path(s).expanduser()
    ap.add_argument("--data-dir", type=ex, default=DEFAULT_DIR)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    in_csv = args.data_dir / "participants_ep5_cut78.csv"
    if not in_csv.exists():
        sys.exit(f"Could not find {in_csv}. Run generate_final_report.py first.")

    P = pd.read_csv(in_csv)
    req_cols = ["h_q+4__auc_N2", "frac_N3", "age"]
    comp = P[P["group"].notna() & P[req_cols].notna().all(axis=1)].copy()
    comp["y_lt78"] = (comp["teng"] < 78).astype(int)

    n_pos = int((comp["y_lt78"] == 1).sum())
    n_neg = int((comp["y_lt78"] == 0).sum())
    y = comp["y_lt78"].to_numpy()

    # 1. Univariate Metrics (< 78 vs >= 78)
    uni_rows = []
    for feat in req_cols:
        x1 = comp.loc[comp["y_lt78"] == 1, feat].to_numpy(float)
        x0 = comp.loc[comp["y_lt78"] == 0, feat].to_numpy(float)
        raw_u = epoch_auc(x1, x0)
        uni_rows.append({
            "feature": feat,
            "med_lt78": float(np.median(x1)),
            "med_ge78": float(np.median(x0)),
            "univariate_AUC": max(raw_u, 1.0 - raw_u),
            "p_value": float(stats.mannwhitneyu(x1, x0, alternative="two-sided").pvalue),
        })
    uni_df = pd.DataFrame(uni_rows)

    # 2. Repeated 5-Fold Stratified Binary CV
    rskf = RepeatedStratifiedKFold(n_splits=args.n_splits, n_repeats=args.n_repeats, random_state=args.seed)
    models = {
        "Age only": ["age"],
        "h_q+4(auc_N2) only": ["h_q+4__auc_N2"],
        "h_q+4(auc_N2) + age": ["h_q+4__auc_N2", "age"],
        "h_q+4(auc_N2) + frac_N3 + age": ["h_q+4__auc_N2", "frac_N3", "age"],
    }

    fpr_grid = np.linspace(0, 1, 101)
    roc_store = {}
    fold_aucs = {}
    oof_probs = {m: np.zeros(len(comp)) for m in models}
    oof_cnt = np.zeros(len(comp))

    for mname, cols in models.items():
        X = comp[cols].to_numpy(float)
        aucs, prs, tprs = [], [], []
        for tr, te in rskf.split(X, y):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))
            clf.fit(X[tr], y[tr])
            p = clf.predict_proba(X[te])[:, 1]
            aucs.append(roc_auc_score(y[te], p))
            prs.append(average_precision_score(y[te], p))
            fpr, tpr, _ = roc_curve(y[te], p)
            tprs.append(np.interp(fpr_grid, fpr, tpr))

            oof_probs[mname][te] += p
            if mname == "Age only":
                oof_cnt[te] += 1

        fold_aucs[mname] = np.array(aucs)
        roc_store[mname] = (np.mean(tprs, axis=0), np.std(tprs, axis=0), float(np.mean(aucs)), float(np.std(aucs)), float(np.mean(prs)))

    cv_rows = []
    for mname in models:
        mean_auc, sd_auc, mean_pr = roc_store[mname][2], roc_store[mname][3], roc_store[mname][4]
        oof_p = oof_probs[mname] / oof_cnt
        pooled_auc = float(roc_auc_score(y, oof_p))
        d_age, p_age = corrected_resampled_ttest(fold_aucs[mname] - fold_aucs["Age only"], args.n_splits)
        is_age = mname == "Age only"
        cv_rows.append({
            "model": mname,
            "Mean_Fold_AUC": mean_auc,
            "SD_Fold_AUC": sd_auc,
            "Pooled_OOF_AUC": pooled_auc,
            "Mean_PR_AUC": mean_pr,
            "Gain_over_Age": 0.0 if is_age else d_age,
            "p_vs_Age": np.nan if is_age else p_age,
        })
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(args.data_dir / "binary_cut78_cv.csv", index=False)

    comp["oof_prob_lt78"] = oof_probs["h_q+4(auc_N2) + frac_N3 + age"] / oof_cnt

    # 3. Exact Binary Odds Ratios & Operating Points
    feature_specs = [
        ("h_q+4__auc_N2", -0.05, "per -0.05 drop in N3-N2 AUC"),
        ("frac_N3", +0.05, "per +5% (+0.05) increase in N3 fraction"),
        ("age", +5.0, "per +5 years of age"),
    ]
    or_df = fit_binary_or(comp, "y_lt78", feature_specs)
    or_df.to_csv(args.data_dir / "binary_cut78_odds_ratios.csv", index=False)

    op_df = evaluate_operating_points(y, comp["oof_prob_lt78"].to_numpy())
    op_df.to_csv(args.data_dir / "binary_cut78_operating_points.csv", index=False)

    lines = [
        f"BINARY MODEL: 3MS < 78 (n = {n_pos}) vs. 3MS >= 78 (n = {n_neg}) | Total n = {len(comp)} (min_epochs = 5)",
        "",
        "=== 1. Repeated 5-Fold Stratified Binary CV Comparison ===",
        cv_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "=== 2. Univariate Discrimination (< 78 vs. >= 78) ===",
        uni_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "=== 3. Binary Multivariable Odds Ratios (3MS < 78 vs. >= 78) ===",
        or_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "=== 4. Out-of-Fold Classification Operating Points ===",
        op_df[[
            "operating_point", "prob_threshold", "sensitivity", "specificity",
            "ppv", "npv", "balanced_acc", "TP", "FP", "TN", "FN",
        ]].to_string(index=False, float_format=lambda x: f"{x:.4f}"),
    ]
    txt = "\n".join(lines)
    print(txt)
    (args.data_dir / "binary_cut78_summary.txt").write_text(txt + "\n")

    # ------------------------------------------------------------------------- 3-PANEL FIGURE
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.labelsize": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # PANEL A: Out-of-Fold ROC Curves (3MS < 78 vs >= 78)
    ax = axes[0]
    p_final = cv_df.loc[cv_df["model"] == "h_q+4(auc_N2) + frac_N3 + age", "p_vs_Age"].iloc[0]
    roc_specs = [
        ("Age only", "#888888", "--", "Age only"),
        ("h_q+4(auc_N2) only", "#0072B2", "-.", "h_q+4(auc_N2) only"),
        ("h_q+4(auc_N2) + frac_N3 + age", "#D55E00", "-", "h_q+4(auc_N2) + frac_N3 + age"),
    ]
    for mname, col, ls, lbl in roc_specs:
        mean_tpr, sd_tpr, mean_auc, _, _ = roc_store[mname]
        extra = f", p={p_final:.3f} vs age" if "frac_N3" in mname else ""
        ax.plot(fpr_grid, mean_tpr, color=col, ls=ls, lw=2.3, label=f"{lbl}\n(AUC = {mean_auc:.3f}{extra})")
        if "frac_N3" in mname:
            ax.fill_between(
                fpr_grid,
                np.clip(mean_tpr - sd_tpr, 0, 1),
                np.clip(mean_tpr + sd_tpr, 0, 1),
                color=col,
                alpha=0.14,
            )

    # Mark Youden and High-Sensitivity points on ROC
    youden_row = op_df.iloc[0]
    sens80_row = op_df.iloc[1]
    ax.scatter([1 - youden_row["specificity"]], [youden_row["sensitivity"]], color="#D55E00", edgecolor="black", s=65, zorder=6)
    ax.annotate(
        f"Youden (Se={youden_row['sensitivity']*100:.0f}%, Sp={youden_row['specificity']*100:.0f}%)",
        xy=(1 - youden_row["specificity"], youden_row["sensitivity"]),
        xytext=(0.36, 0.56),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
        fontsize=8.2,
    )
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("A. Binary OOF ROC (3MS < 78 vs. ≥ 78)", loc="left", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.0, frameon=False)

    # PANEL B: Out-of-Fold Predicted Risk Distribution by 3MS Group
    ax = axes[1]
    rng = np.random.default_rng(42)
    groups_bin = [
        ("3MS ≥ 88\n(Normal)", comp[comp["teng"] >= 88]["oof_prob_lt78"].to_numpy(), "#0072B2"),
        ("3MS 78–87\n(MCI)", comp[(comp["teng"] >= 78) & (comp["teng"] < 88)]["oof_prob_lt78"].to_numpy(), "#E69F00"),
        ("3MS < 78\n(Dementia)", comp[comp["teng"] < 78]["oof_prob_lt78"].to_numpy(), "#D55E00"),
    ]
    for idx, (glbl, vals, col) in enumerate(groups_bin):
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jitter, vals, color=col, alpha=0.45, s=22, edgecolors="none")
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax.plot([idx - 0.22, idx + 0.22], [med, med], color="black", lw=2.4, zorder=5)
        ax.errorbar([idx], [med], yerr=[[med - q25], [q75 - med]], color="black", lw=1.6, capsize=4, zorder=5)

    th_youden = float(youden_row["prob_threshold"])
    ax.axhline(th_youden, color="#D55E00", ls="--", lw=1.3, label=f"Youden cut-off ({th_youden:.2f})")
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{g[0]}\n(n={len(g[1])})" for g in groups_bin])
    ax.set_ylabel("Out-of-Fold Predicted P(3MS < 78)")
    ax.set_ylim(0.05, 0.95)
    ax.set_title("B. Predicted Dementia Risk Across 3MS Strata", loc="left", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.3, frameon=False)

    # PANEL C: Multivariable Odds Ratios (3MS < 78 vs >= 78)
    ax = axes[2]
    y_pos = np.arange(len(or_df))
    ax.errorbar(
        or_df["std_OR"], y_pos,
        xerr=[or_df["std_OR"] - or_df["std_OR_lo"], or_df["std_OR_hi"] - or_df["std_OR"]],
        fmt="o", color="#D55E00", ecolor="#D55E00", elinewidth=2.2, capsize=4, markersize=7.5,
    )
    ax.axvline(1.0, color="black", ls="--", lw=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(["h_q+4 auc_N2\n(per +1 SD)", "frac_N3\n(per +1 SD)", "Age\n(per +1 SD)"])
    ax.invert_yaxis()
    ax.set_xlabel("Adjusted Odds Ratio (95% CI)")
    ax.set_title("C. Multivariable ORs (3MS < 78 vs. ≥ 78)", loc="left", fontweight="bold")
    for i, r in or_df.iterrows():
        ax.text(r["std_OR_hi"] + 0.05, i, f"OR={r['std_OR']:.2f}\np={r['p_value']:.4f}", va="center", fontsize=8.4)
    ax.set_xlim(0.35, max(or_df["std_OR_hi"]) + 0.58)

    fig.tight_layout(pad=1.5)
    out_png = args.data_dir / "binary_cut78_model.png"
    out_pdf = args.data_dir / "binary_cut78_model.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"\nSaved binary <78 vs >=78 report & figures to:\n  {out_png}\n  {out_pdf}\n  {args.data_dir / 'binary_cut78_summary.txt'}")


if __name__ == "__main__":
    sys.exit(main())
