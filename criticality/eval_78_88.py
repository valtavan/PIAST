#!/usr/bin/env python
"""
eval_3class_78_88.py
Comprehensive 3-class (Normal vs. MCI vs. Dementia) evaluation at 3MS < 78 / < 88
using the finalized cohort (min_epochs = 5, n = 293).

Reads:
    ~/pl1358-01/project_data/worksof/criticality/high0.5/final_model_ep5_cut78/participants_ep5_cut78.csv

Writes to the same folder:
    - three_class_summary_78_88.txt
    - three_class_cv_78_88.csv
    - three_class_pairwise_univariate_78_88.csv
    - three_class_confusion_78_88.csv
    - three_class_eval_78_88.png

Usage:
    cd ~/pl1358-01/project_data/code
    uv run --frozen python eval_3class_78_88.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path("~/pl1358-01/project_data").expanduser()
DEFAULT_DIR = PROJECT / "worksof/criticality/high0.5/final_model_ep5_cut78"
GROUPS = ["Normal", "MCI", "Dementia"]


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
    counts = {g: int((comp["group"] == g).sum()) for g in GROUPS}

    # 1. Univariate Pairwise Separation Across All 3 Pairs
    pairs = [("Dementia", "Normal"), ("Dementia", "MCI"), ("MCI", "Normal")]
    uni_rows = []
    for feat in req_cols:
        for g1, g0 in pairs:
            x1 = comp.loc[comp["group"] == g1, feat].to_numpy(float)
            x0 = comp.loc[comp["group"] == g0, feat].to_numpy(float)
            raw_u = epoch_auc(x1, x0)
            auc_v = max(raw_u, 1.0 - raw_u)
            p_v = float(stats.mannwhitneyu(x1, x0, alternative="two-sided").pvalue)
            uni_rows.append({
                "feature": feat,
                "pair": f"{g1} vs {g0}",
                "med_pos": float(np.median(x1)),
                "med_neg": float(np.median(x0)),
                "direction": f"{g1} > {g0}" if raw_u >= 0.5 else f"{g1} < {g0}",
                "univariate_AUC": auc_v,
                "p_value": p_v,
            })
    uni_df = pd.DataFrame(uni_rows)
    uni_df.to_csv(args.data_dir / "three_class_pairwise_univariate_78_88.csv", index=False)

    # 2. Repeated 5-Fold Stratified 3-Class CV Across Feature Sets
    y_multi = comp["group"].map({g: i for i, g in enumerate(GROUPS)}).to_numpy()
    rskf = RepeatedStratifiedKFold(n_splits=args.n_splits, n_repeats=args.n_repeats, random_state=args.seed)

    models = {
        "1_Age_only": ["age"],
        "2_h_q+4(auc_N2)_only": ["h_q+4__auc_N2"],
        "3_EEG_only (h_q+4 + frac_N3)": ["h_q+4__auc_N2", "frac_N3"],
        "4_h_q+4(auc_N2) + age": ["h_q+4__auc_N2", "age"],
        "5_Final: h_q+4 + frac_N3 + age": ["h_q+4__auc_N2", "frac_N3", "age"],
    }

    fold_metrics = {m: {k: [] for k in [
        "ovo_auc", "ovr_auc", "bal_acc",
        "dem_vs_norm", "dem_vs_mci", "mci_vs_norm",
        "dem_vs_rest", "mci_vs_rest", "norm_vs_rest",
    ]} for m in models}

    oof_probs_final = np.zeros((len(comp), 3))
    oof_counts = np.zeros(len(comp))
    pooled_true = []
    pooled_pred = []

    for mname, cols in models.items():
        X = comp[cols].to_numpy(float)
        for tr, te in rskf.split(X, y_multi):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))
            clf.fit(X[tr], y_multi[tr])
            probs = clf.predict_proba(X[te])
            preds = clf.predict(X[te])
            yte = y_multi[te]

            fm = fold_metrics[mname]
            fm["ovo_auc"].append(roc_auc_score(yte, probs, multi_class="ovo", average="macro"))
            fm["ovr_auc"].append(roc_auc_score(yte, probs, multi_class="ovr", average="macro"))
            fm["bal_acc"].append(balanced_accuracy_score(yte, preds))

            # Pairwise conditional probabilities
            for key, (i_neg, i_pos) in [
                ("dem_vs_norm", (0, 2)),
                ("dem_vs_mci", (1, 2)),
                ("mci_vs_norm", (0, 1)),
            ]:
                mask = np.isin(yte, [i_neg, i_pos])
                y_bin = (yte[mask] == i_pos).astype(int)
                p_bin = probs[mask, i_pos] / np.clip(probs[mask, i_neg] + probs[mask, i_pos], 1e-12, None)
                fm[key].append(roc_auc_score(y_bin, p_bin))

            # One-vs-Rest AUCs
            fm["norm_vs_rest"].append(roc_auc_score((yte == 0).astype(int), probs[:, 0]))
            fm["mci_vs_rest"].append(roc_auc_score((yte == 1).astype(int), probs[:, 1]))
            fm["dem_vs_rest"].append(roc_auc_score((yte == 2).astype(int), probs[:, 2]))

            if mname == "5_Final: h_q+4 + frac_N3 + age":
                oof_probs_final[te] += probs
                oof_counts[te] += 1
                pooled_true.append(yte)
                pooled_pred.append(preds)

    base_fm = fold_metrics["1_Age_only"]
    cv_rows = []
    for mname in models:
        fm = fold_metrics[mname]
        d_ovo, p_ovo = corrected_resampled_ttest(np.array(fm["ovo_auc"]) - np.array(base_fm["ovo_auc"]), args.n_splits)
        d_bal, p_bal = corrected_resampled_ttest(np.array(fm["bal_acc"]) - np.array(base_fm["bal_acc"]), args.n_splits)
        _, p_dmci = corrected_resampled_ttest(np.array(fm["dem_vs_mci"]) - np.array(base_fm["dem_vs_mci"]), args.n_splits)
        _, p_dnorm = corrected_resampled_ttest(np.array(fm["dem_vs_norm"]) - np.array(base_fm["dem_vs_norm"]), args.n_splits)

        is_age = mname == "1_Age_only"
        cv_rows.append({
            "model": mname,
            "3Class_OvO_AUC": float(np.mean(fm["ovo_auc"])),
            "OvO_vs_Age_p": np.nan if is_age else p_ovo,
            "3Class_OvR_AUC": float(np.mean(fm["ovr_auc"])),
            "3Class_Bal_Acc": float(np.mean(fm["bal_acc"])),
            "BalAcc_vs_Age_p": np.nan if is_age else p_bal,
            "Dem_vs_Norm_AUC": float(np.mean(fm["dem_vs_norm"])),
            "DemNorm_p": np.nan if is_age else p_dnorm,
            "Dem_vs_MCI_AUC": float(np.mean(fm["dem_vs_mci"])),
            "DemMCI_p": np.nan if is_age else p_dmci,
            "MCI_vs_Norm_AUC": float(np.mean(fm["mci_vs_norm"])),
            "Dem_vs_Rest_AUC": float(np.mean(fm["dem_vs_rest"])),
            "MCI_vs_Rest_AUC": float(np.mean(fm["mci_vs_rest"])),
            "Norm_vs_Rest_AUC": float(np.mean(fm["norm_vs_rest"])),
        })

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(args.data_dir / "three_class_cv_78_88.csv", index=False)

    # 3. 3x3 Out-of-Fold Confusion Matrix & Per-Class Performance (Final Model)
    y_true_pool = np.concatenate(pooled_true)
    y_pred_pool = np.concatenate(pooled_pred)
    cm_counts = confusion_matrix(y_true_pool, y_pred_pool, labels=[0, 1, 2]) / args.n_repeats
    cm_pct = cm_counts / cm_counts.sum(axis=1, keepdims=True) * 100.0

    cm_df = pd.DataFrame(
        cm_counts,
        index=[f"True_{g}" for g in GROUPS],
        columns=[f"Pred_{g}" for g in GROUPS],
    )
    cm_df.to_csv(args.data_dir / "three_class_confusion_78_88.csv")

    per_class_rows = []
    tot_n = cm_counts.sum()
    for i, g in enumerate(GROUPS):
        tp = cm_counts[i, i]
        fn = cm_counts[i, :].sum() - tp
        fp = cm_counts[:, i].sum() - tp
        tn = tot_n - (tp + fn + fp)
        sens = tp / max(1e-9, tp + fn)
        spec = tn / max(1e-9, tn + fp)
        ppv = tp / max(1e-9, tp + fp)
        npv = tn / max(1e-9, tn + fn)
        per_class_rows.append({
            "class": g,
            "n": counts[g],
            "sensitivity_recall": sens,
            "specificity": spec,
            "precision_ppv": ppv,
            "npv": npv,
        })
    per_class_df = pd.DataFrame(per_class_rows)

    # Print & Save Summary
    lines = [
        f"3-CLASS EVALUATION AT 3MS < 78 / < 88 (min_epochs = 5, n = {len(comp)}: Normal={counts['Normal']}, MCI={counts['MCI']}, Dementia={counts['Dementia']})",
        "",
        "=== 1. Repeated 5-Fold Stratified 3-Class & Pairwise CV Metrics ===",
        cv_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "=== 2. Univariate Pairwise Feature Discrimination (Mann-Whitney AUC) ===",
        uni_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "=== 3. Final Model (h_q+4 + frac_N3 + age) Mean OOF 3x3 Confusion Matrix (Counts) ===",
        cm_df.to_string(float_format=lambda x: f"{x:.1f}"),
        "",
        "=== 4. Final Model Per-Class One-vs-Rest Operating Metrics (Argmax Prediction) ===",
        per_class_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
    ]
    txt = "\n".join(lines)
    print(txt)
    (args.data_dir / "three_class_summary_78_88.txt").write_text(txt + "\n")

    # 4. 2-Panel Visualization: Pairwise AUCs & 3x3 Normalized Confusion Matrix
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Panel A: Grouped Bar Chart of Pairwise & 3-Class AUCs
    ax = axes[0]
    metrics_plot = ["3Class_OvO_AUC", "Dem_vs_Norm_AUC", "Dem_vs_MCI_AUC", "MCI_vs_Norm_AUC"]
    labels_plot = ["3-Class Macro\n(OvO AUC)", "Dementia vs.\nNormal", "Dementia vs.\nMCI", "MCI vs.\nNormal"]
    x = np.arange(len(metrics_plot))
    w = 0.25

    bar_specs = [
        ("1_Age_only", "Age only", "#888888"),
        ("2_h_q+4(auc_N2)_only", "h_q+4(auc_N2) only", "#0072B2"),
        ("5_Final: h_q+4 + frac_N3 + age", "Final (h_q+4 + frac_N3 + age)", "#D55E00"),
    ]
    for idx, (mkey, mlabel, mcol) in enumerate(bar_specs):
        row = cv_df[cv_df["model"] == mkey].iloc[0]
        vals = [row[m] for m in metrics_plot]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=mcol, label=mlabel)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)

    ax.axhline(0.5, color="black", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_plot)
    ax.set_ylabel("Out-of-Fold ROC-AUC")
    ax.set_ylim(0.45, 0.80)
    ax.set_title("A. 3-Class & Pairwise Discrimination (3MS < 78 / 88)", loc="left", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.2, frameon=False)

    # Panel B: Row-Normalized 3x3 Confusion Matrix
    ax = axes[1]
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=65)
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels([f"Pred\n{g}" for g in GROUPS])
    ax.set_yticklabels([f"True {g}\n(n={counts[g]})" for g in GROUPS])
    for i in range(3):
        for j in range(3):
            txt_col = "white" if cm_pct[i, j] > 38 else "black"
            ax.text(
                j, i, f"{cm_pct[i, j]:.1f}%\n({cm_counts[i, j]:.1f})",
                ha="center", va="center", color=txt_col, fontsize=9.2, fontweight="bold" if i == j else "normal",
            )
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    ax.set_title("B. Final Model 3×3 OOF Confusion Matrix", loc="left", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row %")

    fig.tight_layout()
    out_png = args.data_dir / "three_class_eval_78_88.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"\nSaved 3-class tables & figure to:\n  {args.data_dir / 'three_class_summary_78_88.txt'}\n  {out_png}")


if __name__ == "__main__":
    sys.exit(main())
