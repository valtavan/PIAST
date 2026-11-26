#!/usr/bin/env python
"""
eval_lz_addition.py
Evaluates whether Lempel-Ziv complexity (lz_norm) adds incremental diagnostic
or predictive value to the finalized 3-feature model:
    h_q+4(auc_N2) + frac_N3 + age
at the 3MS < 78 / < 88 cutoffs (min_epochs = 5, n = 293).

Reads:
    ~/pl1358-01/project_data/worksof/criticality/high0.5/final_model_ep5_cut78/participants_ep5_cut78.csv
    ~/pl1358-01/project_data/worksof/lz_results/lz_epochs_all.csv
    ~/pl1358-01/project_data/worksof/lz_results/night_change/night_change_subject.csv (if present)

Writes to ~/pl1358-01/project_data/worksof/criticality/high0.5/final_model_ep5_cut78/:
    - lz_evaluation_summary.txt
    - lz_univariate_scan.csv
    - lz_collinearity.csv
    - lz_nested_lrt.csv
    - lz_cv_comparison.csv
    - lz_incremental_eval.png / .pdf

Usage:
    cd ~/pl1358-01/project_data/code
    uv run --frozen python eval_lz_addition.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path("~/pl1358-01/project_data").expanduser()
DEFAULT_MODEL_DIR = PROJECT / "worksof/criticality/high0.5/final_model_ep5_cut78"
DEFAULT_LZ_DIR = PROJECT / "worksof/lz_results"
GROUPS = ["Normal", "MCI", "Dementia"]


def clean_id(series):
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(5)
    )


def epoch_auc(pos, neg):
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return np.nan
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


def extract_lz_features(lz_dir, min_epochs=5):
    ep_file = lz_dir / "lz_epochs_all.csv"
    if not ep_file.exists():
        sys.exit(f"Could not find {ep_file}")

    usecols = ["subject", "epoch", "stage_code", "channel", "artifact", "lz_norm"]
    df = pd.read_csv(ep_file, usecols=usecols, dtype={"subject": str})
    df["subject"] = clean_id(df["subject"])

    # Keep only artifact-free epochs in N2 (2), N3 (3), REM (4)
    clean_mask = df["artifact"].astype(str).str.strip().str.lower().isin(["false", "0"])
    df = df[clean_mask & df["stage_code"].isin([2, 3, 4]) & np.isfinite(df["lz_norm"])].copy()

    # Average across channels within each (subject, epoch, stage_code)
    ep = (
        df.groupby(["subject", "epoch", "stage_code"], as_index=False)["lz_norm"]
        .mean()
    )

    rows = []
    for sid, g in ep.groupby("subject"):
        st = g["stage_code"].to_numpy()
        val = g["lz_norm"].to_numpy(float)

        n2 = val[st == 2]
        n3 = val[st == 3]
        rem = val[st == 4]

        row = {
            "id": sid,
            "lz_n_N2": len(n2),
            "lz_n_N3": len(n3),
            "lz_n_REM": len(rem),
            "lz__N2_med": float(np.median(n2)) if len(n2) >= min_epochs else np.nan,
            "lz__N3_med": float(np.median(n3)) if len(n3) >= min_epochs else np.nan,
            "lz__REM_med": float(np.median(rem)) if len(rem) >= min_epochs else np.nan,
        }
        if len(n2) >= min_epochs and len(n3) >= min_epochs:
            row["lz__N3_minus_N2"] = row["lz__N3_med"] - row["lz__N2_med"]
            row["lz__N3_div_N2"] = row["lz__N3_med"] / max(1e-9, row["lz__N2_med"])
            row["lz__auc_N2"] = epoch_auc(n3, n2)
        else:
            row["lz__N3_minus_N2"] = np.nan
            row["lz__N3_div_N2"] = np.nan
            row["lz__auc_N2"] = np.nan
        rows.append(row)

    lz_df = pd.DataFrame(rows).set_index("id")

    # Optionally merge numeric subject-level metrics from night_change_subject.csv
    nc_file = lz_dir / "night_change/night_change_subject.csv"
    nc_cols = []
    if nc_file.exists():
        nc = pd.read_csv(nc_file)
        id_candidates = [c for c in nc.columns if c.lower() in ("subject", "id", "sid")]
        if id_candidates:
            nc["id"] = clean_id(nc[id_candidates[0]])
            nc = nc.drop_duplicates("id").set_index("id")
            for c in nc.select_dtypes(include=[np.number]).columns:
                if c.lower() not in ("subject", "id", "teng", "v9teng", "age", "v8age"):
                    new_name = f"lz_nc__{c}"
                    lz_df[new_name] = nc[c]
                    nc_cols.append(new_name)

    core_cols = [
        "lz__auc_N2",
        "lz__N3_minus_N2",
        "lz__N3_div_N2",
        "lz__N3_med",
        "lz__N2_med",
        "lz__REM_med",
    ]
    return lz_df, core_cols + nc_cols


def nested_lrt_and_wald(df, y_col, base_cols, add_col):
    sub = df[[y_col] + base_cols + [add_col]].dropna().copy()
    y = sub[y_col].to_numpy(float)
    X_base = StandardScaler().fit_transform(sub[base_cols].to_numpy(float))
    X_full = StandardScaler().fit_transform(sub[base_cols + [add_col]].to_numpy(float))

    lr_base = LogisticRegression(C=1e9, max_iter=2000, solver="lbfgs").fit(X_base, y)
    lr_full = LogisticRegression(C=1e9, max_iter=2000, solver="lbfgs").fit(X_full, y)

    ll_base = -log_loss(y, lr_base.predict_proba(X_base)[:, 1], normalize=False)
    ll_full = -log_loss(y, lr_full.predict_proba(X_full)[:, 1], normalize=False)
    lrt_stat = max(0.0, 2.0 * (ll_full - ll_base))
    lrt_p = float(stats.chi2.sf(lrt_stat, df=1))

    # Exact Fisher information Wald SEs for full model
    Z_design = np.column_stack([np.ones(len(X_full)), X_full])
    probs = lr_full.predict_proba(X_full)[:, 1]
    W = probs * (1.0 - probs)
    cov = np.linalg.inv((Z_design.T * W) @ Z_design)
    se = np.sqrt(np.diag(cov))
    beta = np.concatenate([[lr_full.intercept_[0]], lr_full.coef_[0]])

    # Index 1 is h_q+4__auc_N2, last index (-1) is add_col
    b_lz, se_lz = beta[-1], se[-1]
    p_lz = float(2 * stats.norm.sf(abs(b_lz / se_lz)))
    b_hq, se_hq = beta[1], se[1]
    p_hq = float(2 * stats.norm.sf(abs(b_hq / se_hq)))

    return {
        "n": len(sub),
        "lz_std_OR": float(np.exp(b_lz)),
        "lz_OR_lo": float(np.exp(b_lz - 1.96 * se_lz)),
        "lz_OR_hi": float(np.exp(b_lz + 1.96 * se_lz)),
        "lz_Wald_p": p_lz,
        "LRT_chi2": float(lrt_stat),
        "LRT_p": lrt_p,
        "hq4_Wald_p_in_full": p_hq,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ex = lambda s: Path(s).expanduser()
    ap.add_argument("--model-dir", type=ex, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--lz-dir", type=ex, default=DEFAULT_LZ_DIR)
    ap.add_argument("--min-epochs", type=int, default=5)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--n-repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    part_csv = args.model_dir / "participants_ep5_cut78.csv"
    if not part_csv.exists():
        sys.exit(f"Could not find {part_csv}")

    P = pd.read_csv(part_csv, dtype={"id": str})
    P["id"] = clean_id(P["id"])
    P = P.set_index("id")

    base_cols = ["h_q+4__auc_N2", "frac_N3", "age"]
    comp = P[P["group"].notna() & P[base_cols].notna().all(axis=1)].copy()

    lz_df, lz_cols = extract_lz_features(args.lz_dir, min_epochs=args.min_epochs)
    M = comp.join(lz_df, how="left")

    # Keep LZ columns with at least 80% coverage in the 293 cohort
    valid_lz_cols = [c for c in lz_cols if c in M.columns and M[c].notna().sum() >= int(0.80 * len(M))]
    n_lz_matched = int(M["lz__auc_N2"].notna().sum())

    # 1. Collinearity Audit with Existing Predictors
    coll_rows = []
    for c in valid_lz_cols:
        sub = M[["h_q+4__auc_N2", "frac_N3", "age", "teng", c]].dropna()
        r_hq, p_hq = stats.spearmanr(sub[c], sub["h_q+4__auc_N2"])
        r_n3, p_n3 = stats.spearmanr(sub[c], sub["frac_N3"])
        r_age, p_age = stats.spearmanr(sub[c], sub["age"])
        r_3ms, p_3ms = stats.spearmanr(sub[c], sub["teng"])
        coll_rows.append({
            "lz_feature": c,
            "n": len(sub),
            "r_vs_hq4_aucN2": float(r_hq),
            "p_vs_hq4": float(p_hq),
            "r_vs_fracN3": float(r_n3),
            "p_vs_fracN3": float(p_n3),
            "r_vs_age": float(r_age),
            "r_vs_3MS": float(r_3ms),
            "p_vs_3MS": float(p_3ms),
        })
    coll_df = pd.DataFrame(coll_rows)
    coll_df.to_csv(args.model_dir / "lz_collinearity.csv", index=False)

    # 2. Univariate Diagnostic Scan Across Pairs
    pairs = [
        ("Dementia vs Normal", "Dementia", ["Normal"]),
        ("Dementia vs MCI", "Dementia", ["MCI"]),
        ("MCI vs Normal", "MCI", ["Normal"]),
        ("Dementia vs Non-Dementia", "Dementia", ["Normal", "MCI"]),
    ]
    uni_rows = []
    for c in valid_lz_cols:
        for pname, g_pos, g_neg_list in pairs:
            sub = M[M[c].notna()]
            x1 = sub.loc[sub["group"] == g_pos, c].to_numpy(float)
            x0 = sub.loc[sub["group"].isin(g_neg_list), c].to_numpy(float)
            raw_u = epoch_auc(x1, x0)
            uni_rows.append({
                "lz_feature": c,
                "comparison": pname,
                "med_pos": float(np.median(x1)),
                "med_neg": float(np.median(x0)),
                "univariate_AUC": max(raw_u, 1.0 - raw_u),
                "direction": "higher in pos" if raw_u >= 0.5 else "lower in pos",
                "p_value": float(stats.mannwhitneyu(x1, x0, alternative="two-sided").pvalue),
            })
    uni_df = pd.DataFrame(uni_rows)
    uni_df.to_csv(args.model_dir / "lz_univariate_scan.csv", index=False)

    # 3. Nested Multivariable Likelihood-Ratio & Wald Tests
    lrt_rows = []
    dn_df = M[M["group"].isin(["Normal", "Dementia"])].copy()
    dn_df["y"] = (dn_df["group"] == "Dementia").astype(int)
    dr_df = M.copy()
    dr_df["y"] = (dr_df["group"] == "Dementia").astype(int)

    for c in valid_lz_cols:
        res_dn = nested_lrt_and_wald(dn_df, "y", base_cols, c)
        res_dn.update({"outcome": "Dementia vs Normal", "lz_feature": c})
        lrt_rows.append(res_dn)

        res_dr = nested_lrt_and_wald(dr_df, "y", base_cols, c)
        res_dr.update({"outcome": "Dementia vs Non-Dementia", "lz_feature": c})
        lrt_rows.append(res_dr)

    lrt_df = pd.DataFrame(lrt_rows)[[
        "outcome", "lz_feature", "n", "lz_std_OR", "lz_OR_lo", "lz_OR_hi",
        "lz_Wald_p", "LRT_chi2", "LRT_p", "hq4_Wald_p_in_full",
    ]]
    lrt_df.to_csv(args.model_dir / "lz_nested_lrt.csv", index=False)

    # 4. Out-of-Fold CV on Identical Complete-Case Cohort
    core_eval_lz = [c for c in ["lz__auc_N2", "lz__N3_minus_N2", "lz__N3_med", "lz__N2_med"] if c in valid_lz_cols]
    # Also include top night_change feature by Dem vs Normal LRT if present
    nc_only = [c for c in valid_lz_cols if c.startswith("lz_nc__")]
    if nc_only:
        best_nc = (
            lrt_df[(lrt_df["outcome"] == "Dementia vs Normal") & (lrt_df["lz_feature"].isin(nc_only))]
            .sort_values("LRT_p")
            .iloc[0]["lz_feature"]
        )
        core_eval_lz.append(best_nc)

    cv_sub = M[M[base_cols + core_eval_lz].notna().all(axis=1)].copy()
    y_multi = cv_sub["group"].map({g: i for i, g in enumerate(GROUPS)}).to_numpy()
    rskf = RepeatedStratifiedKFold(n_splits=args.n_splits, n_repeats=args.n_repeats, random_state=args.seed)

    model_specs = {
        "0_Baseline: h_q+4(auc_N2) + frac_N3 + age": base_cols,
        "1_Sub: lz(auc_N2) + frac_N3 + age": ["lz__auc_N2", "frac_N3", "age"],
    }
    for c in core_eval_lz:
        model_specs[f"2_Base + {c}"] = base_cols + [c]

    fold_res = {m: {k: [] for k in ["dn", "dmci", "mnorm", "ovo", "drest"]} for m in model_specs}
    fold_res["3_Base + Nested_Best_LZ"] = {k: [] for k in ["dn", "dmci", "mnorm", "ovo", "drest"]}

    for tr, te in rskf.split(cv_sub, y_multi):
        yte = y_multi[te]
        ytr = y_multi[tr]

        def eval_cols(cols):
            Xtr = cv_sub.iloc[tr][cols].to_numpy(float)
            Xte = cv_sub.iloc[te][cols].to_numpy(float)
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000))
            clf.fit(Xtr, ytr)
            probs = clf.predict_proba(Xte)

            m_dn = np.isin(yte, [0, 2])
            dn = roc_auc_score((yte[m_dn] == 2).astype(int), probs[m_dn, 2] / np.clip(probs[m_dn, 0] + probs[m_dn, 2], 1e-12, None))

            m_dm = np.isin(yte, [1, 2])
            dm = roc_auc_score((yte[m_dm] == 2).astype(int), probs[m_dm, 2] / np.clip(probs[m_dm, 1] + probs[m_dm, 2], 1e-12, None))

            m_mn = np.isin(yte, [0, 1])
            mn = roc_auc_score((yte[m_mn] == 1).astype(int), probs[m_mn, 1] / np.clip(probs[m_mn, 0] + probs[m_mn, 1], 1e-12, None))

            ovo = roc_auc_score(yte, probs, multi_class="ovo", average="macro")
            drest = roc_auc_score((yte == 2).astype(int), probs[:, 2])
            return dn, dm, mn, ovo, drest

        for mname, cols in model_specs.items():
            dn, dm, mn, ovo, drest = eval_cols(cols)
            fold_res[mname]["dn"].append(dn)
            fold_res[mname]["dmci"].append(dm)
            fold_res[mname]["mnorm"].append(mn)
            fold_res[mname]["ovo"].append(ovo)
            fold_res[mname]["drest"].append(drest)

        # Leak-free inside-fold selection across all valid_lz_cols
        tr_dn = np.isin(ytr, [0, 2])
        ytr_dn = (ytr[tr_dn] == 2).astype(int)
        best_c, best_score = valid_lz_cols[0], -1.0
        for c in valid_lz_cols:
            vals = cv_sub.iloc[tr][c].to_numpy(float)[tr_dn]
            ok = np.isfinite(vals)
            if ok.sum() > 20:
                u = epoch_auc(vals[ok][ytr_dn[ok] == 1], vals[ok][ytr_dn[ok] == 0])
                sc = max(u, 1.0 - u)
                if sc > best_score:
                    best_score = sc
                    best_c = c
        dn, dm, mn, ovo, drest = eval_cols(base_cols + [best_c])
        fold_res["3_Base + Nested_Best_LZ"]["dn"].append(dn)
        fold_res["3_Base + Nested_Best_LZ"]["dmci"].append(dm)
        fold_res["3_Base + Nested_Best_LZ"]["mnorm"].append(mn)
        fold_res["3_Base + Nested_Best_LZ"]["ovo"].append(ovo)
        fold_res["3_Base + Nested_Best_LZ"]["drest"].append(drest)

    base_dn = np.array(fold_res["0_Baseline: h_q+4(auc_N2) + frac_N3 + age"]["dn"])
    base_drest = np.array(fold_res["0_Baseline: h_q+4(auc_N2) + frac_N3 + age"]["drest"])

    cv_rows = []
    for mname, fd in fold_res.items():
        is_base = mname.startswith("0_Baseline")
        d_dn, p_dn = corrected_resampled_ttest(np.array(fd["dn"]) - base_dn, args.n_splits)
        d_dr, p_dr = corrected_resampled_ttest(np.array(fd["drest"]) - base_drest, args.n_splits)
        cv_rows.append({
            "model": mname,
            "Dem_vs_Norm_AUC": float(np.mean(fd["dn"])),
            "Delta_DemNorm": 0.0 if is_base else d_dn,
            "p_vs_Base_DemNorm": np.nan if is_base else p_dn,
            "Dem_vs_Rest_AUC": float(np.mean(fd["drest"])),
            "Delta_DemRest": 0.0 if is_base else d_dr,
            "p_vs_Base_DemRest": np.nan if is_base else p_dr,
            "Dem_vs_MCI_AUC": float(np.mean(fd["dmci"])),
            "MCI_vs_Norm_AUC": float(np.mean(fd["mnorm"])),
            "3Class_OvO_AUC": float(np.mean(fd["ovo"])),
        })
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(args.model_dir / "lz_cv_comparison.csv", index=False)

    # Save & Print Report
    dn_uni = uni_df[uni_df["comparison"] == "Dementia vs Normal"].sort_values("p_value")
    dn_lrt = lrt_df[lrt_df["outcome"] == "Dementia vs Normal"].sort_values("LRT_p")
    dr_lrt = lrt_df[lrt_df["outcome"] == "Dementia vs Non-Dementia"].sort_values("LRT_p")

    lines = [
        f"LEMPEL-ZIV COMPLEXITY INCREMENTAL EVALUATION (3MS < 78 / < 88, min_epochs = {args.min_epochs})",
        f"Cohort matched: {n_lz_matched} / {len(comp)} participants (CV complete-case n = {len(cv_sub)})",
        "",
        "=== 1. Out-of-Fold Cross-Validation Comparison (Repeated 5-Fold x 20) ===",
        cv_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "=== 2. Nested Multivariable Likelihood-Ratio & Wald Tests: Dementia vs. Normal ===",
        dn_lrt.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "=== 3. Nested Multivariable Likelihood-Ratio & Wald Tests: Dementia vs. Non-Dementia (<78 vs >=78) ===",
        dr_lrt.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "=== 4. Univariate Discrimination (Dementia vs. Normal) ===",
        dn_uni.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "=== 5. Collinearity Audit (Spearman r vs. Existing Predictors & 3MS) ===",
        coll_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
    ]
    txt = "\n".join(lines)
    print(txt)
    (args.model_dir / "lz_evaluation_summary.txt").write_text(txt + "\n")

    # 5. 3-Panel Summary Figure
    plt.rcParams.update({"font.size": 9.3, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Collinearity between h_q+4(auc_N2) and lz(auc_N2)
    ax = axes[0]
    pal = {"Normal": "#0072B2", "MCI": "#E69F00", "Dementia": "#D55E00"}
    for g in GROUPS:
        sub = cv_sub[cv_sub["group"] == g]
        ax.scatter(sub["h_q+4__auc_N2"], sub["lz__auc_N2"], color=pal[g], alpha=0.5, s=24, label=g)
    r_val = coll_df.loc[coll_df["lz_feature"] == "lz__auc_N2", "r_vs_hq4_aucN2"].iloc[0]
    p_val = coll_df.loc[coll_df["lz_feature"] == "lz__auc_N2", "p_vs_hq4"].iloc[0]
    ax.set_xlabel("Multifractal Separation: h_q+4(auc_N2)")
    ax.set_ylabel("Lempel-Ziv Separation: lz(auc_N2)")
    ax.set_title(f"A. Feature Orthogonality (r = {r_val:.2f}, p = {p_val:.1e})", loc="left", fontweight="bold")
    ax.legend(loc="best", fontsize=8.3, frameon=False)

    # Panel B: Nested LRT -log10(p) for Adding Each LZ Feature
    ax = axes[1]
    plot_lrt = dn_lrt.iloc[::-1]
    y_pos = np.arange(len(plot_lrt))
    neg_logp = -np.log10(np.clip(plot_lrt["LRT_p"].to_numpy(), 1e-12, 1.0))
    colors = ["#009E73" if p < 0.05 else "#888888" for p in plot_lrt["LRT_p"]]
    ax.barh(y_pos, neg_logp, color=colors, height=0.6)
    ax.axvline(-np.log10(0.05), color="#D55E00", ls="--", lw=1.2, label="p = 0.05 threshold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f.replace("lz__", "lz: ").replace("lz_nc__", "nc: ") for f in plot_lrt["lz_feature"]])
    ax.set_xlabel("Incremental LRT Significance (−log10 p)")
    ax.set_title("B. Incremental Gain Over Base Model (LRT)", loc="left", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2, frameon=False)

    # Panel C: Out-of-Fold CV ROC-AUC Comparison
    ax = axes[2]
    plot_cv = cv_df.iloc[::-1]
    y_cv = np.arange(len(plot_cv))
    bar_cols = ["#D55E00" if m.startswith("0_Baseline") else ("#0072B2" if m.startswith("1_Sub") else "#56B4E9") for m in plot_cv["model"]]
    ax.barh(y_cv, plot_cv["Dem_vs_Norm_AUC"], color=bar_cols, height=0.62)
    base_auc_val = cv_df.iloc[0]["Dem_vs_Norm_AUC"]
    ax.axvline(base_auc_val, color="#D55E00", ls="--", lw=1.2)
    ax.set_yticks(y_cv)
    ax.set_yticklabels([m.split(": ")[-1].replace("2_Base + ", "+ ") for m in plot_cv["model"]])
    ax.set_xlim(0.55, 0.78)
    ax.set_xlabel("Out-of-Fold ROC-AUC (Dementia vs. Normal)")
    ax.set_title("C. Cross-Validated AUC Comparison", loc="left", fontweight="bold")
    for idx, v in enumerate(plot_cv["Dem_vs_Norm_AUC"]):
        ax.text(v + 0.003, idx, f"{v:.3f}", va="center", fontsize=8.2)

    fig.tight_layout(pad=1.4)
    out_png = args.model_dir / "lz_incremental_eval.png"
    out_pdf = args.model_dir / "lz_incremental_eval.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"\nSaved LZ evaluation report & figures to:\n  {args.model_dir / 'lz_evaluation_summary.txt'}\n  {out_png}")


if __name__ == "__main__":
    sys.exit(main())
