#!/usr/bin/env python
"""
eval_dynamics.py
Tests whether:
  1) Overnight changes in Hurst exponent (slopes, late-minus-early night shifts,
     and half-night change in N3-N2 auc_N2)
  2) Within-stage continuous bout changes (contiguous hypnogram episodes >= 5
     or >= 10 epochs: end-minus-start, last2-minus-first2, within-bout slope,
     and step MAD, ignoring <1% artifact epochs without breaking bouts)
add incremental diagnostic or predictive value to the finalized 3-feature model:
    h_q+4(auc_N2) + frac_N3 + age
at the 3MS < 78 / < 88 cutoffs (min_epochs = 5, n = 293).

All paths strictly resolve relative to Path.home() / "pl1358-01/project_data".

Usage:
    cd ~/pl1358-01/project_data/code
    uv run --frozen python -u eval_dynamics.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT = Path.home() / "pl1358-01/project_data"
DEFAULT_HQ_DIR = PROJECT / "worksof/criticality/high0.5"
DEFAULT_HYP_DIR = PROJECT / "worksof/hypnograms/expert"
DEFAULT_MODEL_DIR = DEFAULT_HQ_DIR / "final_model_ep5_cut78"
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


def map_stage_codes(stage_code_series, four_is_rem=True):
    """Map integer hypnogram stage_code to canonical {'W', 'N1', 'N2', 'N3', 'REM'}."""
    codes = pd.to_numeric(stage_code_series, errors="coerce")
    if four_is_rem:
        lut = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM", 5: "REM"}
    else:
        lut = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "N3", 5: "REM"}
    return codes.map(lut).fillna("OTHER")


def detect_four_is_rem(hq_dir, hyp_dir, comp_df):
    """Verify whether stage_code == 4 is REM (AASM) or SWS/N3 (R&K) against saved auc_N2."""
    for sid in comp_df.index:
        pq_path = hq_dir / f"{sid}.parquet"
        hyp_path = hyp_dir / f"hypnogram_{sid}.csv"
        target_auc = comp_df.loc[sid, "h_q+4__auc_N2"]
        if not (pq_path.exists() and hyp_path.exists() and np.isfinite(target_auc)):
            continue

        df = pd.read_parquet(pq_path, columns=["epoch_idx", "status", "h_q+4"])
        df = df[df["status"].astype(str).str.strip().str.lower() == "ok"]
        ep_hq = df.groupby("epoch_idx", as_index=False)["h_q+4"].mean()

        hyp = pd.read_csv(hyp_path, usecols=["epoch", "stage_code"])
        m = ep_hq.merge(hyp, left_on="epoch_idx", right_on="epoch", how="inner")

        best_flag, best_err = True, 999.0
        for flag in (True, False):
            st = map_stage_codes(m["stage_code"], four_is_rem=flag)
            n2 = m.loc[st == "N2", "h_q+4"].to_numpy(float)
            n3 = m.loc[st == "N3", "h_q+4"].to_numpy(float)
            if len(n2) >= 5 and len(n3) >= 5:
                err = abs(epoch_auc(n3, n2) - target_auc)
                if err < best_err:
                    best_err = err
                    best_flag = flag
        return best_flag
    return True


def ols_slope(x, y):
    if len(x) < 4:
        return np.nan
    vx = np.var(x)
    if vx <= 1e-12:
        return np.nan
    return float(np.cov(x, y, ddof=0)[0, 1] / vx)


def extract_continuous_bout_stats(ep_idx, is_target_stage, vals, min_len=5):
    """
    Identify contiguous runs on the hypnogram where is_target_stage is True
    and consecutive hypnogram epochs have step == 1. Ignores <1% artifact
    epochs (NaNs in vals) without splitting the sleep stage episode.
    """
    n = len(ep_idx)
    if n < min_len:
        return {
            "n_bouts": 0,
            "end_minus_start": np.nan,
            "last2_minus_first2": np.nan,
            "slope": np.nan,
            "step_mad": np.nan,
        }

    breaks = np.zeros(n, dtype=bool)
    breaks[0] = True
    breaks[1:] = (is_target_stage[1:] != is_target_stage[:-1]) | ((ep_idx[1:] - ep_idx[:-1]) != 1)
    bout_ids = np.cumsum(breaks)

    weights, half_diffs, edge2_diffs, slopes, mads = [], [], [], [], []
    min_valid = max(4, min_len - 1)

    for bid in np.unique(bout_ids):
        mask = bout_ids == bid
        if not is_target_stage[mask][0]:
            continue
        b_raw = vals[mask]
        L_hyp = len(b_raw)
        if L_hyp < min_len:
            continue

        ok = np.isfinite(b_raw)
        L_val = int(ok.sum())
        if L_val < min_valid:
            continue

        b_vals = b_raw[ok]
        t_local = np.arange(L_hyp, dtype=float)[ok]

        half = L_val // 2
        weights.append(float(L_val))
        half_diffs.append(float(np.mean(b_vals[-half:]) - np.mean(b_vals[:half])))
        edge2_diffs.append(float(np.mean(b_vals[-2:]) - np.mean(b_vals[:2])))
        slopes.append(ols_slope(t_local, b_vals))
        mads.append(float(np.mean(np.abs(np.diff(b_vals)))))

    if not weights:
        return {
            "n_bouts": 0,
            "end_minus_start": np.nan,
            "last2_minus_first2": np.nan,
            "slope": np.nan,
            "step_mad": np.nan,
        }

    w = np.asarray(weights, float)
    w /= w.sum()
    return {
        "n_bouts": len(weights),
        "end_minus_start": float(np.sum(w * np.asarray(half_diffs))),
        "last2_minus_first2": float(np.sum(w * np.asarray(edge2_diffs))),
        "slope": float(np.sum(w * np.asarray(slopes))),
        "step_mad": float(np.sum(w * np.asarray(mads))),
    }


def extract_subject_dynamics(pq_path, hyp_path, four_is_rem=True, min_epochs=5):
    cols = ["epoch_idx", "status", "h_q+4", "h_q-4", "delta_h"]
    df = pd.read_parquet(pq_path, columns=cols)
    df = df[df["status"].astype(str).str.strip().str.lower() == "ok"].copy()
    df = df[np.isfinite(df["h_q+4"])].copy()

    # Average across central channels within each clean epoch_idx
    ep_hq = (
        df.groupby("epoch_idx", as_index=False)[["h_q+4", "h_q-4", "delta_h"]]
        .mean()
    )

    hyp = pd.read_csv(hyp_path, usecols=["epoch", "stage_code"])
    hyp["stage_canon"] = map_stage_codes(hyp["stage_code"], four_is_rem=four_is_rem)

    # Left-join onto full hypnogram timeline so <1% artifact epochs don't break bouts
    ep = (
        hyp[["epoch", "stage_canon"]]
        .merge(ep_hq, left_on="epoch", right_on="epoch_idx", how="left")
        .sort_values("epoch")
        .reset_index(drop=True)
    )

    ep_idx = ep["epoch"].to_numpy(int)
    st = ep["stage_canon"].to_numpy(str)
    hq4 = ep["h_q+4"].to_numpy(float)
    hqm4 = ep["h_q-4"].to_numpy(float)
    dh = ep["delta_h"].to_numpy(float)

    n2_all = hq4[(st == "N2") & np.isfinite(hq4)]
    n3_all = hq4[(st == "N3") & np.isfinite(hq4)]
    recon_auc_n2 = epoch_auc(n3_all, n2_all) if (len(n2_all) >= min_epochs and len(n3_all) >= min_epochs) else np.nan
    out = {"recon_hq4__auc_N2": recon_auc_n2}

    sleep_mask = np.isin(st, ["N1", "N2", "N3", "REM"])
    if sleep_mask.sum() < 10:
        return out

    ep_sleep = ep_idx[sleep_mask]
    st_sleep = st[sleep_mask]
    hq4_sleep = hq4[sleep_mask]
    hqm4_sleep = hqm4[sleep_mask]
    dh_sleep = dh[sleep_mask]
    hours = (ep_sleep - ep_sleep[0]) * (30.0 / 3600.0)

    # --- FAMILY A: OVERNIGHT DYNAMICS ---
    for label, mask in [
        ("N2", (st_sleep == "N2") & np.isfinite(hq4_sleep)),
        ("N3", (st_sleep == "N3") & np.isfinite(hq4_sleep)),
        ("NREM", np.isin(st_sleep, ["N2", "N3"]) & np.isfinite(hq4_sleep)),
    ]:
        h_sub = hours[mask]
        v_sub = hq4_sleep[mask]
        if len(v_sub) >= min_epochs and (h_sub[-1] - h_sub[0]) >= 0.5:
            out[f"hq4__overnight_slope_{label}"] = ols_slope(h_sub, v_sub)
            mid = len(v_sub) // 2
            out[f"hq4__late_minus_early_{label}"] = float(np.median(v_sub[mid:]) - np.median(v_sub[:mid]))
        else:
            out[f"hq4__overnight_slope_{label}"] = np.nan
            out[f"hq4__late_minus_early_{label}"] = np.nan

    # Overnight change in N3-N2 separation (second half vs first half of sleep)
    mid_sleep = len(st_sleep) // 2
    st_h1, v_h1 = st_sleep[:mid_sleep], hq4_sleep[:mid_sleep]
    st_h2, v_h2 = st_sleep[mid_sleep:], hq4_sleep[mid_sleep:]
    n2_h1, n3_h1 = v_h1[(st_h1 == "N2") & np.isfinite(v_h1)], v_h1[(st_h1 == "N3") & np.isfinite(v_h1)]
    n2_h2, n3_h2 = v_h2[(st_h2 == "N2") & np.isfinite(v_h2)], v_h2[(st_h2 == "N3") & np.isfinite(v_h2)]
    if len(n2_h1) >= 3 and len(n3_h1) >= 3 and len(n2_h2) >= 3 and len(n3_h2) >= 3:
        out["hq4__delta_auc_N2_half"] = float(epoch_auc(n3_h2, n2_h2) - epoch_auc(n3_h1, n2_h1))
    else:
        out["hq4__delta_auc_N2_half"] = np.nan

    # Small-fluctuation (h_q-4) & multifractal width (delta_h) overnight NREM shifts
    nrem_mask = np.isin(st_sleep, ["N2", "N3"])
    if nrem_mask.sum() >= min_epochs:
        hn = hours[nrem_mask]
        for tag, arr in [("hqm4", hqm4_sleep[nrem_mask]), ("deltah", dh_sleep[nrem_mask])]:
            ok = np.isfinite(arr)
            if ok.sum() >= min_epochs and (hn[ok][-1] - hn[ok][0]) >= 0.5:
                out[f"{tag}__overnight_slope_NREM"] = ols_slope(hn[ok], arr[ok])
                m0 = ok.sum() // 2
                out[f"{tag}__late_minus_early_NREM"] = float(np.median(arr[ok][m0:]) - np.median(arr[ok][:m0]))
            else:
                out[f"{tag}__overnight_slope_NREM"] = np.nan
                out[f"{tag}__late_minus_early_NREM"] = np.nan

    # --- FAMILY B: WITHIN-STAGE CONTINUOUS BOUT DYNAMICS ---
    for min_len in [5, 10]:
        for st_lbl, target_bool in [
            ("N2", st == "N2"),
            ("N3", st == "N3"),
            ("NREM", np.isin(st, ["N2", "N3"])),
        ]:
            if min_len == 10 and st_lbl == "N3":
                continue
            bstats = extract_continuous_bout_stats(ep_idx, target_bool, hq4, min_len=min_len)
            prefix = f"hq4__bout{min_len}_{st_lbl}"
            out[f"{prefix}_n_bouts"] = bstats["n_bouts"]
            out[f"{prefix}_end_minus_start"] = bstats["end_minus_start"]
            out[f"{prefix}_last2_minus_first2"] = bstats["last2_minus_first2"]
            out[f"{prefix}_slope"] = bstats["slope"]
            out[f"{prefix}_step_mad"] = bstats["step_mad"]

    return out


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

    Z_design = np.column_stack([np.ones(len(X_full)), X_full])
    probs = lr_full.predict_proba(X_full)[:, 1]
    W = probs * (1.0 - probs)
    cov = np.linalg.inv((Z_design.T * W) @ Z_design)
    se = np.sqrt(np.diag(cov))
    beta = np.concatenate([[lr_full.intercept_[0]], lr_full.coef_[0]])

    b_dyn, se_dyn = beta[-1], se[-1]
    p_dyn = float(2 * stats.norm.sf(abs(b_dyn / se_dyn)))
    b_hq, se_hq = beta[1], se[1]
    p_hq = float(2 * stats.norm.sf(abs(b_hq / se_hq)))

    return {
        "n": len(sub),
        "dyn_std_OR": float(np.exp(b_dyn)),
        "dyn_OR_lo": float(np.exp(b_dyn - 1.96 * se_dyn)),
        "dyn_OR_hi": float(np.exp(b_dyn + 1.96 * se_dyn)),
        "dyn_Wald_p": p_dyn,
        "LRT_chi2": float(lrt_stat),
        "LRT_p": lrt_p,
        "hq4_Wald_p_in_full": p_hq,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hq-dir", type=Path, default=DEFAULT_HQ_DIR)
    ap.add_argument("--hyp-dir", type=Path, default=DEFAULT_HYP_DIR)
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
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

    four_is_rem = detect_four_is_rem(args.hq_dir, args.hyp_dir, comp)

    dyn_rows = []
    missing_files = 0
    for sid in comp.index:
        pq_path = args.hq_dir / f"{sid}.parquet"
        hyp_path = args.hyp_dir / f"hypnogram_{sid}.csv"
        if not (pq_path.exists() and hyp_path.exists()):
            missing_files += 1
            continue
        rec = extract_subject_dynamics(pq_path, hyp_path, four_is_rem=four_is_rem, min_epochs=args.min_epochs)
        rec["id"] = sid
        dyn_rows.append(rec)

    dyn_df = pd.DataFrame(dyn_rows).set_index("id")
    M = comp.join(dyn_df, how="left")

    chk = M[["h_q+4__auc_N2", "recon_hq4__auc_N2"]].dropna()
    if len(chk) == 0:
        sys.exit("No overlapping epochs between parquet files and hypnograms.")

    recon_r, _ = stats.spearmanr(chk["h_q+4__auc_N2"], chk["recon_hq4__auc_N2"])
    recon_mae = float(np.mean(np.abs(chk["h_q+4__auc_N2"] - chk["recon_hq4__auc_N2"])))

    all_dyn_cols = [
        c for c in dyn_df.columns
        if not c.endswith("_n_bouts") and c != "recon_hq4__auc_N2"
    ]

    # 1. Coverage & Collinearity Audit
    coll_rows = []
    for c in all_dyn_cols:
        sub = M[["h_q+4__auc_N2", "frac_N3", "age", "teng", c]].dropna()
        if len(sub) < 30 or sub[c].std() == 0:
            continue
        r_hq, p_hq = stats.spearmanr(sub[c], sub["h_q+4__auc_N2"])
        r_n3, _ = stats.spearmanr(sub[c], sub["frac_N3"])
        r_age, _ = stats.spearmanr(sub[c], sub["age"])
        r_3ms, p_3ms = stats.spearmanr(sub[c], sub["teng"])
        coll_rows.append({
            "feature": c,
            "n_valid": len(sub),
            "r_vs_hq4_aucN2": float(r_hq),
            "p_vs_hq4": float(p_hq),
            "r_vs_fracN3": float(r_n3),
            "r_vs_age": float(r_age),
            "r_vs_3MS": float(r_3ms),
            "p_vs_3MS": float(p_3ms),
        })
    coll_df = pd.DataFrame(coll_rows)
    if coll_df.empty:
        sys.exit("No dynamic features met minimum sample size (n >= 30).")
    coll_df.to_csv(args.model_dir / "hurst_dynamics_collinearity.csv", index=False)

    valid_dyn_cols = list(coll_df["feature"])

    # 2. Univariate Pairwise Diagnostic Scan
    pairs = [
        ("Dementia vs Normal", "Dementia", ["Normal"]),
        ("Dementia vs MCI", "Dementia", ["MCI"]),
        ("MCI vs Normal", "MCI", ["Normal"]),
        ("Dementia vs Non-Dementia", "Dementia", ["Normal", "MCI"]),
    ]
    uni_rows = []
    for c in valid_dyn_cols:
        sub = M[M[c].notna()]
        for pname, g_pos, g_neg_list in pairs:
            x1 = sub.loc[sub["group"] == g_pos, c].to_numpy(float)
            x0 = sub.loc[sub["group"].isin(g_neg_list), c].to_numpy(float)
            raw_u = epoch_auc(x1, x0)
            uni_rows.append({
                "feature": c,
                "comparison": pname,
                "n_pos": len(x1),
                "n_neg": len(x0),
                "med_pos": float(np.median(x1)),
                "med_neg": float(np.median(x0)),
                "univariate_AUC": max(raw_u, 1.0 - raw_u),
                "direction": "higher in pos" if raw_u >= 0.5 else "lower in pos",
                "p_value": float(stats.mannwhitneyu(x1, x0, alternative="two-sided").pvalue),
            })
    uni_df = pd.DataFrame(uni_rows)
    uni_df.to_csv(args.model_dir / "hurst_dynamics_univariate.csv", index=False)

    # 3. Nested Multivariable LRT & Wald Tests (exact un-imputed complete cases)
    lrt_rows = []
    dn_df = M[M["group"].isin(["Normal", "Dementia"])].copy()
    dn_df["y"] = (dn_df["group"] == "Dementia").astype(int)
    dr_df = M.copy()
    dr_df["y"] = (dr_df["group"] == "Dementia").astype(int)

    for c in valid_dyn_cols:
        res_dn = nested_lrt_and_wald(dn_df, "y", base_cols, c)
        res_dn.update({"outcome": "Dementia vs Normal", "feature": c})
        lrt_rows.append(res_dn)

        res_dr = nested_lrt_and_wald(dr_df, "y", base_cols, c)
        res_dr.update({"outcome": "Dementia vs Non-Dementia", "feature": c})
        lrt_rows.append(res_dr)

    lrt_df = pd.DataFrame(lrt_rows)[[
        "outcome", "feature", "n", "dyn_std_OR", "dyn_OR_lo", "dyn_OR_hi",
        "dyn_Wald_p", "LRT_chi2", "LRT_p", "hq4_Wald_p_in_full",
    ]]
    lrt_df.to_csv(args.model_dir / "hurst_dynamics_lrt.csv", index=False)

    # 4. Out-of-Fold CV on Full Finalized Cohort (n = 293, inside-fold median imputation)
    high_cov_cols = list(coll_df.loc[coll_df["n_valid"] >= int(0.85 * len(M)), "feature"])
    if not high_cov_cols:
        high_cov_cols = valid_dyn_cols

    dn_lrt_hc = lrt_df[(lrt_df["outcome"] == "Dementia vs Normal") & (lrt_df["feature"].isin(high_cov_cols))].sort_values("LRT_p")
    overnight_top = [c for c in dn_lrt_hc["feature"] if "bout" not in c][:3]
    bout_top = [c for c in dn_lrt_hc["feature"] if "bout" in c][:3]
    eval_cols_list = overnight_top + bout_top

    cv_sub = M.copy()
    y_multi = cv_sub["group"].map({g: i for i, g in enumerate(GROUPS)}).to_numpy()
    rskf = RepeatedStratifiedKFold(n_splits=args.n_splits, n_repeats=args.n_repeats, random_state=args.seed)

    model_specs = {"0_Baseline: h_q+4(auc_N2) + frac_N3 + age": base_cols}
    for c in eval_cols_list:
        model_specs[f"1_Base + {c}"] = base_cols + [c]

    fold_res = {m: {k: [] for k in ["dn", "dmci", "mnorm", "ovo", "drest"]} for m in model_specs}
    fold_res["2_Base + Nested_Best_Dynamic"] = {k: [] for k in ["dn", "dmci", "mnorm", "ovo", "drest"]}

    for tr, te in rskf.split(cv_sub, y_multi):
        ytr, yte = y_multi[tr], y_multi[te]

        def eval_cols(cols):
            Xtr = cv_sub.iloc[tr][cols].to_numpy(float)
            Xte = cv_sub.iloc[te][cols].to_numpy(float)
            clf = make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler(),
                LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000),
            )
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

        # Leak-free inside-fold selection across high-coverage dynamic features
        tr_dn = np.isin(ytr, [0, 2])
        ytr_dn = (ytr[tr_dn] == 2).astype(int)
        best_c, best_sc = high_cov_cols[0], -1.0
        for c in high_cov_cols:
            vals = cv_sub.iloc[tr][c].to_numpy(float)[tr_dn]
            ok = np.isfinite(vals)
            if ok.sum() > 20 and np.nanstd(vals[ok]) > 0:
                u = epoch_auc(vals[ok][ytr_dn[ok] == 1], vals[ok][ytr_dn[ok] == 0])
                sc = max(u, 1.0 - u)
                if sc > best_sc:
                    best_sc = sc
                    best_c = c
        dn, dm, mn, ovo, drest = eval_cols(base_cols + [best_c])
        fold_res["2_Base + Nested_Best_Dynamic"]["dn"].append(dn)
        fold_res["2_Base + Nested_Best_Dynamic"]["dmci"].append(dm)
        fold_res["2_Base + Nested_Best_Dynamic"]["mnorm"].append(mn)
        fold_res["2_Base + Nested_Best_Dynamic"]["ovo"].append(ovo)
        fold_res["2_Base + Nested_Best_Dynamic"]["drest"].append(drest)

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
    cv_df.to_csv(args.model_dir / "hurst_dynamics_cv.csv", index=False)

    dn_lrt = lrt_df[lrt_df["outcome"] == "Dementia vs Normal"].sort_values("LRT_p")
    dr_lrt = lrt_df[lrt_df["outcome"] == "Dementia vs Non-Dementia"].sort_values("LRT_p")
    dn_uni = uni_df[uni_df["comparison"] == "Dementia vs Normal"].sort_values("p_value")

    lines = [
        f"OVERNIGHT & WITHIN-BOUT HURST DYNAMICS EVALUATION (3MS < 78 / < 88, min_epochs = {args.min_epochs})",
        f"Stage code '4' mapped as: {'REM (AASM)' if four_is_rem else 'SWS/N3 (R&K)'}",
        f"Cohort matched: {len(comp) - missing_files} / {len(comp)} | Recon auc_N2 vs saved Spearman r = {recon_r:.4f} (MAE = {recon_mae:.4f}) | CV n = {len(cv_sub)}",
        "",
        "=== 1. Out-of-Fold Cross-Validation Comparison (Repeated 5-Fold x 20, n = 293) ===",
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
        "=== 5. Coverage & Collinearity Audit (Spearman r vs. Existing Predictors & 3MS) ===",
        coll_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
    ]
    txt = "\n".join(lines)
    print(txt)
    (args.model_dir / "hurst_dynamics_summary.txt").write_text(txt + "\n")

    # 5. 3-Panel Summary Figure
    plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.2))

    ax = axes[0]
    top_lrt = dn_lrt.head(12).iloc[::-1]
    y_pos = np.arange(len(top_lrt))
    neg_logp = -np.log10(np.clip(top_lrt["LRT_p"].to_numpy(), 1e-12, 1.0))
    cols_bar = ["#009E73" if p < 0.05 else "#888888" for p in top_lrt["LRT_p"]]
    ax.barh(y_pos, neg_logp, color=cols_bar, height=0.62)
    ax.axvline(-np.log10(0.05), color="#D55E00", ls="--", lw=1.2, label="p = 0.05")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f.replace("hq4__", "").replace("hqm4__", "q-4:").replace("deltah__", "Δh:") for f in top_lrt["feature"]], fontsize=8.0)
    ax.set_xlabel("Incremental LRT Significance (−log10 p)")
    ax.set_title("A. Incremental Fit Gain Over Base Model", loc="left", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2, frameon=False)

    ax = axes[1]
    f_bout = bout_top[0] if bout_top else dn_lrt_hc.iloc[0]["feature"]
    rng = np.random.default_rng(7)
    pal = {"Normal": "#0072B2", "MCI": "#E69F00", "Dementia": "#D55E00"}
    for idx, g in enumerate(GROUPS):
        vals = M.loc[M["group"] == g, f_bout].dropna().to_numpy(float)
        jit = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jit, vals, color=pal[g], alpha=0.5, s=22)
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax.plot([idx - 0.22, idx + 0.22], [med, med], color="black", lw=2.2)
        ax.errorbar([idx], [med], yerr=[[med - q25], [q75 - med]], color="black", lw=1.5, capsize=4)
    ax.axhline(0.0, color="gray", ls=":", lw=1)
    ax.set_xticks(range(3))
    ax.set_xticklabels(GROUPS)
    ax.set_ylabel(f_bout.replace("hq4__", ""))
    ax.set_title("B. Top Within-Bout Metric by Group", loc="left", fontweight="bold")

    ax = axes[2]
    plot_cv = cv_df.iloc[::-1]
    y_cv = np.arange(len(plot_cv))
    bar_c = ["#D55E00" if m.startswith("0_Baseline") else "#56B4E9" for m in plot_cv["model"]]
    ax.barh(y_cv, plot_cv["Dem_vs_Norm_AUC"], color=bar_c, height=0.62)
    base_val = cv_df.iloc[0]["Dem_vs_Norm_AUC"]
    ax.axvline(base_val, color="#D55E00", ls="--", lw=1.2)
    ax.set_yticks(y_cv)
    ax.set_yticklabels([m.split(": ")[-1].replace("1_Base + hq4__", "+ ").replace("2_Base + ", "+ ") for m in plot_cv["model"]], fontsize=8.0)
    ax.set_xlim(0.60, 0.78)
    ax.set_xlabel("Out-of-Fold ROC-AUC (Dementia vs. Normal)")
    ax.set_title("C. Cross-Validated AUC Comparison", loc="left", fontweight="bold")
    for idx, v in enumerate(plot_cv["Dem_vs_Norm_AUC"]):
        ax.text(v + 0.002, idx, f"{v:.3f}", va="center", fontsize=8.0)

    fig.tight_layout(pad=1.4)
    out_png = args.model_dir / "hurst_dynamics_eval.png"
    out_pdf = args.model_dir / "hurst_dynamics_eval.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"\nSaved Hurst dynamics report & figures to:\n  {args.model_dir / 'hurst_dynamics_summary.txt'}\n  {out_png}")


if __name__ == "__main__":
    sys.exit(main())
