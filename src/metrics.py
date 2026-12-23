"""Evaluation metrics, bootstrap confidence intervals, and statistical testing helpers."""

import numpy as np
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(y_true, y_pred, baseline_mae=None):
    """Compute RMSE (primary), MAE, R2, MAPE, SMAPE, NRMSE, and MASE."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mae = float(mean_absolute_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p))

    # Safe MAPE (for y_true >= 1.0 ug/m3 to avoid near-zero explosion, plus standard SMAPE)
    mask_pos = y_t >= 1.0
    mape = float(100.0 * np.mean(np.abs((y_t[mask_pos] - y_p[mask_pos]) / y_t[mask_pos]))) if mask_pos.any() else np.nan
    denom = np.abs(y_t) + np.abs(y_p)
    smape = float(100.0 * np.mean(2.0 * np.abs(y_t - y_p) / np.where(denom == 0, 1.0, denom)))
    nrmse = float(rmse / np.mean(y_t)) if np.mean(y_t) > 0 else np.nan
    mase = float(mae / baseline_mae) if (baseline_mae is not None and baseline_mae > 0) else np.nan

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mape": mape,
        "smape": smape,
        "nrmse": nrmse,
        "mase": mase,
    }


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=42):
    """Compute mean, std, and percentile bootstrap 95% CI across a vector of scores."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, np.nan, np.nan
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    if len(arr) == 1:
        return mean_val, std_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boot_means[b] = np.mean(sample)
    lo = float(np.percentile(boot_means, 100 * (alpha / 2.0)))
    hi = float(np.percentile(boot_means, 100 * (1.0 - alpha / 2.0)))
    return mean_val, std_val, lo, hi


def paired_statistical_tests(scores_a, scores_b, n_permutations=10000, n_boot=2000, seed=42):
    """Paired Wilcoxon signed-rank, exact/MC permutation test, bootstrap CI on delta, and effect size."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    diff = a - b
    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    delta = float(np.mean(diff))
    _, _, ci_lo, ci_hi = bootstrap_ci(diff, n_boot=n_boot, seed=seed)

    # Effect size: paired Cohen's d_z and Wilcoxon r approximation
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    cohens_dz = float(delta / sd_diff) if sd_diff > 1e-12 else 0.0

    # Paired Wilcoxon signed-rank test
    if np.allclose(diff, 0.0):
        w_pval = 1.0
        w_r = 0.0
    else:
        try:
            w_res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
            w_pval = float(w_res.pvalue)
            n = len(diff)
            # Rank-biserial correlation r = 1 - 2W / (n*(n+1)/2) signed by delta
            max_w = n * (n + 1) / 2.0
            w_r = float((1.0 - (2.0 * min(w_res.statistic, max_w - w_res.statistic)) / max_w) * np.sign(delta))
        except Exception:
            w_pval = 1.0
            w_r = 0.0

    # Paired sign-flip permutation test (exact for n<=10, Monte Carlo otherwise)
    rng = np.random.default_rng(seed)
    n = len(diff)
    obs_abs = abs(delta)
    if n <= 12:
        # Exact 2^n sign flips
        signs = np.array(np.meshgrid(*[[-1, 1]] * n)).T.reshape(-1, n)
        perm_means = np.abs((signs * diff).mean(axis=1))
        perm_pval = float(np.mean(perm_means >= obs_abs - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_permutations, n))
        perm_means = np.abs((signs * diff).mean(axis=1))
        perm_pval = float((np.sum(perm_means >= obs_abs - 1e-12) + 1) / (n_permutations + 1))

    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta": delta,
        "delta_ci_lower": ci_lo,
        "delta_ci_upper": ci_hi,
        "wilcoxon_p": w_pval,
        "wilcoxon_r": w_r,
        "cohens_dz": cohens_dz,
        "perm_p": perm_pval,
    }


def holm_bonferroni(p_values):
    """Apply Holm-Bonferroni step-down correction to a list of p-values."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    corrected = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, adj)
        corrected[idx] = running_max
    return corrected.tolist()


def ranking_agreement(imp_a, imp_b, top_k=5):
    """Compute Spearman rho and Jaccard top-k overlap between two feature importance vectors/dicts."""
    common = sorted(set(imp_a.keys()) & set(imp_b.keys()))
    if not common:
        return np.nan, np.nan
    vec_a = [imp_a[f] for f in common]
    vec_b = [imp_b[f] for f in common]
    rho, _ = spearmanr(vec_a, vec_b)
    top_a = set(sorted(common, key=lambda f: imp_a[f], reverse=True)[:top_k])
    top_b = set(sorted(common, key=lambda f: imp_b[f], reverse=True)[:top_k])
    jaccard = len(top_a & top_b) / max(1, len(top_a | top_b))
    return float(rho) if not np.isnan(rho) else 0.0, float(jaccard)
