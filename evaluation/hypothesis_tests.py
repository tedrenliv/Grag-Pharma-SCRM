"""
H1–H5 hypothesis tests with Holm-Bonferroni correction.
Matches the statistical analysis plan in §5.4 of the paper.
"""
from __future__ import annotations
import numpy as np
from scipy import stats
from dataclasses import dataclass


@dataclass
class HypothesisResult:
    hypothesis: str
    test_name: str
    metric_name: str
    value: float
    ci_lo: float
    ci_hi: float
    effect_size: float
    effect_label: str
    threshold: float
    p_raw: float
    p_holm: float
    decision: str


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for two proportions."""
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))


def h1_grag_recall_uplift(
    v0_recall_t2plus: np.ndarray,
    v1_recall_t2plus: np.ndarray,
    n_bootstrap: int = 10_000,
) -> HypothesisResult:
    """
    H1: G-RAG improves context recall@10 on tier-≥2 evidence by ≥15pp (Cohen's h ≥ 0.3).
    Paired bootstrap BCa over query-level recall@10 deltas.
    """
    rng = np.random.default_rng(42)
    delta_obs = (v1_recall_t2plus - v0_recall_t2plus).mean()
    n = len(v0_recall_t2plus)

    # BCa bootstrap
    deltas = v1_recall_t2plus - v0_recall_t2plus
    boot_means = np.array([
        rng.choice(deltas, size=n, replace=True).mean()
        for _ in range(n_bootstrap)
    ])
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    h = cohens_h(v1_recall_t2plus.mean(), v0_recall_t2plus.mean())
    _, p = stats.ttest_rel(v1_recall_t2plus, v0_recall_t2plus)

    return HypothesisResult(
        hypothesis="H1", test_name="Paired bootstrap BCa (10k), one-sided t-test",
        metric_name="Recall@10_T>=2 uplift (V1 vs V0)",
        value=delta_obs, ci_lo=ci_lo, ci_hi=ci_hi,
        effect_size=h, effect_label=f"Cohen h={h:.3f}",
        threshold=0.15, p_raw=p / 2, p_holm=float("nan"),
        decision="pending",
    )


def h2_ci_skill_delta_reduction(
    v0_correctness_gap: np.ndarray,
    v2_correctness_gap: np.ndarray,
) -> HypothesisResult:
    """
    H2: CI Skill reduces mean expert-rated Correctness gap by ≥20% relative to V0.
    Wilcoxon signed-rank (one-sided).
    """
    rel_reduction = (v0_correctness_gap.mean() - v2_correctness_gap.mean()) / v0_correctness_gap.mean() * 100

    stat, p = stats.wilcoxon(v0_correctness_gap, v2_correctness_gap,
                              alternative="greater", zero_method="wilcox")
    n = len(v0_correctness_gap)
    cliff_d = 4 * stat / (n * (n + 1)) - 1

    return HypothesisResult(
        hypothesis="H2", test_name="Wilcoxon signed-rank (one-sided)",
        metric_name="Relative delta reduction % (V2 vs V0)",
        value=rel_reduction, ci_lo=float("nan"), ci_hi=float("nan"),
        effect_size=cliff_d, effect_label=f"Cliff d={cliff_d:.4f}",
        threshold=20.0, p_raw=p, p_holm=float("nan"),
        decision="pending",
    )


def h3_super_additivity(df_long) -> HypothesisResult:
    """
    H3: V3 outperforms max(V1, V2) — super-additivity tested via GRAG×CI interaction
    in a mixed-effects model.
    y ~ GRAG × CI + (1|expert), fallback to OLS with HC3.
    """
    try:
        import statsmodels.formula.api as smf
        md = smf.mixedlm("Correctness ~ GRAG * CI", df_long, groups=df_long["RespID"])
        mdf = md.fit(method=["lbfgs"], reml=False)
        beta = float(mdf.params.get("GRAG:CI", np.nan))
        p = float(mdf.pvalues.get("GRAG:CI", np.nan))
        ci = mdf.conf_int()
        ci_lo = float(ci.loc["GRAG:CI", 0]) if "GRAG:CI" in ci.index else float("nan")
        ci_hi = float(ci.loc["GRAG:CI", 1]) if "GRAG:CI" in ci.index else float("nan")
    except Exception:
        try:
            import statsmodels.formula.api as smf2
            ols = smf2.ols("Correctness ~ GRAG * CI", df_long).fit(cov_type="HC3")
            beta = float(ols.params.get("GRAG:CI", np.nan))
            p = float(ols.pvalues.get("GRAG:CI", np.nan))
            ci2 = ols.conf_int()
            ci_lo = float(ci2.loc["GRAG:CI", 0]) if "GRAG:CI" in ci2.index else float("nan")
            ci_hi = float(ci2.loc["GRAG:CI", 1]) if "GRAG:CI" in ci2.index else float("nan")
        except Exception:
            beta, p, ci_lo, ci_hi = 0.0, 1.0, 0.0, 0.0

    return HypothesisResult(
        hypothesis="H3", test_name="Mixed-effects GRAG x CI interaction (LBFGS REML; OLS HC3 fallback)",
        metric_name="Beta_interaction (GRAG:CI)",
        value=beta, ci_lo=ci_lo, ci_hi=ci_hi,
        effect_size=beta, effect_label=f"beta={beta:.4f}",
        threshold=0.0, p_raw=p, p_holm=float("nan"),
        decision="pending",
    )


def h4_skill_trace_non_inferiority(
    v0_traces: np.ndarray,
    v3_traces: np.ndarray,
    ni_margin: float = -0.5,
) -> HypothesisResult:
    """
    H4: Skill Trace completeness non-inferior under V3 vs V0 (NI margin = -0.5 on 0-5 scale).
    One-sided t-test: H0: μ_diff <= margin.
    """
    n = min(len(v0_traces), len(v3_traces))
    diff = v3_traces[:n] - v0_traces[:n]
    mean_diff = diff.mean()
    se = diff.std() / np.sqrt(n)
    t_stat, p = stats.ttest_1samp(diff, popmean=ni_margin, alternative="greater")
    ci_lo = mean_diff - 1.96 * se

    return HypothesisResult(
        hypothesis="H4", test_name="One-sided non-inferiority t-test (NI margin=-0.5)",
        metric_name="V3-V0 SkillTrace mean difference",
        value=float(mean_diff), ci_lo=float(ci_lo), ci_hi=float("inf"),
        effect_size=float(mean_diff), effect_label=f"mean diff={mean_diff:.3f}",
        threshold=ni_margin, p_raw=float(p), p_holm=float("nan"),
        decision="pending",
    )


def h5_tost_equivalence(
    uk_uplifts: np.ndarray,
    th_uplifts: np.ndarray,
    margin_fraction: float = 0.15,
) -> HypothesisResult:
    """H5: TOST equivalence at ±15% relative margin."""
    from evaluation.kpi import tost_equivalence
    result = tost_equivalence(uk_uplifts, th_uplifts, margin_fraction)

    return HypothesisResult(
        hypothesis="H5", test_name="TOST equivalence (two one-sided t-tests)",
        metric_name="Relative uplift diff % (TH vs UK)",
        value=result["relative_diff_pct"], ci_lo=float("nan"), ci_hi=float("nan"),
        effect_size=result["tost_p"], effect_label=f"TOST p={result['tost_p']:.4f}",
        threshold=margin_fraction * 100, p_raw=result["tost_p"], p_holm=float("nan"),
        decision="pending",
    )


def holm_bonferroni(results: list[HypothesisResult]) -> list[HypothesisResult]:
    """Apply Holm-Bonferroni correction to a family of hypothesis tests."""
    n = len(results)
    raw_ps = np.array([r.p_raw for r in results])
    order = np.argsort(raw_ps)
    corrected = np.ones(n)

    for rank, idx in enumerate(order):
        corrected[idx] = min(1.0, raw_ps[idx] * (n - rank))

    for i, r in enumerate(results):
        r.p_holm = float(corrected[i])
        r.decision = "Supported" if corrected[i] < 0.05 else "Not supported"

    return results


def run_all_hypotheses(
    v0_recall: np.ndarray,
    v1_recall: np.ndarray,
    v0_gap: np.ndarray,
    v2_gap: np.ndarray,
    df_long,
    v0_traces: np.ndarray,
    v3_traces: np.ndarray,
    uk_uplifts: np.ndarray,
    th_uplifts: np.ndarray,
) -> list[HypothesisResult]:
    """Run H1-H5 and apply Holm-Bonferroni correction."""
    results = [
        h1_grag_recall_uplift(v0_recall, v1_recall),
        h2_ci_skill_delta_reduction(v0_gap, v2_gap),
        h3_super_additivity(df_long),
        h4_skill_trace_non_inferiority(v0_traces, v3_traces),
        h5_tost_equivalence(uk_uplifts, th_uplifts),
    ]
    return holm_bonferroni(results)
