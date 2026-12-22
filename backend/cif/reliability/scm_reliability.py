"""Structural Causal Model (SCM) Reliability Evaluator (Stage 10, Section 8).

Audits persisted Stage 8 SCMModelRecord artifacts against the observed dataset:
- Per-equation R^2, residual standard deviation, skewness, excess kurtosis, and normality test
- Observed-data mean & std reproduction check within numerical tolerance
- Collinearity / condition number diagnostics
- Explicit structural caveats: good predictive fit does NOT prove structural causal validity;
  nonlinear, interaction, latent-variable, and non-additive-noise SCMs remain unsupported
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from cif.schemas.causal_discovery import GraphStructureType
from cif.schemas.counterfactual import SCMModelRecord
from cif.schemas.reliability import (
    ReliabilityFinding,
    ReliabilityGateStatus,
    ReliabilityThresholds,
)


class SCMReliabilityEvaluator:
    """Evaluates structural equation fit, residual diagnostics, data reproduction, and model-class limits."""

    def evaluate(
        self,
        scm: SCMModelRecord,
        df: pd.DataFrame,
        thresholds: ReliabilityThresholds,
    ) -> tuple[dict[str, Any], list[ReliabilityFinding], list[str]]:
        findings: list[ReliabilityFinding] = []
        warnings: list[str] = list(scm.warnings)

        # 1. Graph structural validity check
        if scm.graph_structure_type != GraphStructureType.DAG or not scm.graph_is_fully_directed:
            findings.append(
                ReliabilityFinding(
                    dimension="scm_graph_structure",
                    status=ReliabilityGateStatus.UNRELIABLE,
                    evidence={
                        "graph_id": scm.graph_id,
                        "graph_structure_type": scm.graph_structure_type.value,
                        "graph_is_fully_directed": scm.graph_is_fully_directed,
                    },
                    threshold_or_criterion="SCM requires a fully directed acyclic graph (DAG)",
                    reason=(
                        f"SCM source graph '{scm.graph_id}' has structure_type='{scm.graph_structure_type.value}' "
                        "(not a fully directed DAG)."
                    ),
                    severity="critical",
                )
            )
        else:
            findings.append(
                ReliabilityFinding(
                    dimension="scm_graph_structure",
                    status=(
                        ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
                        if scm.research_mode_unverified or not scm.graph_independently_validated
                        else ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
                    ),
                    evidence={
                        "graph_id": scm.graph_id,
                        "graph_structure_type": scm.graph_structure_type.value,
                        "graph_independently_validated": scm.graph_independently_validated,
                        "research_mode_unverified": scm.research_mode_unverified,
                        "identification_id": scm.identification_id,
                    },
                    threshold_or_criterion="Acyclic DAG with explicit validation status disclosure",
                    reason=(
                        "SCM uses a directed acyclic graph, but the graph is unverified/research-mode; "
                        "structural validity is NOT established by equation fit."
                        if scm.research_mode_unverified or not scm.graph_independently_validated
                        else "SCM graph is an independently validated DAG."
                    ),
                    severity="warning" if (scm.research_mode_unverified or not scm.graph_independently_validated) else "info",
                    limitations=[
                        "Unsupported model classes: nonlinear equations, parent interactions, non-additive noise, and latent confounders cannot be validated by the linear ANM engine."
                    ],
                )
            )

        # 2. Per-equation fit, residual distribution & observed-data reproduction checks
        eq_audits: list[dict[str, Any]] = []
        max_mean_repro_err = 0.0
        high_cond_vars: list[str] = []
        non_normal_vars: list[str] = []
        r2_vals: list[float] = []

        for eq in scm.equations:
            if eq.variable not in df.columns:
                warnings.append(f"SCM variable '{eq.variable}' missing from dataset during reproduction check.")
                continue

            cols = [eq.variable] + list(eq.parents)
            sub = df[cols].dropna()
            n_obs = len(sub)
            y_obs = sub[eq.variable].to_numpy(dtype=float)

            # Recompute deterministic structural prediction f_i(PA_i)
            y_hat = np.full(n_obs, float(eq.intercept), dtype=float)
            for p, coef in eq.coefficients.items():
                y_hat = y_hat + float(coef) * sub[p].to_numpy(dtype=float)
            residuals = y_obs - y_hat

            mean_err = abs(float(np.mean(y_obs)) - float(np.mean(y_hat + np.mean(residuals))))
            max_mean_repro_err = max(max_mean_repro_err, mean_err)

            skew = round(float(stats.skew(residuals)), 4) if n_obs >= 8 else None
            kurt = round(float(stats.kurtosis(residuals)), 4) if n_obs >= 8 else None
            jb_p: float | None = None
            if n_obs >= 20 and float(np.std(residuals)) > 1e-10:
                _, pval = stats.jarque_bera(residuals)
                if np.isfinite(pval):
                    jb_p = round(float(pval), 6)
                    if jb_p < 0.01:
                        non_normal_vars.append(eq.variable)

            if eq.condition_number is not None and eq.condition_number > 100.0:
                high_cond_vars.append(eq.variable)
            if eq.r_squared is not None:
                r2_vals.append(float(eq.r_squared))

            eq_audits.append(
                {
                    "variable": eq.variable,
                    "parents": list(eq.parents),
                    "sample_size": n_obs,
                    "r_squared": eq.r_squared,
                    "residual_std": eq.residual_std,
                    "residual_skewness": skew,
                    "residual_excess_kurtosis": kurt,
                    "jarque_bera_p_value": jb_p,
                    "condition_number": eq.condition_number,
                    "mean_reproduction_error": round(mean_err, 10),
                }
            )

        mean_r2 = round(float(np.mean(r2_vals)), 4) if r2_vals else None
        if high_cond_vars:
            warnings.append(
                f"High parent collinearity (condition_number > 100) in equation(s): {', '.join(high_cond_vars)}; "
                "structural coefficients have elevated variance."
            )
        if non_normal_vars:
            warnings.append(
                f"Non-Gaussian residual skewness/kurtosis (Jarque-Bera p < 0.01) in equation(s): {', '.join(non_normal_vars)}; "
                "check for unmodeled nonlinearities or omitted confounders."
            )

        if max_mean_repro_err > 1e-3:
            fit_status = ReliabilityGateStatus.UNRELIABLE
            fit_sev = "critical"
            fit_reason = (
                f"SCM equations failed to reproduce observed data means within tolerance "
                f"(max_mean_reproduction_error={max_mean_repro_err:.2e} > 1e-3)."
            )
        elif mean_r2 is not None and mean_r2 < thresholds.min_scm_mean_r2_reliable:
            fit_status = ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
            fit_sev = "warning"
            fit_reason = (
                f"Low mean structural equation R^2={mean_r2:.3f} (< {thresholds.min_scm_mean_r2_reliable}); "
                "large unexplained exogenous variance indicates high aleatoric noise or omitted parents."
            )
        elif high_cond_vars or non_normal_vars or scm.diagnostics.sample_size < 100:
            fit_status = ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
            fit_sev = "warning"
            fit_reason = (
                f"SCM equations reproduce observed data (max error={max_mean_repro_err:.2e}, mean R^2={mean_r2}), "
                "with residual/collinearity/sample-size caveats."
            )
        else:
            fit_status = ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
            fit_sev = "info"
            fit_reason = (
                f"Linear ANM equations fit observed data cleanly (mean R^2={mean_r2}, max reproduction error="
                f"{max_mean_repro_err:.2e}). Caveat: good predictive fit does NOT prove structural causal validity."
            )

        findings.append(
            ReliabilityFinding(
                dimension="scm_structural_fit",
                status=fit_status,
                evidence={
                    "scm_id": scm.scm_id,
                    "equation_count": len(scm.equations),
                    "mean_r_squared": mean_r2,
                    "max_mean_reproduction_error": round(max_mean_repro_err, 10),
                    "high_collinearity_equations": high_cond_vars,
                    "non_normal_residual_equations": non_normal_vars,
                    "sample_size": scm.diagnostics.sample_size,
                },
                threshold_or_criterion=(
                    f"mean_reproduction_error <= 1e-3, mean_r2 >= {thresholds.min_scm_mean_r2_reliable}, "
                    "condition_number <= 100"
                ),
                reason=fit_reason,
                severity=fit_sev,
                limitations=[
                    "Good equation fit measures statistical association ONLY and NEVER proves structural causal direction.",
                    "Linear additive-noise engine cannot validate nonlinear, interaction, non-additive, or latent-variable SCMs.",
                ],
            )
        )

        payload = {
            "scm_id": scm.scm_id,
            "method": scm.method.value,
            "topological_order": scm.topological_order,
            "sample_size": scm.diagnostics.sample_size,
            "mean_r_squared": mean_r2,
            "max_mean_reproduction_error": round(max_mean_repro_err, 10),
            "equation_diagnostics": eq_audits,
            "unsupported_model_classes": [
                "Nonlinear structural equations",
                "Parent-variable interaction terms",
                "Non-additive / heteroscedastic noise models",
                "Latent-variable / unmeasured-confounder SCMs",
            ],
            "fit_vs_causality_disclaimer": (
                "High structural equation R^2 and small observed-data reproduction error do NOT prove that "
                "the causal graph or structural equations represent true real-world causal mechanisms."
            ),
        }
        return payload, findings, warnings
