"""Diagnostics engine for SCM residual fit and intervention/counterfactual support checks."""

from __future__ import annotations

import networkx as nx
import numpy as np

from cif.counterfactual_engine.structural_equations import StructuralEquationModel
from cif.schemas.counterfactual import (
    InterventionDiagnosticsReport,
    InterventionSupportCheck,
    SCMDiagnosticsReport,
)


class CounterfactualDiagnosticsEngine:
    """Computes residual diagnostics for SCMs and support/extrapolation checks for interventions."""

    @staticmethod
    def build_scm_diagnostics(
        equations: dict[str, StructuralEquationModel],
        *,
        sample_size: int,
        rows_dropped: int,
    ) -> SCMDiagnosticsReport:
        r2_vals = [eq.r_squared for eq in equations.values() if eq.r_squared is not None]
        resid_stds = [eq.residual_std for eq in equations.values()]
        collinearity_warnings: list[str] = []
        residual_summary: dict[str, dict[str, float]] = {}

        for var, eq in equations.items():
            if eq.condition_number is not None and eq.condition_number > 1e4:
                collinearity_warnings.append(
                    f"Structural equation for '{var}' has high parent collinearity (condition_number={eq.condition_number:.1f})."
                )
            if len(eq.residuals) > 0:
                residual_summary[var] = {
                    "mean": round(float(np.mean(eq.residuals)), 6),
                    "std": round(float(eq.residual_std), 6),
                    "min": round(float(np.min(eq.residuals)), 6),
                    "max": round(float(np.max(eq.residuals)), 6),
                }

        return SCMDiagnosticsReport(
            sample_size=sample_size,
            rows_dropped_for_missing=rows_dropped,
            equation_count=len(equations),
            mean_r_squared=round(float(np.mean(r2_vals)), 4) if r2_vals else None,
            max_residual_std=round(float(max(resid_stds)), 4) if resid_stds else None,
            residual_summary=residual_summary,
            collinearity_warnings=collinearity_warnings,
        )

    @staticmethod
    def check_intervention_support(
        equations: dict[str, StructuralEquationModel],
        interventions: dict[str, float],
    ) -> tuple[list[InterventionSupportCheck], list[str], list[str]]:
        """Check whether intervened values lie within observed [min, max] and [p05, p95] support."""
        checks: list[InterventionSupportCheck] = []
        out_of_range_vars: list[str] = []
        warnings: list[str] = []

        for var, val in interventions.items():
            eq = equations.get(var)
            if eq is None:
                continue
            out_range = bool(val < eq.observed_min or val > eq.observed_max)
            out_core = bool(val < eq.observed_p05 or val > eq.observed_p95)
            warn_parts: list[str] = []

            if out_range:
                out_of_range_vars.append(var)
                warn_parts.append(
                    f"Intervention do({var}={val}) is OUTSIDE observed range "
                    f"[{eq.observed_min:.4f}, {eq.observed_max:.4f}] — high linear extrapolation risk."
                )
            elif out_core and not eq.is_binary_observed:
                warn_parts.append(
                    f"Intervention do({var}={val}) lies in the extreme empirical tails outside "
                    f"[p05={eq.observed_p05:.4f}, p95={eq.observed_p95:.4f}]."
                )

            if eq.is_binary_observed and val not in (0.0, 1.0):
                warn_parts.append(
                    f"Variable '{var}' is binary (0/1) in observed data, but non-binary value {val} was requested."
                )

            warn_str = " ".join(warn_parts) if warn_parts else None
            if warn_str:
                warnings.append(warn_str)

            checks.append(
                InterventionSupportCheck(
                    variable=var,
                    intervened_value=float(val),
                    observed_min=round(eq.observed_min, 6),
                    observed_max=round(eq.observed_max, 6),
                    observed_p05=round(eq.observed_p05, 6),
                    observed_p95=round(eq.observed_p95, 6),
                    is_binary_observed=eq.is_binary_observed,
                    out_of_observed_range=out_range,
                    out_of_core_support=out_core,
                    warning=warn_str,
                )
            )

        return checks, out_of_range_vars, warnings

    @staticmethod
    def compute_affected_descendants(
        dg: nx.DiGraph,
        interventions: dict[str, float],
    ) -> tuple[list[str], list[str]]:
        affected: set[str] = set()
        for var in interventions:
            if var in dg:
                affected.update(nx.descendants(dg, var))
        affected_only = sorted(affected - set(interventions.keys()))
        unaffected = sorted(set(dg.nodes) - affected - set(interventions.keys()))
        return affected_only, unaffected

    def build_intervention_diagnostics(
        self,
        dg: nx.DiGraph,
        equations: dict[str, StructuralEquationModel],
        interventions: dict[str, float],
        *,
        n_samples_propagated: int,
    ) -> InterventionDiagnosticsReport:
        affected, unaffected = self.compute_affected_descendants(dg, interventions)
        checks, out_vars, warnings = self.check_intervention_support(equations, interventions)
        return InterventionDiagnosticsReport(
            affected_descendants=affected,
            unaffected_variables=unaffected,
            support_checks=checks,
            extrapolation_detected=len(out_vars) > 0 or len(warnings) > 0,
            extrapolation_warnings=warnings,
            n_samples_propagated=n_samples_propagated,
        )
