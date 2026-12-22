"""Explanation quality diagnostics: feature correlation checks, additivity checks, and assumption gaps."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cif.schemas.causal_discovery import CandidateCausalGraph, StandardEdgeType
from cif.schemas.explainability import ExplanationDiagnosticsReport


class ExplainabilityDiagnosticsEngine:
    """Audits collinearity instability, local additivity accuracy, and graph ambiguities."""

    CORRELATION_WARNING_THRESHOLD = 0.7

    def inspect_feature_correlations(
        self, df: pd.DataFrame, feature_columns: list[str]
    ) -> tuple[list[dict[str, Any]], list[str]]:
        numeric_cols = [c for c in feature_columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        if len(numeric_cols) < 2:
            return [], []

        corr_mat = df[numeric_cols].corr(numeric_only=True)
        correlated_pairs: list[dict[str, Any]] = []
        warnings: list[str] = []

        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                c1, c2 = numeric_cols[i], numeric_cols[j]
                val = float(corr_mat.iloc[i, j])
                if np.isfinite(val) and abs(val) >= self.CORRELATION_WARNING_THRESHOLD:
                    correlated_pairs.append(
                        {"feature_a": c1, "feature_b": c2, "pearson_r": round(val, 4)}
                    )

        if correlated_pairs:
            top = ", ".join(
                f"{p['feature_a']}~{p['feature_b']} (r={p['pearson_r']})"
                for p in correlated_pairs[:5]
            )
            warnings.append(
                f"Detected {len(correlated_pairs)} highly correlated feature pair(s) (|r| >= {self.CORRELATION_WARNING_THRESHOLD}): "
                f"{top}. Permutation importance, linear coefficients, and interventional SHAP attributions can split "
                "or distort credit arbitrarily across correlated predictors."
            )
        return correlated_pairs, warnings

    def build_predictive_diagnostics(
        self,
        df: pd.DataFrame,
        feature_columns: list[str],
        *,
        additivity_error: float | None = None,
        extra_notes: list[str] | None = None,
    ) -> ExplanationDiagnosticsReport:
        corr_pairs, stab_warnings = self.inspect_feature_correlations(df, feature_columns)
        notes = list(extra_notes or [])
        if additivity_error is not None:
            notes.append(f"Local attribution additivity check error: |sum(phi) + baseline - f(x)| = {additivity_error:.2e}.")
        return ExplanationDiagnosticsReport(
            correlated_feature_pairs=corr_pairs,
            attribution_stability_warnings=stab_warnings,
            additivity_check_error=round(additivity_error, 10) if additivity_error is not None else None,
            quality_notes=notes,
        )

    @staticmethod
    def build_graph_diagnostics(
        graph: CandidateCausalGraph,
        *,
        assumption_gaps: list[str] | None = None,
        quality_notes: list[str] | None = None,
    ) -> ExplanationDiagnosticsReport:
        unresolved = sum(1 for e in graph.edges if e.edge_type != StandardEdgeType.DIRECTED)
        gaps = list(assumption_gaps or [])
        if not graph.is_validated_causal_model:
            gaps.append("Source graph is a candidate causal structure, not an independently validated causal model.")
        if unresolved > 0:
            gaps.append(
                f"Graph contains {unresolved} undirected/unresolved edge(s); pathway interpretations cannot assume orientation."
            )
        return ExplanationDiagnosticsReport(
            graph_unresolved_edge_count=unresolved,
            assumption_gaps=gaps,
            quality_notes=list(quality_notes or []),
        )
