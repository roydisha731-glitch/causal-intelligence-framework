"""Pre-discovery dataset, variable, missingness, and domain-constraint validator (Tasks 3 & 4).

Strict scientific guardrails:
- Never silently drops rows or columns.
- Never automatically label-encodes arbitrary categorical strings assuming causal meaning.
- Validates user domain constraints (required/forbidden/temporal) for conflicts and cycles prior to execution.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from cif.causal_discovery.algorithm_registry import CausalDiscoveryAlgorithmRegistry
from cif.schemas.causal_discovery import (
    DiscoveryAlgorithmId,
    DiscoveryConfig,
    DiscoveryValidationReport,
    DomainKnowledgeConstraints,
    GESScoreFunction,
    PCIndependenceTest,
)
from cif.schemas.common import MissingDataPolicy


class CausalDiscoveryValidator:
    """Validates dataset eligibility, variable types, missingness, and domain constraints."""

    def __init__(self, algorithm_registry: CausalDiscoveryAlgorithmRegistry) -> None:
        self.algorithm_registry = algorithm_registry

    def validate(
        self,
        df: pd.DataFrame,
        config: DiscoveryConfig,
    ) -> DiscoveryValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        missing_summary: dict[str, int] = {}
        constant_variables: list[str] = []
        unsupported_variables: list[str] = []
        constraint_conflicts: list[str] = []
        sample_size_warnings: list[str] = []

        # Ensure registered algorithm exists
        self.algorithm_registry.get(config.algorithm)

        row_count = int(len(df))
        if row_count == 0 or len(df.columns) == 0:
            errors.append("Dataset contains zero usable observations or zero columns.")
            return DiscoveryValidationReport(
                valid=False,
                dataset_id=config.dataset_id,
                dataset_version=config.dataset_version,
                algorithm=config.algorithm,
                selected_variables=list(config.selected_variables),
                row_count=row_count,
                errors=errors,
            )

        # 1. Validate selected variables exist
        available_cols = set(df.columns)
        missing_cols = [c for c in config.selected_variables if c not in available_cols]
        if missing_cols:
            errors.append(
                f"Selected variable(s) not found in dataset: {', '.join(missing_cols)}."
            )
            return DiscoveryValidationReport(
                valid=False,
                dataset_id=config.dataset_id,
                dataset_version=config.dataset_version,
                algorithm=config.algorithm,
                selected_variables=list(config.selected_variables),
                row_count=row_count,
                errors=errors,
            )

        # 2. Check missing values & explicit missing-data policy (NEVER silently drop rows)
        sub_df = df[config.selected_variables]
        for col in config.selected_variables:
            n_miss = int(sub_df[col].isna().sum())
            if n_miss > 0:
                missing_summary[col] = n_miss

        effective_rows = row_count
        if missing_summary:
            if config.missing_data_policy == MissingDataPolicy.COMPLETE_CASE_EXPLICIT:
                complete_df = sub_df.dropna()
                effective_rows = int(len(complete_df))
                dropped = row_count - effective_rows
                warnings.append(
                    f"Explicit complete_case_explicit policy will analyze {effective_rows} of {row_count} rows "
                    f"({dropped} incomplete row(s) excluded without modifying raw data). "
                    "Complete-case analysis can introduce selection bias if data are not MCAR."
                )
                if effective_rows == 0:
                    errors.append(
                        "No complete observations remain across selected variables under complete_case_explicit."
                    )
            else:
                errors.append(
                    f"Missing values detected in variable(s): {missing_summary}. "
                    f"Policy '{config.missing_data_policy.value}' does not permit running causal discovery on "
                    "incomplete matrices. Preprocess missingness explicitly in Stage 2 or choose "
                    "'complete_case_explicit' if scientifically justified."
                )

        analysis_df = sub_df.dropna() if (missing_summary and config.missing_data_policy == MissingDataPolicy.COMPLETE_CASE_EXPLICIT) else sub_df

        # 3. Validate variable types, numeric validity, constants, and discrete vs continuous compatibility
        requires_discrete = (
            config.algorithm == DiscoveryAlgorithmId.PC
            and config.independence_test in (PCIndependenceTest.CHISQ, PCIndependenceTest.GSQ)
        ) or (
            config.algorithm == DiscoveryAlgorithmId.GES
            and config.score_function == GESScoreFunction.LOCAL_SCORE_BDEU
        )

        for col in config.selected_variables:
            series = analysis_df[col]
            if series.dropna().empty:
                unsupported_variables.append(col)
                errors.append(f"Variable '{col}' has zero non-null values.")
                continue

            if pd.api.types.is_datetime64_any_dtype(series):
                unsupported_variables.append(col)
                errors.append(
                    f"Datetime variable '{col}' is unsupported directly in {config.algorithm.value}; "
                    "engineer explicit numeric temporal representations first."
                )
                continue

            is_num = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
            if not is_num:
                unsupported_variables.append(col)
                errors.append(
                    f"Variable '{col}' has non-numeric dtype '{series.dtype}'. "
                    "CIF does not silently encode categorical strings into numbers because arbitrary "
                    "encoding may distort causal meaning. Explicitly encode or select numeric variables in Stage 2."
                )
                continue

            arr = series.dropna().to_numpy(dtype=float)
            if not np.isfinite(arr).all():
                unsupported_variables.append(col)
                errors.append(f"Variable '{col}' contains non-finite (+/-inf) numeric values.")
                continue

            if int(pd.Series(arr).nunique()) <= 1:
                constant_variables.append(col)
                errors.append(
                    f"Variable '{col}' is constant (zero variance) and cannot be tested for conditional independence."
                )
                continue

            if requires_discrete:
                # Verify values are integer-valued discrete states
                if not np.all(np.isclose(arr, np.round(arr))):
                    unsupported_variables.append(col)
                    errors.append(
                        f"Variable '{col}' has continuous fractional values, which are incompatible with "
                        f"discrete method '{config.independence_test.value if config.algorithm == DiscoveryAlgorithmId.PC else config.score_function.value}'."
                    )

        # 4. Detect duplicate identical columns (collinearity breaks Fisher-Z precision matrix inversion)
        if not errors and len(analysis_df) > 1:
            cols = list(config.selected_variables)
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    if np.allclose(
                        analysis_df[cols[i]].to_numpy(dtype=float),
                        analysis_df[cols[j]].to_numpy(dtype=float),
                        equal_nan=True,
                    ):
                        warnings.append(
                            f"Variables '{cols[i]}' and '{cols[j]}' are numerically identical (perfect collinearity), "
                            "which may destabilize conditional independence tests or score computations."
                        )

        # 5. Sample-size checks
        p = len(config.selected_variables)
        if effective_rows < max(10, p + 2):
            errors.append(
                f"Insufficient sample size ({effective_rows} rows for {p} variables); "
                f"at least {max(10, p + 2)} complete observations are required."
            )
        elif effective_rows < max(50, 10 * p):
            msg = (
                f"Limited sample size ({effective_rows} complete rows for {p} variables; recommended >= {max(50, 10 * p)}). "
                "Conditional independence tests and score comparisons have elevated Type II error and orientation instability."
            )
            sample_size_warnings.append(msg)
            warnings.append(msg)

        # 6. Validate domain knowledge constraints (Task 4)
        dk_errors, dk_warnings = self._validate_domain_knowledge(
            config.selected_variables, config.domain_knowledge
        )
        constraint_conflicts.extend(dk_errors)
        errors.extend(dk_errors)
        warnings.extend(dk_warnings)

        if config.domain_knowledge.suspected_latent_confounders:
            warnings.append(
                "Suspected latent confounders declared ("
                + ", ".join(config.domain_knowledge.suspected_latent_confounders)
                + "). Both PC and GES assume Causal Sufficiency (no unmeasured confounding); "
                "interpret discovered edges with caution."
            )

        return DiscoveryValidationReport(
            valid=len(errors) == 0,
            dataset_id=config.dataset_id,
            dataset_version=config.dataset_version,
            algorithm=config.algorithm,
            selected_variables=list(config.selected_variables),
            row_count=effective_rows,
            errors=errors,
            warnings=warnings,
            missing_value_summary=missing_summary,
            constant_variables=constant_variables,
            unsupported_variables=unsupported_variables,
            constraint_conflicts=constraint_conflicts,
            sample_size_warnings=sample_size_warnings,
        )

    @staticmethod
    def _validate_domain_knowledge(
        selected_variables: list[str],
        dk: DomainKnowledgeConstraints,
    ) -> tuple[list[str], list[str]]:
        errors: list[str] = []
        warnings: list[str] = []
        selected_set = set(selected_variables)

        req_pairs: set[tuple[str, str]] = set()
        forb_pairs: set[tuple[str, str]] = set()

        for edge in dk.required_edges:
            if edge.source == edge.target:
                errors.append(f"Required edge self-loop '{edge.source} -> {edge.target}' is prohibited.")
            if edge.source not in selected_set or edge.target not in selected_set:
                errors.append(
                    f"Required edge '{edge.source} -> {edge.target}' references variable(s) not in selected_variables."
                )
            req_pairs.add((edge.source, edge.target))

        for edge in dk.forbidden_edges:
            if edge.source == edge.target:
                warnings.append(f"Forbidden self-loop '{edge.source} -> {edge.target}' is redundant.")
            if edge.source not in selected_set or edge.target not in selected_set:
                errors.append(
                    f"Forbidden edge '{edge.source} -> {edge.target}' references variable(s) not in selected_variables."
                )
            forb_pairs.add((edge.source, edge.target))

        # Direct contradiction between required and forbidden edges
        overlap = req_pairs.intersection(forb_pairs)
        for src, tgt in sorted(overlap):
            errors.append(
                f"Conflicting constraint: edge '{src} -> {tgt}' is declared both required and forbidden."
            )

        # Temporal tier validation
        var_to_tier: dict[str, int] = {}
        for tier_spec in dk.temporal_tiers:
            for var in tier_spec.variables:
                if var not in selected_set:
                    errors.append(
                        f"Temporal tier {tier_spec.tier} references variable '{var}' not in selected_variables."
                    )
                elif var in var_to_tier and var_to_tier[var] != tier_spec.tier:
                    errors.append(
                        f"Variable '{var}' is assigned to multiple conflicting temporal tiers "
                        f"({var_to_tier[var]} and {tier_spec.tier})."
                    )
                else:
                    var_to_tier[var] = tier_spec.tier

        # Required edges must respect temporal ordering (cannot point backward in time)
        for src, tgt in sorted(req_pairs):
            if src in var_to_tier and tgt in var_to_tier and var_to_tier[src] > var_to_tier[tgt]:
                errors.append(
                    f"Conflicting constraint: required edge '{src} -> {tgt}' violates temporal ordering "
                    f"(tier {var_to_tier[src]} -> tier {var_to_tier[tgt]})."
                )

        # Required edges alone must not form a directed cycle
        if req_pairs:
            g = nx.DiGraph()
            g.add_edges_from(req_pairs)
            cycles = list(nx.simple_cycles(g))
            if cycles:
                cycle_str = " -> ".join(cycles[0] + [cycles[0][0]])
                errors.append(
                    f"Conflicting constraint: user-specified required edges form a directed cycle ({cycle_str})."
                )

        return errors, warnings
