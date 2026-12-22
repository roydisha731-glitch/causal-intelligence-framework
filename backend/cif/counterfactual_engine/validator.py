"""Validation and Scientific Eligibility Safeguards for Stage 8 SCMs, Interventions, and Counterfactuals."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

from cif.causal_discovery.graph_validator import CausalGraphValidator
from cif.causal_discovery.temporal_guard import audit_graph_temporal_contradictions
from cif.counterfactual_engine.diagnostics import CounterfactualDiagnosticsEngine
from cif.counterfactual_engine.registry import SCMMethodRegistry
from cif.counterfactual_engine.structural_equations import (
    LinearAdditiveNoiseEquation,
    StructuralEquationModel,
)
from cif.domain_adapters import DomainAdapterRegistry
from cif.schemas.causal_discovery import CandidateCausalGraph, GraphStructureType, StandardEdgeType
from cif.schemas.causal_identification import IdentificationResultRecord
from cif.schemas.common import MissingDataPolicy
from cif.schemas.counterfactual import (
    CounterfactualRequest,
    InterventionRequest,
    InterventionValidationReport,
    SCMConfig,
    SCMMethodId,
    SCMValidationReport,
)
from cif.schemas.dataset import DatasetMetadata


class CounterfactualValidator:
    """Enforces DAG acyclicity, data eligibility, identification compatibility, and scientific safeguards."""

    MIN_ROWS = 20

    def __init__(
        self,
        method_registry: SCMMethodRegistry | None = None,
        graph_validator: CausalGraphValidator | None = None,
        diagnostics: CounterfactualDiagnosticsEngine | None = None,
    ) -> None:
        self._registry = method_registry or SCMMethodRegistry()
        self._graph_validator = graph_validator or CausalGraphValidator()
        self._diagnostics = diagnostics or CounterfactualDiagnosticsEngine()

    def validate_scm_config(
        self,
        config: SCMConfig,
        graph: CandidateCausalGraph,
        df: pd.DataFrame,
        dataset_meta: DatasetMetadata,
        *,
        identification: IdentificationResultRecord | None = None,
        domain_registry: DomainAdapterRegistry | None = None,
    ) -> SCMValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        unsupported_cols: list[str] = []
        missing_summary: dict[str, int] = {}
        refusal_reason: str | None = None
        topo_order: list[str] = []

        if self._registry.get_method(config.method) is None:
            errors.append(f"Unsupported SCM method '{config.method}'.")

        # 0. Strict graph-to-dataset association check (prevent cross-dataset graph leakage)
        if graph.dataset_id and graph.dataset_id != config.dataset_id:
            msg = (
                f"Candidate graph '{graph.graph_id}' belongs to dataset '{graph.dataset_id}', "
                f"which does not match SCM config dataset '{config.dataset_id}'. "
                "Refusing to fit an SCM across mismatched dataset/graph artifacts."
            )
            refusal_reason = refusal_reason or msg
            errors.append(msg)
        if (
            graph.dataset_version
            and config.dataset_version
            and graph.dataset_version != config.dataset_version
        ):
            warnings.append(
                f"Candidate graph '{graph.graph_id}' was discovered on dataset_version='{graph.dataset_version}', "
                f"whereas SCM config specifies dataset_version='{config.dataset_version}'."
            )

        # 1. Strict DAG & acyclicity check (no silent orientation of CPDAGs!)
        graph_val = self._graph_validator.validate(graph)
        if not graph_val.valid:
            errors.append(
                f"Candidate graph '{graph.graph_id}' failed structural validation: {'; '.join(graph_val.errors)}"
            )
        if graph_val.has_cycles:
            refusal_reason = (
                f"Graph '{graph.graph_id}' contains directed cycles; structural causal models require an acyclic DAG."
            )
            errors.append(refusal_reason)

        non_directed = [e for e in graph.edges if e.edge_type != StandardEdgeType.DIRECTED]
        if non_directed or graph_val.structure_type != GraphStructureType.DAG:
            msg = (
                f"Graph '{graph.graph_id}' has structure '{graph_val.structure_type.value}' with "
                f"{len(non_directed)} undirected/unresolved edge(s). CIF refuses to silently convert "
                "a CPDAG into a DAG for structural equation fitting. Supply a scientifically justified, "
                "explicitly validated DAG orientation (e.g., via documented temporal_tiers or "
                "forbidden/required edges in Stage 4 Causal Discovery) before fitting an SCM."
            )
            refusal_reason = refusal_reason or msg
            errors.append(msg)

        # 2. Latent nodes check (cannot fit exact additive-noise SCM equations with unobserved nodes)
        latent_nodes = [n.node_id for n in graph.nodes if n.is_latent]
        if latent_nodes:
            msg = (
                f"Graph '{graph.graph_id}' declares latent/unobserved node(s) {latent_nodes}. "
                "Linear additive-noise SCM abduction requires all graph variables to be observed (Causal Sufficiency)."
            )
            refusal_reason = refusal_reason or msg
            errors.append(msg)

        # 2b. Temporal ordering, immutable-root, and causal role contradiction safeguards
        temporal_contradictions = audit_graph_temporal_contradictions(
            graph, dataset_meta, domain_registry=domain_registry
        )
        if temporal_contradictions:
            msg = (
                f"Candidate graph '{graph.graph_id}' contains {len(temporal_contradictions)} temporal/domain "
                "contradiction(s): "
                + " ".join(temporal_contradictions)
                + " Supply explicit temporal_tiers / forbidden_edges in Stage 4 Causal Discovery before fitting an SCM."
            )
            refusal_reason = refusal_reason or msg
            errors.append(msg)

        # 3. Research-mode / graph-validation safeguard (Section 5)
        if not config.graph_independently_validated and not config.research_mode_acknowledged:
            msg = (
                f"Candidate graph '{graph.graph_id}' is not marked independently validated. "
                "To construct a research-mode candidate SCM, explicitly set research_mode_acknowledged=True "
                "acknowledging that outputs are assumption-dependent and unverified."
            )
            refusal_reason = refusal_reason or msg
            errors.append(msg)

        # 4. Stage 6 Identification compatibility & ownership check (when provided)
        if identification is not None:
            if identification.dataset_id != config.dataset_id:
                msg = (
                    f"Stage 6 identification '{identification.identification_id}' belongs to dataset "
                    f"'{identification.dataset_id}', which does not match SCM dataset '{config.dataset_id}'. "
                    "Refusing to link identification across mismatched datasets."
                )
                refusal_reason = refusal_reason or msg
                errors.append(msg)
            if identification.graph_id != graph.graph_id:
                msg = (
                    f"Stage 6 identification '{identification.identification_id}' referenced graph "
                    f"'{identification.graph_id}', which does not match SCM graph '{graph.graph_id}'. "
                    "Refusing to link identification across mismatched graphs."
                )
                refusal_reason = refusal_reason or msg
                errors.append(msg)
            if not identification.is_identifiable:
                msg = (
                    f"Referenced Stage 6 identification '{identification.identification_id}' reported "
                    f"status='{identification.status.value}' (NOT identifiable). Refusing SCM construction."
                )
                refusal_reason = refusal_reason or msg
                errors.append(msg)
            else:
                warnings.append(
                    f"Identification-backed context: Stage 6 identification '{identification.identification_id}' "
                    "provides graphical identifiability for population estimands, but does NOT by itself validate "
                    "individual-level structural equation functional forms."
                )
        else:
            warnings.append(
                "No verified Stage 6 identification_id linked: fitting proceeds strictly in exploratory "
                "research mode (assumption-dependent structural fit), distinct from identification-backed "
                "causal analysis."
            )

        # 5. Variable availability & numeric type checks (no silent encoding!)
        node_names = [n.node_id for n in graph.nodes if not n.is_latent]
        missing_cols = [c for c in node_names if c not in df.columns]
        if missing_cols:
            msg = f"Graph node(s) missing from dataset '{config.dataset_id}': {', '.join(missing_cols)}."
            refusal_reason = refusal_reason or msg
            errors.append(msg)

        present_cols = [c for c in node_names if c in df.columns]
        for col in present_cols:
            if not pd.api.types.is_numeric_dtype(df[col]):
                unsupported_cols.append(col)
                errors.append(
                    f"Variable '{col}' has unsupported non-numeric dtype '{df[col].dtype}'. "
                    "CIF will not silently encode categorical or string variables into structural equations."
                )

        # 6. Explicit missing-data policy check (never silently drop!)
        sample_size = 0
        if present_cols and not unsupported_cols:
            sub = df[present_cols]
            missing_summary = {c: int(sub[c].isna().sum()) for c in present_cols if int(sub[c].isna().sum()) > 0}
            n_missing_rows = int(sub.isna().any(axis=1).sum())
            if n_missing_rows > 0:
                if config.missing_data_policy in (
                    MissingDataPolicy.FAIL_ON_MISSING,
                    MissingDataPolicy.FLAG_AND_PRESERVE,
                ):
                    errors.append(
                        f"Dataset has {n_missing_rows} row(s) with missing values across SCM variables "
                        f"({missing_summary}) under missing_data_policy='{config.missing_data_policy.value}'. "
                        "Use Stage 2 preprocessing or explicitly select 'complete_case_explicit'."
                    )
                elif config.missing_data_policy == MissingDataPolicy.COMPLETE_CASE_EXPLICIT:
                    warnings.append(
                        f"Explicit complete_case_explicit policy will drop {n_missing_rows} row(s) with missing values."
                    )
                else:
                    errors.append(f"Unsupported missing_data_policy '{config.missing_data_policy.value}' for SCM fitting.")

            clean = sub.dropna()
            sample_size = int(len(clean))
            if sample_size < self.MIN_ROWS:
                errors.append(
                    f"Usable sample size ({sample_size}) is below minimum required ({self.MIN_ROWS}) for SCM fitting."
                )
            else:
                for col in present_cols:
                    vals = clean[col].to_numpy(dtype=float)
                    if not np.all(np.isfinite(vals)):
                        errors.append(f"Variable '{col}' contains non-finite (+/-inf) values.")

        # 7. Topological ordering & structural equation family vs actual variable-type validation
        binary_nodes: list[str] = []
        binary_children: list[str] = []
        continuous_nodes: list[str] = []
        recommended_method: SCMMethodId | None = None

        if present_cols and not unsupported_cols:
            clean_types_df = df[present_cols].dropna()
            if len(clean_types_df) > 0:
                dg_types = nx.DiGraph()
                dg_types.add_nodes_from(present_cols)
                for e in graph.edges:
                    if e.edge_type == StandardEdgeType.DIRECTED and e.source in dg_types and e.target in dg_types:
                        dg_types.add_edge(e.source, e.target)
                for col in present_cols:
                    vals = clean_types_df[col].to_numpy(dtype=float)
                    if not np.all(np.isfinite(vals)):
                        continue
                    uniq = sorted(float(v) for v in np.unique(vals))
                    if uniq == [0.0, 1.0]:
                        binary_nodes.append(col)
                        if dg_types.in_degree(col) > 0:
                            binary_children.append(col)
                    else:
                        continuous_nodes.append(col)
                recommended_method = (
                    SCMMethodId.MIXED_LINEAR_LOGISTIC
                    if binary_nodes
                    else SCMMethodId.LINEAR_ADDITIVE_NOISE
                )

        if not errors:
            dg = nx.DiGraph()
            dg.add_nodes_from(node_names)
            for e in graph.edges:
                dg.add_edge(e.source, e.target)
            if nx.is_directed_acyclic_graph(dg):
                topo_order = list(nx.topological_sort(dg))
            else:
                errors.append("Graph failed NetworkX DAG topological sort check.")

            if config.method == SCMMethodId.LINEAR_ADDITIVE_NOISE and binary_nodes:
                if binary_children:
                    warnings.append(
                        f"Binary (0/1) endogenous child variable(s) {binary_children} are modeled via unconstrained "
                        "Linear Additive-Noise (Linear Probability Model), whose predictions can fall outside [0, 1] "
                        "and are NOT valid probabilities. Targeting these binary outcomes in interventions/counterfactuals "
                        "is blocked under linear_additive_noise; use method='mixed_linear_logistic' instead."
                    )
                else:
                    warnings.append(
                        f"Binary (0/1) root variable(s) {binary_nodes} detected under linear_additive_noise; "
                        "do not interpret linear residuals as calibrated binary probabilities. "
                        "Consider method='mixed_linear_logistic' for explicit logistic binary modeling."
                    )

        if not config.graph_independently_validated:
            warnings.append(
                "Research-mode SCM: candidate graph has not been independently validated; "
                "all intervention and counterfactual outputs will be labeled assumption-dependent and unverified."
            )

        return SCMValidationReport(
            valid=len(errors) == 0,
            eligible=len(errors) == 0 and refusal_reason is None,
            refusal_reason=refusal_reason if errors else None,
            dataset_id=config.dataset_id,
            dataset_version=config.dataset_version,
            graph_id=graph.graph_id,
            identification_id=config.identification_id,
            graph_structure_type=graph_val.structure_type,
            topological_order=topo_order,
            sample_size=sample_size,
            missing_value_summary=missing_summary,
            unsupported_columns=unsupported_cols,
            binary_variables=binary_nodes,
            binary_endogenous_children=binary_children,
            continuous_variables=continuous_nodes,
            recommended_method=recommended_method,
            errors=errors,
            warnings=warnings,
        )

    def validate_intervention(
        self,
        request: InterventionRequest,
        dg: nx.DiGraph,
        equations: dict[str, StructuralEquationModel],
        dataset_meta: DatasetMetadata,
        *,
        domain_registry: DomainAdapterRegistry | None = None,
        scm_method: SCMMethodId = SCMMethodId.LINEAR_ADDITIVE_NOISE,
    ) -> InterventionValidationReport:
        errors: list[str] = []
        warnings: list[str] = []
        refusal_reason: str | None = None

        scm_nodes = set(equations.keys())
        intervened = list(request.interventions.keys())

        if request.target_outcome not in scm_nodes:
            errors.append(f"Target outcome '{request.target_outcome}' is not a variable in SCM '{request.scm_id}'.")
        else:
            target_eq = equations[request.target_outcome]
            if (
                scm_method == SCMMethodId.LINEAR_ADDITIVE_NOISE
                and isinstance(target_eq, LinearAdditiveNoiseEquation)
                and target_eq.is_binary_observed
                and len(target_eq.parents) > 0
            ):
                msg = (
                    f"Target outcome '{request.target_outcome}' is a binary (0/1) endogenous variable with parents "
                    f"{target_eq.parents}. Under linear_additive_noise, unconstrained linear predictions can fall "
                    "outside [0, 1] and must NOT be treated as valid probabilities. Refit the SCM with "
                    "method='mixed_linear_logistic' before evaluating interventions or counterfactuals on this outcome."
                )
                refusal_reason = refusal_reason or msg
                errors.append(msg)

        for var, val in request.interventions.items():
            if var not in scm_nodes:
                errors.append(f"Intervened variable '{var}' is not a variable in SCM '{request.scm_id}'.")
                continue
            if not np.isfinite(val):
                errors.append(f"Intervention value for '{var}' must be a finite number.")
                continue
            eq = equations[var]
            if eq.is_binary_observed:
                if val < 0.0 or val > 1.0:
                    msg = (
                        f"Invalid intervention do({var}={val}): '{var}' is a binary (0/1) variable; "
                        "values outside [0, 1] are invalid."
                    )
                    refusal_reason = refusal_reason or msg
                    errors.append(msg)
                elif val not in (0.0, 1.0) and (
                    not request.allow_extrapolation or scm_method == SCMMethodId.MIXED_LINEAR_LOGISTIC
                ):
                    msg = (
                        f"Invalid non-binary intervention do({var}={val}): '{var}' is a binary (0/1) variable "
                        "and requires an intervention value in {0, 1}."
                    )
                    refusal_reason = refusal_reason or msg
                    errors.append(msg)
            if var == request.target_outcome:
                msg = (
                    f"Cannot simultaneously intervene on '{var}' and query '{var}' as the target outcome "
                    "(intervention trivially fixes the outcome)."
                )
                refusal_reason = refusal_reason or msg
                errors.append(msg)

        # Domain adapter prohibited-intervention guard (preserves multi-domain ethical safety!)
        if domain_registry is not None:
            try:
                adapter = domain_registry.get(dataset_meta.domain.domain_type)
                prohibited = {p.lower() for p in adapter.get_prohibited_interventions()}
                violated = [v for v in intervened if v.lower() in prohibited]
                if violated:
                    msg = (
                        f"Domain adapter '{adapter.domain_type.value}' prohibits intervening on immutable/protected "
                        f"variable(s): {', '.join(violated)}."
                    )
                    refusal_reason = refusal_reason or msg
                    errors.append(msg)
            except Exception:
                pass

        if request.reference_interventions is not None:
            for r_var, r_val in request.reference_interventions.items():
                if r_var not in scm_nodes:
                    errors.append(f"Reference intervention variable '{r_var}' is not in SCM '{request.scm_id}'.")
                if not np.isfinite(r_val):
                    errors.append(f"Reference intervention value for '{r_var}' must be finite.")

        affected, _ = self._diagnostics.compute_affected_descendants(dg, request.interventions)
        checks, out_vars, ext_warnings = self._diagnostics.check_intervention_support(
            equations, request.interventions
        )

        if request.target_outcome in scm_nodes and request.target_outcome not in affected:
            warnings.append(
                f"Target outcome '{request.target_outcome}' is NOT a causal descendant of intervened variable(s) "
                f"{intervened} in the SCM DAG; structural effect of this intervention on '{request.target_outcome}' is 0."
            )

        if out_vars and not request.allow_extrapolation:
            msg = (
                f"Intervention refused because allow_extrapolation=False and variable(s) {out_vars} "
                "lie outside observed empirical support."
            )
            refusal_reason = refusal_reason or msg
            errors.append(msg)

        warnings.extend(ext_warnings)

        return InterventionValidationReport(
            valid=len(errors) == 0,
            eligible=len(errors) == 0 and refusal_reason is None,
            refusal_reason=refusal_reason if errors else None,
            scm_id=request.scm_id,
            target_outcome=request.target_outcome,
            intervened_variables=intervened,
            affected_descendants=affected,
            out_of_range_variables=out_vars,
            support_checks=checks,
            extrapolation_warnings=ext_warnings,
            errors=errors,
            warnings=warnings,
        )

    def validate_counterfactual(
        self,
        request: CounterfactualRequest,
        dg: nx.DiGraph,
        equations: dict[str, StructuralEquationModel],
        dataset_meta: DatasetMetadata,
        factual_obs: dict[str, float],
        *,
        domain_registry: DomainAdapterRegistry | None = None,
        scm_method: SCMMethodId = SCMMethodId.LINEAR_ADDITIVE_NOISE,
    ) -> InterventionValidationReport:
        # Reuse intervention checks first
        as_interv = InterventionRequest(
            scm_id=request.scm_id,
            interventions=request.interventions,
            target_outcome=request.target_outcome,
            confidence_level=request.confidence_level,
            allow_extrapolation=request.allow_extrapolation,
            random_seed=request.random_seed,
        )
        base = self.validate_intervention(
            as_interv,
            dg,
            equations,
            dataset_meta,
            domain_registry=domain_registry,
            scm_method=scm_method,
        )
        errors = list(base.errors)
        refusal = base.refusal_reason

        # Check all required endogenous variables are observed for exact abduction
        scm_nodes = set(equations.keys())
        missing_factual = sorted(scm_nodes - set(factual_obs.keys()))
        if missing_factual:
            msg = (
                f"Cannot perform exact exogenous noise abduction: factual_observation is missing required "
                f"SCM variable(s) {missing_factual}. CIF refuses to fabricate missing individual observations."
            )
            refusal = refusal or msg
            errors.append(msg)

        for k, v in factual_obs.items():
            if k in scm_nodes and (v is None or not np.isfinite(float(v))):
                msg = f"Factual observation for '{k}' is missing or non-finite; abduction cannot proceed."
                refusal = refusal or msg
                errors.append(msg)

        return base.model_copy(
            update={
                "valid": len(errors) == 0,
                "eligible": len(errors) == 0 and refusal is None,
                "refusal_reason": refusal if errors else None,
                "errors": errors,
            }
        )
