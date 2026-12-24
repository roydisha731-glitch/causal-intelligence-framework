"""Deterministic synthetic fixture builders for CI-independent backend regression tests.

Generates synthetic tabular datasets and persisted Discovery / Identification / SCM JSON artifacts
strictly inside pytest `tmp_path` directories so CI runs cleanly on a fresh checkout with zero
dependency on git-ignored local `data/raw/*` or `experiments/runs/*` files.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from cif.schemas.causal_discovery import (
    CandidateCausalGraph,
    CandidateGraphEdge,
    CandidateGraphNode,
    DiscoveryAlgorithmId,
    DiscoveryConfig,
    DiscoveryResultRecord,
    DomainKnowledgeConstraints,
    EdgeOrientationStatus,
    EdgeOrigin,
    GraphStructureType,
    GraphValidationReport,
    StandardEdgeType,
)
from cif.schemas.causal_identification import (
    AdjustmentSetCandidate,
    CausalQuery,
    CPDAGOrientationSummary,
    EstimandType,
    IdentificationMethodId,
    IdentificationResultRecord,
    IdentificationStatus,
    StudyDesignType,
)
from cif.schemas.common import DomainType, ProvenanceRecord
from cif.schemas.counterfactual import (
    SCMConfig,
    SCMDiagnosticsReport,
    SCMMethodId,
    SCMModelRecord,
    StructuralEquationSpec,
)


def write_synthetic_healthcare_csv(
    raw_dir: Path,
    *,
    dataset_id: str,
    n_rows: int = 300,
    seed: int = 202607,
) -> Path:
    """Write a deterministic synthetic healthcare cohort CSV with binary 0/1 treatment and healthy positivity."""
    rng = np.random.default_rng(seed)
    age = rng.integers(22, 82, size=n_rows)
    sex = rng.choice(["Female", "Male"], size=n_rows)
    comorbidity_count = rng.poisson(lam=1.4, size=n_rows).clip(0, 6)
    prior_admissions = rng.poisson(lam=0.8 + 0.25 * comorbidity_count, size=n_rows).clip(0, 5)
    baseline_severity = np.round(
        (2.5 + 0.04 * age + 0.65 * comorbidity_count + 0.45 * prior_admissions + rng.normal(0.0, 1.1, size=n_rows))
        .clip(1.0, 10.0),
        2,
    )
    # Moderate propensity logits ensuring strong overlap (positivity) across covariate strata
    logits = -0.4 + 0.01 * (age - 50) + 0.25 * (baseline_severity - 5.0) - 0.15 * comorbidity_count + 0.1 * prior_admissions
    propensity = 1.0 / (1.0 + np.exp(-logits))
    treatment_received = rng.binomial(1, propensity, size=n_rows)
    adherence_pct = np.round(
        (68.0 + 10.0 * treatment_received - 1.5 * baseline_severity + rng.normal(0.0, 9.0, size=n_rows)).clip(20.0, 100.0),
        1,
    )
    followup_days = rng.integers(30, 120, size=n_rows)
    recovery_score = np.round(
        (
            52.0
            + 9.5 * treatment_received
            + 0.22 * adherence_pct
            - 2.6 * baseline_severity
            - 0.12 * age
            - 1.4 * comorbidity_count
            - 1.1 * prior_admissions
            + rng.normal(0.0, 4.0, size=n_rows)
        ).clip(5.0, 100.0),
        2,
    )
    readm_logits = 1.2 - 0.045 * recovery_score + 0.2 * prior_admissions
    readmission_30d = rng.binomial(1, 1.0 / (1.0 + np.exp(-readm_logits)), size=n_rows)

    df = pd.DataFrame(
        {
            "record_id": [f"SYN-{i + 1:04d}" for i in range(n_rows)],
            "age": age,
            "sex": sex,
            "baseline_severity": baseline_severity,
            "comorbidity_count": comorbidity_count,
            "prior_admissions": prior_admissions,
            "treatment_received": treatment_received,
            "adherence_pct": adherence_pct,
            "followup_days": followup_days,
            "recovery_score": recovery_score,
            "readmission_30d": readmission_30d,
        }
    )
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / f"{dataset_id}_cif_synthetic_healthcare_causal_dataset.csv"
    df.to_csv(out_path, index=False)
    return out_path


def write_synthetic_phase4_csv(
    raw_dir: Path,
    *,
    dataset_id: str = "ds-263f78ab",
    n_rows: int = 450,
    seed: int = 202604,
) -> Path:
    """Write a deterministic 7-column synthetic numeric CSV for CPDAG orientation & SCM audit fixtures."""
    rng = np.random.default_rng(seed)
    x_cause = rng.normal(0.0, 1.0, size=n_rows)
    y_cause = rng.normal(0.0, 1.0, size=n_rows)
    z_collider = 0.8 * x_cause + 0.8 * y_cause + rng.normal(0.0, 0.5, size=n_rows)
    w_effect = 0.9 * z_collider + rng.normal(0.0, 0.5, size=n_rows)
    a_chain = rng.normal(0.0, 1.0, size=n_rows)
    b_chain = 0.7 * a_chain + rng.normal(0.0, 0.6, size=n_rows)
    c_chain = 0.7 * b_chain + rng.normal(0.0, 0.6, size=n_rows)

    df = pd.DataFrame(
        {
            "x_cause": np.round(x_cause, 5),
            "y_cause": np.round(y_cause, 5),
            "z_collider": np.round(z_collider, 5),
            "w_effect": np.round(w_effect, 5),
            "a_chain": np.round(a_chain, 5),
            "b_chain": np.round(b_chain, 5),
            "c_chain": np.round(c_chain, 5),
        }
    )
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / f"{dataset_id}_phase4_synthetic_test_fixture_only.csv"
    df.to_csv(out_path, index=False)
    return out_path


def write_discovery_result_fixture(
    disc_dir: Path,
    *,
    result_id: str,
    graph_id: str,
    dataset_id: str,
    nodes: list[str],
    edges: list[tuple[str, str, str]],
    structure_type: str = "dag",
    domain_type: str = "healthcare",
) -> Path:
    """Persist a schema-valid DiscoveryResultRecord JSON artifact inside `disc_dir / result_id / result.json`."""
    struct_enum = GraphStructureType(structure_type)
    is_dag = struct_enum == GraphStructureType.DAG
    is_partial = struct_enum == GraphStructureType.CPDAG_PARTIALLY_DIRECTED

    graph_nodes = [
        CandidateGraphNode(
            node_id=name,
            feature_name=name,
            source_dataset=dataset_id,
        )
        for name in nodes
    ]
    graph_edges = [
        CandidateGraphEdge(
            edge_id=f"e-{idx:03d}",
            source=src,
            target=dst,
            edge_type=StandardEdgeType(etype),
            discovery_method="pc",
            origin=EdgeOrigin.ALGORITHM_CANDIDATE,
            orientation_status=(
                EdgeOrientationStatus.DIRECTED if etype == "directed" else EdgeOrientationStatus.UNDIRECTED_EQUIVALENCE
            ),
        )
        for idx, (src, dst, etype) in enumerate(edges, start=1)
    ]
    candidate_graph = CandidateCausalGraph(
        graph_id=graph_id,
        name=f"Synthetic Fixture Graph {graph_id}",
        dataset_id=dataset_id,
        domain_type=DomainType(domain_type),
        structure_type=struct_enum,
        nodes=graph_nodes,
        edges=graph_edges,
    )
    validation = GraphValidationReport(
        valid=True,
        structure_type=struct_enum,
        is_dag=is_dag,
        is_partially_directed=is_partial,
        has_cycles=False,
    )
    record = DiscoveryResultRecord(
        result_id=result_id,
        graph_id=graph_id,
        dataset_id=dataset_id,
        dataset_version="raw",
        selected_variables=list(nodes),
        algorithm=DiscoveryAlgorithmId.PC,
        algorithm_display_name="PC (Constraint-Based)",
        random_seed=42,
        preprocessing_note="Synthetic CI fixture.",
        config=DiscoveryConfig(
            dataset_id=dataset_id,
            dataset_version="raw",
            algorithm=DiscoveryAlgorithmId.PC,
            selected_variables=list(nodes),
            random_seed=42,
        ),
        config_hash=hashlib.sha256(result_id.encode("utf-8")).hexdigest(),
        user_domain_knowledge=DomainKnowledgeConstraints(),
        candidate_graph=candidate_graph,
        graph_validation=validation,
        execution_duration_ms=12.0,
        provenance=ProvenanceRecord(source_id=f"synthetic-fixture:{result_id}"),
    )
    target_dir = disc_dir / result_id
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "result.json"
    out_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def write_stale_cid_8daf4a15_fixture(
    ident_dir: Path,
    *,
    dataset_id: str = "ds-7e1f819d",
    graph_id: str = "cg-f79c7032",
) -> Path:
    """Persist a historical stale temporally invalid identification record (`cid-8daf4a15`) for live revalidation tests."""
    rec = IdentificationResultRecord(
        identification_id="cid-8daf4a15",
        dataset_id=dataset_id,
        dataset_version="raw",
        graph_id=graph_id,
        graph_name=f"Synthetic Fixture Graph {graph_id}",
        graph_structure_type=GraphStructureType.DAG,
        graph_is_fully_directed=True,
        graph_is_validated_causal_model=False,
        graph_validation_status=True,
        treatment="baseline_severity",
        outcome="age",
        estimand_type=EstimandType.ATE,
        method=IdentificationMethodId.BACKDOOR,
        status=IdentificationStatus.IDENTIFIABLE_UNDER_ASSUMPTIONS,
        is_identifiable=True,
        identified_confounders=["recovery_score", "treatment_received"],
        recommended_adjustment_set=["recovery_score", "treatment_received"],
        valid_adjustment_sets=[
            AdjustmentSetCandidate(
                variables=["recovery_score", "treatment_received"],
                is_minimal=True,
                criterion="backdoor",
                blocks_all_backdoor_paths=True,
                contains_descendants_of_treatment=False,
                explanation="Historical pre-temporal-guard adjustment set fixture.",
            )
        ],
        study_design=StudyDesignType.OBSERVATIONAL,
        causal_sufficiency_assumed=True,
        unmeasured_confounding_possible=True,
        consistency_and_positivity_assumed=True,
        conditional_exchangeability_assumed=True,
        selection_bias_warning="Historical synthetic test fixture.",
        query=CausalQuery(
            dataset_id=dataset_id,
            dataset_version="raw",
            graph_id=graph_id,
            treatment="baseline_severity",
            outcome="age",
            method=IdentificationMethodId.BACKDOOR,
            estimand_type=EstimandType.ATE,
        ),
        config_hash=hashlib.sha256(b"cid-8daf4a15").hexdigest(),
        sample_size=300,
        execution_duration_ms=8.0,
        epistemic_disclaimer="Historical identification fixture preserved read-only for revalidation testing.",
    )
    target_dir = ident_dir / "cid-8daf4a15"
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "result.json"
    out_path.write_text(rec.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def write_cpdag_cid_d77b4bb2_fixture(
    ident_dir: Path,
    *,
    dataset_id: str = "ds-263f78ab",
    graph_id: str = "cg-c8c143b6",
) -> Path:
    """Persist a historical CPDAG refused identification record (`cid-d77b4bb2`) for read-only diagnostic hydration."""
    rec = IdentificationResultRecord(
        identification_id="cid-d77b4bb2",
        dataset_id=dataset_id,
        dataset_version="raw",
        graph_id=graph_id,
        graph_name=f"Synthetic Fixture Graph {graph_id}",
        graph_structure_type=GraphStructureType.CPDAG_PARTIALLY_DIRECTED,
        graph_is_fully_directed=False,
        graph_is_validated_causal_model=False,
        graph_validation_status=True,
        treatment="x_cause",
        outcome="y_cause",
        estimand_type=EstimandType.ATE,
        method=IdentificationMethodId.BACKDOOR,
        status=IdentificationStatus.INSUFFICIENT_GRAPH_INFORMATION,
        is_identifiable=False,
        identified_confounders=[],
        recommended_adjustment_set=None,
        valid_adjustment_sets=[],
        cpdag_orientation_summary=CPDAGOrientationSummary(
            has_unresolved_orientations=True,
            unresolved_edge_count=2,
            orientations_evaluated=4,
            orientations_truncated=False,
            all_orientations_identifiable=False,
            invariant_adjustment_sets=[],
            explanation=(
                "Evaluated 4 acyclic CPDAG orientation(s); no single adjustment set is invariant across all "
                "admissible orientations."
            ),
        ),
        study_design=StudyDesignType.OBSERVATIONAL,
        causal_sufficiency_assumed=True,
        unmeasured_confounding_possible=True,
        consistency_and_positivity_assumed=True,
        conditional_exchangeability_assumed=True,
        selection_bias_warning="Historical synthetic CPDAG test fixture.",
        query=CausalQuery(
            dataset_id=dataset_id,
            dataset_version="raw",
            graph_id=graph_id,
            treatment="x_cause",
            outcome="y_cause",
            method=IdentificationMethodId.BACKDOOR,
            estimand_type=EstimandType.ATE,
            unobserved_confounders=["Potential unmeasured common causes cannot be ruled out."],
            evaluate_admissible_cpdag_orientations=True,
        ),
        config_hash=hashlib.sha256(b"cid-d77b4bb2").hexdigest(),
        sample_size=450,
        execution_duration_ms=9.0,
        epistemic_disclaimer="Historical CPDAG identification fixture preserved read-only.",
    )
    target_dir = ident_dir / "cid-d77b4bb2"
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "result.json"
    out_path.write_text(rec.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def write_historical_scm_592528af_fixture(
    cf_dir: Path,
    *,
    dataset_id: str = "ds-a299080d",
    graph_id: str = "cg-2a081bbd",
) -> Path:
    """Persist a historical SCM record (`scm-592528af`) on disk with no in-memory residual state & mismatched graph owner."""
    topo = [
        "comorbidity_count",
        "prior_admissions",
        "treatment_received",
        "followup_days",
        "recovery_score",
        "readmission_30d",
        "age",
        "adherence_pct",
        "baseline_severity",
    ]
    parent_map: dict[str, list[str]] = {
        "comorbidity_count": [],
        "prior_admissions": [],
        "treatment_received": [],
        "followup_days": [],
        "recovery_score": [],
        "readmission_30d": [],
        "age": ["recovery_score", "treatment_received"],
        "adherence_pct": ["recovery_score", "treatment_received"],
        "baseline_severity": ["readmission_30d", "recovery_score", "treatment_received"],
    }
    equations = [
        StructuralEquationSpec(
            variable=var,
            parents=parent_map[var],
            equation_type="linear_additive_noise",
            intercept=1.0,
            coefficients={p: 0.25 for p in parent_map[var]},
            residual_mean=0.0,
            residual_std=1.0,
            r_squared=0.25 if parent_map[var] else None,
            sample_size=300,
            observed_min=0.0,
            observed_max=100.0,
            observed_p05=1.0,
            observed_p95=95.0,
            is_binary_observed=var in ("treatment_received", "readmission_30d"),
            condition_number=1.0,
            formula_display=f"{var} = 1.0000 + U_{var}",
        )
        for var in topo
    ]
    rec = SCMModelRecord(
        scm_id="scm-592528af",
        scm_name="Historical Synthetic SCM Fixture",
        dataset_id=dataset_id,
        dataset_version="raw",
        graph_id=graph_id,
        graph_name=f"Synthetic Fixture Graph {graph_id}",
        graph_structure_type="dag",
        graph_is_fully_directed=True,
        graph_independently_validated=False,
        identification_id=None,
        identification_compatible=False,
        method=SCMMethodId.LINEAR_ADDITIVE_NOISE,
        method_display_name="Linear Additive-Noise SCM",
        topological_order=topo,
        equations=equations,
        diagnostics=SCMDiagnosticsReport(
            sample_size=300,
            rows_dropped_for_missing=0,
            equation_count=len(equations),
            mean_r_squared=0.25,
            max_residual_std=1.0,
        ),
        study_design=StudyDesignType.OBSERVATIONAL,
        research_mode_unverified=True,
        config=SCMConfig(
            dataset_id=dataset_id,
            dataset_version="raw",
            graph_id=graph_id,
            method=SCMMethodId.LINEAR_ADDITIVE_NOISE,
            research_mode_acknowledged=True,
            random_seed=42,
        ),
        config_hash=hashlib.sha256(b"scm-592528af").hexdigest(),
        random_seed=42,
        execution_duration_ms=15.0,
        epistemic_disclaimer="Historical synthetic SCM fixture preserved read-only without in-memory residual state.",
    )
    target_dir = cf_dir / "scm-592528af"
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "result.json"
    out_path.write_text(rec.model_dump_json(indent=2), encoding="utf-8")
    return out_path
