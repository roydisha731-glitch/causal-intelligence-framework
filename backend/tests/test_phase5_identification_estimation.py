"""Phase 5 Tests: Causal Identification (Stage 6) and Causal Effect Estimation (Stage 7).

NOTE: All datasets generated in this test module are controlled synthetic test fixtures
used strictly for software verification. They are NOT empirical research findings.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient


def _upload_df(
    client: TestClient,
    df: pd.DataFrame,
    filename: str = "synthetic_phase5_fixture.csv",
    treatment: str = "treatment",
    outcome: str = "outcome",
    confounders: str = "conf1,conf2",
) -> str:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": (filename, buf.getvalue().encode("utf-8"), "text/csv")},
        data={
            "name": f"Synthetic Fixture ({filename})",
            "description": "Controlled synthetic test fixture for Phase 5 verification only.",
            "domain_type": "healthcare",
            "treatment_column": treatment,
            "outcome_column": outcome,
            "confounder_columns": confounders,
        },
    )
    assert resp.status_code == 201, resp.text
    return str(resp.json()["dataset_id"])


def _make_confounded_binary_fixture(n: int = 500, seed: int = 123, true_ate: float = 2.0) -> pd.DataFrame:
    """Controlled synthetic DGP: conf1, conf2 -> treatment -> outcome; conf1, conf2 -> outcome; mediator M."""
    rng = np.random.default_rng(seed)
    conf1 = rng.normal(0.0, 1.0, n)
    conf2 = rng.normal(0.0, 1.0, n)
    proxy_parent = 0.8 * conf1 + rng.normal(0.0, 0.5, n)
    logits = 0.65 * conf1 - 0.55 * conf2
    prob = 1.0 / (1.0 + np.exp(-logits))
    treatment = (rng.uniform(0.0, 1.0, n) < prob).astype(int)
    mediator = 1.0 * treatment + rng.normal(0.0, 0.5, n)
    outcome = true_ate * treatment + 1.4 * conf1 - 1.1 * conf2 + rng.normal(0.0, 0.8, n)
    return pd.DataFrame(
        {
            "conf1": conf1,
            "conf2": conf2,
            "proxy_parent": proxy_parent,
            "treatment": treatment,
            "mediator": mediator,
            "outcome": outcome,
        }
    )


def _make_positivity_violation_fixture(n: int = 300, seed: int = 99) -> pd.DataFrame:
    """Controlled synthetic fixture with severe overlap violation and rare-arm tail units (extreme weights)."""
    rng = np.random.default_rng(seed)
    conf1 = rng.normal(0.0, 1.0, n)
    logits = 9.0 * conf1
    prob = 1.0 / (1.0 + np.exp(-logits))
    treatment = (rng.uniform(0.0, 1.0, n) < prob).astype(int)
    # Flip 4 extreme-tail units to create genuinely extreme inverse-probability weights (>20)
    tail_pos = np.argsort(conf1)[-2:]
    tail_neg = np.argsort(conf1)[:2]
    treatment[tail_pos] = 0
    treatment[tail_neg] = 1
    outcome = 1.5 * treatment + 2.0 * conf1 + rng.normal(0.0, 0.5, n)
    return pd.DataFrame({"conf1": conf1, "treatment": treatment, "outcome": outcome})


def _make_inline_graph(
    graph_id: str,
    dataset_id: str,
    nodes: list[str],
    edges: list[tuple[str, str, str]],
    structure_type: str = "dag",
    latent_nodes: set[str] | None = None,
) -> dict:
    latent = latent_nodes or set()
    node_objs = [
        {
            "node_id": n,
            "feature_name": n,
            "data_type": "continuous",
            "variable_role": "unassigned",
            "source_dataset": dataset_id,
            "domain_type": "healthcare",
            "temporal_tier": None,
            "is_latent": n in latent,
            "domain_metadata": {},
        }
        for n in nodes
    ]
    edge_objs = [
        {
            "edge_id": f"e{i}",
            "source": src,
            "target": tgt,
            "edge_type": etype,
            "discovery_method": "synthetic_test_fixture",
            "origin": "user_domain_knowledge",
            "orientation_status": "directed" if etype == "directed" else "undirected_equivalence",
            "stability_frequency": None,
            "supporting_metadata": {},
        }
        for i, (src, tgt, etype) in enumerate(edges)
    ]
    return {
        "graph_id": graph_id,
        "name": f"Synthetic Test Graph ({graph_id})",
        "dataset_id": dataset_id,
        "dataset_version": "raw",
        "domain_type": "healthcare",
        "structure_type": structure_type,
        "epistemic_status": "causal_hypothesized",
        "is_validated_causal_model": False,
        "nodes": node_objs,
        "edges": edge_objs,
        "directed_edge_count": sum(1 for _, _, t in edges if t == "directed"),
        "undirected_edge_count": sum(1 for _, _, t in edges if t == "undirected"),
        "partially_directed_edge_count": sum(1 for _, _, t in edges if t == "partially_directed"),
        "unresolved_edge_count": sum(1 for _, _, t in edges if t == "unresolved"),
        "user_specified_edge_count": len(edges),
        "algorithm_candidate_edge_count": 0,
    }


def test_list_identification_methods_and_effect_estimators(client: TestClient) -> None:
    m_resp = client.get("/api/v1/causal-identification/methods")
    assert m_resp.status_code == 200
    methods = m_resp.json()
    assert {m["method_id"] for m in methods} == {"backdoor", "frontdoor", "instrumental_variable"}
    for m in methods:
        assert len(m["statistical_assumptions"]) >= 3
        assert len(m["known_limitations"]) >= 2

    e_resp = client.get("/api/v1/causal-estimation/estimators")
    assert e_resp.status_code == 200
    estimators = e_resp.json()
    assert {e["estimator_id"] for e in estimators} == {
        "outcome_regression_g_computation",
        "iptw",
        "propensity_score_matching",
        "doubly_robust_aipw",
        "linear_adjustment",
    }
    for e in estimators:
        assert len(e["statistical_assumptions"]) >= 3
        assert len(e["known_limitations"]) >= 2


def test_backdoor_identification_confounders_and_multiple_adjustment_sets(client: TestClient) -> None:
    df = _make_confounded_binary_fixture(n=300)
    ds_id = _upload_df(client, df)

    # DAG: conf1 -> treatment, conf1 -> outcome, conf2 -> treatment, conf2 -> outcome,
    # conf1 -> proxy_parent, treatment -> mediator -> outcome, treatment -> outcome
    graph = _make_inline_graph(
        "cg-backdoor-multi",
        ds_id,
        ["conf1", "conf2", "proxy_parent", "treatment", "mediator", "outcome"],
        [
            ("conf1", "treatment", "directed"),
            ("conf1", "outcome", "directed"),
            ("conf2", "treatment", "directed"),
            ("conf2", "outcome", "directed"),
            ("conf1", "proxy_parent", "directed"),
            ("treatment", "mediator", "directed"),
            ("mediator", "outcome", "directed"),
            ("treatment", "outcome", "directed"),
        ],
    )

    resp = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": graph,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
        },
    )
    assert resp.status_code == 201, resp.text
    rec = resp.json()
    assert rec["status"] == "identifiable_under_assumptions"
    assert rec["is_identifiable"] is True
    assert rec["graph_is_validated_causal_model"] is False
    assert set(rec["identified_confounders"]) == {"conf1", "conf2"}
    assert rec["recommended_adjustment_set"] == ["conf1", "conf2"]

    # Multiple valid adjustment sets: ['conf1', 'conf2'] (minimal) and ['conf1', 'conf2', 'proxy_parent']
    sets = [s["variables"] for s in rec["valid_adjustment_sets"]]
    assert ["conf1", "conf2"] in sets
    assert ["conf1", "conf2", "proxy_parent"] in sets
    # Mediator (descendant of treatment) must NEVER appear in any valid backdoor adjustment set
    assert all("mediator" not in s for s in sets)

    # Retrieval endpoints work and file is persisted immutably
    adj_resp = client.get(f"/api/v1/causal-identification/results/{rec['identification_id']}/adjustment-sets")
    assert adj_resp.status_code == 200
    assert len(adj_resp.json()) >= 2
    assert Path(rec["storage_path"]).exists()


def test_frontdoor_and_instrumental_variable_identification(client: TestClient) -> None:
    df = _make_confounded_binary_fixture(n=250)
    ds_id = _upload_df(client, df)

    # Frontdoor DAG with unobserved confounder U -> treatment & U -> outcome, mediated solely by mediator
    fd_graph = _make_inline_graph(
        "cg-frontdoor",
        ds_id,
        ["U_latent", "treatment", "mediator", "outcome"],
        [
            ("U_latent", "treatment", "directed"),
            ("U_latent", "outcome", "directed"),
            ("treatment", "mediator", "directed"),
            ("mediator", "outcome", "directed"),
        ],
        latent_nodes={"U_latent"},
    )
    fd_resp = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": fd_graph,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "frontdoor",
        },
    )
    assert fd_resp.status_code == 201, fd_resp.text
    fd_rec = fd_resp.json()
    assert fd_rec["is_identifiable"] is True
    assert fd_rec["recommended_adjustment_set"] == ["mediator"]
    assert any(c["satisfies_frontdoor"] and c["mediators"] == ["mediator"] for c in fd_rec["frontdoor_candidates"])

    # Backdoor on the same latent-confounded graph must NOT be identifiable
    bd_fail = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": fd_graph,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
        },
    )
    assert bd_fail.status_code == 201
    assert bd_fail.json()["is_identifiable"] is False
    assert bd_fail.json()["status"] == "not_identifiable"

    # IV DAG: proxy_parent -> treatment -> outcome, U_latent -> treatment, U_latent -> outcome
    iv_graph = _make_inline_graph(
        "cg-iv",
        ds_id,
        ["proxy_parent", "U_latent", "treatment", "outcome"],
        [
            ("proxy_parent", "treatment", "directed"),
            ("U_latent", "treatment", "directed"),
            ("U_latent", "outcome", "directed"),
            ("treatment", "outcome", "directed"),
        ],
        latent_nodes={"U_latent"},
    )
    iv_resp = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": iv_graph,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "instrumental_variable",
            "candidate_instruments": ["proxy_parent"],
        },
    )
    assert iv_resp.status_code == 201, iv_resp.text
    iv_rec = iv_resp.json()
    assert iv_rec["is_identifiable"] is True
    assert iv_rec["iv_assessments"][0]["instrument"] == "proxy_parent"
    assert iv_rec["iv_assessments"][0]["eligible_under_graph"] is True


def test_cpdag_unresolved_orientation_and_invalid_queries(client: TestClient) -> None:
    df = _make_confounded_binary_fixture(n=200)
    ds_id = _upload_df(client, df)

    # Partially directed CPDAG: conf1 -- treatment (undirected), conf1 -> outcome, treatment -> outcome
    cpdag = _make_inline_graph(
        "cg-cpdag-unresolved",
        ds_id,
        ["conf1", "treatment", "outcome"],
        [
            ("conf1", "treatment", "undirected"),
            ("conf1", "outcome", "directed"),
            ("treatment", "outcome", "directed"),
        ],
        structure_type="cpdag_partially_directed",
    )

    # Default behavior: must NOT silently convert CPDAG to DAG
    resp_default = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": cpdag,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
        },
    )
    assert resp_default.status_code == 201
    rec_default = resp_default.json()
    assert rec_default["is_identifiable"] is False
    assert rec_default["status"] == "insufficient_graph_information"
    assert rec_default["cpdag_orientation_summary"]["has_unresolved_orientations"] is True

    # Explicit orientation evaluation: conf1 -> treatment requires adjusting for conf1,
    # while treatment -> conf1 makes conf1 a descendant of treatment (forbidding adjustment!).
    # Therefore NO invariant adjustment set exists -> must STILL report insufficient_graph_information!
    resp_eval = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": cpdag,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
            "evaluate_admissible_cpdag_orientations": True,
        },
    )
    assert resp_eval.status_code == 201
    rec_eval = resp_eval.json()
    assert rec_eval["is_identifiable"] is False
    assert rec_eval["status"] == "insufficient_graph_information"
    assert rec_eval["cpdag_orientation_summary"]["orientations_evaluated"] == 2

    # Invalid cyclic graph must fail validation
    cyclic = _make_inline_graph(
        "cg-cyclic",
        ds_id,
        ["conf1", "treatment", "outcome"],
        [
            ("treatment", "outcome", "directed"),
            ("outcome", "treatment", "directed"),
        ],
        structure_type="cyclic_invalid",
    )
    val_cyc = client.post(
        "/api/v1/causal-identification/validate",
        json={
            "dataset_id": ds_id,
            "inline_graph": cyclic,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
        },
    )
    assert val_cyc.status_code == 200
    assert val_cyc.json()["valid"] is False

    # Invalid query: treatment == outcome
    val_same = client.post(
        "/api/v1/causal-identification/validate",
        json={
            "dataset_id": ds_id,
            "inline_graph": cpdag,
            "treatment": "treatment",
            "outcome": "treatment",
            "method": "backdoor",
        },
    )
    assert val_same.status_code == 200
    assert val_same.json()["valid"] is False


@pytest.mark.parametrize(
    "estimator_id",
    [
        "outcome_regression_g_computation",
        "iptw",
        "propensity_score_matching",
        "doubly_robust_aipw",
        "linear_adjustment",
    ],
)
def test_all_five_estimators_recover_synthetic_ate_with_diagnostics_and_provenance(
    client: TestClient, estimator_id: str
) -> None:
    df = _make_confounded_binary_fixture(n=550, seed=42, true_ate=2.0)
    ds_id = _upload_df(client, df)
    dag = _make_inline_graph(
        "cg-est-dag",
        ds_id,
        ["conf1", "conf2", "treatment", "outcome"],
        [
            ("conf1", "treatment", "directed"),
            ("conf1", "outcome", "directed"),
            ("conf2", "treatment", "directed"),
            ("conf2", "outcome", "directed"),
            ("treatment", "outcome", "directed"),
        ],
    )
    id_resp = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": dag,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
        },
    )
    assert id_resp.status_code == 201
    ident_id = id_resp.json()["identification_id"]

    est_resp = client.post(
        "/api/v1/causal-estimation/run",
        json={
            "identification_id": ident_id,
            "estimator": estimator_id,
            "bootstrap_replicates": 30,
            "random_seed": 42,
            "use_cross_fitting": estimator_id == "doubly_robust_aipw",
        },
    )
    assert est_resp.status_code == 201, est_resp.text
    rec = est_resp.json()
    assert rec["status"] == "estimated_under_assumptions"
    assert rec["causal_effect_identified"] is True
    assert rec["graph_is_validated_causal_model"] is False
    assert rec["study_design"] == "observational"
    assert Path(rec["storage_path"]).exists()

    # Ground-truth synthetic ATE is 2.0 (unadjusted naive diff is ~2.7 due to positive confounding)
    ate = rec["ate"]
    assert ate["estimate"] is not None
    assert 1.5 <= ate["estimate"] <= 2.5, f"{estimator_id} ATE={ate['estimate']}"
    assert ate["standard_error"] is not None and ate["standard_error"] > 0
    assert ate["ci_lower"] < ate["estimate"] < ate["ci_upper"]

    # ATT supported on binary treatment
    assert rec["att"]["supported"] is True
    assert rec["att"]["estimate"] is not None

    # Diagnostics & balance checks
    diag = rec["diagnostics"]
    assert diag["sample_size"] == 550
    assert diag["treated_count"] + diag["control_count"] == 550
    assert len(diag["covariate_balance"]) == 2
    if estimator_id in ("iptw", "doubly_robust_aipw", "propensity_score_matching"):
        assert diag["max_abs_smd_after"] is not None
        assert diag["max_abs_smd_after"] < diag["max_abs_smd_before"]

    # Retrieve diagnostics endpoint directly
    d_resp = client.get(f"/api/v1/causal-estimation/results/{rec['estimation_id']}/diagnostics")
    assert d_resp.status_code == 200
    assert d_resp.json()["sample_size"] == 550


def test_refusals_positivity_violation_reproducibility_and_comparison(client: TestClient) -> None:
    # 1. Refusal when Stage 6 did NOT identify the query
    df_ok = _make_confounded_binary_fixture(n=250, seed=7)
    ds_ok = _upload_df(client, df_ok)
    unident_graph = _make_inline_graph(
        "cg-unident",
        ds_ok,
        ["U_latent", "treatment", "outcome"],
        [
            ("U_latent", "treatment", "directed"),
            ("U_latent", "outcome", "directed"),
            ("treatment", "outcome", "directed"),
        ],
        latent_nodes={"U_latent"},
    )
    id_unident = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_ok,
            "inline_graph": unident_graph,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
        },
    ).json()["identification_id"]

    refused = client.post(
        "/api/v1/causal-estimation/run",
        json={"identification_id": id_unident, "estimator": "doubly_robust_aipw"},
    )
    assert refused.status_code == 422
    assert refused.json()["error_code"] == "CAUSAL_ESTIMATION_REFUSED"

    # 2. Severe positivity violation & extreme weights triggers refusal on IPTW
    df_bad = _make_positivity_violation_fixture(n=300, seed=99)
    ds_bad = _upload_df(client, df_bad, filename="positivity_bad.csv", confounders="conf1")
    bad_dag = _make_inline_graph(
        "cg-positivity",
        ds_bad,
        ["conf1", "treatment", "outcome"],
        [
            ("conf1", "treatment", "directed"),
            ("conf1", "outcome", "directed"),
            ("treatment", "outcome", "directed"),
        ],
    )
    id_bad = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_bad,
            "inline_graph": bad_dag,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
        },
    ).json()["identification_id"]

    pos_resp = client.post(
        "/api/v1/causal-estimation/run",
        json={
            "identification_id": id_bad,
            "estimator": "iptw",
            "strict_positivity_refusal": True,
            "bootstrap_replicates": 20,
        },
    )
    assert pos_resp.status_code == 201, pos_resp.text
    pos_rec = pos_resp.json()
    assert pos_rec["status"] == "refused_positivity_violation"
    assert pos_rec["ate"]["estimate"] is None
    assert pos_rec["diagnostics"]["weight_diagnostics"]["extreme_weight_count"] > 0
    assert pos_rec["diagnostics"]["propensity_overlap"]["positivity_adequate"] is False

    # 3. Reproducibility & comparison on valid DAG (never overwrites prior artifacts)
    good_dag = _make_inline_graph(
        "cg-good-cmp",
        ds_ok,
        ["conf1", "conf2", "treatment", "outcome"],
        [
            ("conf1", "treatment", "directed"),
            ("conf1", "outcome", "directed"),
            ("conf2", "treatment", "directed"),
            ("conf2", "outcome", "directed"),
            ("treatment", "outcome", "directed"),
        ],
    )
    id_good = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_ok,
            "inline_graph": good_dag,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
        },
    ).json()["identification_id"]

    r1 = client.post(
        "/api/v1/causal-estimation/run",
        json={"identification_id": id_good, "estimator": "doubly_robust_aipw", "random_seed": 42},
    ).json()
    r2 = client.post(
        "/api/v1/causal-estimation/run",
        json={"identification_id": id_good, "estimator": "doubly_robust_aipw", "random_seed": 42},
    ).json()
    r3 = client.post(
        "/api/v1/causal-estimation/run",
        json={"identification_id": id_good, "estimator": "linear_adjustment", "random_seed": 42},
    ).json()

    assert r1["estimation_id"] != r2["estimation_id"]
    assert r1["ate"]["estimate"] == r2["ate"]["estimate"]
    assert r1["ate"]["standard_error"] == r2["ate"]["standard_error"]

    cmp_resp = client.post(
        "/api/v1/causal-estimation/compare",
        json={"estimation_ids": [r1["estimation_id"], r3["estimation_id"]]},
    )
    assert cmp_resp.status_code == 200
    cmp_data = cmp_resp.json()
    assert cmp_data["same_identification_context"] is True
    assert cmp_data["sign_consistent"] is True
    assert "do NOT prove causal identification" in cmp_data["interpretation_note"]

    # 4. Invalid adjustment set rejected by Stage 7 validator
    bad_adj = client.post(
        "/api/v1/causal-estimation/validate",
        json={
            "identification_id": id_good,
            "estimator": "linear_adjustment",
            "adjustment_variables": ["conf1"],  # omits conf2!
        },
    )
    assert bad_adj.status_code == 200
    assert bad_adj.json()["valid"] is False


def test_discovery_to_identification_to_estimation_persistence_and_invalid_associations(
    tmp_path: Path,
) -> None:
    """Verify full Stage 4 -> Stage 6 -> disk reload -> Stage 7 pipeline and refusal safeguards."""
    from cif.core.config import CIFSettings
    from cif.core.registry import create_default_registry
    from cif.main import create_app

    def _build_client() -> TestClient:
        settings = CIFSettings.from_yaml_and_env()
        reg = create_default_registry(
            raw_storage_dir=tmp_path / "raw",
            processed_storage_dir=tmp_path / "processed",
            models_storage_dir=tmp_path / "models",
            discovery_storage_dir=tmp_path / "causal_discovery",
            identification_storage_dir=tmp_path / "causal_identification",
            estimation_storage_dir=tmp_path / "causal_estimation",
            counterfactual_storage_dir=tmp_path / "counterfactual",
            explainability_storage_dir=tmp_path / "explainability",
            reliability_storage_dir=tmp_path / "reliability",
            evidence_storage_dir=tmp_path / "evidence",
            decisions_storage_dir=tmp_path / "decisions",
            abstention_storage_dir=tmp_path / "abstention",
            recommendations_storage_dir=tmp_path / "recommendations",
            monitoring_storage_dir=tmp_path / "monitoring",
        )
        return TestClient(create_app(settings=settings, registry=reg))

    client1 = _build_client()
    df = _make_confounded_binary_fixture(n=320, seed=101, true_ate=2.0)
    ds_1 = _upload_df(client1, df, filename="ds1.csv")
    ds_2 = _upload_df(client1, df, filename="ds2.csv")

    # Stage 4: Discover a valid DAG on ds_1 with explicit temporal constraints
    disc_resp = client1.post(
        "/api/v1/causal-discovery/run",
        json={
            "dataset_id": ds_1,
            "algorithm": "pc",
            "selected_variables": ["conf1", "conf2", "treatment", "outcome"],
            "alpha": 0.05,
            "domain_knowledge": {
                "required_edges": [
                    {"source": "conf1", "target": "treatment"},
                    {"source": "conf1", "target": "outcome"},
                    {"source": "conf2", "target": "treatment"},
                    {"source": "conf2", "target": "outcome"},
                    {"source": "treatment", "target": "outcome"},
                ],
                "forbidden_edges": [
                    {"source": "outcome", "target": "treatment"},
                    {"source": "outcome", "target": "conf1"},
                    {"source": "outcome", "target": "conf2"},
                    {"source": "treatment", "target": "conf1"},
                    {"source": "treatment", "target": "conf2"},
                ],
            },
            "random_seed": 42,
        },
    )
    assert disc_resp.status_code == 201, disc_resp.text
    graph_id = disc_resp.json()["graph_id"]

    # Invalid graph-to-dataset association (ds_2 paired with graph from ds_1) must be rejected
    bad_assoc_val = client1.post(
        "/api/v1/causal-identification/validate",
        json={
            "dataset_id": ds_2,
            "graph_id": graph_id,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
        },
    )
    assert bad_assoc_val.status_code == 200
    assert bad_assoc_val.json()["valid"] is False
    assert any("does not match queried dataset" in e for e in bad_assoc_val.json()["errors"])

    bad_assoc_run = client1.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_2,
            "graph_id": graph_id,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
        },
    )
    assert bad_assoc_run.status_code == 400
    assert bad_assoc_run.json()["error_code"] == "CAUSAL_IDENTIFICATION_VALIDATION_ERROR"

    # Missing graph_id returns 404
    missing_graph = client1.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_1,
            "graph_id": "cg-does-not-exist",
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
        },
    )
    assert missing_graph.status_code == 404

    # Stage 6: Run backdoor identification using the discovered graph_id
    id_resp = client1.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_1,
            "graph_id": graph_id,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
        },
    )
    assert id_resp.status_code == 201, id_resp.text
    ident_id = id_resp.json()["identification_id"]
    assert id_resp.json()["is_identifiable"] is True

    # Simulate backend restart (brand-new CIFRegistry pointed at same storage directories)
    client2 = _build_client()
    assert any(d["dataset_id"] == ds_1 for d in client2.get("/api/v1/datasets").json())
    assert any(g["graph_id"] == graph_id for g in client2.get("/api/v1/causal-discovery/results").json())

    id_list = client2.get(
        f"/api/v1/causal-identification/results?dataset_id={ds_1}&graph_id={graph_id}&identifiable_only=true"
    )
    assert id_list.status_code == 200
    assert any(r["identification_id"] == ident_id for r in id_list.json())

    # Stage 7: AIPW (ATE & ATT) succeeds using hydrated Stage 6 identification after restart
    est_resp = client2.post(
        "/api/v1/causal-estimation/run",
        json={
            "identification_id": ident_id,
            "estimator": "doubly_robust_aipw",
            "random_seed": 42,
        },
    )
    assert est_resp.status_code == 201, est_resp.text
    est_rec = est_resp.json()
    assert est_rec["status"] == "estimated_under_assumptions"
    assert est_rec["ate"]["estimate"] is not None
    assert est_rec["att"]["estimate"] is not None

    # Missing Stage 6 identification_id returns 404 in Stage 7
    missing_est = client2.post(
        "/api/v1/causal-estimation/run",
        json={"identification_id": "cid-missing", "estimator": "doubly_robust_aipw"},
    )
    assert missing_est.status_code == 404

    # Unidentified Stage 6 result (declared unobserved confounder) remains strictly blocked across ATE/ATT/AIPW
    unident_resp = client2.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_1,
            "graph_id": graph_id,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
            "unobserved_confounders": ["U_hidden_severity"],
        },
    )
    assert unident_resp.status_code == 201, unident_resp.text
    unident_id = unident_resp.json()["identification_id"]
    assert unident_resp.json()["is_identifiable"] is False

    for blocked_estimator in ("doubly_robust_aipw", "outcome_regression_g_computation", "iptw"):
        blocked = client2.post(
            "/api/v1/causal-estimation/run",
            json={"identification_id": unident_id, "estimator": blocked_estimator},
        )
        assert blocked.status_code == 422
        assert blocked.json()["error_code"] == "CAUSAL_ESTIMATION_REFUSED"


def test_binary_vs_continuous_treatment_validation_and_no_silent_recoding(
    client: TestClient,
) -> None:
    """Regression test for binary vs continuous treatment validation (zero silent rounding/recoding)."""
    rng = np.random.default_rng(202655)
    n = 300
    age = rng.uniform(20.0, 80.0, size=n)
    baseline_severity = np.round(np.clip(1.0 + 0.08 * age + rng.normal(0.0, 1.2, size=n), 1.0, 10.0), 1)
    p_treat = 1.0 / (1.0 + np.exp(-(-1.0 + 0.25 * baseline_severity)))
    treatment_received = rng.binomial(1, p_treat, size=n)
    treatment_non01 = np.where(treatment_received == 1, 2, 1)  # 2-level non-0/1 coding {1, 2}
    recovery_score = 45.0 + 6.0 * treatment_received - 2.0 * baseline_severity - 0.1 * age + rng.normal(0.0, 3.0, size=n)
    p_readm = 1.0 / (1.0 + np.exp(-(2.0 - 0.07 * recovery_score + 0.3 * baseline_severity - 0.5 * treatment_received)))
    readmission_30d = rng.binomial(1, p_readm, size=n)

    df = pd.DataFrame(
        {
            "age": np.round(age, 1),
            "baseline_severity": baseline_severity,
            "treatment_received": treatment_received,
            "treatment_non01": treatment_non01,
            "recovery_score": np.round(recovery_score, 2),
            "readmission_30d": readmission_30d,
        }
    )
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    up_resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("bin_vs_cont_treatment.csv", buf.getvalue().encode("utf-8"), "text/csv")},
        data={"domain_type": "healthcare"},
    )
    assert up_resp.status_code == 201, up_resp.text
    ds_id = str(up_resp.json()["dataset_id"])

    dag = _make_inline_graph(
        "cg-bin-cont",
        ds_id,
        ["age", "baseline_severity", "treatment_received", "treatment_non01", "recovery_score", "readmission_30d"],
        [
            ("age", "baseline_severity", "directed"),
            ("age", "treatment_received", "directed"),
            ("baseline_severity", "treatment_received", "directed"),
            ("baseline_severity", "treatment_non01", "directed"),
            ("age", "recovery_score", "directed"),
            ("baseline_severity", "recovery_score", "directed"),
            ("treatment_received", "recovery_score", "directed"),
            ("treatment_non01", "recovery_score", "directed"),
            ("baseline_severity", "readmission_30d", "directed"),
            ("treatment_received", "readmission_30d", "directed"),
            ("recovery_score", "readmission_30d", "directed"),
        ],
    )

    # 1. Stage 6 identification where treatment is continuous 'baseline_severity'
    cont_ident = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": dag,
            "treatment": "baseline_severity",
            "outcome": "recovery_score",
            "method": "backdoor",
        },
    )
    assert cont_ident.status_code == 201, cont_ident.text
    cont_ident_id = cont_ident.json()["identification_id"]

    # Binary-only estimators MUST reject continuous 'baseline_severity' without silently rounding/thresholding
    for bin_est in ("doubly_robust_aipw", "outcome_regression_g_computation", "iptw", "propensity_score_matching"):
        val_bad = client.post(
            "/api/v1/causal-estimation/validate",
            json={"identification_id": cont_ident_id, "estimator": bin_est},
        )
        assert val_bad.status_code == 200
        assert val_bad.json()["valid"] is False
        assert any("baseline_severity" in e and "requires binary 0/1" in e for e in val_bad.json()["errors"])

        run_bad = client.post(
            "/api/v1/causal-estimation/run",
            json={"identification_id": cont_ident_id, "estimator": bin_est},
        )
        assert run_bad.status_code == 400
        assert run_bad.json()["error_code"] == "CAUSAL_ESTIMATION_VALIDATION_ERROR"

    # Continuous-treatment supported estimator ('linear_adjustment') succeeds with clear per-unit marginal estimand
    cont_ok = client.post(
        "/api/v1/causal-estimation/run",
        json={"identification_id": cont_ident_id, "estimator": "linear_adjustment", "random_seed": 42},
    )
    assert cont_ok.status_code == 201, cont_ok.text
    cont_rec = cont_ok.json()
    assert cont_rec["status"] == "estimated_under_assumptions"
    assert cont_rec["ate"]["estimate"] is not None
    assert cont_rec["att"]["supported"] is False
    assert any("Continuous/multi-valued treatment" in w for w in cont_rec["warnings"])

    # 2. Non-0/1 two-level treatment {1, 2} MUST be rejected without silent recoding
    non01_ident = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": dag,
            "treatment": "treatment_non01",
            "outcome": "recovery_score",
            "method": "backdoor",
        },
    ).json()["identification_id"]
    val_non01 = client.post(
        "/api/v1/causal-estimation/validate",
        json={"identification_id": non01_ident, "estimator": "doubly_robust_aipw"},
    )
    assert val_non01.status_code == 200
    assert val_non01.json()["valid"] is False
    assert any("not 0/1" in e and "NOT silently recode" in e for e in val_non01.json()["errors"])

    # 3. Genuine binary 0/1 'treatment_received' -> continuous 'recovery_score' AND binary 'readmission_30d' succeed with AIPW
    for target_outcome in ("recovery_score", "readmission_30d"):
        bin_ident_id = client.post(
            "/api/v1/causal-identification/run",
            json={
                "dataset_id": ds_id,
                "inline_graph": dag,
                "treatment": "treatment_received",
                "outcome": target_outcome,
                "method": "backdoor",
            },
        ).json()["identification_id"]
        aipw_ok = client.post(
            "/api/v1/causal-estimation/run",
            json={
                "identification_id": bin_ident_id,
                "estimator": "doubly_robust_aipw",
                "random_seed": 42,
            },
        )
        assert aipw_ok.status_code == 201, aipw_ok.text
        rec = aipw_ok.json()
        assert rec["treatment"] == "treatment_received"
        assert rec["outcome"] == target_outcome
        assert rec["status"] == "estimated_under_assumptions"
        assert rec["ate"]["estimate"] is not None
        assert rec["att"]["estimate"] is not None


def test_stage6_and_stage7_reject_impossible_causal_directions_and_verify_pretreatment_confounders(
    client: TestClient,
) -> None:
    """Verify Stage 6 rejects temporally contradictory DAGs (like cg-f79c7032) and immutable outcomes (like age),
    while accepting temporally valid DAGs whose adjustment set contains only pre-treatment confounders."""
    rng = np.random.default_rng(202677)
    n = 280
    age = rng.uniform(20.0, 80.0, size=n)
    baseline_severity = np.round(np.clip(1.0 + 0.08 * age + rng.normal(0.0, 1.1, size=n), 1.0, 10.0), 1)
    p_treat = 1.0 / (1.0 + np.exp(-(-1.0 + 0.25 * baseline_severity)))
    treatment_received = rng.binomial(1, p_treat, size=n)
    adherence_pct = np.clip(65.0 + 10.0 * treatment_received - 1.5 * baseline_severity + rng.normal(0.0, 5.0, size=n), 20.0, 100.0)
    recovery_score = 44.0 + 5.5 * treatment_received + 0.15 * adherence_pct - 2.0 * baseline_severity - 0.1 * age + rng.normal(0.0, 3.0, size=n)
    p_readm = 1.0 / (1.0 + np.exp(-(2.2 - 0.07 * recovery_score + 0.3 * baseline_severity - 0.5 * treatment_received)))
    readmission_30d = rng.binomial(1, p_readm, size=n)

    df = pd.DataFrame(
        {
            "age": np.round(age, 1),
            "baseline_severity": baseline_severity,
            "treatment_received": treatment_received,
            "adherence_pct": np.round(adherence_pct, 1),
            "recovery_score": np.round(recovery_score, 2),
            "readmission_30d": readmission_30d,
        }
    )
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    up_resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("temporal_audit.csv", buf.getvalue().encode("utf-8"), "text/csv")},
        data={"domain_type": "healthcare"},
    )
    assert up_resp.status_code == 201, up_resp.text
    ds_id = str(up_resp.json()["dataset_id"])

    # 1. Exact cg-f79c7032 temporally impossible DAG must be REJECTED by Stage 6 validation & execution
    cg_f79_like = _make_inline_graph(
        "cg-f79-impossible",
        ds_id,
        ["age", "baseline_severity", "treatment_received", "adherence_pct", "recovery_score", "readmission_30d"],
        [
            ("treatment_received", "baseline_severity", "directed"),
            ("recovery_score", "baseline_severity", "directed"),
            ("readmission_30d", "baseline_severity", "directed"),
            ("adherence_pct", "treatment_received", "directed"),
            ("age", "treatment_received", "directed"),
            ("adherence_pct", "recovery_score", "directed"),
            ("age", "recovery_score", "directed"),
        ],
    )
    val_bad_query = client.post(
        "/api/v1/causal-identification/validate",
        json={
            "dataset_id": ds_id,
            "inline_graph": cg_f79_like,
            "treatment": "baseline_severity",
            "outcome": "age",
            "method": "backdoor",
        },
    )
    assert val_bad_query.status_code == 200
    body_bad = val_bad_query.json()
    assert body_bad["valid"] is False
    assert any("baseline_severity" in e and "temporal contradiction" in e for e in body_bad["errors"])
    assert any("adherence_pct -> treatment_received" in e for e in body_bad["errors"])
    assert any("Outcome variable 'age' is an immutable baseline attribute" in e for e in body_bad["errors"])

    # Stage 6 also rejects treatment_received -> recovery_score on the temporally contradictory graph
    run_bad = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": cg_f79_like,
            "treatment": "treatment_received",
            "outcome": "recovery_score",
            "method": "backdoor",
        },
    )
    assert run_bad.status_code == 400
    assert run_bad.json()["error_code"] == "CAUSAL_IDENTIFICATION_VALIDATION_ERROR"

    # 2. Temporally valid healthcare DAG yields ONLY pre-treatment confounders ['age', 'baseline_severity']
    #    and excludes post-treatment mediator 'adherence_pct' and outcome 'readmission_30d'
    valid_hc_dag = _make_inline_graph(
        "cg-hc-temporal-ok",
        ds_id,
        ["age", "baseline_severity", "treatment_received", "adherence_pct", "recovery_score", "readmission_30d"],
        [
            ("age", "baseline_severity", "directed"),
            ("age", "treatment_received", "directed"),
            ("baseline_severity", "treatment_received", "directed"),
            ("treatment_received", "adherence_pct", "directed"),
            ("baseline_severity", "adherence_pct", "directed"),
            ("age", "recovery_score", "directed"),
            ("baseline_severity", "recovery_score", "directed"),
            ("treatment_received", "recovery_score", "directed"),
            ("adherence_pct", "recovery_score", "directed"),
            ("baseline_severity", "readmission_30d", "directed"),
            ("recovery_score", "readmission_30d", "directed"),
        ],
    )
    id_ok = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": valid_hc_dag,
            "treatment": "treatment_received",
            "outcome": "recovery_score",
            "method": "backdoor",
        },
    )
    assert id_ok.status_code == 201, id_ok.text
    id_rec = id_ok.json()
    assert id_rec["is_identifiable"] is True
    assert id_rec["recommended_adjustment_set"] == ["age", "baseline_severity"]
    # Post-treatment mediator 'adherence_pct' and downstream 'readmission_30d' must NEVER be in valid backdoor sets
    for adj_candidate in id_rec["valid_adjustment_sets"]:
        assert "adherence_pct" not in adj_candidate["variables"]
        assert "readmission_30d" not in adj_candidate["variables"]


def test_stage6_identification_valid_discovered_graph_and_mismatched_graph_error_details(
    client: TestClient,
) -> None:
    """Verify Stage 6 Validate/Run work on a valid discovered graph and surface full backend error
    reasons in both `message` and `details.errors` for invalid or cross-dataset mismatched graphs."""
    rng = np.random.default_rng(202688)
    n = 260
    c1 = rng.normal(0.0, 1.0, size=n)
    t = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.7 * c1)), size=n)
    y = 4.0 + 2.5 * t + 1.8 * c1 + rng.normal(0.0, 0.5, size=n)
    df_a = pd.DataFrame({"baseline_c1": c1, "intervention": t, "primary_outcome": y})
    df_b = pd.DataFrame({"baseline_c1": c1 + 1.0, "intervention": t, "primary_outcome": y + 1.0})

    buf_a, buf_b = io.StringIO(), io.StringIO()
    df_a.to_csv(buf_a, index=False)
    df_b.to_csv(buf_b, index=False)
    ds_a = str(
        client.post(
            "/api/v1/datasets/upload",
            files={"file": ("ds_a.csv", buf_a.getvalue().encode("utf-8"), "text/csv")},
            data={"domain_type": "healthcare"},
        ).json()["dataset_id"]
    )
    ds_b = str(
        client.post(
            "/api/v1/datasets/upload",
            files={"file": ("ds_b.csv", buf_b.getvalue().encode("utf-8"), "text/csv")},
            data={"domain_type": "healthcare"},
        ).json()["dataset_id"]
    )

    disc = client.post(
        "/api/v1/causal-discovery/run",
        json={
            "dataset_id": ds_a,
            "dataset_version": "raw",
            "selected_variables": ["baseline_c1", "intervention", "primary_outcome"],
            "algorithm": "pc",
            "alpha": 0.05,
            "independence_test": "fisherz",
            "missing_data_policy": "fail_on_missing",
            "random_seed": 42,
            "domain_knowledge": {
                "temporal_tiers": [
                    {"tier": 0, "variables": ["baseline_c1"]},
                    {"tier": 1, "variables": ["intervention"]},
                    {"tier": 2, "variables": ["primary_outcome"]},
                ]
            },
        },
    )
    assert disc.status_code == 201, disc.text
    graph_a = str(disc.json()["graph_id"])

    # 1. Valid discovered graph -> Validate returns 200 valid=True; Run returns 201
    valid_q = {
        "dataset_id": ds_a,
        "dataset_version": "raw",
        "graph_id": graph_a,
        "treatment": "intervention",
        "outcome": "primary_outcome",
        "method": "backdoor",
    }
    val_ok = client.post("/api/v1/causal-identification/validate", json=valid_q)
    assert val_ok.status_code == 200
    assert val_ok.json()["valid"] is True

    run_ok = client.post("/api/v1/causal-identification/run", json=valid_q)
    assert run_ok.status_code == 201, run_ok.text
    assert run_ok.json()["dataset_id"] == ds_a
    assert run_ok.json()["graph_id"] == graph_a

    # 2. Mismatched graph ownership (ds_b paired with graph_a) -> Validate 200 valid=False, Run 400 with full message
    mismatch_q = {**valid_q, "dataset_id": ds_b}
    val_bad = client.post("/api/v1/causal-identification/validate", json=mismatch_q)
    assert val_bad.status_code == 200
    assert val_bad.json()["valid"] is False
    assert any("does not match queried dataset" in e for e in val_bad.json()["errors"])

    run_bad = client.post("/api/v1/causal-identification/run", json=mismatch_q)
    assert run_bad.status_code == 400
    err_body = run_bad.json()
    assert err_body["error_code"] == "CAUSAL_IDENTIFICATION_VALIDATION_ERROR"
    assert "does not match queried dataset" in err_body["message"]
    assert any("does not match queried dataset" in e for e in err_body["details"]["errors"])


def test_stage7_revalidates_stale_cid_8daf4a15_rejects_invalid_adjustment_sets_and_allows_valid_binary_handoff(
    tmp_path,
) -> None:
    """Verify:
    1. Historical cid-8daf4a15 / cg-f79c7032 is preserved on disk read-only, revalidated live as
       rejected_temporal_violation, and blocked across ALL Stage 7 estimators (including linear_adjustment).
    2. Treatment-in-adjustment-set and post-treatment mediator/outcome adjustments are explicitly rejected.
    3. Valid healthcare query (treatment_received 0/1 -> recovery_score with pre-treatment covariates
       age, baseline_severity, comorbidity_count, prior_admissions) on a temporally valid DAG passes
       Stage 6 revalidation and unlocks Stage 7 binary estimators (AIPW, G-Comp, IPTW, PSM).
    """
    import json
    from cif.core.registry import create_default_registry
    from cif.main import create_app
    from tests._synthetic_ci_fixtures import (
        write_discovery_result_fixture,
        write_stale_cid_8daf4a15_fixture,
        write_synthetic_healthcare_csv,
    )

    raw_dir = tmp_path / "raw"
    disc_dir = tmp_path / "disc"
    ident_dir = tmp_path / "ident"
    raw_dir.mkdir(parents=True)
    disc_dir.mkdir(parents=True)
    ident_dir.mkdir(parents=True)

    write_synthetic_healthcare_csv(raw_dir, dataset_id="ds-7e1f819d", seed=202607)
    write_discovery_result_fixture(
        disc_dir,
        result_id="cdres-70fe28a8",
        graph_id="cg-f79c7032",
        dataset_id="ds-7e1f819d",
        nodes=[
            "baseline_severity",
            "comorbidity_count",
            "prior_admissions",
            "treatment_received",
            "adherence_pct",
            "followup_days",
            "recovery_score",
            "readmission_30d",
            "age",
        ],
        edges=[
            ("treatment_received", "baseline_severity", "directed"),
            ("recovery_score", "baseline_severity", "directed"),
            ("readmission_30d", "baseline_severity", "directed"),
            ("adherence_pct", "treatment_received", "directed"),
            ("age", "treatment_received", "directed"),
            ("adherence_pct", "recovery_score", "directed"),
            ("age", "recovery_score", "directed"),
        ],
        structure_type="dag",
    )
    write_stale_cid_8daf4a15_fixture(ident_dir, dataset_id="ds-7e1f819d", graph_id="cg-f79c7032")
    original_cid_text = (ident_dir / "cid-8daf4a15" / "result.json").read_text(encoding="utf-8")

    reg = create_default_registry(
        raw_storage_dir=raw_dir,
        processed_storage_dir=tmp_path / "processed",
        models_storage_dir=tmp_path / "models",
        discovery_storage_dir=disc_dir,
        identification_storage_dir=ident_dir,
        estimation_storage_dir=tmp_path / "est",
        counterfactual_storage_dir=tmp_path / "cf",
        explainability_storage_dir=tmp_path / "exp",
        reliability_storage_dir=tmp_path / "rel",
        evidence_storage_dir=tmp_path / "ev",
        decisions_storage_dir=tmp_path / "dec",
        abstention_storage_dir=tmp_path / "abs",
        recommendations_storage_dir=tmp_path / "rec",
        monitoring_storage_dir=tmp_path / "mon",
    )
    local_client = TestClient(create_app(registry=reg))

    # 1. Historical cid-8daf4a15 is revalidated live as rejected_temporal_violation and NOT modified on disk
    ident_list = local_client.get("/api/v1/causal-identification/results").json()
    cid_rec = next(r for r in ident_list if r["identification_id"] == "cid-8daf4a15")
    reval = cid_rec["current_revalidation"]
    assert reval["eligibility_status"] == "rejected_temporal_violation"
    assert reval["eligible_for_estimation"] is False
    assert reval["status_label"] == "Rejected: temporal violation"
    assert len(reval["temporal_violations"]) >= 2
    assert len(reval["adjustment_set_violations"]) >= 2

    # Stage 7 MUST refuse cid-8daf4a15 for BOTH binary estimators and linear_adjustment
    for est_id in ("doubly_robust_aipw", "outcome_regression_g_computation", "iptw", "propensity_score_matching", "linear_adjustment"):
        val_stale = local_client.post(
            "/api/v1/causal-estimation/validate",
            json={"identification_id": "cid-8daf4a15", "estimator": est_id, "random_seed": 42},
        )
        assert val_stale.status_code == 200
        v_body = val_stale.json()
        assert v_body["valid"] is False
        assert v_body["can_proceed"] is False
        assert v_body["eligibility_status"] == "rejected_temporal_violation"

        run_stale = local_client.post(
            "/api/v1/causal-estimation/run",
            json={"identification_id": "cid-8daf4a15", "estimator": est_id, "random_seed": 42},
        )
        assert run_stale.status_code == 422
        assert run_stale.json()["error_code"] == "CAUSAL_ESTIMATION_REFUSED"

    # Historical result.json on disk must remain byte-for-byte unchanged
    assert (ident_dir / "cid-8daf4a15" / "result.json").read_text(encoding="utf-8") == original_cid_text

    # 2. Valid healthcare DAG on ds-7e1f819d (treatment_received 0/1 -> recovery_score)
    valid_hc_dag = _make_inline_graph(
        "cg-hc-valid-ds7e",
        "ds-7e1f819d",
        [
            "age",
            "baseline_severity",
            "comorbidity_count",
            "prior_admissions",
            "treatment_received",
            "adherence_pct",
            "followup_days",
            "recovery_score",
            "readmission_30d",
        ],
        [
            ("age", "baseline_severity", "directed"),
            ("age", "comorbidity_count", "directed"),
            ("comorbidity_count", "prior_admissions", "directed"),
            ("age", "treatment_received", "directed"),
            ("baseline_severity", "treatment_received", "directed"),
            ("comorbidity_count", "treatment_received", "directed"),
            ("prior_admissions", "treatment_received", "directed"),
            ("treatment_received", "adherence_pct", "directed"),
            ("treatment_received", "followup_days", "directed"),
            ("age", "recovery_score", "directed"),
            ("baseline_severity", "recovery_score", "directed"),
            ("comorbidity_count", "recovery_score", "directed"),
            ("prior_admissions", "recovery_score", "directed"),
            ("treatment_received", "recovery_score", "directed"),
            ("adherence_pct", "recovery_score", "directed"),
            ("recovery_score", "readmission_30d", "directed"),
        ],
    )
    id_ok_resp = local_client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": "ds-7e1f819d",
            "inline_graph": valid_hc_dag,
            "treatment": "treatment_received",
            "outcome": "recovery_score",
            "method": "backdoor",
            "estimand_type": "ATE",
        },
    )
    assert id_ok_resp.status_code == 201, id_ok_resp.text
    id_ok = id_ok_resp.json()
    valid_id = id_ok["identification_id"]
    assert id_ok["is_identifiable"] is True
    assert id_ok["current_revalidation"]["eligibility_status"] == "validated_and_eligible"
    assert id_ok["current_revalidation"]["eligible_for_estimation"] is True
    assert set(id_ok["recommended_adjustment_set"]) == {
        "age",
        "baseline_severity",
        "comorbidity_count",
        "prior_admissions",
    }

    # 3. Treatment-in-adjustment-set rejection
    val_treat_in_adj = local_client.post(
        "/api/v1/causal-estimation/validate",
        json={
            "identification_id": valid_id,
            "estimator": "doubly_robust_aipw",
            "adjustment_variables": ["treatment_received", "age", "baseline_severity", "comorbidity_count", "prior_admissions"],
            "random_seed": 42,
        },
    )
    assert val_treat_in_adj.status_code == 200
    vt_body = val_treat_in_adj.json()
    assert vt_body["valid"] is False
    assert vt_body["eligibility_status"] == "rejected_invalid_adjustment_set"
    assert any("treatment variable 'treatment_received' must not be included" in e for e in vt_body["errors"])

    # 4. Post-treatment mediator / outcome adjustment rejection
    val_post_treat = local_client.post(
        "/api/v1/causal-estimation/validate",
        json={
            "identification_id": valid_id,
            "estimator": "doubly_robust_aipw",
            "adjustment_variables": ["adherence_pct", "age", "baseline_severity", "comorbidity_count", "prior_admissions"],
            "random_seed": 42,
        },
    )
    assert val_post_treat.status_code == 200
    vp_body = val_post_treat.json()
    assert vp_body["valid"] is False
    assert vp_body["eligibility_status"] == "rejected_invalid_adjustment_set"
    assert any("adherence_pct" in e and ("descendant" in e or "post-treatment" in e) for e in vp_body["errors"])

    # 5. Valid binary treatment (treatment_received 0/1 -> recovery_score) succeeds cleanly in Stage 7
    val_good = local_client.post(
        "/api/v1/causal-estimation/validate",
        json={"identification_id": valid_id, "estimator": "doubly_robust_aipw", "random_seed": 42},
    )
    assert val_good.status_code == 200
    vg_body = val_good.json()
    assert vg_body["valid"] is True
    assert vg_body["can_proceed"] is True
    assert vg_body["eligibility_status"] == "validated_and_eligible"

    run_good = local_client.post(
        "/api/v1/causal-estimation/run",
        json={"identification_id": valid_id, "estimator": "doubly_robust_aipw", "random_seed": 42},
    )
    assert run_good.status_code == 201, run_good.text
    est_rec = run_good.json()
    assert est_rec["treatment"] == "treatment_received"
    assert est_rec["outcome"] == "recovery_score"
    assert est_rec["status"] == "estimated_under_assumptions"
    assert est_rec["ate"]["estimate"] is not None
    assert est_rec["diagnostics"]["propensity_overlap"]["applicable"] is True
    assert est_rec["diagnostics"]["weight_diagnostics"]["applicable"] is True
    assert len(est_rec["diagnostics"]["covariate_balance"]) == 4

    # Sanity: JSON serialized identification record on disk still contains only clean valid JSON
    assert json.loads((ident_dir / valid_id / "result.json").read_text(encoding="utf-8"))["identification_id"] == valid_id


def test_stage7_revalidation_separates_identification_failure_graph_ambiguity_and_frontdoor_iv_incompatibility(
    client: TestClient,
) -> None:
    """Verify live revalidation exposes separated graph_ambiguity_reasons, identification_failure_reasons,
    and estimator_incompatibility_reasons for CPDAG, Frontdoor, and 2SLS IV Stage 6 records."""
    rng = np.random.default_rng(202655)
    n = 220
    z = rng.normal(0.0, 1.0, size=n)
    t = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.8 * z)), size=n)
    m = 0.5 + 1.5 * t + rng.normal(0.0, 0.5, size=n)
    y = 2.0 + 1.8 * m + rng.normal(0.0, 0.5, size=n)
    df = pd.DataFrame({"z_inst": z, "treatment_bin": t, "mediator_x": m, "outcome_y": y})
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    ds_id = str(
        client.post(
            "/api/v1/datasets/upload",
            files={"file": ("stage7_refusal_ux.csv", csv_bytes, "text/csv")},
            data={"domain_type": "business"},
        ).json()["dataset_id"]
    )

    # 1. Partially directed CPDAG -> unidentified with separate graph ambiguity + identification failure reasons
    cpdag = _make_inline_graph(
        "cg-cpdag-ambig",
        ds_id,
        ["z_inst", "treatment_bin", "outcome_y"],
        [
            ("z_inst", "treatment_bin", "undirected"),
            ("treatment_bin", "outcome_y", "directed"),
        ],
        structure_type="cpdag_partially_directed",
    )
    id_cpdag = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": cpdag,
            "treatment": "treatment_bin",
            "outcome": "outcome_y",
            "method": "backdoor",
        },
    )
    assert id_cpdag.status_code == 201, id_cpdag.text
    cpdag_rec = id_cpdag.json()
    assert cpdag_rec["is_identifiable"] is False
    cpdag_reval = cpdag_rec["current_revalidation"]
    assert cpdag_reval["eligibility_status"] == "rejected_not_identifiable"
    assert cpdag_reval["eligible_for_estimation"] is False
    assert len(cpdag_reval["graph_ambiguity_reasons"]) >= 1
    assert len(cpdag_reval["identification_failure_reasons"]) >= 1
    assert any(
        "changing the Stage 7 estimator cannot resolve" in r
        for r in cpdag_reval["identification_failure_reasons"]
    )
    assert (
        client.post(
            "/api/v1/causal-estimation/run",
            json={"identification_id": cpdag_rec["identification_id"], "estimator": "doubly_robust_aipw"},
        ).status_code
        == 422
    )

    # 2. Frontdoor-identified DAG -> explicitly flagged as backdoor-only Stage 7 incompatibility
    fd_dag = _make_inline_graph(
        "cg-fd-dag",
        ds_id,
        ["treatment_bin", "mediator_x", "outcome_y"],
        [
            ("treatment_bin", "mediator_x", "directed"),
            ("mediator_x", "outcome_y", "directed"),
        ],
    )
    id_fd = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": fd_dag,
            "treatment": "treatment_bin",
            "outcome": "outcome_y",
            "method": "frontdoor",
            "unobserved_confounders": ["U_hidden"],
        },
    )
    assert id_fd.status_code == 201, id_fd.text
    fd_rec = id_fd.json()
    assert fd_rec["is_identifiable"] is True
    fd_reval = fd_rec["current_revalidation"]
    assert fd_reval["eligibility_status"] == "rejected_unsupported_method"
    assert fd_reval["eligible_for_estimation"] is False
    assert any("backdoor covariate adjustment only" in r for r in fd_reval["estimator_incompatibility_reasons"])
    assert (
        client.post(
            "/api/v1/causal-estimation/run",
            json={"identification_id": fd_rec["identification_id"], "estimator": "doubly_robust_aipw"},
        ).status_code
        == 422
    )

    # 3. IV (2SLS) DAG -> explicitly flagged as backdoor-only Stage 7 incompatibility
    iv_dag = _make_inline_graph(
        "cg-iv-dag",
        ds_id,
        ["z_inst", "treatment_bin", "outcome_y"],
        [
            ("z_inst", "treatment_bin", "directed"),
            ("treatment_bin", "outcome_y", "directed"),
        ],
    )
    id_iv = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": iv_dag,
            "treatment": "treatment_bin",
            "outcome": "outcome_y",
            "method": "instrumental_variable",
            "candidate_instruments": ["z_inst"],
        },
    )
    assert id_iv.status_code == 201, id_iv.text
    iv_rec = id_iv.json()
    iv_reval = iv_rec["current_revalidation"]
    assert iv_reval["eligibility_status"] == "rejected_unsupported_method"
    assert iv_reval["eligible_for_estimation"] is False
    assert any(
        "2SLS" in r and "backdoor covariate adjustment only" in r
        for r in iv_reval["estimator_incompatibility_reasons"]
    )
    assert (
        client.post(
            "/api/v1/causal-estimation/run",
            json={"identification_id": iv_rec["identification_id"], "estimator": "linear_adjustment"},
        ).status_code
        == 422
    )


def test_cpdag_orientation_diagnostics_invariance_refusal_acceptance_and_cid_d77b4bb2_preservation(
    tmp_path,
) -> None:
    """Verify:
    1. Historical cid-d77b4bb2 / cg-c8c143b6 hydrates all 4 admissible orientations & edge diagnostics
       read-only without mutating the stored CPDAG or identification result on disk.
    2. When adjustment sets disagree across admissible orientations, identification is REFUSED,
       empty sets are explicitly shown per orientation, and the exact disagreement-causing edge is attributed.
    3. Identification is ACCEPTED on a CPDAG ONLY when an adjustment set is invariant across EVERY
       non-truncated admissible orientation (and never via silent orientation).
    """
    from cif.core.registry import create_default_registry
    from cif.main import create_app
    from tests._synthetic_ci_fixtures import (
        write_cpdag_cid_d77b4bb2_fixture,
        write_discovery_result_fixture,
        write_synthetic_phase4_csv,
    )

    raw_dir = tmp_path / "raw"
    disc_dir = tmp_path / "disc"
    ident_dir = tmp_path / "ident"
    raw_dir.mkdir(parents=True)
    disc_dir.mkdir(parents=True)
    ident_dir.mkdir(parents=True)

    write_synthetic_phase4_csv(raw_dir, dataset_id="ds-263f78ab", seed=202604)
    write_discovery_result_fixture(
        disc_dir,
        result_id="cdres-9d077756",
        graph_id="cg-c8c143b6",
        dataset_id="ds-263f78ab",
        nodes=["x_cause", "y_cause", "z_collider", "w_effect", "a_chain", "b_chain", "c_chain"],
        edges=[
            ("x_cause", "z_collider", "directed"),
            ("y_cause", "z_collider", "directed"),
            ("z_collider", "w_effect", "directed"),
            ("a_chain", "b_chain", "undirected"),
            ("b_chain", "c_chain", "undirected"),
        ],
        structure_type="cpdag_partially_directed",
    )
    write_cpdag_cid_d77b4bb2_fixture(ident_dir, dataset_id="ds-263f78ab", graph_id="cg-c8c143b6")
    orig_cid_bytes = (ident_dir / "cid-d77b4bb2" / "result.json").read_bytes()
    orig_graph_bytes = (disc_dir / "cdres-9d077756" / "result.json").read_bytes()

    reg = create_default_registry(
        raw_storage_dir=raw_dir,
        processed_storage_dir=tmp_path / "processed",
        models_storage_dir=tmp_path / "models",
        discovery_storage_dir=disc_dir,
        identification_storage_dir=ident_dir,
        estimation_storage_dir=tmp_path / "est",
        counterfactual_storage_dir=tmp_path / "cf",
        explainability_storage_dir=tmp_path / "exp",
        reliability_storage_dir=tmp_path / "rel",
        evidence_storage_dir=tmp_path / "ev",
        decisions_storage_dir=tmp_path / "dec",
        abstention_storage_dir=tmp_path / "abs",
        recommendations_storage_dir=tmp_path / "rec",
        monitoring_storage_dir=tmp_path / "mon",
    )
    local_client = TestClient(create_app(registry=reg))

    # 1. Historical cid-d77b4bb2 read-only diagnostics
    hist_resp = local_client.get("/api/v1/causal-identification/results/cid-d77b4bb2")
    assert hist_resp.status_code == 200
    hist = hist_resp.json()
    assert hist["is_identifiable"] is False
    cpdag_hist = hist["cpdag_orientation_summary"]
    assert cpdag_hist["orientations_evaluated"] == 4
    assert len(cpdag_hist["evaluated_orientations"]) == 4
    assert [o["orientation_id"] for o in cpdag_hist["evaluated_orientations"]] == ["O1", "O2", "O3", "O4"]
    assert cpdag_hist["evaluated_orientations"][0]["differences_from_reference"] == []
    assert len(cpdag_hist["evaluated_orientations"][3]["differences_from_reference"]) == 2
    assert len(cpdag_hist["unresolved_edge_diagnostics"]) == 2
    assert len(cpdag_hist["constraint_guidance"]) >= 1

    # Persisted files remain byte-for-byte untouched
    assert (ident_dir / "cid-d77b4bb2" / "result.json").read_bytes() == orig_cid_bytes
    assert (disc_dir / "cdres-9d077756" / "result.json").read_bytes() == orig_graph_bytes

    # 2. Non-invariant CPDAG (4 orientations): c_node -- x_cause causes adjustment-set disagreement
    #    (O1/O2 require ['c_node']; O3/O4 require [] empty set because c_node becomes a descendant of x_cause)
    #    while a_node -- b_node does NOT cause adjustment-set disagreement.
    rng = np.random.default_rng(202644)
    n = 200
    c_v = rng.normal(0.0, 1.0, size=n)
    x_v = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.7 * c_v)), size=n)
    y_v = 2.0 + 1.5 * x_v + 1.2 * c_v + rng.normal(0.0, 0.5, size=n)
    a_v = rng.normal(0.0, 1.0, size=n)
    b_v = 0.6 * a_v + rng.normal(0.0, 0.5, size=n)
    df_cpdag = pd.DataFrame(
        {"c_node": c_v, "x_cause": x_v, "y_cause": y_v, "a_node": a_v, "b_node": b_v}
    )
    ds_cpdag = str(
        local_client.post(
            "/api/v1/datasets/upload",
            files={"file": ("cpdag_diag.csv", df_cpdag.to_csv(index=False).encode("utf-8"), "text/csv")},
            data={"domain_type": "business"},
        ).json()["dataset_id"]
    )

    non_invariant_cpdag = _make_inline_graph(
        "cg-cpdag-noninv",
        ds_cpdag,
        ["c_node", "x_cause", "y_cause", "a_node", "b_node"],
        [
            ("c_node", "x_cause", "undirected"),
            ("c_node", "y_cause", "directed"),
            ("x_cause", "y_cause", "directed"),
            ("a_node", "b_node", "undirected"),
        ],
        structure_type="cpdag_partially_directed",
    )
    refused_resp = local_client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_cpdag,
            "inline_graph": non_invariant_cpdag,
            "treatment": "x_cause",
            "outcome": "y_cause",
            "method": "backdoor",
            "evaluate_admissible_cpdag_orientations": True,
        },
    )
    assert refused_resp.status_code == 201, refused_resp.text
    refused = refused_resp.json()
    assert refused["is_identifiable"] is False
    assert refused["status"] == "insufficient_graph_information"
    assert refused["recommended_adjustment_set"] is None

    summary_ref = refused["cpdag_orientation_summary"]
    assert summary_ref["orientations_evaluated"] == 4
    assert summary_ref["all_orientations_identifiable"] is False
    assert summary_ref["invariant_adjustment_sets"] == []
    assert summary_ref["disagreement_edges"] == ["c_node -- x_cause"]

    # Verify empty set [] appears explicitly in orientations where x_cause -> c_node
    orientations_by_dir = {
        o["edge_directions"]["c_node -- x_cause"]: o for o in summary_ref["evaluated_orientations"]
    }
    assert ["c_node"] in orientations_by_dir["c_node -> x_cause"]["valid_adjustment_sets"]
    assert [] not in orientations_by_dir["c_node -> x_cause"]["valid_adjustment_sets"]
    assert [] in orientations_by_dir["x_cause -> c_node"]["valid_adjustment_sets"]
    assert ["c_node"] not in orientations_by_dir["x_cause -> c_node"]["valid_adjustment_sets"]

    diag_by_edge = {d["edge_key"]: d for d in summary_ref["unresolved_edge_diagnostics"]}
    assert diag_by_edge["c_node -- x_cause"]["causes_adjustment_disagreement"] is True
    assert diag_by_edge["a_node -- b_node"]["causes_adjustment_disagreement"] is False

    # 3. Resolving ONLY c_node -> x_cause via documented constraint leaves a_node -- b_node undirected
    #    (2 admissible orientations), both sharing invariant adjustment set ['c_node']:
    #    - With evaluate_admissible_cpdag_orientations=False -> still REFUSED (no silent orientation)
    #    - With evaluate_admissible_cpdag_orientations=True -> ACCEPTED with invariant set ['c_node']
    invariant_cpdag = _make_inline_graph(
        "cg-cpdag-inv",
        ds_cpdag,
        ["c_node", "x_cause", "y_cause", "a_node", "b_node"],
        [
            ("c_node", "x_cause", "directed"),
            ("c_node", "y_cause", "directed"),
            ("x_cause", "y_cause", "directed"),
            ("a_node", "b_node", "undirected"),
        ],
        structure_type="cpdag_partially_directed",
    )
    no_eval_resp = local_client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_cpdag,
            "inline_graph": invariant_cpdag,
            "treatment": "x_cause",
            "outcome": "y_cause",
            "method": "backdoor",
            "evaluate_admissible_cpdag_orientations": False,
        },
    )
    assert no_eval_resp.status_code == 201
    assert no_eval_resp.json()["is_identifiable"] is False

    accepted_resp = local_client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_cpdag,
            "inline_graph": invariant_cpdag,
            "treatment": "x_cause",
            "outcome": "y_cause",
            "method": "backdoor",
            "evaluate_admissible_cpdag_orientations": True,
        },
    )
    assert accepted_resp.status_code == 201, accepted_resp.text
    accepted = accepted_resp.json()
    assert accepted["is_identifiable"] is True
    assert accepted["status"] == "identifiable_under_assumptions"
    assert accepted["recommended_adjustment_set"] == ["c_node"]
    assert accepted["cpdag_orientation_summary"]["all_orientations_identifiable"] is True
    assert accepted["cpdag_orientation_summary"]["orientations_evaluated"] == 2
    assert ["c_node"] in accepted["cpdag_orientation_summary"]["invariant_adjustment_sets"]
    assert accepted["cpdag_orientation_summary"]["disagreement_edges"] == []
