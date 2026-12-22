"""Phase 4 tests: Causal Knowledge & Discovery Engine (PC, GES, validation, constraints, graph validation, stability, comparison).

NOTE: All synthetic datasets in this module are controlled software-testing fixtures only
and are never presented as empirical scientific findings.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient


def _synthetic_collider_test_fixture_csv(n: int = 300, seed: int = 2026) -> bytes:
    """Controlled synthetic linear-Gaussian test fixture: X -> Z <- Y and Z -> W."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=n)
    y = rng.normal(0.0, 1.0, size=n)
    z = 1.0 * x - 1.0 * y + rng.normal(0.0, 0.8, size=n)
    w = 0.9 * z + rng.normal(0.0, 1.0, size=n)
    df = pd.DataFrame(
        {
            "x_cause": np.round(x, 5),
            "y_cause": np.round(y, 5),
            "z_collider": np.round(z, 5),
            "w_effect": np.round(w, 5),
        }
    )
    return df.to_csv(index=False).encode("utf-8")


def _upload_test_csv(client: TestClient, filename: str, content: bytes, domain: str = "healthcare") -> str:
    resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": (filename, content, "text/csv")},
        data={"domain_type": domain},
    )
    assert resp.status_code == 201
    return resp.json()["dataset_id"]


def test_list_discovery_algorithms_and_documented_assumptions(client: TestClient) -> None:
    resp = client.get("/api/v1/causal-discovery/algorithms")
    assert resp.status_code == 200
    algos = resp.json()
    assert {a["algorithm_id"] for a in algos} == {"pc", "ges"}
    for algo in algos:
        assert algo["library_name"] == "causal-learn"
        assert len(algo["statistical_assumptions"]) >= 3
        assert len(algo["data_requirements"]) >= 2
        assert len(algo["known_limitations"]) >= 2


def test_pc_and_ges_discovery_provenance_reproducibility_and_comparison(client: TestClient) -> None:
    dataset_id = _upload_test_csv(
        client,
        "synthetic_collider_fixture.csv",
        _synthetic_collider_test_fixture_csv(),
        "healthcare",
    )

    pc_cfg = {
        "dataset_id": dataset_id,
        "dataset_version": "raw",
        "selected_variables": ["x_cause", "y_cause", "z_collider", "w_effect"],
        "algorithm": "pc",
        "alpha": 0.05,
        "independence_test": "fisherz",
        "missing_data_policy": "fail_on_missing",
        "random_seed": 42,
        "domain_knowledge": {
            "background_assumptions": ["Controlled synthetic test fixture for software verification only."]
        },
        "stability": {"enabled": True, "bootstrap_resamples": 4, "sample_fraction": 0.85, "random_seed": 42},
    }

    # Save & retrieve config
    save_resp = client.put(f"/api/v1/causal-discovery/configs/{dataset_id}", json=pc_cfg)
    assert save_resp.status_code == 200
    assert client.get(f"/api/v1/causal-discovery/configs/{dataset_id}").status_code == 200

    # Run PC twice with identical config -> reproducible candidate edges and non-overwriting result IDs
    pc_res_1 = client.post("/api/v1/causal-discovery/run", json=pc_cfg)
    assert pc_res_1.status_code == 201, pc_res_1.text
    r1 = pc_res_1.json()
    pc_res_2 = client.post("/api/v1/causal-discovery/run", json=pc_cfg)
    assert pc_res_2.status_code == 201
    r2 = pc_res_2.json()

    assert r1["result_id"] != r2["result_id"]
    assert r1["graph_id"] != r2["graph_id"]
    assert r1["candidate_graph"]["epistemic_status"] == "causal_hypothesized"
    assert r1["candidate_graph"]["is_validated_causal_model"] is False
    assert r1["graph_validation"]["valid"] is True
    assert "causal-learn" in r1["library_versions"]
    assert len(r1["assumptions"]) >= 4
    assert r1["stability_results"] is not None
    assert "does NOT establish causal truth" in r1["stability_disclaimer"]

    edges_1 = sorted((e["source"], e["target"], e["edge_type"]) for e in r1["candidate_graph"]["edges"])
    edges_2 = sorted((e["source"], e["target"], e["edge_type"]) for e in r2["candidate_graph"]["edges"])
    assert edges_1 == edges_2
    # Collider v-structure (x_cause -> z_collider <- y_cause) and z_collider -> w_effect are genuinely identified by PC
    assert ("x_cause", "z_collider", "directed") in edges_1
    assert ("y_cause", "z_collider", "directed") in edges_1
    assert ("z_collider", "w_effect", "directed") in edges_1

    # Run GES on the same controlled fixture
    ges_cfg = {
        "dataset_id": dataset_id,
        "dataset_version": "raw",
        "selected_variables": ["x_cause", "y_cause", "z_collider", "w_effect"],
        "algorithm": "ges",
        "score_function": "local_score_BIC",
        "missing_data_policy": "fail_on_missing",
        "random_seed": 42,
    }
    ges_resp = client.post("/api/v1/causal-discovery/run", json=ges_cfg)
    assert ges_resp.status_code == 201, ges_resp.text
    ges_rec = ges_resp.json()
    assert ges_rec["graph_validation"]["valid"] is True
    assert len(ges_rec["candidate_graph"]["edges"]) >= 3

    # Verify result, graph structure, graph metadata, and job endpoints
    assert len(client.get("/api/v1/causal-discovery/results").json()) == 3
    assert client.get(f"/api/v1/causal-discovery/results/{r1['result_id']}").status_code == 200
    assert client.get(f"/api/v1/causal-discovery/graphs/{r1['graph_id']}").status_code == 200
    assert client.get(f"/api/v1/causal-discovery/graphs/{r1['graph_id']}/metadata").status_code == 200
    jobs = client.get("/api/v1/causal-discovery/jobs").json()
    assert len(jobs) == 3
    assert client.get(f"/api/v1/causal-discovery/jobs/{jobs[0]['job_id']}").status_code == 200

    # Compare PC and GES results
    cmp_resp = client.post(
        "/api/v1/causal-discovery/compare",
        json={"result_ids": [r1["result_id"], ges_rec["result_id"]]},
    )
    assert cmp_resp.status_code == 200
    cmp = cmp_resp.json()
    assert 0.0 <= cmp["skeleton_jaccard_similarity"] <= 1.0
    assert "does NOT establish causal truth" in cmp["interpretation_note"]


def test_domain_knowledge_required_forbidden_and_temporal_constraints(client: TestClient) -> None:
    dataset_id = _upload_test_csv(
        client,
        "synthetic_constraints_fixture.csv",
        _synthetic_collider_test_fixture_csv(),
        "finance",
    )

    # 1. Valid constraints: required edge, forbidden edge, temporal tiers
    cfg = {
        "dataset_id": dataset_id,
        "selected_variables": ["x_cause", "y_cause", "z_collider", "w_effect"],
        "algorithm": "ges",
        "score_function": "local_score_BIC",
        "domain_knowledge": {
            "required_edges": [
                {"source": "x_cause", "target": "w_effect", "rationale": "Expert hypothesized direct path"}
            ],
            "forbidden_edges": [
                {"source": "w_effect", "target": "z_collider", "rationale": "Outcome cannot cause prior state"}
            ],
            "temporal_tiers": [
                {"tier": 0, "variables": ["x_cause", "y_cause"], "description": "Baseline"},
                {"tier": 1, "variables": ["z_collider"], "description": "Intermediate"},
                {"tier": 2, "variables": ["w_effect"], "description": "Outcome"},
            ],
            "suspected_latent_confounders": ["unmeasured_macro_factor"],
        },
    }
    resp = client.post("/api/v1/causal-discovery/run", json=cfg)
    assert resp.status_code == 201, resp.text
    rec = resp.json()

    # User-specified required edge is tagged as user_domain_knowledge (not mislabeled empirical!)
    req_edges = [
        e for e in rec["candidate_graph"]["edges"]
        if e["source"] == "x_cause" and e["target"] == "w_effect"
    ]
    assert len(req_edges) == 1
    assert req_edges[0]["origin"] == "user_domain_knowledge"
    # Forbidden / temporally backward edge w_effect -> z_collider is absent
    assert not any(
        e["source"] == "w_effect" and e["target"] == "z_collider" and e["edge_type"] == "directed"
        for e in rec["candidate_graph"]["edges"]
    )
    # Suspected latent confounder warning is surfaced
    assert any("latent confounder" in w.lower() for w in rec["validation_warnings"])

    # 2. Conflicting required + forbidden edge rejected cleanly
    conflict_cfg = {
        "dataset_id": dataset_id,
        "selected_variables": ["x_cause", "z_collider"],
        "algorithm": "pc",
        "domain_knowledge": {
            "required_edges": [{"source": "x_cause", "target": "z_collider"}],
            "forbidden_edges": [{"source": "x_cause", "target": "z_collider"}],
        },
    }
    val_conflict = client.post("/api/v1/causal-discovery/validate", json=conflict_cfg).json()
    assert val_conflict["valid"] is False
    assert len(val_conflict["constraint_conflicts"]) >= 1

    # 3. Required edge violating temporal tier order rejected cleanly
    bad_temporal = {
        "dataset_id": dataset_id,
        "selected_variables": ["x_cause", "w_effect"],
        "algorithm": "pc",
        "domain_knowledge": {
            "required_edges": [{"source": "w_effect", "target": "x_cause"}],
            "temporal_tiers": [
                {"tier": 0, "variables": ["x_cause"]},
                {"tier": 1, "variables": ["w_effect"]},
            ],
        },
    }
    val_temp = client.post("/api/v1/causal-discovery/validate", json=bad_temporal).json()
    assert val_temp["valid"] is False
    assert any("temporal ordering" in c.lower() for c in val_temp["constraint_conflicts"])


def test_validation_handles_missing_data_unsupported_types_and_constants(client: TestClient) -> None:
    rng = np.random.default_rng(99)
    df = pd.DataFrame(
        {
            "a": rng.normal(0, 1, size=60),
            "b": [None, None] + list(rng.normal(0, 1, size=58)),
            "cat_str": ["north", "south"] * 30,
            "const_num": [5.0] * 60,
        }
    )
    dataset_id = _upload_test_csv(
        client, "dirty_discovery_fixture.csv", df.to_csv(index=False).encode("utf-8"), "education"
    )

    # Missing data under fail_on_missing, categorical string, and constant variable are all rejected explicitly
    val = client.post(
        "/api/v1/causal-discovery/validate",
        json={
            "dataset_id": dataset_id,
            "selected_variables": ["a", "b", "cat_str", "const_num"],
            "algorithm": "pc",
            "missing_data_policy": "fail_on_missing",
        },
    ).json()
    assert val["valid"] is False
    assert "b" in val["missing_value_summary"]
    assert "cat_str" in val["unsupported_variables"]
    assert "const_num" in val["constant_variables"]

    # Explicit complete_case_explicit on clean numeric columns (a, b) succeeds with clear selection-bias warning
    ok_val = client.post(
        "/api/v1/causal-discovery/validate",
        json={
            "dataset_id": dataset_id,
            "selected_variables": ["a", "b"],
            "algorithm": "pc",
            "missing_data_policy": "complete_case_explicit",
        },
    ).json()
    assert ok_val["valid"] is True
    assert ok_val["row_count"] == 58
    assert any("selection bias" in w.lower() for w in ok_val["warnings"])


def test_graph_validation_distinguishes_dag_cpdag_and_cycles(client: TestClient) -> None:
    base_nodes = [
        {"node_id": "A", "feature_name": "A", "source_dataset": "ds-1"},
        {"node_id": "B", "feature_name": "B", "source_dataset": "ds-1"},
        {"node_id": "C", "feature_name": "C", "source_dataset": "ds-1"},
    ]

    # 1. Valid partially directed CPDAG must pass validation (not falsely rejected for undirected edge!)
    cpdag_resp = client.post(
        "/api/v1/causal-discovery/graphs/validate",
        json={
            "graph": {
                "graph_id": "cg-cpdag",
                "name": "Test CPDAG",
                "dataset_id": "ds-1",
                "structure_type": "cpdag_partially_directed",
                "nodes": base_nodes,
                "edges": [
                    {
                        "edge_id": "e1",
                        "source": "A",
                        "target": "B",
                        "edge_type": "undirected",
                        "discovery_method": "pc",
                        "origin": "algorithm_candidate",
                        "orientation_status": "undirected_equivalence",
                    },
                    {
                        "edge_id": "e2",
                        "source": "B",
                        "target": "C",
                        "edge_type": "directed",
                        "discovery_method": "pc",
                        "origin": "algorithm_candidate",
                        "orientation_status": "directed",
                    },
                ],
            }
        },
    )
    assert cpdag_resp.status_code == 200
    cpdag = cpdag_resp.json()
    assert cpdag["valid"] is True
    assert cpdag["is_partially_directed"] is True
    assert cpdag["is_dag"] is False

    # 2. Directed cycle must be detected and rejected
    cyclic_resp = client.post(
        "/api/v1/causal-discovery/graphs/validate",
        json={
            "graph": {
                "graph_id": "cg-cycle",
                "name": "Cyclic Invalid Graph",
                "dataset_id": "ds-1",
                "structure_type": "dag",
                "nodes": base_nodes,
                "edges": [
                    {
                        "edge_id": "e1",
                        "source": "A",
                        "target": "B",
                        "edge_type": "directed",
                        "discovery_method": "manual",
                        "origin": "user_domain_knowledge",
                        "orientation_status": "directed",
                    },
                    {
                        "edge_id": "e2",
                        "source": "B",
                        "target": "C",
                        "edge_type": "directed",
                        "discovery_method": "manual",
                        "origin": "user_domain_knowledge",
                        "orientation_status": "directed",
                    },
                    {
                        "edge_id": "e3",
                        "source": "C",
                        "target": "A",
                        "edge_type": "directed",
                        "discovery_method": "manual",
                        "origin": "user_domain_knowledge",
                        "orientation_status": "directed",
                    },
                ],
            }
        },
    )
    assert cyclic_resp.status_code == 200
    cyc = cyclic_resp.json()
    assert cyc["valid"] is False
    assert cyc["has_cycles"] is True
    assert cyc["structure_type"] == "cyclic_invalid"
    assert len(cyc["cycle_paths"]) >= 1

    # 3. Phase 10: Stages 12-15 (decision_engine, monitoring) are now implemented
    assert client.post("/api/v1/pipeline/modules/decision_engine/execute", json={}).status_code == 200
    assert client.post("/api/v1/pipeline/modules/monitoring/execute", json={}).status_code == 200


def test_domain_filtered_multidomain_dataset_discovery_and_invalid_config_errors(
    client: TestClient,
) -> None:
    """Verify domain-filtered ds-c633a099-like dataset discovery succeeds with numeric columns
    and returns explicit 400 validation errors (never auto-encoding) when non-numeric columns are included."""
    rng = np.random.default_rng(202699)
    n = 240
    b1 = rng.normal(0.0, 1.0, size=n)
    b2 = 0.5 * b1 + rng.normal(0.0, 0.8, size=n)
    p_int = 1.0 / (1.0 + np.exp(-(0.6 * b1 - 0.3 * b2)))
    intervention = rng.binomial(1, p_int, size=n)
    primary_outcome = 10.0 + 3.0 * intervention + 1.4 * b1 - 0.8 * b2 + rng.normal(0.0, 0.7, size=n)
    secondary_outcome = rng.binomial(1, 1.0 / (1.0 + np.exp(-(primary_outcome - 11.0))), size=n)
    followup_measure = np.round(np.clip(30 + 5 * intervention + rng.normal(0, 3, size=n), 1, 90)).astype(int)

    df = pd.DataFrame(
        {
            "record_id": [f"HEA-{i:03d}" for i in range(1, n + 1)],
            "domain": ["healthcare"] * n,
            "intervention": intervention,
            "baseline_covariate_1": np.round(b1, 4),
            "baseline_covariate_2": np.round(b2, 4),
            "primary_outcome": np.round(primary_outcome, 4),
            "secondary_outcome": secondary_outcome,
            "followup_measure": followup_measure,
            "source_type": ["synthetic"] * n,
        }
    )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    up = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("healthcare_filtered_multidomain.csv", csv_bytes, "text/csv")},
        data={"domain_type": "healthcare"},
    )
    assert up.status_code == 201, up.text
    ds_id = str(up.json()["dataset_id"])

    # 1. Invalid discovery config including non-numeric string columns (must NOT auto-encode)
    invalid_cfg = {
        "dataset_id": ds_id,
        "dataset_version": "raw",
        "selected_variables": ["record_id", "domain", "intervention", "primary_outcome", "source_type"],
        "algorithm": "pc",
        "alpha": 0.05,
        "independence_test": "fisherz",
        "missing_data_policy": "fail_on_missing",
        "random_seed": 42,
    }
    val_bad = client.post("/api/v1/causal-discovery/validate", json=invalid_cfg)
    assert val_bad.status_code == 200
    val_bad_body = val_bad.json()
    assert val_bad_body["valid"] is False
    assert set(val_bad_body["unsupported_variables"]) == {"record_id", "domain", "source_type"}
    assert len(val_bad_body["errors"]) == 3

    run_bad = client.post("/api/v1/causal-discovery/run", json=invalid_cfg)
    assert run_bad.status_code == 400
    run_bad_body = run_bad.json()
    assert run_bad_body["error_code"] == "CAUSAL_DISCOVERY_VALIDATION_ERROR"
    assert "non-numeric" in run_bad_body["message"]
    assert len(run_bad_body["details"]["errors"]) == 3

    # 2. Valid discovery config on numeric columns of the domain-filtered dataset
    valid_cfg = {
        "dataset_id": ds_id,
        "dataset_version": "raw",
        "selected_variables": [
            "baseline_covariate_1",
            "baseline_covariate_2",
            "intervention",
            "primary_outcome",
            "secondary_outcome",
            "followup_measure",
        ],
        "algorithm": "pc",
        "alpha": 0.05,
        "independence_test": "fisherz",
        "missing_data_policy": "fail_on_missing",
        "random_seed": 42,
        "domain_knowledge": {
            "temporal_tiers": [
                {"tier": 0, "variables": ["baseline_covariate_1", "baseline_covariate_2"]},
                {"tier": 1, "variables": ["intervention"]},
                {"tier": 2, "variables": ["followup_measure", "primary_outcome", "secondary_outcome"]},
            ]
        },
    }
    val_ok = client.post("/api/v1/causal-discovery/validate", json=valid_cfg)
    assert val_ok.status_code == 200
    assert val_ok.json()["valid"] is True

    run_ok = client.post("/api/v1/causal-discovery/run", json=valid_cfg)
    assert run_ok.status_code == 201, run_ok.text
    rec = run_ok.json()
    assert rec["dataset_id"] == ds_id
    assert rec["graph_id"].startswith("cg-")
    assert len(rec["candidate_graph"]["nodes"]) == 6
