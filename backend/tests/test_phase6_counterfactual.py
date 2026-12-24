"""Phase 6 Tests: Counterfactual and Intervention Engine (Stage 8).

NOTE: All datasets generated here are controlled synthetic linear additive-noise
Structural Causal Models with KNOWN analytical ground-truth equations used strictly
for software verification — NOT real-world empirical findings.

Ground-truth synthetic SCM (used across tests):
    Z ~ N(0, 1)                                      (confounder / root)
    T = 1.0 + 0.8 * Z + U_T,          U_T ~ N(0, 0.5) (treatment)
    M = -0.5 + 1.5 * T + 0.4 * Z + U_M, U_M ~ N(0, 0.4) (mediator)
    Y = 2.0 + 1.2 * T + 2.0 * M + 0.7 * Z + U_Y, U_Y ~ N(0, 0.5) (outcome)

Analytical ground-truth total causal effect of 1-unit change in do(T):
    Direct (T -> Y): 1.2
    Indirect (T -> M -> Y): 1.5 * 2.0 = 3.0
    Total causal effect per unit of do(T): 1.2 + 3.0 = 4.2
    Note: Observational regression Y ~ T alone is severely biased by Z!
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient


def _make_known_scm_df(n: int = 800, seed: int = 202606) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, n)
    t = 1.0 + 0.8 * z + rng.normal(0.0, 0.5, n)
    m = -0.5 + 1.5 * t + 0.4 * z + rng.normal(0.0, 0.4, n)
    y = 2.0 + 1.2 * t + 2.0 * m + 0.7 * z + rng.normal(0.0, 0.5, n)
    return pd.DataFrame({"Z": z, "T": t, "M": m, "Y": y})


def _upload_df(
    client: TestClient,
    df: pd.DataFrame,
    filename: str = "synthetic_scm_ground_truth.csv",
    domain_type: str = "healthcare",
) -> str:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": (filename, buf.getvalue().encode("utf-8"), "text/csv")},
        data={
            "name": f"Synthetic SCM Fixture ({filename})",
            "description": "Controlled synthetic linear ANM fixture for Phase 6 software verification only.",
            "domain_type": domain_type,
            "treatment_column": "T" if "T" in df.columns else "",
            "outcome_column": "Y" if "Y" in df.columns else "",
            "confounder_columns": "Z" if "Z" in df.columns else "",
        },
    )
    assert resp.status_code == 201, resp.text
    return str(resp.json()["dataset_id"])


def _make_dag(
    graph_id: str,
    dataset_id: str,
    nodes: list[str],
    edges: list[tuple[str, str, str]],
    structure_type: str = "dag",
    latent_nodes: set[str] | None = None,
) -> dict:
    latent = latent_nodes or set()
    return {
        "graph_id": graph_id,
        "name": f"Synthetic DAG ({graph_id})",
        "dataset_id": dataset_id,
        "dataset_version": "raw",
        "domain_type": "healthcare",
        "structure_type": structure_type,
        "epistemic_status": "causal_hypothesized",
        "is_validated_causal_model": False,
        "nodes": [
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
        ],
        "edges": [
            {
                "edge_id": f"e{i}",
                "source": s,
                "target": t,
                "edge_type": et,
                "discovery_method": "synthetic_fixture",
                "origin": "user_domain_knowledge",
                "orientation_status": "directed" if et == "directed" else "undirected_equivalence",
                "stability_frequency": None,
                "supporting_metadata": {},
            }
            for i, (s, t, et) in enumerate(edges)
        ],
        "directed_edge_count": sum(1 for _, _, et in edges if et == "directed"),
        "undirected_edge_count": sum(1 for _, _, et in edges if et == "undirected"),
        "partially_directed_edge_count": 0,
        "unresolved_edge_count": sum(1 for _, _, et in edges if et == "unresolved"),
        "user_specified_edge_count": len(edges),
        "algorithm_candidate_edge_count": 0,
    }


def _known_scm_dag(dataset_id: str) -> dict:
    return _make_dag(
        "cg-known-scm",
        dataset_id,
        ["Z", "T", "M", "Y"],
        [
            ("Z", "T", "directed"),
            ("Z", "M", "directed"),
            ("Z", "Y", "directed"),
            ("T", "M", "directed"),
            ("T", "Y", "directed"),
            ("M", "Y", "directed"),
        ],
    )


def test_list_scm_methods_and_eligibility_safeguards(client: TestClient) -> None:
    m_resp = client.get("/api/v1/counterfactual/methods")
    assert m_resp.status_code == 200
    methods = m_resp.json()
    assert len(methods) == 2
    method_ids = {m["method_id"] for m in methods}
    assert method_ids == {"linear_additive_noise", "mixed_linear_logistic"}
    assert all(m["supports_abduction"] and m["supports_do_operator"] for m in methods)

    df = _make_known_scm_df(n=200)
    ds_id = _upload_df(client, df)
    dag = _known_scm_dag(ds_id)

    # 1. Refuses unvalidated graph unless research_mode_acknowledged=True (HTTP 422)
    refused_unack = client.post(
        "/api/v1/counterfactual/scm/fit",
        json={
            "dataset_id": ds_id,
            "inline_graph": dag,
            "graph_independently_validated": False,
            "research_mode_acknowledged": False,
        },
    )
    assert refused_unack.status_code == 422
    assert refused_unack.json()["error_code"] == "COUNTERFACTUAL_EXECUTION_REFUSED"

    # 2. Refuses cyclic graph
    cyclic = _make_dag(
        "cg-cyc",
        ds_id,
        ["Z", "T", "Y"],
        [("Z", "T", "directed"), ("T", "Y", "directed"), ("Y", "Z", "directed")],
        structure_type="cyclic_invalid",
    )
    refused_cyc = client.post(
        "/api/v1/counterfactual/scm/fit",
        json={"dataset_id": ds_id, "inline_graph": cyclic, "research_mode_acknowledged": True},
    )
    assert refused_cyc.status_code == 422

    # 3. Refuses CPDAG with undirected edges (no silent conversion)
    cpdag = _make_dag(
        "cg-cpdag",
        ds_id,
        ["Z", "T", "Y"],
        [("Z", "T", "undirected"), ("T", "Y", "directed")],
        structure_type="cpdag_partially_directed",
    )
    refused_cpdag = client.post(
        "/api/v1/counterfactual/scm/fit",
        json={"dataset_id": ds_id, "inline_graph": cpdag, "research_mode_acknowledged": True},
    )
    assert refused_cpdag.status_code == 422

    # 4. Refuses non-numeric columns without silent encoding
    df_cat = df.copy()
    df_cat["Z"] = ["high" if v > 0 else "low" for v in df_cat["Z"]]
    ds_cat = _upload_df(client, df_cat, filename="cat_scm.csv")
    val_cat = client.post(
        "/api/v1/counterfactual/scm/validate",
        json={"dataset_id": ds_cat, "inline_graph": _known_scm_dag(ds_cat), "research_mode_acknowledged": True},
    )
    assert val_cat.status_code == 200
    assert val_cat.json()["valid"] is False
    assert "Z" in val_cat.json()["unsupported_columns"]


def test_scm_fitting_ground_truth_equations_do_interventions_and_comparison(client: TestClient) -> None:
    df = _make_known_scm_df(n=800, seed=202606)
    ds_id = _upload_df(client, df)
    dag = _known_scm_dag(ds_id)

    # Link a real Stage 6 identification first
    id_rec = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": dag,
            "treatment": "T",
            "outcome": "Y",
            "method": "backdoor",
        },
    ).json()

    fit_resp = client.post(
        "/api/v1/counterfactual/scm/fit",
        json={
            "dataset_id": ds_id,
            "inline_graph": dag,
            "identification_id": id_rec["identification_id"],
            "research_mode_acknowledged": True,
            "random_seed": 42,
            "scm_name": "Synthetic Ground-Truth Linear ANM",
        },
    )
    assert fit_resp.status_code == 201, fit_resp.text
    scm = fit_resp.json()
    scm_id = scm["scm_id"]
    assert scm["topological_order"] == ["Z", "T", "M", "Y"]
    assert scm["research_mode_unverified"] is True
    assert scm["graph_independently_validated"] is False
    assert Path(scm["storage_path"]).exists()

    # Inspect fitted equations against known ground-truth coefficients
    eq_resp = client.get(f"/api/v1/counterfactual/scm/{scm_id}/equations")
    assert eq_resp.status_code == 200
    eq_by_var = {e["variable"]: e for e in eq_resp.json()}
    assert abs(eq_by_var["T"]["coefficients"]["Z"] - 0.8) < 0.12
    assert abs(eq_by_var["M"]["coefficients"]["T"] - 1.5) < 0.12
    assert abs(eq_by_var["Y"]["coefficients"]["T"] - 1.2) < 0.12
    assert abs(eq_by_var["Y"]["coefficients"]["M"] - 2.0) < 0.12
    assert abs(eq_by_var["Y"]["coefficients"]["Z"] - 0.7) < 0.12

    # Execute do(T = 2.0) vs explicit reference do(T = 1.0)
    # Ground-truth total causal effect = 1.2 + 1.5 * 2.0 = 4.2
    int1_resp = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": scm_id,
            "interventions": {"T": 2.0},
            "reference_interventions": {"T": 1.0},
            "target_outcome": "Y",
            "random_seed": 42,
            "scenario_name": "do(T=2) vs do(T=1)",
        },
    )
    assert int1_resp.status_code == 201, int1_resp.text
    int1 = int1_resp.json()
    assert int1["run_type"] == "intervention"
    assert abs(int1["outcome_difference"] - 4.2) < 0.25
    # Verify do-operator severed parent Z -> T: Z mean is completely unaffected by do(T=2)!
    assert abs(int1["all_variable_means_intervened"]["Z"] - int1["all_variable_means_baseline"]["Z"]) < 1e-6
    assert set(int1["affected_descendants"]) == {"M", "Y"}
    assert int1["uncertainty"]["uncertainty_available"] is True
    assert int1["uncertainty"]["ci_lower"] < int1["outcome_difference"] < int1["uncertainty"]["ci_upper"]
    assert Path(int1["storage_path"]).exists()

    # Multi-variable intervention: do(T=2.0, M=0.0) blocks the mediated path T -> M -> Y!
    # So difference vs do(T=1.0, M=0.0) equals ONLY the direct effect (~1.2)!
    int2_resp = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": scm_id,
            "interventions": {"T": 2.0, "M": 0.0},
            "reference_interventions": {"T": 1.0, "M": 0.0},
            "target_outcome": "Y",
            "random_seed": 42,
            "scenario_name": "Controlled Direct Effect do(T=2, M=0) vs do(T=1, M=0)",
        },
    )
    assert int2_resp.status_code == 201, int2_resp.text
    int2 = int2_resp.json()
    assert abs(int2["outcome_difference"] - 1.2) < 0.20

    # Compare the two intervention scenarios
    cmp_resp = client.post(
        "/api/v1/counterfactual/interventions/compare",
        json={"run_ids": [int1["run_id"], int2["run_id"]]},
    )
    assert cmp_resp.status_code == 200
    cmp = cmp_resp.json()
    assert cmp["same_scm_and_outcome"] is True
    assert len(cmp["items"]) == 2
    assert "does NOT constitute an experimentally validated policy ranking" in cmp["interpretation_note"]


def test_individual_counterfactual_abduction_action_prediction_reproducibility_and_safeguards(
    client: TestClient,
) -> None:
    df = _make_known_scm_df(n=800, seed=202606)
    ds_id = _upload_df(client, df)
    scm = client.post(
        "/api/v1/counterfactual/scm/fit",
        json={"dataset_id": ds_id, "inline_graph": _known_scm_dag(ds_id), "research_mode_acknowledged": True},
    ).json()
    scm_id = scm["scm_id"]

    # Individual unit with explicit factual observation:
    factual = {"Z": 1.5, "T": 1.0, "M": 2.0, "Y": 9.5}
    # Under alternative do(T = 2.0) (a +1.0 increase in T holding U_Z, U_M, U_Y fixed):
    # Counterfactual Y should shift by exact fitted total effect (beta_YT + beta_YM * beta_MT) * (2.0 - 1.0) ≈ +4.2
    # And Z must remain strictly unchanged at 1.5!
    cf1_resp = client.post(
        "/api/v1/counterfactual/counterfactuals/run",
        json={
            "scm_id": scm_id,
            "factual_observation": factual,
            "interventions": {"T": 2.0},
            "target_outcome": "Y",
            "random_seed": 42,
        },
    )
    assert cf1_resp.status_code == 201, cf1_resp.text
    cf1 = cf1_resp.json()
    assert cf1["run_type"] == "counterfactual"
    assert cf1["abduction"]["exogenous_identifiable"] is True
    # Exact factual reconstruction error must be ~0
    assert cf1["abduction"]["max_factual_reconstruction_error"] < 1e-8
    assert cf1["counterfactual_values"]["Z"] == 1.5
    assert cf1["counterfactual_values"]["T"] == 2.0
    assert abs(cf1["individual_difference"] - 4.2) < 0.25
    assert abs(cf1["counterfactual_outcome"] - (9.5 + cf1["individual_difference"])) < 1e-5
    assert Path(cf1["storage_path"]).exists()

    # Reproducibility check: same seed -> identical counterfactual outcome & CI, distinct immutable run_id
    cf2 = client.post(
        "/api/v1/counterfactual/counterfactuals/run",
        json={
            "scm_id": scm_id,
            "factual_observation": factual,
            "interventions": {"T": 2.0},
            "target_outcome": "Y",
            "random_seed": 42,
        },
    ).json()
    assert cf2["run_id"] != cf1["run_id"]
    assert cf2["counterfactual_outcome"] == cf1["counterfactual_outcome"]
    assert cf2["uncertainty"]["ci_lower"] == cf1["uncertainty"]["ci_lower"]
    assert cf2["uncertainty"]["ci_upper"] == cf1["uncertainty"]["ci_upper"]

    # Missing factual variable -> must refuse abduction cleanly (HTTP 422)
    missing_cf = client.post(
        "/api/v1/counterfactual/counterfactuals/run",
        json={
            "scm_id": scm_id,
            "factual_observation": {"Z": 1.5, "T": 1.0, "Y": 9.5},  # missing M!
            "interventions": {"T": 2.0},
            "target_outcome": "Y",
        },
    )
    assert missing_cf.status_code == 422
    assert missing_cf.json()["error_code"] == "COUNTERFACTUAL_EXECUTION_REFUSED"

    # Extrapolation warning & strict allow_extrapolation=False refusal
    val_ext = client.post(
        "/api/v1/counterfactual/interventions/validate",
        json={
            "scm_id": scm_id,
            "interventions": {"T": 99.0},
            "target_outcome": "Y",
            "allow_extrapolation": True,
        },
    ).json()
    assert val_ext["valid"] is True
    assert "T" in val_ext["out_of_range_variables"]
    assert len(val_ext["extrapolation_warnings"]) >= 1

    refused_ext = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": scm_id,
            "interventions": {"T": 99.0},
            "target_outcome": "Y",
            "allow_extrapolation": False,
        },
    )
    assert refused_ext.status_code == 422

    # Domain adapter prohibited-intervention safeguard (healthcare prohibits 'age')
    df_age = pd.DataFrame(
        {
            "age": np.linspace(20.0, 80.0, 120),
            "outcome": np.linspace(10.0, 40.0, 120) + np.random.default_rng(1).normal(0, 1, 120),
        }
    )
    ds_age = _upload_df(client, df_age, filename="age_guard.csv", domain_type="healthcare")
    age_dag = _make_dag("cg-age", ds_age, ["age", "outcome"], [("age", "outcome", "directed")])
    scm_age = client.post(
        "/api/v1/counterfactual/scm/fit",
        json={"dataset_id": ds_age, "inline_graph": age_dag, "research_mode_acknowledged": True},
    ).json()
    prohibited_resp = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={"scm_id": scm_age["scm_id"], "interventions": {"age": 30.0}, "target_outcome": "outcome"},
    )
    assert prohibited_resp.status_code == 422
    assert "prohibits intervening" in prohibited_resp.json()["message"]

    # Runs list, get by ID, and diagnostics endpoints
    runs = client.get("/api/v1/counterfactual/runs").json()
    assert len(runs) >= 2
    get_one = client.get(f"/api/v1/counterfactual/runs/{cf1['run_id']}")
    assert get_one.status_code == 200
    diag_one = client.get(f"/api/v1/counterfactual/runs/{cf1['run_id']}/diagnostics")
    assert diag_one.status_code == 200
    assert "affected_descendants" in diag_one.json()


def _make_healthcare_mixed_binary_df(n: int = 400, seed: int = 202612) -> pd.DataFrame:
    """Controlled synthetic healthcare fixture with continuous + binary variables for SCM audit tests."""
    rng = np.random.default_rng(seed)
    age = rng.uniform(20.0, 82.0, size=n)
    baseline_severity = np.clip(1.5 + 0.06 * age + rng.normal(0.0, 1.1, size=n), 1.0, 10.0)
    logit_t = -1.2 + 0.35 * baseline_severity - 0.01 * age
    p_t = 1.0 / (1.0 + np.exp(-logit_t))
    treatment_received = rng.binomial(1, p_t, size=n)
    adherence_pct = np.clip(68.0 + 8.0 * treatment_received - 1.5 * baseline_severity + rng.normal(0.0, 6.0, size=n), 20.0, 100.0)
    recovery_score = 48.0 + 6.5 * treatment_received + 0.15 * adherence_pct - 2.4 * baseline_severity - 0.12 * age + rng.normal(0.0, 3.0, size=n)
    logit_readm = 2.8 - 0.08 * recovery_score + 0.32 * baseline_severity - 0.4 * treatment_received
    p_readm = 1.0 / (1.0 + np.exp(-logit_readm))
    readmission_30d = rng.binomial(1, p_readm, size=n)
    return pd.DataFrame(
        {
            "age": np.round(age, 2),
            "baseline_severity": np.round(baseline_severity, 3),
            "treatment_received": treatment_received,
            "adherence_pct": np.round(adherence_pct, 2),
            "recovery_score": np.round(recovery_score, 3),
            "readmission_30d": readmission_30d,
        }
    )


def test_scm_audit_temporal_contradictions_edge_preservation_binary_models_and_invalid_inputs(
    client: TestClient, tmp_path: Path
) -> None:
    df = _make_healthcare_mixed_binary_df(n=400, seed=202612)
    ds_id = _upload_df(client, df, filename="healthcare_audit.csv", domain_type="healthcare")
    ds_other = _upload_df(client, df, filename="healthcare_other.csv", domain_type="healthcare")

    # 1. Temporal contradiction: immutable baseline attribute 'age' modeled as effect of 'recovery_score'
    #    and 'baseline_severity' modeled as effect of 'readmission_30d' (exact scm-b3e24f12 failure pattern!)
    backwards_dag = _make_dag(
        "cg-backwards",
        ds_id,
        ["age", "baseline_severity", "treatment_received", "adherence_pct", "recovery_score", "readmission_30d"],
        [
            ("recovery_score", "age", "directed"),
            ("treatment_received", "age", "directed"),
            ("readmission_30d", "baseline_severity", "directed"),
            ("recovery_score", "baseline_severity", "directed"),
            ("recovery_score", "adherence_pct", "directed"),
        ],
    )
    val_back = client.post(
        "/api/v1/counterfactual/scm/validate",
        json={"dataset_id": ds_id, "inline_graph": backwards_dag, "research_mode_acknowledged": True},
    )
    assert val_back.status_code == 200
    val_body = val_back.json()
    assert val_body["valid"] is False
    assert val_body["eligible"] is False
    assert any("immutable baseline attribute 'age'" in e for e in val_body["errors"])
    assert any("baseline covariate 'baseline_severity'" in e for e in val_body["errors"])

    fit_back = client.post(
        "/api/v1/counterfactual/scm/fit",
        json={"dataset_id": ds_id, "inline_graph": backwards_dag, "research_mode_acknowledged": True},
    )
    assert fit_back.status_code == 422
    assert fit_back.json()["error_code"] == "COUNTERFACTUAL_EXECUTION_REFUSED"

    # 2. Explicit temporal_tier contradiction (tier 2 -> tier 0) refused
    tiered_bad = _make_dag(
        "cg-tier-bad",
        ds_id,
        ["adherence_pct", "recovery_score"],
        [("recovery_score", "adherence_pct", "directed")],
    )
    tiered_bad["nodes"][0]["temporal_tier"] = 1  # adherence_pct = tier 1
    tiered_bad["nodes"][1]["temporal_tier"] = 2  # recovery_score = tier 2
    fit_tier_bad = client.post(
        "/api/v1/counterfactual/scm/fit",
        json={"dataset_id": ds_id, "inline_graph": tiered_bad, "research_mode_acknowledged": True},
    )
    assert fit_tier_bad.status_code == 422
    assert "violates declared temporal tiers" in fit_tier_bad.json()["message"]

    # 3. Cross-dataset graph mismatch refused (prevents scm-7c630ee0 cross-dataset pairing bug)
    valid_edges = [
        ("age", "baseline_severity", "directed"),
        ("age", "treatment_received", "directed"),
        ("baseline_severity", "treatment_received", "directed"),
        ("baseline_severity", "adherence_pct", "directed"),
        ("treatment_received", "adherence_pct", "directed"),
        ("age", "recovery_score", "directed"),
        ("baseline_severity", "recovery_score", "directed"),
        ("treatment_received", "recovery_score", "directed"),
        ("adherence_pct", "recovery_score", "directed"),
        ("baseline_severity", "readmission_30d", "directed"),
        ("treatment_received", "readmission_30d", "directed"),
        ("recovery_score", "readmission_30d", "directed"),
    ]
    valid_dag = _make_dag(
        "cg-hc-valid",
        ds_id,
        ["age", "baseline_severity", "treatment_received", "adherence_pct", "recovery_score", "readmission_30d"],
        valid_edges,
    )
    mismatch_fit = client.post(
        "/api/v1/counterfactual/scm/fit",
        json={"dataset_id": ds_other, "inline_graph": valid_dag, "research_mode_acknowledged": True},
    )
    assert mismatch_fit.status_code == 422
    assert "does not match SCM config dataset" in mismatch_fit.json()["message"]

    # 4. Linear ANM on binary endogenous child 'readmission_30d':
    #    - Fitting succeeds in research mode with explicit LPM warning AND exact edge preservation
    #    - Targeting binary child 'readmission_30d' in interventions or counterfactuals is REFUSED
    lin_fit = client.post(
        "/api/v1/counterfactual/scm/fit",
        json={
            "dataset_id": ds_id,
            "inline_graph": valid_dag,
            "method": "linear_additive_noise",
            "research_mode_acknowledged": True,
        },
    )
    assert lin_fit.status_code == 201, lin_fit.text
    lin_scm = lin_fit.json()
    assert any("Linear Probability Model" in w for w in lin_scm["warnings"])
    assert "statistical fit ONLY" in lin_scm["diagnostics"]["model_fit_caveat"]

    # Exact graph-edge preservation: parent sets match valid_edges 1-to-1 with zero additions/reversals
    expected_parents: dict[str, set[str]] = {n["node_id"]: set() for n in valid_dag["nodes"]}
    for src, tgt, _ in valid_edges:
        expected_parents[tgt].add(src)
    for eq in lin_scm["equations"]:
        assert set(eq["parents"]) == expected_parents[eq["variable"]]

    # Refuses treating unconstrained linear prediction of binary child 'readmission_30d' as valid probability
    refused_lin_bin = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": lin_scm["scm_id"],
            "interventions": {"treatment_received": 1.0},
            "target_outcome": "readmission_30d",
        },
    )
    assert refused_lin_bin.status_code == 422
    assert "mixed_linear_logistic" in refused_lin_bin.json()["message"]

    # 5. Supported alternative: mixed_linear_logistic models binary nodes with bounded [0, 1] logistic equations
    mix_fit = client.post(
        "/api/v1/counterfactual/scm/fit",
        json={
            "dataset_id": ds_id,
            "inline_graph": valid_dag,
            "method": "mixed_linear_logistic",
            "research_mode_acknowledged": True,
            "random_seed": 42,
        },
    )
    assert mix_fit.status_code == 201, mix_fit.text
    mix_scm = mix_fit.json()
    eq_map = {e["variable"]: e for e in mix_scm["equations"]}
    assert eq_map["treatment_received"]["equation_type"] == "logistic_structural"
    assert eq_map["readmission_30d"]["equation_type"] == "logistic_structural"
    assert eq_map["recovery_score"]["equation_type"] == "linear_additive_noise"
    for eq in mix_scm["equations"]:
        assert set(eq["parents"]) == expected_parents[eq["variable"]]

    # Population intervention on binary outcome returns valid [0, 1] probabilities
    mix_int = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": mix_scm["scm_id"],
            "interventions": {"treatment_received": 1.0},
            "reference_interventions": {"treatment_received": 0.0},
            "target_outcome": "readmission_30d",
            "random_seed": 42,
        },
    )
    assert mix_int.status_code == 201, mix_int.text
    int_body = mix_int.json()
    assert 0.0 <= int_body["baseline_outcome_mean"] <= 1.0
    assert 0.0 <= int_body["intervened_outcome_mean"] <= 1.0
    # In the synthetic DGP, treatment increases recovery and directly lowers readmission probability
    assert int_body["outcome_difference"] < 0.0

    # Individual counterfactual on binary outcome returns bounded [0, 1] probability & honest partial identifiability
    mix_cf = client.post(
        "/api/v1/counterfactual/counterfactuals/run",
        json={
            "scm_id": mix_scm["scm_id"],
            "dataset_row_index": 0,
            "interventions": {"treatment_received": 1.0},
            "target_outcome": "readmission_30d",
            "random_seed": 42,
        },
    )
    assert mix_cf.status_code == 201, mix_cf.text
    cf_body = mix_cf.json()
    assert 0.0 <= cf_body["counterfactual_outcome"] <= 1.0
    assert cf_body["abduction"]["exogenous_identifiable"] is False
    assert cf_body["abduction"]["abduction_method"] == "mixed_additive_noise_and_monotonic_logit_abduction"

    # 6. Invalid intervention inputs refused
    # 6a. Non-binary intervention on binary variable under mixed_linear_logistic
    bad_bin_frac = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": mix_scm["scm_id"],
            "interventions": {"treatment_received": 0.5},
            "target_outcome": "readmission_30d",
        },
    )
    assert bad_bin_frac.status_code == 422
    assert "binary (0/1)" in bad_bin_frac.json()["message"]

    # 6b. Out-of-[0,1] intervention on binary variable always refused
    bad_bin_oob = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": lin_scm["scm_id"],
            "interventions": {"treatment_received": 2.5},
            "target_outcome": "recovery_score",
            "allow_extrapolation": True,
        },
    )
    assert bad_bin_oob.status_code == 422

    # 6c. Intervening on target outcome itself refused
    bad_self = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": mix_scm["scm_id"],
            "interventions": {"recovery_score": 50.0},
            "target_outcome": "recovery_score",
        },
    )
    assert bad_self.status_code == 422

    # 6d. Intervening on unknown variable rejected (HTTP 400 validation error)
    bad_unknown = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": mix_scm["scm_id"],
            "interventions": {"nonexistent_var": 1.0},
            "target_outcome": "recovery_score",
        },
    )
    assert bad_unknown.status_code == 400
    assert bad_unknown.json()["error_code"] == "COUNTERFACTUAL_VALIDATION_ERROR"

    # 6e. Intervening on healthcare-prohibited immutable attribute 'age' refused
    bad_age = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": mix_scm["scm_id"],
            "interventions": {"age": 35.0},
            "target_outcome": "recovery_score",
        },
    )
    assert bad_age.status_code == 422
    assert "prohibits intervening" in bad_age.json()["message"]


def test_intervention_propagation_zero_effect_non_descendant_and_counterfactual_abduction_independence(
    client: TestClient,
) -> None:
    """Regression test auditing:
    1. Connected intervention propagation modifies the intervened node and propagates to descendants.
    2. Legitimate zero-effect when intervening on an isolated/non-ancestor node (with explicit warning).
    3. Individual counterfactual executes unit-specific Abduction -> Action -> Prediction separately from population do().
    4. Extrapolation diagnostics are computed independently of Stage 6 identification_id.
    """
    rng = np.random.default_rng(202699)
    n = 400
    isolated_cov = rng.normal(2.0, 1.0, size=n)
    dose = rng.normal(1.0, 0.8, size=n)
    mediator = 0.5 + 1.4 * dose + rng.normal(0.0, 0.4, size=n)
    outcome = 3.0 + 1.1 * dose + 2.0 * mediator + rng.normal(0.0, 0.5, size=n)
    df = pd.DataFrame(
        {
            "isolated_cov": np.round(isolated_cov, 5),
            "dose": np.round(dose, 5),
            "mediator": np.round(mediator, 5),
            "outcome": np.round(outcome, 5),
        }
    )
    ds_id = _upload_df(client, df, filename="propagation_audit.csv", domain_type="healthcare")
    dag = _make_dag(
        "cg-prop-audit",
        ds_id,
        ["isolated_cov", "dose", "mediator", "outcome"],
        [
            ("dose", "mediator", "directed"),
            ("dose", "outcome", "directed"),
            ("mediator", "outcome", "directed"),
        ],
    )

    # Fit SCM without linking Stage 6 identification (identification_id=None)
    scm_resp = client.post(
        "/api/v1/counterfactual/scm/fit",
        json={
            "dataset_id": ds_id,
            "inline_graph": dag,
            "identification_id": None,
            "research_mode_acknowledged": True,
            "random_seed": 42,
        },
    )
    assert scm_resp.status_code == 201, scm_resp.text
    scm = scm_resp.json()
    scm_id = scm["scm_id"]
    assert scm["identification_id"] is None

    # 1. Connected intervention: do(dose = 2.0) vs baseline propagates through mediator and outcome
    conn_int = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": scm_id,
            "interventions": {"dose": 2.0},
            "target_outcome": "outcome",
            "random_seed": 42,
        },
    )
    assert conn_int.status_code == 201, conn_int.text
    conn = conn_int.json()
    assert conn["all_variable_means_intervened"]["dose"] == 2.0
    assert abs(conn["all_variable_means_intervened"]["isolated_cov"] - conn["all_variable_means_baseline"]["isolated_cov"]) < 1e-6
    assert set(conn["affected_descendants"]) == {"mediator", "outcome"}
    assert abs(conn["outcome_difference"]) > 2.5
    assert conn["diagnostics"]["extrapolation_detected"] is False  # in support, independent of identification_id=None

    # 2. Zero-effect case: intervening on isolated_cov (not an ancestor of outcome) modifies isolated_cov
    #    but produces exact 0.0 effect with explicit non-descendant warning
    zero_int = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": scm_id,
            "interventions": {"isolated_cov": 1.0},
            "target_outcome": "outcome",
            "random_seed": 42,
        },
    )
    assert zero_int.status_code == 201, zero_int.text
    zero = zero_int.json()
    assert zero["all_variable_means_intervened"]["isolated_cov"] == 1.0
    assert zero["outcome_difference"] == 0.0
    assert zero["affected_descendants"] == []
    assert zero["uncertainty"]["standard_error"] == 0.0
    assert any("NOT a causal descendant" in w for w in zero["warnings"])
    assert zero["diagnostics"]["extrapolation_detected"] is False

    # 3. Extrapolation detection works independently of Stage 6 identification_id=None
    ext_int = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": scm_id,
            "interventions": {"dose": 25.0},
            "target_outcome": "outcome",
            "allow_extrapolation": True,
            "random_seed": 42,
        },
    )
    assert ext_int.status_code == 201, ext_int.text
    ext = ext_int.json()
    assert ext["identification_id"] is None
    assert ext["diagnostics"]["extrapolation_detected"] is True
    assert ext["diagnostics"]["support_checks"][0]["out_of_observed_range"] is True

    # 4. Individual counterfactual executes unit-specific Abduction -> Action -> Prediction
    #    (distinct from population intervention mean!)
    row0 = df.iloc[0]
    cf_conn = client.post(
        "/api/v1/counterfactual/counterfactuals/run",
        json={
            "scm_id": scm_id,
            "dataset_row_index": 0,
            "interventions": {"dose": float(row0["dose"]) + 1.0},
            "target_outcome": "outcome",
            "random_seed": 42,
        },
    )
    assert cf_conn.status_code == 201, cf_conn.text
    cf_body = cf_conn.json()
    assert cf_body["abduction"]["abduction_method"] == "exact_additive_noise_inversion"
    assert cf_body["abduction"]["max_factual_reconstruction_error"] < 1e-8
    assert cf_body["diagnostics"]["n_samples_propagated"] == 1
    assert abs(cf_body["factual_observed_outcome"] - float(row0["outcome"])) < 1e-5
    # +1.0 shift in dose shifts individual outcome by direct + indirect ≈ 1.1 + 1.4*2.0 = 3.9
    assert 3.4 < cf_body["individual_difference"] < 4.4
    assert abs(cf_body["counterfactual_outcome"] - (cf_body["factual_observed_outcome"] + cf_body["individual_difference"])) < 1e-5

    # Individual counterfactual on isolated_cov produces exact 0.0 individual difference with warning
    cf_zero = client.post(
        "/api/v1/counterfactual/counterfactuals/run",
        json={
            "scm_id": scm_id,
            "dataset_row_index": 0,
            "interventions": {"isolated_cov": float(row0["isolated_cov"]) + 1.0},
            "target_outcome": "outcome",
            "random_seed": 42,
        },
    )
    assert cf_zero.status_code == 201, cf_zero.text
    cf_z = cf_zero.json()
    assert cf_z["individual_difference"] == 0.0
    assert cf_z["counterfactual_outcome"] == cf_z["factual_observed_outcome"]
    assert any("NOT a causal descendant" in w for w in cf_z["warnings"])


def test_scm_eligibility_cpdag_rejection_missing_residual_state_ownership_mixed_types_and_valid_dag_fit(
    tmp_path,
) -> None:
    """Comprehensive Stage 8 audit regression test covering:
    1. CPDAG rejection (cg-c8c143b6 with 2 unresolved edges refused; never silently oriented).
    2. Missing in-memory residual state on historical scm-592528af (marked read-only audit artifact,
       refuses interventions & counterfactuals requiring refit, preserved untouched on disk).
    3. Dataset & graph ownership enforcement across dataset, graph, SCM, and Stage 6 identification.
    4. Mixed variable-type compatibility reporting (binary + continuous -> recommends mixed_linear_logistic,
       refuses non-numeric columns).
    5. Valid DAG fitting produces executable in-memory residual state supporting both population
       do-interventions and unit-level Abduction-Action-Prediction counterfactuals.
    """
    from cif.core.registry import create_default_registry
    from cif.main import create_app
    from tests._synthetic_ci_fixtures import (
        write_discovery_result_fixture,
        write_historical_scm_592528af_fixture,
        write_synthetic_healthcare_csv,
        write_synthetic_phase4_csv,
    )

    raw_dir = tmp_path / "raw"
    disc_dir = tmp_path / "disc"
    cf_dir = tmp_path / "cf"
    raw_dir.mkdir(parents=True)
    disc_dir.mkdir(parents=True)
    cf_dir.mkdir(parents=True)

    write_synthetic_phase4_csv(raw_dir, dataset_id="ds-263f78ab", seed=202604)
    write_synthetic_healthcare_csv(raw_dir, dataset_id="ds-a299080d", seed=202608)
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
    write_discovery_result_fixture(
        disc_dir,
        result_id="cdres-5e060f56",
        graph_id="cg-2a081bbd",
        dataset_id="ds-7e1f819d",
        nodes=[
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
        edges=[
            ("treatment_received", "age", "directed"),
            ("recovery_score", "age", "directed"),
            ("treatment_received", "baseline_severity", "directed"),
            ("recovery_score", "baseline_severity", "directed"),
            ("readmission_30d", "baseline_severity", "directed"),
            ("treatment_received", "adherence_pct", "directed"),
            ("recovery_score", "adherence_pct", "directed"),
        ],
        structure_type="dag",
    )
    write_historical_scm_592528af_fixture(cf_dir, dataset_id="ds-a299080d", graph_id="cg-2a081bbd")
    orig_scm_bytes = (cf_dir / "scm-592528af" / "result.json").read_bytes()

    reg = create_default_registry(
        raw_storage_dir=raw_dir,
        processed_storage_dir=tmp_path / "processed",
        models_storage_dir=tmp_path / "models",
        discovery_storage_dir=disc_dir,
        identification_storage_dir=tmp_path / "ident",
        estimation_storage_dir=tmp_path / "est",
        counterfactual_storage_dir=cf_dir,
        explainability_storage_dir=tmp_path / "exp",
        reliability_storage_dir=tmp_path / "rel",
        evidence_storage_dir=tmp_path / "ev",
        decisions_storage_dir=tmp_path / "dec",
        abstention_storage_dir=tmp_path / "abs",
        recommendations_storage_dir=tmp_path / "rec",
        monitoring_storage_dir=tmp_path / "mon",
    )
    local_client = TestClient(create_app(registry=reg))

    # 1. CPDAG cg-c8c143b6 (2 unresolved edges) is rejected for SCM validation & fitting
    val_cpdag = local_client.post(
        "/api/v1/counterfactual/scm/validate",
        json={"dataset_id": "ds-263f78ab", "graph_id": "cg-c8c143b6", "research_mode_acknowledged": True},
    )
    assert val_cpdag.status_code == 200
    vc = val_cpdag.json()
    assert vc["valid"] is False
    assert vc["eligible"] is False
    assert vc["graph_structure_type"] == "cpdag_partially_directed"
    assert "2 undirected/unresolved edge(s)" in vc["refusal_reason"]

    fit_cpdag = local_client.post(
        "/api/v1/counterfactual/scm/fit",
        json={"dataset_id": "ds-263f78ab", "graph_id": "cg-c8c143b6", "research_mode_acknowledged": True},
    )
    assert fit_cpdag.status_code == 422
    assert fit_cpdag.json()["error_code"] == "COUNTERFACTUAL_EXECUTION_REFUSED"

    # 2. Historical scm-592528af reports read-only audit state (no in-memory residual state) & flags graph ownership mismatch
    scm_hist = local_client.get("/api/v1/counterfactual/scm/scm-592528af")
    assert scm_hist.status_code == 200
    rt = scm_hist.json()["runtime_state"]
    assert rt["status"] == "historical_read_only_needs_refit"
    assert rt["executable"] is False
    assert rt["has_in_memory_residual_state"] is False
    assert rt["requires_refit"] is True
    assert rt["graph_ownership_valid"] is False
    assert any("cg-2a081bbd" in w and "ds-7e1f819d" in w for w in rt["ownership_warnings"])

    # Attempting to run intervention or counterfactual on historical SCM without residual state is refused
    hist_int = local_client.post(
        "/api/v1/counterfactual/interventions/run",
        json={"scm_id": "scm-592528af", "interventions": {"treatment_received": 1.0}, "target_outcome": "recovery_score"},
    )
    assert hist_int.status_code == 400
    assert "without in-memory residual state" in hist_int.json()["message"]

    hist_cf = local_client.post(
        "/api/v1/counterfactual/counterfactuals/run",
        json={
            "scm_id": "scm-592528af",
            "dataset_row_index": 0,
            "interventions": {"treatment_received": 1.0},
            "target_outcome": "recovery_score",
        },
    )
    assert hist_cf.status_code == 400
    assert "without in-memory residual state" in hist_cf.json()["message"]

    # Historical artifact on disk remains byte-for-byte untouched
    assert (cf_dir / "scm-592528af" / "result.json").read_bytes() == orig_scm_bytes

    # 3. Dataset / graph / identification ownership mismatch rejected
    rng = np.random.default_rng(202633)
    n = 180
    c1 = rng.normal(0.0, 1.0, size=n)
    t_bin = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.6 * c1)), size=n)
    y_cont = 1.5 + 2.2 * t_bin + 0.9 * c1 + rng.normal(0.0, 0.5, size=n)
    y_bin = rng.binomial(1, 1.0 / (1.0 + np.exp(-(y_cont - 2.5))), size=n)
    df_mix = pd.DataFrame(
        {"c1": c1, "t_bin": t_bin, "y_cont": y_cont, "y_bin": y_bin, "label_str": ["grp_a"] * n}
    )
    ds_mix = _upload_df(local_client, df_mix, filename="mixed_scm_audit.csv", domain_type="business")

    dag_a = _make_dag(
        "cg-mix-dag-a",
        ds_mix,
        ["c1", "t_bin", "y_cont", "y_bin"],
        [
            ("c1", "t_bin", "directed"),
            ("c1", "y_cont", "directed"),
            ("t_bin", "y_cont", "directed"),
            ("y_cont", "y_bin", "directed"),
        ],
    )
    dag_b = _make_dag(
        "cg-mix-dag-b",
        ds_mix,
        ["c1", "t_bin", "y_cont"],
        [("c1", "t_bin", "directed"), ("t_bin", "y_cont", "directed")],
    )
    id_a = local_client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_mix,
            "inline_graph": dag_a,
            "treatment": "t_bin",
            "outcome": "y_cont",
            "method": "backdoor",
        },
    ).json()["identification_id"]

    # Linking identification from dag_a to dag_b is refused (graph ownership mismatch)
    bad_ident_graph = local_client.post(
        "/api/v1/counterfactual/scm/fit",
        json={
            "dataset_id": ds_mix,
            "inline_graph": dag_b,
            "identification_id": id_a,
            "research_mode_acknowledged": True,
        },
    )
    assert bad_ident_graph.status_code == 422
    assert "does not match SCM graph" in bad_ident_graph.json()["message"]

    # 4. Mixed variable types: recommends mixed_linear_logistic, rejects non-numeric string column
    val_mix = local_client.post(
        "/api/v1/counterfactual/scm/validate",
        json={
            "dataset_id": ds_mix,
            "inline_graph": dag_a,
            "method": "linear_additive_noise",
            "research_mode_acknowledged": True,
        },
    )
    assert val_mix.status_code == 200
    vm = val_mix.json()
    assert vm["valid"] is True
    assert set(vm["binary_variables"]) == {"t_bin", "y_bin"}
    assert set(vm["binary_endogenous_children"]) == {"t_bin", "y_bin"}
    assert vm["recommended_method"] == "mixed_linear_logistic"
    assert any("exploratory research mode" in w for w in vm["warnings"])

    dag_nonnum = _make_dag("cg-nonnum", ds_mix, ["label_str", "y_cont"], [("label_str", "y_cont", "directed")])
    val_nonnum = local_client.post(
        "/api/v1/counterfactual/scm/validate",
        json={"dataset_id": ds_mix, "inline_graph": dag_nonnum, "research_mode_acknowledged": True},
    )
    assert val_nonnum.status_code == 200
    assert val_nonnum.json()["valid"] is False
    assert "label_str" in val_nonnum.json()["unsupported_columns"]

    # 5. Valid DAG fitting with mixed_linear_logistic + linked identification yields executable in-memory SCM
    fit_ok = local_client.post(
        "/api/v1/counterfactual/scm/fit",
        json={
            "dataset_id": ds_mix,
            "inline_graph": dag_a,
            "identification_id": id_a,
            "method": "mixed_linear_logistic",
            "research_mode_acknowledged": True,
            "random_seed": 42,
        },
    )
    assert fit_ok.status_code == 201, fit_ok.text
    fitted_rec = fit_ok.json()
    assert fitted_rec["runtime_state"]["status"] == "executable_in_memory"
    assert fitted_rec["runtime_state"]["executable"] is True
    assert fitted_rec["runtime_state"]["has_in_memory_residual_state"] is True
    assert fitted_rec["identification_id"] == id_a

    # Both population do-intervention and individual Abduction-Action-Prediction execute cleanly
    pop_int = local_client.post(
        "/api/v1/counterfactual/interventions/run",
        json={"scm_id": fitted_rec["scm_id"], "interventions": {"t_bin": 1.0}, "target_outcome": "y_cont"},
    )
    assert pop_int.status_code == 201, pop_int.text
    ind_cf = local_client.post(
        "/api/v1/counterfactual/counterfactuals/run",
        json={
            "scm_id": fitted_rec["scm_id"],
            "dataset_row_index": 0,
            "interventions": {"t_bin": 1.0},
            "target_outcome": "y_cont",
        },
    )
    assert ind_cf.status_code == 201, ind_cf.text
