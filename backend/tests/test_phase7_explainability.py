"""Comprehensive Phase 7 Pytest suite for Stage 9: Explainability Engine.

Uses controlled synthetic datasets (explicitly labeled as software test fixtures) with known
ground-truth predictive coefficients and linear structural causal model pathways.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient


def _upload_df(
    client: TestClient,
    df: pd.DataFrame,
    *,
    filename: str = "synthetic_phase7_test.csv",
    domain_type: str = "business",
) -> str:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": (filename, buf.getvalue().encode("utf-8"), "text/csv")},
        data={"name": f"Test Fixture ({filename})", "domain_type": domain_type},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["dataset_id"]


def _make_known_scm_df(n: int = 800, seed: int = 202607) -> pd.DataFrame:
    """Controlled synthetic linear ANM fixture (NOT empirical findings):
    Z ~ N(0, 1)
    T = 0.8*Z + U_T  (continuous)
    M = 1.5*T + 0.5*Z + U_M
    Y = 1.2*T + 2.0*M + 0.7*Z + U_Y
    Exact linear pathway decomposition T -> Y:
      Direct (T -> Y): 1.2
      Indirect (T -> M -> Y): 1.5 * 2.0 = 3.0
      Total: 4.2
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, size=n)
    t = 0.8 * z + rng.normal(0.0, 0.7, size=n)
    m = 1.5 * t + 0.5 * z + rng.normal(0.0, 0.4, size=n)
    y = 1.2 * t + 2.0 * m + 0.7 * z + rng.normal(0.0, 0.3, size=n)
    return pd.DataFrame({"Z": z, "T": t, "M": m, "Y": y})


def _make_binary_treatment_df(n: int = 600, seed: int = 2026071) -> pd.DataFrame:
    """Controlled synthetic fixture with binary treatment for Stage 7 effect estimation."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, size=n)
    prob = 1.0 / (1.0 + np.exp(-0.7 * z))
    t = rng.binomial(1, prob, size=n)
    y = 2.5 * t + 1.1 * z + rng.normal(0.0, 0.6, size=n)
    return pd.DataFrame({"Z": z, "T": t, "Y": y})


def _make_collinear_predictive_df(n: int = 300, seed: int = 2026072) -> pd.DataFrame:
    """Controlled synthetic fixture with strongly correlated features x_a and x_b (|r| > 0.95)."""
    rng = np.random.default_rng(seed)
    x_a = rng.normal(0.0, 1.0, size=n)
    x_b = 0.98 * x_a + rng.normal(0.0, 0.08, size=n)
    x_indep = rng.normal(0.0, 1.0, size=n)
    y = 3.0 * x_a - 1.5 * x_indep + rng.normal(0.0, 0.3, size=n)
    cls = (y > np.median(y)).astype(int)
    return pd.DataFrame(
        {"x_a": x_a, "x_b": x_b, "x_indep": x_indep, "y_reg": y, "y_cls": cls}
    )


def _dag_payload(graph_id: str, ds_id: str, nodes: list[str], edges: list[tuple[str, str, str]]) -> dict[str, Any]:
    has_undir = any(et != "directed" for _, _, et in edges)
    return {
        "graph_id": graph_id,
        "name": f"Synthetic Graph {graph_id}",
        "dataset_id": ds_id,
        "structure_type": "cpdag_partially_directed" if has_undir else "dag",
        "is_validated_causal_model": False,
        "nodes": [
            {"node_id": n, "feature_name": n, "source_dataset": ds_id}
            for n in nodes
        ],
        "edges": [
            {
                "edge_id": f"e-{i + 1}",
                "source": s,
                "target": t,
                "edge_type": et,
                "discovery_method": "synthetic_fixture",
                "origin": "user_domain_knowledge" if et == "directed" else "algorithm_candidate",
                "orientation_status": "directed" if et == "directed" else "undirected_equivalence",
            }
            for i, (s, t, et) in enumerate(edges)
        ],
    }


def test_list_explainability_methods_separates_associational_and_causal(client: TestClient) -> None:
    resp = client.get("/api/v1/explainability/methods")
    assert resp.status_code == 200
    methods = resp.json()
    assert len(methods) == 13
    predictive = [m for m in methods if m["category"] == "predictive_associational"]
    causal = [m for m in methods if m["category"] == "causal_structural"]
    assert len(predictive) == 6
    assert len(causal) == 7
    # Every predictive method MUST explicitly report produces_causal_evidence=False
    assert all(m["produces_causal_evidence"] is False for m in predictive)


def test_predictive_global_local_shap_comparison_collinearity_and_refusals(client: TestClient) -> None:
    df = _make_collinear_predictive_df(n=300, seed=701)
    ds_id = _upload_df(client, df, filename="collinear_pred.csv")

    # 1. Train Linear Regression model
    lin_resp = client.post(
        "/api/v1/predictive/train",
        json={
            "dataset_id": ds_id,
            "task_type": "regression",
            "algorithm": "linear_regression",
            "target_column": "y_reg",
            "feature_columns": ["x_a", "x_b", "x_indep"],
            "model_name": "Linear Baseline",
            "split": {"random_seed": 42},
        },
    )
    assert lin_resp.status_code == 201, lin_resp.text
    lin_id = lin_resp.json()["model_id"]

    # 2. Train Random Forest Classifier
    rf_resp = client.post(
        "/api/v1/predictive/train",
        json={
            "dataset_id": ds_id,
            "task_type": "classification",
            "algorithm": "random_forest_classifier",
            "target_column": "y_cls",
            "feature_columns": ["x_a", "x_b", "x_indep"],
            "model_name": "RF Classifier Baseline",
            "split": {"random_seed": 42},
        },
    )
    assert rf_resp.status_code == 201, rf_resp.text
    rf_id = rf_resp.json()["model_id"]

    # Global linear SHAP + permutation importance + model coefficients
    g_shap = client.post(
        "/api/v1/explainability/predictive/global",
        json={"model_id": lin_id, "method": "shap_linear_exact", "random_seed": 42},
    )
    assert g_shap.status_code == 201, g_shap.text
    g_shap_body = g_shap.json()
    assert g_shap_body["epistemic_status"] == "associational_only"
    assert g_shap_body["is_causal_claim"] is False
    assert len(g_shap_body["feature_attributions"]) == 3
    # Collinear x_a ~ x_b must trigger correlation instability diagnostics & warning!
    assert len(g_shap_body["diagnostics"]["correlated_feature_pairs"]) >= 1
    assert len(g_shap_body["diagnostics"]["attribution_stability_warnings"]) >= 1
    assert g_shap_body["status"] == "qualified_with_warnings"
    assert Path(g_shap_body["storage_path"]).is_file()

    g_perm = client.post(
        "/api/v1/explainability/predictive/global",
        json={"model_id": lin_id, "method": "permutation_importance", "n_repeats": 5, "random_seed": 42},
    )
    assert g_perm.status_code == 201, g_perm.text
    g_perm_body = g_perm.json()
    assert g_perm_body["epistemic_status"] == "associational_only"
    assert g_perm_body["explanation_id"] != g_shap_body["explanation_id"]

    g_coef = client.post(
        "/api/v1/explainability/predictive/global",
        json={"model_id": lin_id, "method": "model_coefficients"},
    )
    assert g_coef.status_code == 201, g_coef.text

    # Tree feature importance on RF
    g_tree = client.post(
        "/api/v1/explainability/predictive/global",
        json={"model_id": rf_id, "method": "tree_feature_importance"},
    )
    assert g_tree.status_code == 201, g_tree.text
    assert g_tree.json()["is_causal_claim"] is False

    # Local exact linear SHAP (additivity check |sum(phi) + baseline - pred| ~ 0)
    l_lin = client.post(
        "/api/v1/explainability/predictive/local",
        json={
            "model_id": lin_id,
            "method": "shap_linear_exact",
            "record": {"x_a": 1.0, "x_b": 0.98, "x_indep": -0.5},
            "random_seed": 42,
        },
    )
    assert l_lin.status_code == 201, l_lin.text
    l_lin_body = l_lin.json()
    assert l_lin_body["epistemic_status"] == "associational_only"
    assert l_lin_body["diagnostics"]["additivity_check_error"] < 1e-6

    # Local interventional Shapley sampling on RF via dataset_row_index
    l_rf = client.post(
        "/api/v1/explainability/predictive/local",
        json={
            "model_id": rf_id,
            "method": "shap_interventional_sampling",
            "dataset_row_index": 0,
            "n_shapley_permutations": 32,
            "max_background_samples": 40,
            "random_seed": 42,
        },
    )
    assert l_rf.status_code == 201, l_rf.text
    l_rf_body = l_rf.json()
    assert l_rf_body["diagnostics"]["additivity_check_error"] < 1e-6

    # Compare two predictive global explanations
    cmp_resp = client.post(
        "/api/v1/explainability/predictive/compare",
        json={"explanation_ids": [g_shap_body["explanation_id"], g_perm_body["explanation_id"]]},
    )
    assert cmp_resp.status_code == 200, cmp_resp.text
    cmp = cmp_resp.json()
    assert cmp["same_model_id"] is True
    assert len(cmp["shared_features"]) == 3
    assert "NEVER establishes causal importance" in cmp["interpretation_note"]

    # Unsupported model-method combinations MUST be refused with HTTP 422
    bad_rf_coef = client.post(
        "/api/v1/explainability/predictive/global",
        json={"model_id": rf_id, "method": "model_coefficients"},
    )
    assert bad_rf_coef.status_code == 422
    assert bad_rf_coef.json()["error_code"] == "EXPLAINABILITY_EXECUTION_REFUSED"

    bad_lin_tree = client.post(
        "/api/v1/explainability/predictive/global",
        json={"model_id": lin_id, "method": "tree_feature_importance"},
    )
    assert bad_lin_tree.status_code == 422

    # Validation endpoint reports ineligibility cleanly
    val_bad = client.post(
        "/api/v1/explainability/validate",
        json={
            "explanation_type": "predictive_global",
            "method": "shap_linear_exact",
            "model_id": rf_id,
        },
    )
    assert val_bad.status_code == 200
    assert val_bad.json()["valid"] is False
    assert val_bad.json()["eligible"] is False


def test_causal_graph_cpdag_identification_and_effect_explanations(client: TestClient) -> None:
    df = _make_binary_treatment_df(n=500, seed=702)
    ds_id = _upload_df(client, df, filename="causal_bin.csv")

    # 1. Run Stage 4 discovery (PC) to obtain a real persisted graph in discovery service
    disc_resp = client.post(
        "/api/v1/causal-discovery/run",
        json={
            "dataset_id": ds_id,
            "algorithm": "pc",
            "selected_variables": ["Z", "T", "Y"],
            "alpha": 0.05,
            "domain_knowledge": {
                "required_edges": [{"source": "Z", "target": "T"}, {"source": "Z", "target": "Y"}, {"source": "T", "target": "Y"}]
            },
        },
    )
    assert disc_resp.status_code == 201, disc_resp.text
    graph_id = disc_resp.json()["graph_id"]

    # Explain candidate graph
    g_exp = client.post(
        "/api/v1/explainability/causal/graph",
        json={"graph_id": graph_id, "treatment": "T", "outcome": "Y"},
    )
    assert g_exp.status_code == 201, g_exp.text
    g_body = g_exp.json()
    assert g_body["is_causal_claim"] is True
    assert g_body["structured_breakdown"]["directed_pathway_count"] >= 1
    assert g_body["structured_breakdown"]["confounding_pathway_count"] >= 1
    assert any(p["pathway_type"] == "confounding_backdoor" for p in g_body["pathways"])

    # Also test a CPDAG with an unresolved edge via Stage 4 discovery without required edges on a 2-var subset
    cpdag_disc = client.post(
        "/api/v1/causal-discovery/run",
        json={
            "dataset_id": ds_id,
            "algorithm": "pc",
            "selected_variables": ["Z", "T"],
            "alpha": 0.05,
        },
    )
    assert cpdag_disc.status_code == 201, cpdag_disc.text
    cpdag_graph_id = cpdag_disc.json()["graph_id"]
    cpdag_graph = client.get(f"/api/v1/causal-discovery/graphs/{cpdag_graph_id}").json()
    cpdag_exp = client.post(
        "/api/v1/explainability/causal/graph",
        json={"graph_id": cpdag_graph_id, "treatment": "Z", "outcome": "T"},
    )
    assert cpdag_exp.status_code == 201, cpdag_exp.text
    cpdag_body = cpdag_exp.json()
    if cpdag_graph["structure_type"] != "dag":
        assert cpdag_body["diagnostics"]["graph_unresolved_edge_count"] >= 1
        assert any("NOT silently orient" in w for w in cpdag_body["warnings"])

    # 2. Run Stage 6 Causal Identification (backdoor)
    id_resp = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "graph_id": graph_id,
            "treatment": "T",
            "outcome": "Y",
            "method": "backdoor",
        },
    )
    assert id_resp.status_code == 201, id_resp.text
    id_id = id_resp.json()["identification_id"]

    id_exp = client.post(
        "/api/v1/explainability/causal/identification",
        json={"identification_id": id_id},
    )
    assert id_exp.status_code == 201, id_exp.text
    id_exp_body = id_exp.json()
    assert id_exp_body["structured_breakdown"]["is_identifiable"] is True
    assert "Z" in id_exp_body["structured_breakdown"]["recommended_adjustment_set"]

    # 3. Run Stage 7 Causal Effect Estimation (outcome regression) and explain it
    est_resp = client.post(
        "/api/v1/causal-estimation/run",
        json={
            "identification_id": id_id,
            "estimator": "outcome_regression_g_computation",
            "estimator_selection_rationale": "Controlled linear test fixture for Phase 7 effect explanation.",
            "bootstrap_replicates": 40,
            "random_seed": 42,
        },
    )
    assert est_resp.status_code == 201, est_resp.text
    est_id = est_resp.json()["estimation_id"]

    eff_exp = client.post(
        "/api/v1/explainability/causal/effect",
        json={"estimation_id": est_id},
    )
    assert eff_exp.status_code == 201, eff_exp.text
    eff_body = eff_exp.json()
    assert eff_body["estimation_id"] == est_id
    assert "why_not_predictive_feature_importance" in eff_body["structured_breakdown"]
    assert "zero estimator recomputation" in eff_body["diagnostics"]["quality_notes"][0]


def test_scm_pathways_mediation_intervention_and_counterfactual_explanations(client: TestClient) -> None:
    df = _make_known_scm_df(n=800, seed=202607)
    ds_id = _upload_df(client, df, filename="known_scm_phase7.csv")
    dag = _dag_payload(
        "cg-p7-scm",
        ds_id,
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

    scm_resp = client.post(
        "/api/v1/counterfactual/scm/fit",
        json={"dataset_id": ds_id, "inline_graph": dag, "research_mode_acknowledged": True, "random_seed": 42},
    )
    assert scm_resp.status_code == 201, scm_resp.text
    scm_id = scm_resp.json()["scm_id"]

    # 1. SCM Pathway decomposition must recover analytical ground truth:
    #    direct ≈ 1.2, indirect ≈ 3.0, total ≈ 4.2, and direct + indirect == total
    pw_resp = client.post(
        "/api/v1/explainability/causal/pathways",
        json={"scm_id": scm_id, "treatment": "T", "outcome": "Y"},
    )
    assert pw_resp.status_code == 201, pw_resp.text
    pw = pw_resp.json()
    bd = pw["structured_breakdown"]
    assert abs(bd["direct_effect_linear_scm"] - 1.2) < 0.2
    assert abs(bd["indirect_effect_linear_scm"] - 3.0) < 0.25
    assert abs(bd["total_effect_linear_scm"] - 4.2) < 0.25
    assert abs((bd["direct_effect_linear_scm"] + bd["indirect_effect_linear_scm"]) - bd["total_effect_linear_scm"]) < 1e-5
    assert len(pw["pathways"]) == 2

    # 2. Mediation analysis without sequential ignorability -> descriptive classification
    med_resp = client.post(
        "/api/v1/explainability/causal/mediation",
        json={"scm_id": scm_id, "treatment": "T", "outcome": "Y", "mediators": ["M"], "assume_sequential_ignorability": False},
    )
    assert med_resp.status_code == 201, med_resp.text
    med = med_resp.json()
    assert med["structured_breakdown"]["mediation_classification"] == "descriptive_candidate_pathway_decomposition"
    assert any("Sequential ignorability" in w for w in med["warnings"])
    assert abs(med["structured_breakdown"]["mediator_contributions"]["M"]["indirect_contribution"] - 3.0) < 0.25

    # Invalid mediator equal to treatment -> HTTP 422 refusal
    bad_med = client.post(
        "/api/v1/explainability/causal/mediation",
        json={"scm_id": scm_id, "treatment": "T", "outcome": "Y", "mediators": ["T"]},
    )
    assert bad_med.status_code == 422

    # 3. Stage 8 Intervention run + Stage 9 Intervention explanation
    int_run = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": scm_id,
            "interventions": {"T": 1.0},
            "reference_interventions": {"T": 0.0},
            "target_outcome": "Y",
            "random_seed": 42,
        },
    ).json()
    int_exp = client.post(
        "/api/v1/explainability/intervention",
        json={"run_id": int_run["run_id"]},
    )
    assert int_exp.status_code == 201, int_exp.text
    int_body = int_exp.json()
    int_bd = int_body["structured_breakdown"]
    assert int_bd["severed_incoming_relationships"][0]["severed_parent_edges"] == ["Z -> T"]
    assert set(int_bd["affected_descendants"]) == {"M", "Y"}
    assert "Z" in int_bd["unchanged_variables"]
    assert abs(int_bd["outcome_difference"] - 4.2) < 0.25

    # 4. Stage 8 Individual Counterfactual run + Stage 9 Counterfactual explanation (raw + redacted)
    cf_run = client.post(
        "/api/v1/counterfactual/counterfactuals/run",
        json={
            "scm_id": scm_id,
            "factual_observation": {"Z": 1.0, "T": 0.5, "M": 1.5, "Y": 5.0},
            "interventions": {"T": 1.5},
            "target_outcome": "Y",
            "random_seed": 42,
        },
    ).json()

    cf_raw = client.post(
        "/api/v1/explainability/counterfactual",
        json={"run_id": cf_run["run_id"], "redact_raw_exogenous_values": False},
    )
    assert cf_raw.status_code == 201, cf_raw.text
    cf_raw_body = cf_raw.json()
    assert cf_raw_body["structured_breakdown"]["counterfactual_was_observed"] is False
    assert cf_raw_body["structured_breakdown"]["step_a_abduction"]["exogenous_context"]["redacted"] is False
    assert "inferred_exogenous_noise" in cf_raw_body["structured_breakdown"]["step_a_abduction"]["exogenous_context"]
    assert any("MUST NOT be interpreted as certainty" in w for w in cf_raw_body["warnings"])

    cf_redacted = client.post(
        "/api/v1/explainability/counterfactual",
        json={"run_id": cf_run["run_id"], "redact_raw_exogenous_values": True},
    )
    assert cf_redacted.status_code == 201, cf_redacted.text
    exo_ctx = cf_redacted.json()["structured_breakdown"]["step_a_abduction"]["exogenous_context"]
    assert exo_ctx["redacted"] is True
    assert "inferred_exogenous_noise" not in exo_ctx
    assert "max_abs_exogenous_magnitude" in exo_ctx

    # Mismatched run type refusal (HTTP 422)
    wrong_type = client.post(
        "/api/v1/explainability/intervention",
        json={"run_id": cf_run["run_id"]},
    )
    assert wrong_type.status_code == 422

    # Missing artifact returns HTTP 404
    assert client.get("/api/v1/explainability/results/exp-nonexistent").status_code == 404
    assert client.post("/api/v1/explainability/causal/pathways", json={"scm_id": "scm-missing", "treatment": "T", "outcome": "Y"}).status_code == 404

    # Results listing, retrieval, diagnostics, and immutable disk persistence
    listed = client.get("/api/v1/explainability/results")
    assert listed.status_code == 200
    assert len(listed.json()) >= 5

    fetched = client.get(f"/api/v1/explainability/results/{pw['explanation_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["explanation_id"] == pw["explanation_id"]
    assert Path(fetched.json()["storage_path"]).is_file()

    diag = client.get(f"/api/v1/explainability/results/{pw['explanation_id']}/diagnostics")
    assert diag.status_code == 200
    assert "quality_notes" in diag.json()
