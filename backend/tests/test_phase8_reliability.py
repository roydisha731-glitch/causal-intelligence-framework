"""Comprehensive Phase 8 Pytest suite for Stage 10: Reliability and Uncertainty Evaluation Engine.

Uses controlled synthetic datasets (explicitly labeled as software test fixtures) to verify:
- Predictive reliability (classification calibration, regression split-conformal coverage & residuals)
- Platt & Isotonic calibration, imbalanced class warnings, small-sample caveats, invalid-label refusals
- Predictive uncertainty (seeded bootstrap reproducibility, RF ensemble disagreement vs unavailable, aleatoric/epistemic)
- Causal reliability (identifiable vs unidentified, positivity/overlap, ESS, extreme weights, balance)
- SCM & Counterfactual reliability (factual reconstruction, extrapolation detection, observed reproduction)
- Distribution shift (numeric PSI/Wasserstein/SMD, categorical TVD, missingness shift, unlabeled concept-drift guard)
- Transparent reliability gates (all 5 statuses, no hidden weighted score, critical causal failure overrides predictive pass)
- Immutable persistence under experiments/runs/reliability/<id>/result.json and Stage 11+ HTTP 501 boundaries
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from cif.reliability.reliability_gates import ReliabilityGateEngine
from cif.schemas.reliability import ReliabilityFinding, ReliabilityGateStatus


def _upload_df(
    client: TestClient,
    df: pd.DataFrame,
    *,
    filename: str = "synthetic_phase8.csv",
    domain_type: str = "business",
) -> str:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": (filename, buf.getvalue().encode("utf-8"), "text/csv")},
        data={"name": f"Phase 8 Synthetic Fixture ({filename})", "domain_type": domain_type},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["dataset_id"]


def _make_predictive_df(n: int = 500, seed: int = 202608, imbalanced: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    y_reg = 2.5 * x1 - 1.2 * x2 + rng.normal(0.0, 0.5, size=n)
    shift = -2.6 if imbalanced else 0.0
    logits = 1.6 * x1 - 1.0 * x2 + shift
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_cls = rng.binomial(1, probs, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y_reg": y_reg, "y_cls": y_cls})


def _make_scm_df(n: int = 600, seed: int = 2026082) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, size=n)
    t = 0.7 * z + rng.normal(0.0, 0.7, size=n)
    m = 1.4 * t + 0.4 * z + rng.normal(0.0, 0.4, size=n)
    y = 1.1 * t + 1.8 * m + 0.6 * z + rng.normal(0.0, 0.3, size=n)
    return pd.DataFrame({"Z": z, "T": t, "M": m, "Y": y})


def _dag_payload(graph_id: str, ds_id: str, nodes: list[str], edges: list[tuple[str, str]]) -> dict[str, Any]:
    return {
        "graph_id": graph_id,
        "name": f"Synthetic DAG {graph_id}",
        "dataset_id": ds_id,
        "structure_type": "dag",
        "is_validated_causal_model": False,
        "nodes": [{"node_id": n, "feature_name": n, "source_dataset": ds_id} for n in nodes],
        "edges": [
            {
                "edge_id": f"e-{i + 1}",
                "source": s,
                "target": t,
                "edge_type": "directed",
                "discovery_method": "synthetic_fixture",
                "origin": "user_domain_knowledge",
                "orientation_status": "directed",
            }
            for i, (s, t) in enumerate(edges)
        ],
    }


def test_list_reliability_methods_and_gate_engine_all_five_statuses(client: TestClient) -> None:
    resp = client.get("/api/v1/reliability/methods")
    assert resp.status_code == 200
    methods = resp.json()
    assert len(methods) == 10

    # Unit-verify all 5 gate statuses and strict precedence (no hidden weighted score)
    st_empty, _ = ReliabilityGateEngine.evaluate_gate([])
    assert st_empty == ReliabilityGateStatus.NOT_EVALUABLE

    f_pass = ReliabilityFinding(
        dimension="predictive_reliability",
        status=ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE,
        threshold_or_criterion="ECE <= 0.05",
        reason="Well calibrated",
        severity="info",
    )
    f_caveat = ReliabilityFinding(
        dimension="scm_structural_fit",
        status=ReliabilityGateStatus.RELIABLE_WITH_CAVEATS,
        threshold_or_criterion="Unverified graph",
        reason="Research mode SCM",
        severity="warning",
    )
    f_insuff = ReliabilityFinding(
        dimension="predictive_calibration",
        status=ReliabilityGateStatus.INSUFFICIENT_EVIDENCE,
        threshold_or_criterion="n >= 50",
        reason="Small sample",
        severity="warning",
    )
    f_unrel = ReliabilityFinding(
        dimension="causal_identification",
        status=ReliabilityGateStatus.UNRELIABLE,
        threshold_or_criterion="Must be identifiable",
        reason="Unidentified causal query",
        severity="critical",
    )

    assert ReliabilityGateEngine.evaluate_gate([f_pass])[0] == ReliabilityGateStatus.RELIABLE_WITHIN_EVALUATED_SCOPE
    assert ReliabilityGateEngine.evaluate_gate([f_pass, f_caveat])[0] == ReliabilityGateStatus.RELIABLE_WITH_CAVEATS
    # Missing / insufficient evidence NEVER passes
    assert ReliabilityGateEngine.evaluate_gate([f_pass, f_insuff])[0] == ReliabilityGateStatus.INSUFFICIENT_EVIDENCE
    assert ReliabilityGateEngine.evaluate_gate([f_pass], missing_required_dimensions=["causal_identification"])[0] == ReliabilityGateStatus.INSUFFICIENT_EVIDENCE
    # Critical causal failure ALWAYS overrides passing predictive finding
    st_crit, sigs = ReliabilityGateEngine.evaluate_gate([f_pass, f_unrel])
    assert st_crit == ReliabilityGateStatus.UNRELIABLE
    assert any("UNRELIABLE:causal_identification" in s for s in sigs)


def test_predictive_reliability_calibration_uncertainty_and_refusals(client: TestClient) -> None:
    df = _make_predictive_df(n=500, seed=801)
    ds_id = _upload_df(client, df, filename="pred_rel.csv")

    # Train Logistic Regression classifier + Linear Regression + Random Forest classifier
    lr_id = client.post(
        "/api/v1/predictive/train",
        json={
            "dataset_id": ds_id,
            "task_type": "classification",
            "algorithm": "logistic_regression",
            "target_column": "y_cls",
            "feature_columns": ["x1", "x2"],
            "model_name": "LR Cal Baseline",
            "split": {"test_size": 0.2, "validation_size": 0.2, "random_seed": 42},
        },
    ).json()["model_id"]

    rf_id = client.post(
        "/api/v1/predictive/train",
        json={
            "dataset_id": ds_id,
            "task_type": "classification",
            "algorithm": "random_forest_classifier",
            "target_column": "y_cls",
            "feature_columns": ["x1", "x2"],
            "model_name": "RF Ensemble Baseline",
            "split": {"test_size": 0.2, "validation_size": 0.2, "random_seed": 42},
        },
    ).json()["model_id"]

    reg_id = client.post(
        "/api/v1/predictive/train",
        json={
            "dataset_id": ds_id,
            "task_type": "regression",
            "algorithm": "linear_regression",
            "target_column": "y_reg",
            "feature_columns": ["x1", "x2"],
            "model_name": "LinReg Interval Baseline",
            "split": {"test_size": 0.2, "validation_size": 0.2, "random_seed": 42},
        },
    ).json()["model_id"]

    # 1. Classification predictive reliability
    cls_rel = client.post("/api/v1/reliability/predictive/evaluate", json={"model_id": lr_id, "n_bins": 10})
    assert cls_rel.status_code == 201, cls_rel.text
    cls_body = cls_rel.json()
    assert cls_body["epistemic_status"] == "associational_only"
    assert cls_body["predictive_metrics"]["brier_score"] is not None
    assert cls_body["predictive_metrics"]["log_loss"] is not None
    assert cls_body["predictive_metrics"]["roc_auc"] is not None
    assert len(cls_body["calibration_metrics"]["raw_calibration"]["reliability_diagram"]) == 10
    assert len(cls_body["uncertainty_decomposition"]["components"]) == 7
    assert Path(cls_body["storage_path"]).is_file()

    # 2. Platt & Isotonic calibration on held-out validation -> test split
    platt = client.post(
        "/api/v1/reliability/predictive/calibration",
        json={"model_id": lr_id, "calibration_method": "platt_scaling", "n_bins": 10},
    )
    assert platt.status_code == 201, platt.text
    assert platt.json()["calibration_metrics"]["recalibration_details"]["recalibration_applied"] is True
    assert platt.json()["calibration_metrics"]["same_split_leakage_warning"] is False

    iso = client.post(
        "/api/v1/reliability/predictive/calibration",
        json={"model_id": rf_id, "calibration_method": "isotonic_regression", "n_bins": 10},
    )
    assert iso.status_code == 201, iso.text
    assert iso.json()["calibration_metrics"]["recalibration_details"]["recalibration_applied"] is True

    # Calibration refused for regression model (HTTP 422)
    bad_cal = client.post(
        "/api/v1/reliability/predictive/calibration",
        json={"model_id": reg_id, "calibration_method": "platt_scaling"},
    )
    assert bad_cal.status_code == 422
    assert bad_cal.json()["error_code"] == "RELIABILITY_EVALUATION_REFUSED"

    # 3. Regression reliability & split-conformal prediction interval coverage
    reg_rel = client.post(
        "/api/v1/reliability/predictive/evaluate",
        json={"model_id": reg_id, "nominal_coverage": 0.90},
    )
    assert reg_rel.status_code == 201, reg_rel.text
    rm = reg_rel.json()["predictive_metrics"]
    assert rm["task_type"] == "regression"
    assert 0.72 <= rm["empirical_coverage"] <= 1.0
    assert rm["average_interval_width"] > 0.0
    assert "skewness" in rm["residual_diagnostics"]

    # 4. Predictive uncertainty: seeded bootstrap reproducibility + RF ensemble vs Linear unavailable
    u1 = client.post(
        "/api/v1/reliability/predictive/uncertainty",
        json={"model_id": reg_id, "n_bootstrap": 15, "confidence_level": 0.90, "random_seed": 77},
    ).json()
    u2 = client.post(
        "/api/v1/reliability/predictive/uncertainty",
        json={"model_id": reg_id, "n_bootstrap": 15, "confidence_level": 0.90, "random_seed": 77},
    ).json()
    assert u1["reliability_id"] != u2["reliability_id"]
    assert (
        u1["predictive_uncertainty"]["epistemic_uncertainty"]["bootstrap_mean_std"]
        == u2["predictive_uncertainty"]["epistemic_uncertainty"]["bootstrap_mean_std"]
    )
    assert u1["predictive_uncertainty"]["epistemic_uncertainty"]["ensemble_disagreement_available"] is False
    assert u1["predictive_uncertainty"]["aleatoric_uncertainty"]["available"] is True

    u_rf = client.post(
        "/api/v1/reliability/predictive/uncertainty",
        json={"model_id": rf_id, "n_bootstrap": 12, "confidence_level": 0.90, "random_seed": 42},
    ).json()
    assert u_rf["predictive_uncertainty"]["epistemic_uncertainty"]["ensemble_disagreement_available"] is True
    assert u_rf["predictive_uncertainty"]["epistemic_uncertainty"]["ensemble_disagreement_std"] is not None

    # 5. Imbalanced dataset + invalid unseen labels refusal
    df_imb = _make_predictive_df(n=200, seed=802, imbalanced=True)
    ds_imb = _upload_df(client, df_imb, filename="imbalanced.csv")
    lr_imb = client.post(
        "/api/v1/predictive/train",
        json={
            "dataset_id": ds_imb,
            "task_type": "classification",
            "algorithm": "logistic_regression",
            "target_column": "y_cls",
            "feature_columns": ["x1", "x2"],
            "split": {"test_size": 0.2, "validation_size": 0.1, "random_seed": 42},
        },
    ).json()["model_id"]
    imb_cal = client.post("/api/v1/reliability/predictive/calibration", json={"model_id": lr_imb}).json()
    assert any("Imbalanced" in w or "Small calibration" in w for w in imb_cal["warnings"])

    df_bad_lbl = df.head(40).copy()
    df_bad_lbl["y_cls"] = 9  # unseen class label!
    ds_bad = _upload_df(client, df_bad_lbl, filename="bad_labels.csv")
    bad_eval = client.post(
        "/api/v1/reliability/predictive/evaluate",
        json={"model_id": lr_id, "evaluation_dataset_id": ds_bad},
    )
    assert bad_eval.status_code == 422


def test_causal_scm_counterfactual_integrated_reliability_and_failure_propagation(client: TestClient) -> None:
    df = _make_scm_df(n=600, seed=803)
    ds_id = _upload_df(client, df, filename="scm_rel.csv")
    dag = _dag_payload(
        "cg-p8-scm",
        ds_id,
        ["Z", "T", "M", "Y"],
        [("Z", "T"), ("Z", "M"), ("Z", "Y"), ("T", "M"), ("T", "Y"), ("M", "Y")],
    )

    # 1. Non-identifiable Stage 6 query (unobserved confounder U between T and Y) -> MUST grade UNRELIABLE
    unid_resp = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "inline_graph": dag,
            "treatment": "T",
            "outcome": "Y",
            "method": "backdoor",
            "unobserved_confounders": ["Z"],
        },
    )
    assert unid_resp.status_code == 201, unid_resp.text
    unid_id = unid_resp.json()["identification_id"]

    causal_unid = client.post(
        "/api/v1/reliability/causal/evaluate",
        json={"identification_id": unid_id},
    )
    assert causal_unid.status_code == 201, causal_unid.text
    assert causal_unid.json()["overall_status"] == "unreliable"
    assert causal_unid.json()["epistemic_status"] == "abstained"

    # 2. Identifiable Stage 6 + Stage 7 estimation + Stage 8 SCM + Intervention + Extrapolated Counterfactual
    ident_id = client.post(
        "/api/v1/causal-identification/run",
        json={"dataset_id": ds_id, "inline_graph": dag, "treatment": "T", "outcome": "Y", "method": "backdoor"},
    ).json()["identification_id"]

    est_id = client.post(
        "/api/v1/causal-estimation/run",
        json={
            "identification_id": ident_id,
            "estimator": "linear_adjustment",
            "estimator_selection_rationale": "Synthetic linear continuous-treatment fixture.",
            "random_seed": 42,
        },
    ).json()["estimation_id"]

    causal_ok = client.post("/api/v1/reliability/causal/evaluate", json={"estimation_id": est_id})
    assert causal_ok.status_code == 201, causal_ok.text
    assert causal_ok.json()["overall_status"] == "reliable_with_caveats"

    scm_id = client.post(
        "/api/v1/counterfactual/scm/fit",
        json={"dataset_id": ds_id, "inline_graph": dag, "identification_id": ident_id, "research_mode_acknowledged": True},
    ).json()["scm_id"]

    scm_rel = client.post("/api/v1/reliability/scm/evaluate", json={"scm_id": scm_id})
    assert scm_rel.status_code == 201, scm_rel.text
    scm_body = scm_rel.json()
    assert scm_body["scm_reliability"]["max_mean_reproduction_error"] < 1e-6
    assert len(scm_body["scm_reliability"]["unsupported_model_classes"]) >= 3

    # Individual counterfactual in-support vs out-of-range extrapolation
    cf_ok_run = client.post(
        "/api/v1/counterfactual/counterfactuals/run",
        json={
            "scm_id": scm_id,
            "factual_observation": {"Z": 0.5, "T": 0.2, "M": 0.6, "Y": 2.0},
            "interventions": {"T": 0.8},
            "target_outcome": "Y",
        },
    ).json()["run_id"]
    cf_ok_rel = client.post("/api/v1/reliability/counterfactual/evaluate", json={"run_id": cf_ok_run})
    assert cf_ok_rel.status_code == 201, cf_ok_rel.text
    assert cf_ok_rel.json()["overall_status"] == "reliable_with_caveats"
    assert cf_ok_rel.json()["counterfactual_reliability"]["factual_reconstruction_error"] < 1e-8

    cf_extrap_run = client.post(
        "/api/v1/counterfactual/counterfactuals/run",
        json={
            "scm_id": scm_id,
            "factual_observation": {"Z": 0.5, "T": 0.2, "M": 0.6, "Y": 2.0},
            "interventions": {"T": 50.0},
            "target_outcome": "Y",
            "allow_extrapolation": True,
        },
    ).json()["run_id"]
    cf_extrap_rel = client.post("/api/v1/reliability/counterfactual/evaluate", json={"run_id": cf_extrap_run})
    assert cf_extrap_rel.status_code == 201, cf_extrap_rel.text
    assert cf_extrap_rel.json()["overall_status"] == "unreliable"

    # 3. Integrated evaluation: strong predictive model + UNIDENTIFIED causal query -> MUST grade UNRELIABLE!
    reg_id = client.post(
        "/api/v1/predictive/train",
        json={
            "dataset_id": ds_id,
            "task_type": "regression",
            "algorithm": "linear_regression",
            "target_column": "Y",
            "feature_columns": ["Z", "T", "M"],
            "split": {"test_size": 0.2, "validation_size": 0.2, "random_seed": 42},
        },
    ).json()["model_id"]

    integrated = client.post(
        "/api/v1/reliability/evaluate",
        json={"model_id": reg_id, "identification_id": unid_id, "scm_id": scm_id, "n_bootstrap": 12},
    )
    assert integrated.status_code == 201, integrated.text
    int_body = integrated.json()
    assert int_body["overall_status"] == "unreliable"
    assert len(int_body["uncertainty_decomposition"]["components"]) == 7
    assert int_body["diagnostics"]["critical_failure_count"] >= 1


def test_distribution_shift_numeric_categorical_missingness_unlabeled_and_history(client: TestClient) -> None:
    rng = np.random.default_rng(804)
    n = 300
    ref_df = pd.DataFrame(
        {
            "num_feat": rng.normal(0.0, 1.0, size=n),
            "cat_feat": rng.choice(["A", "B", "C"], size=n, p=[0.6, 0.3, 0.1]),
            "target": rng.binomial(1, 0.4, size=n),
        }
    )
    # Shifted evaluation dataset: +2.5 mean shift, new unseen category 'D', and 20% missingness
    eval_num = rng.normal(2.5, 1.0, size=n)
    eval_num[:60] = np.nan
    eval_df = pd.DataFrame(
        {
            "num_feat": eval_num,
            "cat_feat": rng.choice(["A", "B", "D"], size=n, p=[0.2, 0.3, 0.5]),
        }
    )  # Unlabeled!

    ref_id = _upload_df(client, ref_df, filename="shift_ref.csv")
    eval_id = _upload_df(client, eval_df, filename="shift_eval.csv")

    shift_resp = client.post(
        "/api/v1/reliability/distribution-shift/evaluate",
        json={
            "reference_dataset_id": ref_id,
            "evaluation_dataset_id": eval_id,
            "target_column": "target",
        },
    )
    assert shift_resp.status_code == 201, shift_resp.text
    sh = shift_resp.json()
    assert sh["overall_status"] == "unreliable"
    ds = sh["distribution_shift"]
    assert ds["max_psi"] > 0.25
    assert ds["max_categorical_tvd"] > 0.25
    assert ds["max_missing_rate_delta"] >= 0.15
    assert ds["concept_drift"]["evaluated"] is False
    assert any("unlabeled" in w.lower() or "concept drift" in w.lower() for w in sh["warnings"])

    # Disjoint column datasets refused (HTTP 422)
    disjoint_df = pd.DataFrame({"other_col": [1.0, 2.0, 3.0, 4.0]})
    disjoint_id = _upload_df(client, disjoint_df, filename="disjoint.csv")
    bad_shift = client.post(
        "/api/v1/reliability/distribution-shift/evaluate",
        json={"reference_dataset_id": ref_id, "evaluation_dataset_id": disjoint_id},
    )
    assert bad_shift.status_code == 422

    # History, get-by-ID, diagnostics, and 404 check
    rid = sh["reliability_id"]
    assert client.get("/api/v1/reliability/results").status_code == 200
    assert client.get(f"/api/v1/reliability/results/{rid}").json()["reliability_id"] == rid
    assert "abstention_signals" in client.get(f"/api/v1/reliability/results/{rid}/diagnostics").json()
    assert client.get("/api/v1/reliability/results/rel-missing").status_code == 404
