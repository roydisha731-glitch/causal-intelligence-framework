"""Phase 3 tests: Predictive Intelligence Engine (classification, regression, validation, leakage, persistence, inference)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from cif.predictive_engine.persistence import ModelArtifactStore
from cif.predictive_engine.service import PredictiveIntelligenceService
from cif.schemas.common import DomainType, EpistemicStatus, ProvenanceRecord
from cif.schemas.dataset import (
    DatasetMetadata,
    DomainIdentification,
    FeatureDataType,
    FeatureMetadata,
)
from cif.schemas.predictive import (
    PipelineImputationMode,
    PipelinePreprocessingConfig,
    PipelineScalingMode,
    PredictiveAlgorithmId,
    PredictiveTaskConfig,
    PredictiveTaskType,
    SplitConfig,
)


def _make_classification_csv(n: int = 80, seed: int = 123) -> bytes:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(5.0, 2.0, size=n)
    group = rng.choice(["north", "south", "east"], size=n)
    logits = 1.6 * x1 - 0.5 * (x2 - 5.0) + np.where(group == "north", 0.9, -0.4)
    y = np.where(logits + rng.normal(0.0, 0.35, size=n) > 0, "positive", "negative")
    df = pd.DataFrame(
        {
            "x1": np.round(x1, 4),
            "x2": np.round(x2, 4),
            "region": group,
            "constant_col": "fixed",
            "label": y,
        }
    )
    return df.to_csv(index=False).encode("utf-8")


def _make_regression_csv(n: int = 80, seed: int = 456) -> bytes:
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(1.0, 10.0, size=n)
    x2 = rng.normal(0.0, 2.0, size=n)
    tier = rng.choice(["a", "b"], size=n)
    y = 3.5 * x1 - 2.0 * x2 + np.where(tier == "a", 4.0, -1.0) + rng.normal(0.0, 0.4, size=n)
    df = pd.DataFrame(
        {
            "x1": np.round(x1, 4),
            "x2": np.round(x2, 4),
            "tier": tier,
            "outcome_val": np.round(y, 4),
        }
    )
    return df.to_csv(index=False).encode("utf-8")


def _upload_csv(client: TestClient, filename: str, content: bytes, domain: str = "healthcare") -> str:
    resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": (filename, content, "text/csv")},
        data={"domain_type": domain},
    )
    assert resp.status_code == 201
    return resp.json()["dataset_id"]


def test_list_registered_algorithms(client: TestClient) -> None:
    all_resp = client.get("/api/v1/predictive/algorithms")
    assert all_resp.status_code == 200
    algos = all_resp.json()
    assert len(algos) == 8

    clf_resp = client.get("/api/v1/predictive/algorithms?task_type=classification")
    assert len(clf_resp.json()) == 4
    reg_resp = client.get("/api/v1/predictive/algorithms?task_type=regression")
    assert len(reg_resp.json()) == 4


@pytest.mark.parametrize(
    "algorithm",
    [
        "logistic_regression",
        "decision_tree_classifier",
        "random_forest_classifier",
        "gradient_boosting_classifier",
    ],
)
def test_classification_training_evaluation_persistence_and_inference(
    client: TestClient, algorithm: str
) -> None:
    dataset_id = _upload_csv(client, f"clf_{algorithm}.csv", _make_classification_csv(), "healthcare")

    config = {
        "dataset_id": dataset_id,
        "dataset_version": "raw",
        "task_type": "classification",
        "target_column": "label",
        "feature_columns": ["x1", "x2", "region"],
        "algorithm": algorithm,
        "split": {"test_size": 0.2, "validation_size": 0.15, "random_seed": 42, "stratify": True},
        "preprocessing": {
            "numeric_imputation": "none",
            "categorical_imputation": "none",
            "numeric_scaling": "standard",
            "categorical_encoding": "one_hot",
        },
    }

    train_resp = client.post("/api/v1/predictive/train", json=config)
    assert train_resp.status_code == 201, train_resp.text
    model = train_resp.json()

    assert model["epistemic_status"] == "associational_only"
    assert model["causal_interpretation_allowed"] is False
    assert model["preprocessing_fitted_on"] == "train_split_only"
    assert model["model_version"] == "v1"
    assert Path(model["artifact_path"]).exists()
    assert model["split_summary"]["train_rows"] + model["split_summary"]["validation_rows"] + model["split_summary"]["test_rows"] == 80

    # Train, validation, and test metrics clearly separated
    eval_metrics = model["evaluation"]["classification_metrics"]
    assert set(eval_metrics.keys()) == {"train", "validation", "test"}
    for split_name in ("train", "validation", "test"):
        m = eval_metrics[split_name]
        assert 0.0 <= m["accuracy"] <= 1.0
        assert 0.0 <= m["precision"] <= 1.0
        assert 0.0 <= m["recall"] <= 1.0
        assert 0.0 <= m["f1_score"] <= 1.0
        assert m["roc_auc"] is not None
        assert len(m["confusion_matrix"]) == 2

    # Uncertainty readiness discloses calibration & Stage 10 honesty
    readiness = model["evaluation"]["uncertainty_readiness"]
    assert readiness["calibration_evaluated"] is False
    assert readiness["uncertainty_estimation_implemented"] is False

    # Single prediction
    single_resp = client.post(
        f"/api/v1/predictive/models/{model['model_id']}/predict",
        json={"record": {"x1": 1.2, "x2": 4.2, "region": "north"}},
    )
    assert single_resp.status_code == 200
    single = single_resp.json()
    assert single["probabilities_calibrated"] is False
    assert single["prediction"]["epistemic_status"] == "associational_only"
    assert single["prediction"]["causal_interpretation_allowed"] is False
    assert single["prediction"]["calibration_status"] == "unverified"
    assert single["prediction"]["point_estimate"] in {"positive", "negative"}
    assert abs(sum(single["prediction"]["predicted_probabilities"].values()) - 1.0) < 1e-4

    # Batch prediction
    batch_resp = client.post(
        f"/api/v1/predictive/models/{model['model_id']}/predict/batch",
        json={
            "records": [
                {"x1": 1.5, "x2": 3.5, "region": "north"},
                {"x1": -1.5, "x2": 7.5, "region": "south"},
            ]
        },
    )
    assert batch_resp.status_code == 200
    batch = batch_resp.json()
    assert batch["count"] == 2
    assert len(batch["predictions"]) == 2


@pytest.mark.parametrize(
    "algorithm",
    [
        "linear_regression",
        "decision_tree_regressor",
        "random_forest_regressor",
        "gradient_boosting_regressor",
    ],
)
def test_regression_training_evaluation_and_inference(client: TestClient, algorithm: str) -> None:
    dataset_id = _upload_csv(client, f"reg_{algorithm}.csv", _make_regression_csv(), "finance")

    config = {
        "dataset_id": dataset_id,
        "dataset_version": "raw",
        "task_type": "regression",
        "target_column": "outcome_val",
        "feature_columns": ["x1", "x2", "tier"],
        "algorithm": algorithm,
        "split": {"test_size": 0.2, "validation_size": 0.15, "random_seed": 42, "stratify": False},
    }
    train_resp = client.post("/api/v1/predictive/train", json=config)
    assert train_resp.status_code == 201, train_resp.text
    model = train_resp.json()

    reg_metrics = model["evaluation"]["regression_metrics"]
    assert set(reg_metrics.keys()) == {"train", "validation", "test"}
    test_m = reg_metrics["test"]
    assert test_m["mae"] >= 0.0
    assert test_m["mse"] >= 0.0
    assert test_m["rmse"] >= 0.0
    assert test_m["r2"] is not None
    assert len(test_m["actual_vs_predicted"]) == model["split_summary"]["test_rows"]

    pred_resp = client.post(
        f"/api/v1/predictive/models/{model['model_id']}/predict",
        json={"record": {"x1": 5.0, "x2": 0.0, "tier": "a"}},
    )
    assert pred_resp.status_code == 200
    pred = pred_resp.json()["prediction"]
    assert isinstance(pred["point_estimate"], float)
    assert pred["predicted_probabilities"] is None


def test_validation_rejects_missing_targets_incompatible_tasks_and_detects_leakage_and_constants(
    client: TestClient,
) -> None:
    # Build dataset with missing target, missing feature, constant feature, and target-leaking feature
    df = pd.DataFrame(
        {
            "x_clean": np.linspace(1.0, 20.0, 20),
            "x_missing": [None, 2.0] + [3.0] * 18,
            "x_const": ["same"] * 20,
            "outcome_val_copy": np.linspace(1.0, 20.0, 20) * 2.0,
            "outcome_val": [None] + list(np.linspace(2.0, 20.0, 19) * 2.0),
        }
    )
    dataset_id = _upload_csv(client, "dirty_reg.csv", df.to_csv(index=False).encode("utf-8"), "business")

    val_resp = client.post(
        "/api/v1/predictive/validate",
        json={
            "dataset_id": dataset_id,
            "task_type": "regression",
            "target_column": "outcome_val",
            "feature_columns": ["x_clean", "x_missing", "x_const", "outcome_val_copy"],
            "algorithm": "linear_regression",
        },
    )
    assert val_resp.status_code == 200
    report = val_resp.json()
    assert report["valid"] is False
    assert "outcome_val" in report["missing_value_summary"]
    assert "x_missing" in report["missing_value_summary"]
    assert "x_const" in report["constant_features"]
    assert len(report["target_leakage_risks"]) >= 1
    assert any("missing value" in e.lower() for e in report["errors"])

    # Incompatible algorithm for task_type
    bad_algo_resp = client.post(
        "/api/v1/predictive/validate",
        json={
            "dataset_id": dataset_id,
            "task_type": "classification",
            "target_column": "outcome_val",
            "feature_columns": ["x_clean"],
            "algorithm": "linear_regression",
        },
    )
    assert bad_algo_resp.status_code == 200
    assert bad_algo_resp.json()["valid"] is False
    assert any("incompatible" in e.lower() for e in bad_algo_resp.json()["errors"])


def test_preprocessing_leakage_prevention_fitted_strictly_on_train_split(tmp_path: Path) -> None:
    """Verify StandardScaler statistics inside trained Pipeline match X_train ONLY, never X_test."""
    from cif.predictive_engine.splitting import split_dataset

    rng = np.random.default_rng(7)
    x1 = rng.normal(0.0, 1.0, size=80)
    y = 2.0 * x1 + rng.normal(0.0, 0.5, size=80)
    df = pd.DataFrame({"x1": x1, "y": y})

    split_cfg = SplitConfig(test_size=0.25, validation_size=0.0, random_seed=42, stratify=False)
    probe_splits = split_dataset(
        df,
        feature_columns=["x1"],
        target_column="y",
        task_type=PredictiveTaskType.REGRESSION,
        split_config=split_cfg,
    )
    # Place an extreme value exclusively into a test-split row; train-only scaler must be unaffected.
    test_idx = probe_splits.X_test.index[0]
    df.loc[test_idx, "x1"] = 10000.0

    service = PredictiveIntelligenceService(models_dir=tmp_path / "models")
    ds_meta = DatasetMetadata(
        dataset_id="ds-leak-test",
        name="Leakage Audit Dataset",
        domain=DomainIdentification(
            domain_type=DomainType.EDUCATION,
            adapter_id="cif.domain_adapters.education",
        ),
        source_uri="memory",
        features=[
            FeatureMetadata(name="x1", data_type=FeatureDataType.CONTINUOUS),
            FeatureMetadata(name="y", data_type=FeatureDataType.CONTINUOUS),
        ],
        provenance=ProvenanceRecord(source_id="leak-test"),
    )
    config = PredictiveTaskConfig(
        dataset_id="ds-leak-test",
        task_type=PredictiveTaskType.REGRESSION,
        target_column="y",
        feature_columns=["x1"],
        algorithm=PredictiveAlgorithmId.LINEAR_REGRESSION,
        split=split_cfg,
        preprocessing=PipelinePreprocessingConfig(
            numeric_imputation=PipelineImputationMode.NONE,
            numeric_scaling=PipelineScalingMode.STANDARD,
        ),
    )

    model_meta, _ = service.train_model(df=df, dataset_metadata=ds_meta, config=config)

    # Load persisted joblib pipeline directly from disk and inspect fitted StandardScaler mean
    store = ModelArtifactStore(tmp_path / "models")
    loaded_pipeline = store.load_pipeline(model_meta.artifact_path)
    scaler = loaded_pipeline.named_steps["preprocessor"].named_transformers_["numeric"].named_steps["scaler"]
    fitted_mean = float(scaler.mean_[0])

    splits = split_dataset(
        df,
        feature_columns=["x1"],
        target_column="y",
        task_type=PredictiveTaskType.REGRESSION,
        split_config=config.split,
    )
    train_mean = float(splits.X_train["x1"].mean())
    full_mean = float(df["x1"].mean())

    assert abs(fitted_mean - train_mean) < 1e-8
    assert abs(fitted_mean - full_mean) > 100.0


def test_model_versioning_api_endpoints_and_invalid_prediction_inputs(client: TestClient) -> None:
    dataset_id = _upload_csv(client, "versioned.csv", _make_classification_csv(), "education")
    config = {
        "dataset_id": dataset_id,
        "task_type": "classification",
        "target_column": "label",
        "feature_columns": ["x1", "x2", "region"],
        "algorithm": "logistic_regression",
        "split": {"test_size": 0.2, "validation_size": 0.15, "random_seed": 42, "stratify": True},
    }

    # Save & retrieve config
    put_cfg = client.put(f"/api/v1/predictive/configs/{dataset_id}", json=config)
    assert put_cfg.status_code == 200
    get_cfg = client.get(f"/api/v1/predictive/configs/{dataset_id}")
    assert get_cfg.status_code == 200
    assert get_cfg.json()["config_hash"] == put_cfg.json()["config_hash"]

    # Train v1 and v2 — neither overwrites the other
    m1 = client.post("/api/v1/predictive/train", json=config).json()
    m2 = client.post("/api/v1/predictive/train", json=config).json()
    assert m1["model_version"] == "v1"
    assert m2["model_version"] == "v2"
    assert m1["artifact_path"] != m2["artifact_path"]
    assert Path(m1["artifact_path"]).exists()
    assert Path(m2["artifact_path"]).exists()

    # Reproducibility: same seed & config -> identical test accuracy
    assert (
        m1["evaluation"]["classification_metrics"]["test"]["accuracy"]
        == m2["evaluation"]["classification_metrics"]["test"]["accuracy"]
    )

    # Listing, details, evaluation, and training jobs endpoints
    assert len(client.get("/api/v1/predictive/models").json()) == 2
    assert client.get(f"/api/v1/predictive/models/{m1['model_id']}").status_code == 200
    assert client.get(f"/api/v1/predictive/models/{m1['model_id']}/evaluation").status_code == 200
    jobs = client.get("/api/v1/predictive/jobs").json()
    assert len(jobs) == 2
    assert all(j["status"] == "completed" for j in jobs)
    assert client.get(f"/api/v1/predictive/jobs/{jobs[0]['job_id']}").status_code == 200

    # Invalid prediction inputs rejected cleanly with structured error
    missing_feat = client.post(
        f"/api/v1/predictive/models/{m1['model_id']}/predict",
        json={"record": {"x1": 1.0}},
    )
    assert missing_feat.status_code == 400
    assert missing_feat.json()["error_code"] == "PREDICTIVE_INPUT_VALIDATION_ERROR"

    bad_numeric = client.post(
        f"/api/v1/predictive/models/{m1['model_id']}/predict",
        json={"record": {"x1": "not_a_number", "x2": 5.0, "region": "north"}},
    )
    assert bad_numeric.status_code == 400
    assert bad_numeric.json()["error_code"] == "PREDICTIVE_INPUT_VALIDATION_ERROR"

    unexpected_null = client.post(
        f"/api/v1/predictive/models/{m1['model_id']}/predict",
        json={"record": {"x1": None, "x2": 5.0, "region": "north"}},
    )
    assert unexpected_null.status_code == 400
    assert unexpected_null.json()["error_code"] == "PREDICTIVE_INPUT_VALIDATION_ERROR"
