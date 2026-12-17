"""Tests for the 15-stage pipeline architecture registry, datasets API, and experiments API."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_pipeline_stages_sequence_parallel_branches_and_feedback_loop(client: TestClient) -> None:
    resp = client.get("/api/v1/pipeline/stages")
    assert resp.status_code == 200
    stages = resp.json()
    assert len(stages) == 15
    assert [s["stage_number"] for s in stages] == list(range(1, 16))

    by_num = {s["stage_number"]: s for s in stages}
    # Stage 2 forks to Stage 3 (Predictive) and Stage 4 (Causal Discovery)
    assert by_num[2]["downstream_stages"] == [3, 4]
    # Stage 12 routes to Stage 13 (Abstain) and Stage 14 (Explainable Recommendations)
    assert by_num[12]["downstream_stages"] == [13, 14]
    # Stage 15 preserves feedback loop back to Stage 2
    assert by_num[15]["feedback_targets"] == [2]
    assert 15 in by_num[2]["upstream_stages"]
    # Honest Phase 1 status: no algorithms falsely marked implemented
    assert all(s["algorithmic_capabilities_implemented"] is False for s in stages)


def test_all_12_backend_modules_registered(client: TestClient) -> None:
    resp = client.get("/api/v1/pipeline/modules")
    assert resp.status_code == 200
    modules = resp.json()
    expected = {
        "data_input",
        "preprocessing",
        "predictive_engine",
        "causal_discovery",
        "causal_identification",
        "causal_estimation",
        "counterfactual_engine",
        "explainability",
        "reliability",
        "evidence_check",
        "decision_engine",
        "monitoring",
    }
    assert {m["module_id"] for m in modules} == expected


def test_dataset_validation_and_registration_flow(client: TestClient) -> None:
    # Starts empty — no fabricated datasets
    assert client.get("/api/v1/datasets").json() == []

    payload = {
        "dataset_id": "ds-fin-schema-01",
        "name": "Credit Restructuring Schema Declaration",
        "version": "1.0.0",
        "description": "Metadata-only contract registration for Phase 1 validation.",
        "domain": {
            "domain_type": "finance",
            "subdomain": "credit_policy",
            "adapter_id": "cif.domain_adapters.finance",
            "decision_stakes": "high",
        },
        "source_uri": "data/raw/credit_restructuring.parquet",
        "features": [
            {"name": "rate_reduction", "data_type": "binary", "role": "treatment", "missing_rate": 0.0},
            {"name": "default_12m", "data_type": "binary", "role": "outcome", "missing_rate": 0.02},
            {"name": "debt_to_income", "data_type": "continuous", "role": "confounder", "missing_rate": 0.05},
        ],
        "missing_data_policy": "flag_and_preserve",
        "provenance": {"source_id": "researcher-phase1"},
    }
    val_resp = client.post("/api/v1/datasets/validate?register=true", json=payload)
    assert val_resp.status_code == 200
    body = val_resp.json()
    assert body["valid"] is True
    assert body["registered"] is True
    assert body["feature_count"] == 3

    listed = client.get("/api/v1/datasets").json()
    assert len(listed) == 1
    assert listed[0]["dataset_id"] == "ds-fin-schema-01"


def test_experiment_registration_flow_without_fabricated_results(client: TestClient) -> None:
    assert client.get("/api/v1/experiments").json() == []

    create_resp = client.post(
        "/api/v1/experiments",
        json={
            "name": "Tutoring Intervention Causal Identification Study",
            "domain": "education",
            "config_path": "experiments/configs/experiment_template.yaml",
            "random_seed": 42,
            "missing_data_policy": "flag_and_preserve",
            "hypothesis": "Supplemental tutoring increases course completion after controlling for baseline GPA.",
        },
    )
    assert create_resp.status_code == 201
    exp = create_resp.json()
    assert exp["status"] == "not_executed"
    assert exp["results_available"] is False
    assert exp["random_seed"] == 42

    fetch_resp = client.get(f"/api/v1/experiments/{exp['experiment_id']}")
    assert fetch_resp.status_code == 200
    assert fetch_resp.json()["name"] == exp["name"]
