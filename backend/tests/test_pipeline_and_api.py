"""Tests for the 15-stage pipeline architecture registry, datasets API, and experiments API."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_pipeline_stages_sequence_parallel_branches_and_feedback_loop(client: TestClient) -> None:
    resp = client.get("/api/v1/pipeline/stages")
    assert resp.status_code == 200
    stages = resp.json()
    assert len(stages) == 6
    assert [s["stage_number"] for s in stages] == [1, 2, 3, 4, 5, 6]

    by_num = {s["stage_number"]: s for s in stages}
    # Stage 1 forks to parallel Stage 2 (Predictive) and Stage 3 (Causal Discovery)
    assert by_num[1]["downstream_stages"] == [2, 3]
    # Stage 3 -> Stage 4 -> Stage 5 -> Stage 6 causal backbone
    assert by_num[3]["downstream_stages"] == [4]
    assert by_num[4]["downstream_stages"] == [5]
    assert by_num[5]["downstream_stages"] == [6]
    # Stage 6 preserves controlled feedback loop back to Stage 1
    assert by_num[6]["feedback_targets"] == [1]
    assert 6 in by_num[1]["upstream_stages"]
    # All 15 legacy stages are mapped cleanly without gaps or duplicates
    mapped_legacy = sorted(n for s in stages for n in s["legacy_stage_numbers"])
    assert mapped_legacy == list(range(1, 16))
    for stage_num in range(1, 7):
        assert by_num[stage_num]["algorithmic_capabilities_implemented"] is True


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
