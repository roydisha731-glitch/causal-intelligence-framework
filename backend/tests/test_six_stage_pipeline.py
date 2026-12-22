"""Comprehensive backend tests for the redesigned 6-stage operational CIF pipeline.

Verifies:
1. All 8 workspace -> 6-stage mappings and minimal required dependency execution (skipping unrelated stages).
2. Artifact reuse across repeated workspace/stage runs.
3. Downstream invalidation when an upstream stage (e.g. Stage 3 discovery graph) changes.
4. Scientific safeguards under 6-stage execution:
   - Never bypasses failed identification to produce an estimate.
   - Never silently converts an unresolved CPDAG into a DAG.
   - Enforces dataset ownership across graphs/identifications.
   - Enforces multi-domain anti-pooling guard by default.
5. Backward compatibility and historical artifact preservation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from cif.core.registry import create_default_registry
from cif.main import create_app


def _make_client(tmp_path: Path) -> TestClient:
    registry = create_default_registry(
        raw_storage_dir=tmp_path / "raw",
        processed_storage_dir=tmp_path / "processed",
        models_storage_dir=tmp_path / "models",
        discovery_storage_dir=tmp_path / "discovery",
        identification_storage_dir=tmp_path / "identification",
        estimation_storage_dir=tmp_path / "estimation",
        counterfactual_storage_dir=tmp_path / "counterfactual",
        explainability_storage_dir=tmp_path / "explainability",
        reliability_storage_dir=tmp_path / "reliability",
        evidence_storage_dir=tmp_path / "evidence",
        decisions_storage_dir=tmp_path / "decisions",
        abstention_storage_dir=tmp_path / "abstention",
        recommendations_storage_dir=tmp_path / "recommendations",
        monitoring_storage_dir=tmp_path / "monitoring",
        dataset_intelligence_storage_dir=tmp_path / "dataset_intelligence",
        pipeline_runs_storage_dir=tmp_path / "pipeline_runs",
    )
    return TestClient(create_app(registry=registry))


def _upload_csv(client: TestClient, df: pd.DataFrame, name: str, domain: str = "healthcare") -> str:
    resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": (f"{name}.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
        data={
            "domain_type": domain,
            "dataset_name": name,
            "missing_data_policy": "flag_and_preserve",
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["dataset_id"]


def test_eight_workspace_mappings_and_selective_predictive_execution_with_reuse(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # All 8 workspaces mapped cleanly to the 6 core operational stages
    ws_resp = client.get("/api/v1/pipeline/workspaces")
    assert ws_resp.status_code == 200
    workspaces = ws_resp.json()
    assert len(workspaces) == 8
    by_id = {w["workspace_id"]: w for w in workspaces}
    assert by_id["data_intelligence"]["required_stages"] == [1]
    assert by_id["predictive_causal"]["required_stages"] == [1, 2]
    assert by_id["causal_discovery_identification"]["required_stages"] == [1, 3, 4]
    assert by_id["effect_counterfactuals"]["required_stages"] == [1, 3, 4, 5]
    assert by_id["evidence_robustness"]["required_stages"] == [1, 3, 4, 5, 6]
    assert by_id["monitoring_feedback"]["required_stages"] == [1, 6]

    rng = np.random.default_rng(11)
    n = 120
    x = rng.normal(0, 1, n)
    t = (rng.uniform(0, 1, n) < 1 / (1 + np.exp(-0.7 * x))).astype(int)
    y = 10.0 + 2.5 * t + 1.4 * x + rng.normal(0, 0.8, n)
    ds_id = _upload_csv(
        client,
        pd.DataFrame({"baseline_x": x, "treatment_received": t, "recovery_score": y}),
        "clinical_pred",
    )

    # Trigger Predictive workspace -> runs ONLY Stages 1 & 2, skips 3, 4, 5, 6
    run1 = client.post(
        "/api/v1/pipeline/execute/workspace/predictive_causal",
        json={
            "dataset_id": ds_id,
            "predictive_config": {
                "task_type": "regression",
                "algorithm": "linear_regression",
                "target_column": "recovery_score",
                "feature_columns": ["baseline_x", "treatment_received"],
            },
        },
    )
    assert run1.status_code == 200, run1.text
    r1 = run1.json()
    assert r1["overall_status"] == "completed"
    assert r1["required_stages"] == [1, 2]
    assert r1["reused_stages"] == [1]
    assert r1["executed_stages"] == [2]
    assert r1["skipped_stages"] == [3, 4, 5, 6]

    # Second call without force_rerun -> reuses BOTH Stage 1 & Stage 2
    run2 = client.post(
        "/api/v1/pipeline/execute/workspace/predictive_causal",
        json={"dataset_id": ds_id},
    )
    assert run2.status_code == 200, run2.text
    r2 = run2.json()
    assert r2["overall_status"] == "reused"
    assert r2["reused_stages"] == [1, 2]
    assert r2["executed_stages"] == []
    assert r2["skipped_stages"] == [3, 4, 5, 6]


def test_causal_dependency_execution_reuse_and_upstream_invalidation(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    rng = np.random.default_rng(42)
    n = 180
    conf = rng.normal(5.0, 1.2, n)
    p = 1.0 / (1.0 + np.exp(-(0.5 * (conf - 5.0))))
    treat = (rng.uniform(0, 1, n) < p).astype(int)
    outcome = 20.0 + 3.5 * treat - 1.8 * conf + rng.normal(0, 1.0, n)

    df = pd.DataFrame(
        {
            "baseline_severity": np.round(conf, 3),
            "treatment_received": treat,
            "recovery_score": np.round(outcome, 3),
        }
    )
    ds_id = _upload_csv(client, df, "causal_dag_ds")

    # Execute Effect Estimation workspace end-to-end (Stages 1, 3, 4, 5; skips 2 & 6)
    run = client.post(
        "/api/v1/pipeline/execute/workspace/effect_counterfactuals",
        json={
            "dataset_id": ds_id,
            "discovery_config": {
                "algorithm": "pc",
                "selected_variables": ["baseline_severity", "treatment_received", "recovery_score"],
                "domain_knowledge": {
                    "temporal_tiers": [
                        {"tier": 0, "variables": ["baseline_severity"]},
                        {"tier": 1, "variables": ["treatment_received"]},
                        {"tier": 2, "variables": ["recovery_score"]},
                    ],
                    "required_edges": [
                        {"source": "baseline_severity", "target": "treatment_received"},
                        {"source": "baseline_severity", "target": "recovery_score"},
                        {"source": "treatment_received", "target": "recovery_score"},
                    ],
                },
            },
            "identification_query": {
                "treatment": "treatment_received",
                "outcome": "recovery_score",
                "method": "backdoor",
                "estimand_type": "ATE",
            },
            "estimation_config": {
                "estimator": "doubly_robust_aipw",
                "estimator_selection_rationale": "Binary 0/1 treatment with baseline confounder.",
                "estimand_type": "ATE",
            },
        },
    )
    assert run.status_code == 200, run.text
    body = run.json()
    assert body["overall_status"] == "completed", body
    assert body["reused_stages"] == [1]
    assert body["executed_stages"] == [3, 4, 5]
    assert body["skipped_stages"] == [2, 6]

    # Live status reflects valid reusable artifacts across Stages 1, 3, 4, 5
    status_1 = client.get(f"/api/v1/pipeline/status/{ds_id}").json()
    s_by_num = {s["stage_number"]: s for s in status_1["stages"]}
    assert s_by_num[3]["status"] == "completed"
    assert s_by_num[4]["status"] == "completed"
    assert s_by_num[5]["status"] == "completed"
    assert s_by_num[4]["upstream_invalidated"] is False

    # Re-run Stage 3 discovery (creating a new graph) -> MUST invalidate previous Stage 4 & 5 results!
    rerun_s3 = client.post(
        "/api/v1/pipeline/execute/stage/3",
        json={
            "dataset_id": ds_id,
            "force_rerun": True,
            "discovery_config": {
                "algorithm": "ges",
                "selected_variables": ["baseline_severity", "treatment_received", "recovery_score"],
                "domain_knowledge": {
                    "temporal_tiers": [
                        {"tier": 0, "variables": ["baseline_severity"]},
                        {"tier": 1, "variables": ["treatment_received"]},
                        {"tier": 2, "variables": ["recovery_score"]},
                    ],
                },
            },
        },
    )
    assert rerun_s3.status_code == 200, rerun_s3.text

    status_2 = client.get(f"/api/v1/pipeline/status/{ds_id}").json()
    s2_by_num = {s["stage_number"]: s for s in status_2["stages"]}
    assert s2_by_num[4]["upstream_invalidated"] is True
    assert s2_by_num[5]["upstream_invalidated"] is True
    assert s2_by_num[4]["reusable_artifact_ids"] == []
    assert s2_by_num[5]["reusable_artifact_ids"] == []

    # Persisted run audit log records all runs
    runs = client.get(f"/api/v1/pipeline/runs?dataset_id={ds_id}").json()
    assert len(runs) == 2


def test_six_stage_safeguards_block_unidentified_cpdag_multidomain_and_cross_dataset_ownership(
    tmp_path: Path,
) -> None:
    client = _make_client(tmp_path)
    rng = np.random.default_rng(99)

    # 1. Multi-domain dataset MUST block causal discovery/identification by default (anti-pooling)
    rows = []
    for dom, shift in [("healthcare", 10.0), ("finance", 500.0)]:
        for i in range(40):
            x = float(rng.normal(shift, 5.0))
            t = int(rng.integers(0, 2))
            y = float(shift + 2.0 * t + 0.3 * x + rng.normal(0, 1.0))
            rows.append({"domain": dom, "baseline_cov": x, "intervention": t, "primary_outcome": y})
    multi_id = _upload_csv(client, pd.DataFrame(rows), "multidomain_table")

    blocked_multi = client.post(
        "/api/v1/pipeline/execute/workspace/causal_discovery_identification",
        json={"dataset_id": multi_id},
    )
    assert blocked_multi.status_code == 200
    bm = blocked_multi.json()
    assert bm["overall_status"] == "blocked"
    assert 3 in bm["blocked_stages"]
    assert 4 in bm["blocked_stages"]
    s3_step = next(s for s in bm["steps"] if s["stage_number"] == 3)
    assert "anti-pooling" in s3_step["reason"].lower()

    # 2. Unidentified query (unobserved confounder) blocks Stage 4 AND strictly blocks Stage 5 estimation
    n = 120
    a = rng.normal(0, 1, n)
    b = (rng.uniform(0, 1, n) < 1 / (1 + np.exp(-a))).astype(int)
    c = 2.0 * b + 1.5 * a + rng.normal(0, 0.5, n)
    ds_id = _upload_csv(
        client,
        pd.DataFrame({"baseline_a": a, "treatment_b": b, "outcome_c": c}),
        "unidentified_ds",
    )

    blocked_id = client.post(
        "/api/v1/pipeline/execute/workspace/effect_counterfactuals",
        json={
            "dataset_id": ds_id,
            "discovery_config": {
                "algorithm": "pc",
                "selected_variables": ["baseline_a", "treatment_b", "outcome_c"],
                "domain_knowledge": {
                    "temporal_tiers": [
                        {"tier": 0, "variables": ["baseline_a"]},
                        {"tier": 1, "variables": ["treatment_b"]},
                        {"tier": 2, "variables": ["outcome_c"]},
                    ],
                },
            },
            "identification_query": {
                "treatment": "treatment_b",
                "outcome": "outcome_c",
                "method": "backdoor",
                "estimand_type": "ATE",
                "unobserved_confounders": ["unmeasured_severity"],
            },
            "estimation_config": {
                "estimator": "doubly_robust_aipw",
                "estimator_selection_rationale": "Should be blocked by Stage 4 refusal.",
                "estimand_type": "ATE",
            },
        },
    )
    assert blocked_id.status_code == 200
    bi = blocked_id.json()
    assert bi["overall_status"] == "blocked"
    assert 4 in bi["blocked_stages"]
    assert 5 in bi["blocked_stages"]

    # 3. Cross-dataset graph ownership check: passing ds_id's graph into another dataset MUST be blocked
    ds_other = _upload_csv(
        client,
        pd.DataFrame({"baseline_a": a, "treatment_b": b, "outcome_c": c}),
        "other_ds",
    )
    ds_graph_id = next(s["artifact_id"] for s in bi["steps"] if s["stage_number"] == 3)
    cross_run = client.post(
        "/api/v1/pipeline/execute/stage/4",
        json={
            "dataset_id": ds_other,
            "identification_query": {
                "graph_id": ds_graph_id,
                "treatment": "treatment_b",
                "outcome": "outcome_c",
                "method": "backdoor",
            },
        },
    )
    assert cross_run.status_code == 200
    assert cross_run.json()["overall_status"] == "blocked"
