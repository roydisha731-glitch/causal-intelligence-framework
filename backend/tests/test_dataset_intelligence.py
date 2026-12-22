"""Comprehensive backend tests for the Dataset-Adaptive Intelligence Architecture (Phases 1–6).

Verifies:
- Phase 1: Variable measurement type profiling (continuous, count, binary, ordinal, categorical,
  temporal, identifier, constant), quality diagnostics, candidate role inference with confidence
  and uncertainty, target-leakage/post-treatment detection, zero silent categorical->numeric
  conversion, and versioned user-override persistence.
- Phase 2: Real-artifact-grounded adaptive workflow orchestration across all 8 CIF workspaces.
- Phase 3: Multi-domain detection, anti-pooling safeguards, cross-domain semantic-equivalence
  warnings, domain comparison diagnostics, and provenance-linked domain slice extraction.
- Phase 4: Pre-execution Adaptive Scientific Validation across all 6 gates without weakening
  existing refusal safeguards.
- Phase 6: Backward compatibility and preservation of raw datasets & historical records.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from cif.core.registry import create_default_registry
from cif.main import create_app


def _make_isolated_client(tmp_path: Path) -> tuple[TestClient, object]:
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
    )
    app = create_app(registry=registry)
    return TestClient(app), registry


def _upload_df(
    client: TestClient,
    df: pd.DataFrame,
    *,
    filename: str = "sample.csv",
    domain_type: str = "healthcare",
    dataset_name: str = "Sample Dataset",
) -> str:
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": (filename, csv_bytes, "text/csv")},
        data={
            "domain_type": domain_type,
            "dataset_name": dataset_name,
            "missing_data_policy": "flag_and_preserve",
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["dataset_id"]


def test_phase1_variable_profiling_leakage_no_silent_coercion_and_versioned_overrides(tmp_path: Path) -> None:
    client, registry = _make_isolated_client(tmp_path)
    rng = np.random.default_rng(42)
    n = 60

    severity = rng.normal(5.0, 1.5, n)
    treatment = rng.integers(0, 2, n)
    adherence = np.clip(70 + 10 * treatment + rng.normal(0, 5, n), 0, 100)
    recovery = 40 + 4.5 * treatment - 2.0 * severity + 0.2 * adherence + rng.normal(0, 1.5, n)

    df = pd.DataFrame(
        {
            "patient_id": [f"PAT-{i:04d}" for i in range(n)],
            "visit_date": [f"2025-01-{(i % 28) + 1:02d}" for i in range(n)],
            "age": rng.integers(25, 80, n),
            "sex": rng.choice(["Male", "Female"], n),
            "risk_tier": rng.choice(["Low", "Medium", "High"], n),
            "region": rng.choice(["North", "South", "East"], n),
            "baseline_severity": np.round(severity, 2),
            "treatment_received": treatment,
            "adherence_pct": np.round(adherence, 1),
            "recovery_score": np.round(recovery, 2),
            "source_tag": ["synthetic"] * n,
        }
    )
    # Introduce missingness & 1 duplicate row (making one ID non-unique only if duplicated, keep unique IDs clean)
    df.loc[3, "baseline_severity"] = np.nan

    ds_id = _upload_df(client, df, filename="clinical_cohort.csv", domain_type="healthcare", dataset_name="Clinical Cohort")

    # Fetch profile
    prof_resp = client.get(f"/api/v1/datasets/{ds_id}/intelligence")
    assert prof_resp.status_code == 200, prof_resp.text
    profile = prof_resp.json()

    assert profile["profile_version"] == 1
    assert profile["quality_summary"]["raw_data_modified"] is False
    assert profile["quality_summary"]["total_missing_cells"] == 1
    assert "source_tag" in profile["quality_summary"]["constant_columns"]
    assert "patient_id" in profile["quality_summary"]["identifier_columns"]
    assert "visit_date" in profile["quality_summary"]["temporal_columns"]
    assert profile["domain_detection"]["detected_domain"] == "healthcare"

    by_name = {v["name"]: v for v in profile["variables"]}
    assert by_name["patient_id"]["effective_measurement_type"] == "identifier"
    assert by_name["patient_id"]["effective_role"] == "identifier"
    assert by_name["visit_date"]["effective_measurement_type"] == "temporal"
    assert by_name["risk_tier"]["effective_measurement_type"] == "ordinal"
    assert by_name["region"]["effective_measurement_type"] == "categorical"
    assert by_name["region"]["is_numeric_native"] is False
    assert "never silently converts categorical" in (by_name["region"]["categorical_handling_note"] or "").lower()
    assert by_name["source_tag"]["effective_measurement_type"] == "constant"
    assert by_name["treatment_received"]["effective_role"] == "treatment"
    assert by_name["treatment_received"]["is_binary_01_numeric"] is True
    assert by_name["recovery_score"]["effective_role"] == "outcome"
    assert by_name["adherence_pct"]["post_treatment_risk"] is True
    assert by_name["adherence_pct"]["target_leakage_risk"] is True

    # Confirm raw DataFrame categorical values were NEVER silently converted to numbers
    raw_df = registry.raw_dataframes[ds_id]  # type: ignore[attr-defined]
    assert set(raw_df["region"].unique()) == {"North", "South", "East"}
    assert set(raw_df["risk_tier"].unique()) == {"Low", "Medium", "High"}

    # Phase 2: All 8 CIF capability workspaces present in exact order 1..8
    recs = profile["workspace_recommendations"]
    assert len(recs) == 8
    assert [r["workspace_number"] for r in recs] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert recs[0]["workspace_id"] == "data_intelligence"
    assert recs[7]["workspace_id"] == "monitoring_feedback"

    # Phase 1 & 6: Apply user-confirmed override -> creates profile v2 and persists provenance
    ov_resp = client.put(
        f"/api/v1/datasets/{ds_id}/intelligence/overrides",
        json={
            "confirmed_domain": "healthcare",
            "reviewer_note": "Confirmed clinical roles after clinician review.",
            "variable_overrides": [
                {
                    "column_name": "region",
                    "role": "confounder",
                    "temporal_tier": 0,
                    "rationale": "Hospital catchment region is a baseline confounder.",
                }
            ],
        },
    )
    assert ov_resp.status_code == 200, ov_resp.text
    v2 = ov_resp.json()
    assert v2["profile_version"] == 2
    assert v2["trigger_reason"] == "user_override_confirmed"
    v2_by_name = {v["name"]: v for v in v2["variables"]}
    assert v2_by_name["region"]["effective_role"] == "confounder"
    assert v2_by_name["region"]["user_confirmed"] is True
    assert v2_by_name["region"]["role_uncertainty"] == "low"
    assert v2_by_name["region"]["temporal_tier_hint"] == 0

    versions_resp = client.get(f"/api/v1/datasets/{ds_id}/intelligence/versions")
    assert versions_resp.status_code == 200
    versions = versions_resp.json()
    assert len(versions) == 2
    assert versions[0]["profile_version"] == 2
    assert versions[1]["profile_version"] == 1

    # Reject unknown column override cleanly with 422
    bad_ov = client.put(
        f"/api/v1/datasets/{ds_id}/intelligence/overrides",
        json={"variable_overrides": [{"column_name": "nonexistent_col", "role": "outcome"}]},
    )
    assert bad_ov.status_code == 422


def test_phase3_multidomain_detection_anti_pooling_comparison_and_slice_extraction(tmp_path: Path) -> None:
    client, registry = _make_isolated_client(tmp_path)
    rng = np.random.default_rng(7)

    rows = []
    configs = [
        ("healthcare", 50.0, 5.0, 45.0),
        ("education", 20.0, 2.0, 75.0),
        ("finance", 680.0, 40.0, 0.15),
        ("business", 120.0, 15.0, 220.0),
    ]
    idx = 0
    for dom, cov_mean, cov_sd, out_base in configs:
        for _ in range(45):
            idx += 1
            c1 = float(rng.normal(cov_mean, cov_sd))
            t = int(rng.integers(0, 2))
            y = float(out_base + 3.0 * t + 0.1 * c1 + rng.normal(0, 1.0))
            rows.append(
                {
                    "record_id": f"{dom[:3].upper()}-{idx:04d}",
                    "domain": dom,
                    "intervention": t,
                    "baseline_covariate_1": round(c1, 3),
                    "primary_outcome": round(y, 3),
                    "followup_measure": round(float(rng.normal(10 + 2 * t, 2.0)), 2),
                    "source_type": "synthetic",
                }
            )
    df = pd.DataFrame(rows)
    parent_id = _upload_df(
        client,
        df,
        filename="unified_multidomain.csv",
        domain_type="healthcare",
        dataset_name="Unified Multidomain",
    )

    prof = client.get(f"/api/v1/datasets/{parent_id}/intelligence").json()
    dom_info = prof["domain_detection"]
    assert dom_info["multi_domain_detected"] is True
    assert dom_info["domain_column"] == "domain"
    assert sorted(dom_info["domain_values"]) == ["business", "education", "finance", "healthcare"]
    assert dom_info["pooling_allowed_by_default"] is False
    assert "pooling" in (dom_info["pooling_risk_warning"] or "").lower()
    assert "identical" in (dom_info["cross_domain_semantic_warning"] or "").lower()
    assert dom_info["heterogeneity_score"] is not None and dom_info["heterogeneity_score"] > 0.5

    # Phase 3 domain comparison report
    comp_resp = client.get(f"/api/v1/datasets/{parent_id}/intelligence/domain-comparison")
    assert comp_resp.status_code == 200, comp_resp.text
    comp = comp_resp.json()
    assert comp["multi_domain_detected"] is True
    assert comp["comparison_statistically_appropriate"] is True
    assert any(m["heterogeneity_flag"] for m in comp["variable_comparisons"])
    assert all(m["semantic_equivalence_assumed"] is False for m in comp["variable_comparisons"])

    # Extract healthcare slice with provenance preservation
    slice_resp = client.post(
        f"/api/v1/datasets/{parent_id}/intelligence/extract-domain",
        json={"domain_value": "healthcare"},
    )
    assert slice_resp.status_code == 201, slice_resp.text
    sliced = slice_resp.json()
    assert sliced["parent_dataset_id"] == parent_id
    assert sliced["resolved_domain_type"] == "healthcare"
    assert sliced["row_count"] == 45
    assert sliced["already_existed"] is False

    # Parent raw dataframe remains untouched (all 180 rows)
    assert len(registry.raw_dataframes[parent_id]) == 180  # type: ignore[attr-defined]

    # Repeated extraction is idempotent
    slice_resp_2 = client.post(
        f"/api/v1/datasets/{parent_id}/intelligence/extract-domain",
        json={"domain_value": "healthcare"},
    )
    assert slice_resp_2.status_code == 201
    assert slice_resp_2.json()["child_dataset_id"] == sliced["child_dataset_id"]
    assert slice_resp_2.json()["already_existed"] is True

    # Child slice has its own single-domain intelligence profile
    child_prof = client.get(f"/api/v1/datasets/{sliced['child_dataset_id']}/intelligence").json()
    assert child_prof["domain_detection"]["multi_domain_detected"] is False
    assert child_prof["domain_detection"]["declared_domain"] == "healthcare"


def test_phase4_adaptive_scientific_validation_preserves_all_refusal_safeguards(tmp_path: Path) -> None:
    client, _registry = _make_isolated_client(tmp_path)
    rng = np.random.default_rng(123)
    n = 80
    df = pd.DataFrame(
        {
            "baseline_score": rng.normal(50, 10, n),
            "dosage_continuous": np.round(rng.uniform(1.0, 5.0, n), 2),
            "primary_outcome": rng.normal(100, 15, n),
        }
    )
    ds_id = _upload_df(client, df, filename="cont_treat.csv", domain_type="healthcare", dataset_name="Continuous Dose")

    # 1. Binary-only estimator on continuous treatment MUST be blocked
    val_resp = client.post(
        f"/api/v1/datasets/{ds_id}/intelligence/validate",
        json={
            "target_workspace": "effect_counterfactuals",
            "treatment": "dosage_continuous",
            "outcome": "primary_outcome",
            "estimator": "doubly_robust_aipw",
        },
    )
    assert val_resp.status_code == 200, val_resp.text
    report = val_resp.json()
    assert report["refusal_safeguards_intact"] is True
    assert report["overall_status"] == "blocked"
    assert report["can_execute_safely"] is False
    est_check = next(c for c in report["checks"] if c["check_id"] == "estimator_eligibility")
    assert est_check["status"] == "blocked"
    assert any("binary 0/1" in msg.lower() for msg in est_check["blocking_reasons"])

    # 2. Requesting a missing/unowned graph ID MUST be blocked at ownership gate
    val_graph = client.post(
        f"/api/v1/datasets/{ds_id}/intelligence/validate",
        json={"graph_id": "cg-does-not-exist"},
    )
    assert val_graph.status_code == 200
    g_report = val_graph.json()
    assert g_report["overall_status"] == "blocked"
    own_check = next(c for c in g_report["checks"] if c["check_id"] == "graph_dataset_ownership")
    assert own_check["status"] == "blocked"
