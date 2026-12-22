"""Phase 9 tests: Stage 11 Evidence and Robustness Check Engine.

NOTE: All datasets in this test suite are controlled synthetic software-testing fixtures only
and are never presented as empirical scientific findings.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from cif.evidence_check.evidence_gates import EvidenceGateEngine
from cif.schemas.evidence import EvidenceFinding, EvidenceStatus


def _upload_csv(client: TestClient, filename: str, df: pd.DataFrame, domain: str = "healthcare") -> str:
    content = df.to_csv(index=False).encode("utf-8")
    resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": (filename, content, "text/csv")},
        data={"domain_type": domain},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["dataset_id"]


def _synthetic_clean_causal_df(n: int = 350, seed: int = 2026) -> pd.DataFrame:
    """Controlled synthetic observational DGP with two confounders, strong ATE (~2.0),
    a true clean negative-control outcome, and a contaminated negative-control outcome."""
    rng = np.random.default_rng(seed)
    z1 = rng.normal(0.0, 1.0, size=n)
    z2 = 0.7 * z1 + rng.normal(0.0, 0.8, size=n)
    w_aux = rng.normal(0.0, 1.0, size=n)
    logits = 0.55 * z1 + 0.45 * z2
    probs = 1.0 / (1.0 + np.exp(-logits))
    t = rng.binomial(1, probs, size=n)
    y = 2.0 * t + 1.1 * z1 + 0.9 * z2 + rng.normal(0.0, 0.9, size=n)
    nc_clean = 0.6 * w_aux + rng.normal(0.0, 1.0, size=n)
    nc_contaminated = 1.3 * t + 0.5 * z1 + rng.normal(0.0, 0.8, size=n)
    return pd.DataFrame(
        {
            "z1": np.round(z1, 5),
            "z2": np.round(z2, 5),
            "w_aux": np.round(w_aux, 5),
            "treatment": t,
            "outcome": np.round(y, 5),
            "nc_clean": np.round(nc_clean, 5),
            "nc_contaminated": np.round(nc_contaminated, 5),
        }
    )


def _synthetic_limited_overlap_df(n: int = 320, seed: int = 99) -> pd.DataFrame:
    """Controlled synthetic fixture with severe positivity/overlap violation."""
    rng = np.random.default_rng(seed)
    z1 = rng.normal(0.0, 1.0, size=n)
    z2 = rng.normal(0.0, 1.0, size=n)
    logits = 4.2 * z1 + 1.5 * z2
    probs = np.clip(1.0 / (1.0 + np.exp(-logits)), 0.005, 0.995)
    t = rng.binomial(1, probs, size=n)
    y = 0.4 * t + 2.5 * (z1**2) - 1.2 * z2 + rng.normal(0.0, 1.0, size=n)
    return pd.DataFrame(
        {
            "z1": np.round(z1, 5),
            "z2": np.round(z2, 5),
            "treatment": t,
            "outcome": np.round(y, 5),
        }
    )


def _register_dag_via_discovery(
    client: TestClient,
    dataset_id: str,
    variables: list[str],
    required_edges: list[dict[str, str]],
    forbidden_edges: list[dict[str, str]] | None = None,
) -> str:
    resp = client.post(
        "/api/v1/causal-discovery/run",
        json={
            "dataset_id": dataset_id,
            "algorithm": "pc",
            "selected_variables": variables,
            "alpha": 0.05,
            "domain_knowledge": {
                "required_edges": required_edges,
                "forbidden_edges": forbidden_edges or [],
            },
            "random_seed": 42,
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["candidate_graph"]["graph_id"]


def _build_full_stage6_7_pipeline(
    client: TestClient,
    df: pd.DataFrame,
    filename: str = "synthetic_evidence_fixture.csv",
    estimators: list[str] | None = None,
) -> dict[str, Any]:
    """Upload dataset, create deterministic DAG, identify backdoor sets, and run Stage 7 estimators."""
    dataset_id = _upload_csv(client, filename, df)
    vars_core = ["z1", "z2", "treatment", "outcome"]
    graph_id = _register_dag_via_discovery(
        client,
        dataset_id,
        variables=vars_core,
        required_edges=[
            {"source": "z1", "target": "z2"},
            {"source": "z1", "target": "treatment"},
            {"source": "z1", "target": "outcome"},
            {"source": "z2", "target": "treatment"},
            {"source": "z2", "target": "outcome"},
            {"source": "treatment", "target": "outcome"},
        ],
        forbidden_edges=[
            {"source": "outcome", "target": "treatment"},
            {"source": "outcome", "target": "z1"},
            {"source": "outcome", "target": "z2"},
            {"source": "treatment", "target": "z1"},
            {"source": "treatment", "target": "z2"},
            {"source": "z2", "target": "z1"},
        ],
    )

    ident_resp = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": dataset_id,
            "graph_id": graph_id,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
        },
    )
    assert ident_resp.status_code == 201, ident_resp.text
    ident = ident_resp.json()
    assert ident["status"] == "identifiable_under_assumptions"

    est_list = estimators or ["linear_adjustment"]
    est_ids: list[str] = []
    for est_name in est_list:
        est_resp = client.post(
            "/api/v1/causal-estimation/run",
            json={
                "identification_id": ident["identification_id"],
                "estimator": est_name,
                "bootstrap_replicates": 30,
                "strict_positivity_refusal": False,
                "random_seed": 42,
            },
        )
        assert est_resp.status_code == 201, est_resp.text
        est_ids.append(est_resp.json()["estimation_id"])

    return {
        "dataset_id": dataset_id,
        "graph_id": graph_id,
        "identification_id": ident["identification_id"],
        "estimation_ids": est_ids,
        "primary_estimation_id": est_ids[0],
    }


def test_evidence_gate_engine_all_six_statuses_and_strict_precedence() -> None:
    """Verify all 6 Stage 11 statuses with explicit rule precedence and zero arbitrary scores."""
    st_empty, _ = EvidenceGateEngine.assess([])
    assert st_empty == EvidenceStatus.NOT_EVALUABLE

    def _f(dim: str, st: EvidenceStatus, sev: str = "info") -> EvidenceFinding:
        return EvidenceFinding(
            dimension=dim,
            test_or_method=dim,
            status=st,
            severity=sev,  # type: ignore[arg-type]
            interpretation=f"Finding {st.value}",
        )

    assert EvidenceGateEngine.assess([_f("a", EvidenceStatus.SUPPORTS_ROBUSTNESS_WITHIN_SCOPE)])[0] == (
        EvidenceStatus.SUPPORTS_ROBUSTNESS_WITHIN_SCOPE
    )
    assert EvidenceGateEngine.assess(
        [_f("a", EvidenceStatus.SUPPORTS_ROBUSTNESS_WITHIN_SCOPE), _f("b", EvidenceStatus.SUPPORTS_WITH_CAVEATS)]
    )[0] == EvidenceStatus.SUPPORTS_WITH_CAVEATS
    assert EvidenceGateEngine.assess(
        [_f("a", EvidenceStatus.SUPPORTS_WITH_CAVEATS), _f("b", EvidenceStatus.INSUFFICIENT_EVIDENCE, "warning")]
    )[0] == EvidenceStatus.INSUFFICIENT_EVIDENCE
    assert EvidenceGateEngine.assess(
        [_f("a", EvidenceStatus.INSUFFICIENT_EVIDENCE, "warning"), _f("b", EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS, "warning")]
    )[0] == EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS
    assert EvidenceGateEngine.assess(
        [_f("a", EvidenceStatus.SENSITIVE_TO_ASSUMPTIONS, "warning"), _f("b", EvidenceStatus.CONTRADICTORY_EVIDENCE, "critical")]
    )[0] == EvidenceStatus.CONTRADICTORY_EVIDENCE
    # Missing required dimensions must never be treated as passing
    assert EvidenceGateEngine.assess(
        [_f("a", EvidenceStatus.SUPPORTS_ROBUSTNESS_WITHIN_SCOPE)],
        missing_required_dimensions=["refutation_tests"],
    )[0] == EvidenceStatus.INSUFFICIENT_EVIDENCE


def test_list_evidence_methods_and_validation_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/evidence/methods")
    assert resp.status_code == 200
    methods = resp.json()
    assert len(methods) == 12
    ids = {m["method_id"] for m in methods}
    assert {
        "random_common_cause_refutation",
        "placebo_treatment_refutation",
        "placebo_outcome_negative_control",
        "subsample_stability_refutation",
        "bootstrap_stability_refutation",
        "partial_r2_ovb_sensitivity",
        "e_value_sensitivity",
        "rosenbaum_bounds_sensitivity",
        "alternative_adjustment_set_robustness",
        "estimator_robustness_comparison",
        "graph_cpdag_orientation_robustness",
        "specification_data_robustness",
    } == ids
    for m in methods:
        assert len(m["assumptions"]) >= 1
        assert len(m["limitations"]) >= 1

    # Validation refuses unconfirmed negative-control outcome
    ctx = _build_full_stage6_7_pipeline(client, _synthetic_clean_causal_df())
    val_bad = client.post(
        "/api/v1/evidence/validate",
        json={
            "evaluation_type": "refutation_placebo_outcome",
            "estimation_id": ctx["primary_estimation_id"],
            "placebo_outcome_column": "nc_clean",
            "negative_control_role_confirmed": False,
        },
    )
    assert val_bad.status_code == 200
    body = val_bad.json()
    assert body["eligible"] is False
    assert body["refusal_reason"] is not None

    # Validation succeeds for random common cause
    val_ok = client.post(
        "/api/v1/evidence/validate",
        json={
            "evaluation_type": "refutation_random_common_cause",
            "estimation_id": ctx["primary_estimation_id"],
        },
    )
    assert val_ok.status_code == 200
    assert val_ok.json()["eligible"] is True


def test_refutation_random_common_cause_reproducibility_and_immutability(client: TestClient) -> None:
    ctx = _build_full_stage6_7_pipeline(client, _synthetic_clean_causal_df())
    payload = {
        "estimation_id": ctx["primary_estimation_id"],
        "n_simulations": 4,
        "relative_tolerance": 0.15,
        "absolute_tolerance": 0.10,
        "random_seed": 123,
    }
    r1 = client.post("/api/v1/evidence/refutation/random-common-cause", json=payload)
    r2 = client.post("/api/v1/evidence/refutation/random-common-cause", json=payload)
    assert r1.status_code == 201, r1.text
    assert r2.status_code == 201, r2.text
    d1, d2 = r1.json(), r2.json()

    assert d1["evidence_id"] != d2["evidence_id"]
    assert d1["overall_status"] in ("supports_robustness_within_scope", "supports_with_caveats")
    assert d1["refutation_results"]["perturbed_ate_mean"] == d2["refutation_results"]["perturbed_ate_mean"]
    assert d1["refutation_results"]["abs_difference"] < 0.15
    assert d1["refutation_results"]["original_dataset_mutated"] is False

    # Immutable persistence check on disk
    storage_file = Path(d1["storage_path"])
    assert storage_file.exists()
    stored = json.loads(storage_file.read_text(encoding="utf-8"))
    assert stored["evidence_id"] == d1["evidence_id"]

    # Listing & retrieval & diagnostics
    listed = client.get("/api/v1/evidence/results").json()
    assert len(listed) >= 2
    fetched = client.get(f"/api/v1/evidence/results/{d1['evidence_id']}").json()
    assert fetched["evidence_id"] == d1["evidence_id"]
    diag = client.get(f"/api/v1/evidence/results/{d1['evidence_id']}/diagnostics").json()
    assert "refutation_tests" in diag["dimensions_evaluated"]


def test_refutation_placebo_treatment_and_placebo_outcome_safeguards(client: TestClient) -> None:
    ctx = _build_full_stage6_7_pipeline(client, _synthetic_clean_causal_df())

    # Placebo treatment (permutation)
    pt_resp = client.post(
        "/api/v1/evidence/refutation/placebo-treatment",
        json={
            "estimation_id": ctx["primary_estimation_id"],
            "placebo_method": "permutation",
            "n_simulations": 8,
            "random_seed": 42,
        },
    )
    assert pt_resp.status_code == 201, pt_resp.text
    pt = pt_resp.json()
    assert abs(pt["refutation_results"]["placebo_mean"]) < 0.4
    assert pt["refutation_results"]["treatment_type_preserved"] == "binary"
    assert pt["overall_status"] in ("supports_robustness_within_scope", "supports_with_caveats")

    # Placebo outcome REFUSED when researcher has not explicitly confirmed negative-control role
    po_refused = client.post(
        "/api/v1/evidence/refutation/placebo-outcome",
        json={
            "estimation_id": ctx["primary_estimation_id"],
            "placebo_outcome_column": "nc_clean",
            "negative_control_role_confirmed": False,
            "scientific_rationale": "",
        },
    )
    assert po_refused.status_code == 422
    assert po_refused.json()["error_code"] == "EVIDENCE_CHECK_REFUSED"

    # Clean negative-control outcome passes
    po_clean = client.post(
        "/api/v1/evidence/refutation/placebo-outcome",
        json={
            "estimation_id": ctx["primary_estimation_id"],
            "placebo_outcome_column": "nc_clean",
            "negative_control_role_confirmed": True,
            "scientific_rationale": "Synthetic negative-control variable generated independently of treatment.",
        },
    )
    assert po_clean.status_code == 201, po_clean.text
    assert po_clean.json()["refutation_results"]["suspicious_association_detected"] is False
    assert po_clean.json()["overall_status"] in ("supports_robustness_within_scope", "supports_with_caveats")

    # Contaminated negative-control outcome detects suspicious bias
    po_bad = client.post(
        "/api/v1/evidence/refutation/placebo-outcome",
        json={
            "estimation_id": ctx["primary_estimation_id"],
            "placebo_outcome_column": "nc_contaminated",
            "negative_control_role_confirmed": True,
            "scientific_rationale": "Synthetic negative-control test with intentional bias injection.",
        },
    )
    assert po_bad.status_code == 201, po_bad.text
    assert po_bad.json()["refutation_results"]["suspicious_association_detected"] is True
    assert po_bad.json()["overall_status"] == "contradictory_evidence"


def test_refutation_subsample_and_bootstrap_stability(client: TestClient) -> None:
    ctx = _build_full_stage6_7_pipeline(client, _synthetic_clean_causal_df())

    sub_resp = client.post(
        "/api/v1/evidence/refutation/subsample",
        json={
            "estimation_id": ctx["primary_estimation_id"],
            "subsample_fraction": 0.80,
            "n_subsamples": 6,
            "random_seed": 77,
        },
    )
    assert sub_resp.status_code == 201, sub_resp.text
    sub = sub_resp.json()
    assert sub["refutation_results"]["successful_repetitions"] == 6
    assert sub["refutation_results"]["sign_consistency_rate"] == 1.0
    assert sub["overall_status"] in ("supports_robustness_within_scope", "supports_with_caveats")

    boot_resp = client.post(
        "/api/v1/evidence/refutation/bootstrap",
        json={
            "estimation_id": ctx["primary_estimation_id"],
            "n_bootstrap": 12,
            "confidence_level": 0.95,
            "random_seed": 77,
        },
    )
    assert boot_resp.status_code == 201, boot_resp.text
    boot = boot_resp.json()
    assert boot["refutation_results"]["successful_repetitions"] == 12
    assert boot["refutation_results"]["percentile_ci_lower"] > 0.0
    assert boot["refutation_results"]["sign_consistency_rate"] == 1.0


def test_sensitivity_unmeasured_confounding_partial_r2_and_tipping_point(client: TestClient) -> None:
    ctx = _build_full_stage6_7_pipeline(client, _synthetic_clean_causal_df())
    resp = client.post(
        "/api/v1/evidence/sensitivity/unmeasured-confounding",
        json={
            "estimation_id": ctx["primary_estimation_id"],
            "practical_effect_threshold": 0.5,
            "alpha": 0.05,
        },
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    sens = data["sensitivity_results"]
    assert 0.0 < sens["robustness_value_zero_crossing_rv"] < 1.0
    assert 0.0 < sens["robustness_value_significance_rv_alpha"] <= sens["robustness_value_zero_crossing_rv"]
    assert 0.0 < sens["robustness_value_practical_threshold"] <= sens["robustness_value_zero_crossing_rv"]
    assert len(sens["contour_grid"]) == 36
    assert sens["robustness_value_zero_crossing_rv"] > 0.35


def test_e_value_calculations_and_incompatible_measure_refusal(client: TestClient) -> None:
    # 1. Exact Risk Ratio RR = 2.0 -> E = 2 + sqrt(2*1) = 3.41421356...
    rr_resp = client.post(
        "/api/v1/evidence/sensitivity/e-value",
        json={
            "effect_measure": "risk_ratio",
            "point_estimate": 2.0,
            "ci_lower": 1.5,
            "ci_upper": 2.7,
        },
    )
    assert rr_resp.status_code == 201, rr_resp.text
    ev = rr_resp.json()["e_value_results"]
    assert math.isclose(ev["e_value_point_estimate"], 2.0 + math.sqrt(2.0), rel_tol=1e-4)
    assert math.isclose(ev["e_value_ci_limit"], 1.5 + math.sqrt(1.5 * 0.5), rel_tol=1e-4)

    # 2. Risk Difference WITH valid baseline_risk (p0=0.20, RD=0.20 -> RR=2.0)
    rd_ok = client.post(
        "/api/v1/evidence/sensitivity/e-value",
        json={
            "effect_measure": "risk_difference_with_baseline_risk",
            "point_estimate": 0.20,
            "ci_lower": 0.10,
            "ci_upper": 0.30,
            "baseline_risk": 0.20,
        },
    )
    assert rd_ok.status_code == 201, rd_ok.text
    assert math.isclose(rd_ok.json()["e_value_results"]["e_value_point_estimate"], 2.0 + math.sqrt(2.0), rel_tol=1e-4)

    # 3. Odds Ratio common outcome sqrt approximation
    or_ok = client.post(
        "/api/v1/evidence/sensitivity/e-value",
        json={
            "effect_measure": "odds_ratio_common_outcome_sqrt",
            "point_estimate": 4.0,
            "ci_lower": 2.25,
            "ci_upper": 6.0,
        },
    )
    assert or_ok.status_code == 201, or_ok.text
    assert math.isclose(or_ok.json()["e_value_results"]["converted_risk_ratio"], 2.0, rel_tol=1e-4)

    # 4. Risk Difference WITHOUT baseline_risk MUST be refused (HTTP 422)
    rd_refused = client.post(
        "/api/v1/evidence/sensitivity/e-value",
        json={
            "effect_measure": "risk_difference_with_baseline_risk",
            "point_estimate": 0.20,
        },
    )
    assert rd_refused.status_code == 422
    assert rd_refused.json()["error_code"] == "EVIDENCE_CHECK_REFUSED"

    # 5. Non-positive Risk Ratio MUST be refused
    rr_bad = client.post(
        "/api/v1/evidence/sensitivity/e-value",
        json={"effect_measure": "risk_ratio", "point_estimate": -1.2},
    )
    assert rr_bad.status_code == 422


def test_rosenbaum_bounds_matched_pairs_and_unmatched_refusal(client: TestClient) -> None:
    rng = np.random.default_rng(2026)
    control = rng.normal(10.0, 2.0, size=40)
    treated = control + 1.8 + rng.normal(0.0, 1.0, size=40)

    resp = client.post(
        "/api/v1/evidence/sensitivity/rosenbaum",
        json={
            "treated_outcomes": [round(float(x), 4) for x in treated],
            "control_outcomes": [round(float(x), 4) for x in control],
            "gamma_grid": [1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 8.0],
            "alternative": "greater",
            "alpha": 0.05,
        },
    )
    assert resp.status_code == 201, resp.text
    rb = resp.json()["rosenbaum_results"]
    assert rb["n_matched_pairs_total"] == 40
    bounds = rb["bounds_by_gamma"]
    # Upper p-values must be non-decreasing with Gamma
    p_uppers = [b["p_value_upper_bound"] for b in bounds]
    assert all(p_uppers[i] <= p_uppers[i + 1] + 1e-12 for i in range(len(p_uppers) - 1))
    assert bounds[0]["p_value_upper_bound"] < 0.01
    assert rb["tipping_point_gamma"] is None or rb["tipping_point_gamma"] > 1.5

    # Refusal: mismatched lengths (unmatched data) -> 422 validation error
    bad_len = client.post(
        "/api/v1/evidence/sensitivity/rosenbaum",
        json={
            "treated_outcomes": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "control_outcomes": [1.0, 2.0, 3.0, 4.0, 5.0],
        },
    )
    assert bad_len.status_code == 422

    # Refusal: all zero matched differences -> 422 refusal
    zero_diff = client.post(
        "/api/v1/evidence/sensitivity/rosenbaum",
        json={
            "treated_outcomes": [5.0] * 10,
            "control_outcomes": [5.0] * 10,
        },
    )
    assert zero_diff.status_code == 422
    assert zero_diff.json()["error_code"] == "EVIDENCE_CHECK_REFUSED"


def test_alternative_adjustment_sets_and_invalid_set_refusal(client: TestClient) -> None:
    # Build DGP/DAG with multiple valid backdoor adjustment sets:
    # z1 -> z2 -> treatment, z1 -> outcome, z3 -> outcome (so {z1, z2} and {z1, z2, z3} are both valid)
    rng = np.random.default_rng(101)
    n = 300
    z1 = rng.normal(0, 1, n)
    z2 = 0.6 * z1 + rng.normal(0, 0.8, n)
    z3 = rng.normal(0, 1, n)
    t = rng.binomial(1, 1.0 / (1.0 + np.exp(-(0.6 * z1 + 0.5 * z2))), n)
    y = 1.8 * t + 1.0 * z1 + 0.7 * z2 + 0.5 * z3 + rng.normal(0, 0.9, n)
    df = pd.DataFrame({"z1": z1, "z2": z2, "z3": z3, "treatment": t, "outcome": y})

    ds_id = _upload_csv(client, "multi_adj_fixture.csv", df)
    graph_id = _register_dag_via_discovery(
        client,
        ds_id,
        variables=["z1", "z2", "z3", "treatment", "outcome"],
        required_edges=[
            {"source": "z1", "target": "z2"},
            {"source": "z1", "target": "treatment"},
            {"source": "z1", "target": "outcome"},
            {"source": "z2", "target": "treatment"},
            {"source": "z2", "target": "outcome"},
            {"source": "z3", "target": "outcome"},
            {"source": "treatment", "target": "outcome"},
        ],
        forbidden_edges=[
            {"source": "outcome", "target": "treatment"},
            {"source": "outcome", "target": "z1"},
            {"source": "outcome", "target": "z2"},
            {"source": "outcome", "target": "z3"},
            {"source": "treatment", "target": "z1"},
            {"source": "treatment", "target": "z2"},
            {"source": "treatment", "target": "z3"},
            {"source": "z2", "target": "z1"},
        ],
    )
    ident = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "graph_id": graph_id,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
        },
    ).json()
    assert len(ident["valid_adjustment_sets"]) >= 2

    est = client.post(
        "/api/v1/causal-estimation/run",
        json={
            "identification_id": ident["identification_id"],
            "estimator": "linear_adjustment",
            "random_seed": 42,
        },
    ).json()

    # Valid alternative adjustment sets comparison
    adj_resp = client.post(
        "/api/v1/evidence/robustness/adjustment-sets",
        json={"estimation_id": est["estimation_id"], "max_sets": 5},
    )
    assert adj_resp.status_code == 201, adj_resp.text
    adj = adj_resp.json()["adjustment_set_robustness"]
    assert adj["valid_sets_evaluated"] >= 2
    assert adj["sign_flip_detected"] is False

    # Invalid/unidentified arbitrary covariate set MUST be refused (HTTP 422)
    bad_adj = client.post(
        "/api/v1/evidence/robustness/adjustment-sets",
        json={
            "estimation_id": est["estimation_id"],
            "candidate_adjustment_sets": [["z3"]],
        },
    )
    assert bad_adj.status_code == 422
    assert bad_adj.json()["error_code"] == "EVIDENCE_CHECK_REFUSED"


def test_estimator_robustness_comparison(client: TestClient) -> None:
    ctx = _build_full_stage6_7_pipeline(
        client,
        _synthetic_clean_causal_df(),
        estimators=["linear_adjustment", "outcome_regression_g_computation", "iptw", "doubly_robust_aipw"],
    )
    resp = client.post(
        "/api/v1/evidence/robustness/estimators",
        json={
            "estimation_ids": ctx["estimation_ids"],
            "practical_difference_threshold": 0.4,
        },
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    comp = data["estimator_robustness"]
    assert comp["completed_count"] == 4
    assert comp["sign_flip_detected"] is False
    assert comp["ate_spread"] < 0.6
    assert data["overall_status"] in ("supports_robustness_within_scope", "supports_with_caveats")


def test_graph_cpdag_orientation_robustness_and_truncation(client: TestClient) -> None:
    rng = np.random.default_rng(7)
    n = 300
    a = rng.normal(0, 1, n)
    t = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.8 * a)), n)
    y = 1.5 * t + 0.9 * a + rng.normal(0, 0.8, n)
    df = pd.DataFrame({"a": a, "treatment": t, "outcome": y})
    ds_id = _upload_csv(client, "cpdag_fixture.csv", df)

    disc = client.post(
        "/api/v1/causal-discovery/run",
        json={
            "dataset_id": ds_id,
            "algorithm": "pc",
            "selected_variables": ["a", "treatment", "outcome"],
            "alpha": 0.05,
            "random_seed": 42,
        },
    )
    assert disc.status_code == 201, disc.text
    graph_id = disc.json()["candidate_graph"]["graph_id"]

    gr_resp = client.post(
        "/api/v1/evidence/robustness/graph",
        json={
            "graph_id": graph_id,
            "dataset_id": ds_id,
            "treatment": "treatment",
            "outcome": "outcome",
            "max_orientations": 8,
            "reestimate_effects": True,
        },
    )
    assert gr_resp.status_code == 201, gr_resp.text
    gr = gr_resp.json()
    assert gr["graph_robustness"]["admissible_orientations_evaluated"] >= 1
    assert gr["graph_robustness"]["is_validated_causal_model"] is False


def test_specification_robustness_and_integrated_evidence_with_stage10_failure(client: TestClient) -> None:
    # 1. Clean pipeline specification check
    clean_ctx = _build_full_stage6_7_pipeline(
        client,
        _synthetic_clean_causal_df(),
        filename="spec_clean.csv",
        estimators=["linear_adjustment", "doubly_robust_aipw"],
    )
    spec_resp = client.post(
        "/api/v1/evidence/robustness/specification",
        json={"estimation_id": clean_ctx["primary_estimation_id"]},
    )
    assert spec_resp.status_code == 201, spec_resp.text
    spec = spec_resp.json()["specification_robustness"]
    assert len(spec["specifications_tested"]) >= 3
    assert spec["sign_flip_detected"] is False

    # 2. Integrated assessment on clean data -> supports_robustness_within_scope or supports_with_caveats
    int_clean = client.post(
        "/api/v1/evidence/evaluate",
        json={
            "estimation_id": clean_ctx["primary_estimation_id"],
            "estimation_ids": clean_ctx["estimation_ids"],
            "identification_id": clean_ctx["identification_id"],
            "graph_id": clean_ctx["graph_id"],
            "random_seed": 42,
        },
    )
    assert int_clean.status_code == 201, int_clean.text
    ic = int_clean.json()
    assert ic["overall_status"] in ("supports_robustness_within_scope", "supports_with_caveats", "insufficient_evidence")
    # Ensure NO arbitrary numerical robustness score is fabricated
    assert "robustness_score" not in ic
    assert len(ic["findings"]) >= 5
    # Missing dimensions (like negative_control_outcome or rosenbaum_bounds) must be reported explicitly
    assert len(ic["diagnostics"]["dimensions_missing"]) >= 1

    # 3. Limited overlap dataset -> Stage 10 flags unreliable/caveats -> Stage 11 propagates Stage 10 findings
    bad_ctx = _build_full_stage6_7_pipeline(
        client,
        _synthetic_limited_overlap_df(),
        filename="overlap_severe.csv",
        estimators=["iptw"],
    )
    rel_resp = client.post(
        "/api/v1/reliability/causal/evaluate",
        json={"estimation_id": bad_ctx["primary_estimation_id"]},
    )
    assert rel_resp.status_code == 201, rel_resp.text
    rel = rel_resp.json()

    int_bad = client.post(
        "/api/v1/evidence/evaluate",
        json={
            "estimation_id": bad_ctx["primary_estimation_id"],
            "reliability_id": rel["reliability_id"],
            "run_specification_robustness": False,
            "run_subsample_stability": False,
            "random_seed": 42,
        },
    )
    assert int_bad.status_code == 201, int_bad.text
    ib = int_bad.json()
    assert ib["stage10_reliability_context"] is not None
    assert ib["stage10_reliability_context"]["reliability_id"] == rel["reliability_id"]
    if rel["overall_status"] == "unreliable":
        assert ib["overall_status"] == "contradictory_evidence"
        assert len(ib["diagnostics"]["stage10_reliability_warnings_propagated"]) >= 1


def test_missing_evidence_id_returns_404_and_stage12_remains_501(client: TestClient) -> None:
    resp = client.get("/api/v1/evidence/results/ev-nonexistent")
    assert resp.status_code == 404
    assert resp.json()["error_code"] == "RESOURCE_NOT_FOUND"

    # Phase 10: Stages 12-15 (decision_engine, monitoring) are implemented
    assert client.post("/api/v1/pipeline/modules/decision_engine/execute", json={}).status_code == 200
    assert client.post("/api/v1/pipeline/modules/monitoring/execute", json={}).status_code == 200
