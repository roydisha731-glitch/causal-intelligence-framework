"""Phase 10 tests: Stages 12-15 (Decision Intelligence, Abstention, Recommendations, Human Feedback & Monitoring).

NOTE: All datasets in this test suite are controlled synthetic software-testing fixtures only
and are never presented as empirical scientific findings.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from cif.abstention.abstention_engine import AbstentionEngine
from cif.schemas.abstention import AbstentionStatus, DecisionGateEvaluation, GateCategory


def _upload_csv(client: TestClient, filename: str, df: pd.DataFrame, domain: str = "healthcare") -> str:
    resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": (filename, df.to_csv(index=False).encode("utf-8"), "text/csv")},
        data={"domain_type": domain},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()["dataset_id"]


def _make_clean_df(n: int = 320, seed: int = 202610, shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z1 = rng.normal(shift, 1.0, size=n)
    z2 = 0.6 * z1 + rng.normal(shift * 0.5, 0.8, size=n)
    prob = 1.0 / (1.0 + np.exp(-(0.5 * z1 + 0.4 * z2)))
    t = rng.binomial(1, prob, size=n)
    y = 10.0 + 2.2 * t + 1.0 * z1 + 0.8 * z2 + rng.normal(0.0, 0.8, size=n)
    return pd.DataFrame(
        {
            "z1": np.round(z1, 5),
            "z2": np.round(z2, 5),
            "treatment": t,
            "outcome": np.round(y, 5),
        }
    )


def _make_limited_overlap_df(n: int = 300, seed: int = 8810) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    z1 = rng.normal(0.0, 1.0, size=n)
    z2 = rng.normal(0.0, 1.0, size=n)
    prob = np.clip(1.0 / (1.0 + np.exp(-(4.5 * z1 + 1.5 * z2))), 0.005, 0.995)
    t = rng.binomial(1, prob, size=n)
    y = 10.0 + 0.5 * t + 2.5 * (z1**2) - 1.0 * z2 + rng.normal(0.0, 0.9, size=n)
    return pd.DataFrame(
        {
            "z1": np.round(z1, 5),
            "z2": np.round(z2, 5),
            "treatment": t,
            "outcome": np.round(y, 5),
        }
    )


def _build_full_upstream_artifacts(
    client: TestClient,
    df: pd.DataFrame,
    *,
    filename: str = "phase10_clean.csv",
    domain: str = "healthcare",
    estimator: str = "linear_adjustment",
) -> dict[str, Any]:
    """Run Stages 1-11 cleanly on controlled synthetic data to produce real upstream artifacts."""
    ds_id = _upload_csv(client, filename, df, domain=domain)

    # Stage 4/5: Discovery DAG
    disc = client.post(
        "/api/v1/causal-discovery/run",
        json={
            "dataset_id": ds_id,
            "algorithm": "pc",
            "selected_variables": ["z1", "z2", "treatment", "outcome"],
            "alpha": 0.05,
            "domain_knowledge": {
                "required_edges": [
                    {"source": "z1", "target": "z2"},
                    {"source": "z1", "target": "treatment"},
                    {"source": "z1", "target": "outcome"},
                    {"source": "z2", "target": "treatment"},
                    {"source": "z2", "target": "outcome"},
                    {"source": "treatment", "target": "outcome"},
                ],
                "forbidden_edges": [
                    {"source": "outcome", "target": "treatment"},
                    {"source": "outcome", "target": "z1"},
                    {"source": "outcome", "target": "z2"},
                    {"source": "treatment", "target": "z1"},
                    {"source": "treatment", "target": "z2"},
                    {"source": "z2", "target": "z1"},
                ],
            },
            "random_seed": 42,
        },
    )
    assert disc.status_code == 201, disc.text
    graph_id = disc.json()["candidate_graph"]["graph_id"]

    # Stage 6: Identification
    ident = client.post(
        "/api/v1/causal-identification/run",
        json={
            "dataset_id": ds_id,
            "graph_id": graph_id,
            "treatment": "treatment",
            "outcome": "outcome",
            "method": "backdoor",
        },
    )
    assert ident.status_code == 201, ident.text
    ident_id = ident.json()["identification_id"]

    # Stage 7: Estimation
    est = client.post(
        "/api/v1/causal-estimation/run",
        json={
            "identification_id": ident_id,
            "estimator": estimator,
            "bootstrap_replicates": 25,
            "strict_positivity_refusal": False,
            "random_seed": 42,
        },
    )
    assert est.status_code == 201, est.text
    est_id = est.json()["estimation_id"]

    # Stage 8: Fit SCM & Run two do-interventions (dose=1.0 vs dose=2.0)
    scm = client.post(
        "/api/v1/counterfactual/scm/fit",
        json={
            "dataset_id": ds_id,
            "graph_id": graph_id,
            "identification_id": ident_id,
            "research_mode_acknowledged": True,
            "random_seed": 42,
        },
    )
    assert scm.status_code == 201, scm.text
    scm_id = scm.json()["scm_id"]

    int1 = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": scm_id,
            "interventions": {"treatment": 1.0},
            "target_outcome": "outcome",
            "scenario_name": "Standard Treatment",
            "allow_extrapolation": True,
            "random_seed": 42,
        },
    )
    assert int1.status_code == 201, int1.text

    int2 = client.post(
        "/api/v1/counterfactual/interventions/run",
        json={
            "scm_id": scm_id,
            "interventions": {"treatment": 0.5},
            "target_outcome": "outcome",
            "scenario_name": "Low-Intensity Treatment",
            "allow_extrapolation": True,
            "random_seed": 42,
        },
    )
    assert int2.status_code == 201, int2.text

    # Stage 9: Causal effect explanation
    exp = client.post(
        "/api/v1/explainability/causal/effect",
        json={"estimation_id": est_id},
    )
    assert exp.status_code == 201, exp.text

    # Stage 10: Causal reliability
    rel = client.post(
        "/api/v1/reliability/causal/evaluate",
        json={"estimation_id": est_id},
    )
    assert rel.status_code == 201, rel.text

    # Stage 11: Evidence & robustness check
    ev = client.post(
        "/api/v1/evidence/refutation/random-common-cause",
        json={"estimation_id": est_id, "n_simulations": 4, "random_seed": 42},
    )
    assert ev.status_code == 201, ev.text

    return {
        "dataset_id": ds_id,
        "graph_id": graph_id,
        "identification_id": ident_id,
        "estimation_id": est_id,
        "scm_id": scm_id,
        "intervention_std_id": int1.json()["run_id"],
        "intervention_low_id": int2.json()["run_id"],
        "explainability_id": exp.json()["explanation_id"],
        "reliability_id": rel.json()["reliability_id"],
        "evidence_id": ev.json()["evidence_id"],
        "reliability_status": rel.json()["overall_status"],
    }


def test_abstention_engine_deterministic_precedence_all_eight_statuses() -> None:
    """Verify all 8 Stage 13 abstention statuses and that critical failures can never be cancelled."""

    def _g(gid: str, cat: GateCategory, status: str, blocks: bool) -> DecisionGateEvaluation:
        return DecisionGateEvaluation(
            gate_id=gid,
            gate_category=cat,
            trigger_condition="test",
            threshold="test",
            observed_value="test",
            severity="critical" if blocks else ("warning" if status == "warning" else "info"),
            evaluation_status=status,  # type: ignore[arg-type]
            blocks_recommendation=blocks,
            explanation=f"Gate {gid} -> {status}",
        )

    st, perm, _, _ = AbstentionEngine.resolve_status(
        [_g("gate_identification_sufficiency", GateCategory.IDENTIFICATION, "passed", False)]
    )
    assert st == AbstentionStatus.RECOMMENDATION_PERMITTED and perm is True

    st, perm, _, _ = AbstentionEngine.resolve_status(
        [
            _g("gate_identification_sufficiency", GateCategory.IDENTIFICATION, "passed", False),
            _g("gate_evidence_sensitivity", GateCategory.EVIDENCE, "warning", False),
        ]
    )
    assert st == AbstentionStatus.RECOMMENDATION_PERMITTED_WITH_CAVEATS and perm is True

    st, perm, _, _ = AbstentionEngine.resolve_status(
        [
            _g("gate_identification_sufficiency", GateCategory.IDENTIFICATION, "failed", True),
            _g("gate_decision_feasibility", GateCategory.DECISION, "passed", False),
        ]
    )
    assert st == AbstentionStatus.ABSTAIN_INSUFFICIENT_IDENTIFICATION and perm is False

    st, perm, _, _ = AbstentionEngine.resolve_status(
        [
            _g("gate_identification_sufficiency", GateCategory.IDENTIFICATION, "passed", False),
            _g("gate_reliability_critical_failure", GateCategory.RELIABILITY, "failed", True),
        ]
    )
    assert st == AbstentionStatus.ABSTAIN_RELIABILITY_FAILURE and perm is False

    st, perm, _, _ = AbstentionEngine.resolve_status(
        [
            _g("gate_identification_sufficiency", GateCategory.IDENTIFICATION, "passed", False),
            _g("gate_evidence_contradiction", GateCategory.EVIDENCE, "failed", True),
        ]
    )
    assert st == AbstentionStatus.ABSTAIN_EVIDENCE_FAILURE and perm is False

    st, perm, _, _ = AbstentionEngine.resolve_status(
        [_g("gate_decision_feasibility", GateCategory.DECISION, "failed", True)]
    )
    assert st == AbstentionStatus.ABSTAIN_INFEASIBLE_CONSTRAINTS and perm is False

    st, perm, _, _ = AbstentionEngine.resolve_status(
        [_g("gate_decision_safety_harm_applicability", GateCategory.DECISION, "failed", True)]
    )
    assert st == AbstentionStatus.ABSTAIN_UNSAFE_DECISION and perm is False

    st, perm, _, _ = AbstentionEngine.resolve_status(
        [_g("gate_missing_decision_information", GateCategory.DECISION, "failed", True)]
    )
    assert st == AbstentionStatus.ABSTAIN_MISSING_INFORMATION and perm is False


def test_stage12_decision_comparison_mcda_weight_sensitivity_and_infeasible_optimization(client: TestClient) -> None:
    # Methods & Gates catalogs
    assert len(client.get("/api/v1/decisions/methods").json()) == 7
    assert len(client.get("/api/v1/abstention/gates").json()) == 8

    ctx = _build_full_upstream_artifacts(client, _make_clean_df())

    # Experiment 1 & 2: Compare 2 interventions vs baseline + MCDA weight sensitivity
    base_payload = {
        "name": "Synthetic Treatment Dosage Decision",
        "domain_type": "healthcare",
        "target_population": "Adult synthetic cohort",
        "target_outcome": "outcome",
        "desired_direction": "maximize",
        "decision_horizon": "12 months",
        "dataset_id": ctx["dataset_id"],
        "graph_id": ctx["graph_id"],
        "scm_id": ctx["scm_id"],
        "identification_id": ctx["identification_id"],
        "reliability_id": ctx["reliability_id"],
        "evidence_id": ctx["evidence_id"],
        "explainability_id": ctx["explainability_id"],
        "options": [
            {
                "option_id": "opt_baseline",
                "name": "No Intervention (Baseline)",
                "is_baseline": True,
                "baseline_outcome_reference": 10.0,
                "direct_cost": 0.0,
                "cost_source": "measured",
                "expected_harm": 0.0,
                "safety_score": 1.0,
                "feasibility_score": 1.0,
                "equity_score": 0.8,
                "operational_complexity_score": 0.1,
            },
            {
                "option_id": "opt_low",
                "name": "Low-Intensity Treatment",
                "intervention_variable": "treatment",
                "intervention_value": 0.5,
                "counterfactual_run_id": ctx["intervention_low_id"],
                "direct_cost": 100.0,
                "cost_source": "user_supplied_estimate",
                "expected_harm": 0.05,
                "safety_score": 0.9,
                "feasibility_score": 0.95,
                "equity_score": 0.9,
                "operational_complexity_score": 0.25,
            },
            {
                "option_id": "opt_std",
                "name": "Standard Treatment",
                "intervention_variable": "treatment",
                "intervention_value": 1.0,
                "estimation_id": ctx["estimation_id"],
                "counterfactual_run_id": ctx["intervention_std_id"],
                "direct_cost": 600.0,
                "cost_source": "measured",
                "expected_harm": 0.15,
                "safety_score": 0.7,
                "feasibility_score": 0.8,
                "equity_score": 0.65,
                "operational_complexity_score": 0.6,
            },
        ],
        "utility": {
            "utility_type": "mcda",
            "benefit_weight": 1.0,
            "cost_weight": 0.001,
            "monetary_value_per_outcome_unit": 400.0,
            "mcda_weights": {
                "expected_benefit": 0.80,
                "financial_cost": 0.10,
                "safety": 0.10,
            },
            "weight_justification": "Benefit-prioritizing stakeholder preference.",
        },
        "optimization_objective": "maximize_mcda_score",
    }

    dec_ben = client.post("/api/v1/decisions/evaluate", json=base_payload)
    assert dec_ben.status_code == 201, dec_ben.text
    d1 = dec_ben.json()
    assert d1["preferred_option_id"] == "opt_std"
    assert d1["mcda_summary"]["mcda_executed"] is True
    assert len(d1["weight_sensitivity"]) >= 3
    assert Path(d1["storage_path"]).exists()

    # Flip explicit weights to cost & safety -> ranking changes cleanly!
    cost_payload = {
        **base_payload,
        "utility": {
            **base_payload["utility"],
            "mcda_weights": {
                "expected_benefit": 0.10,
                "financial_cost": 0.55,
                "safety": 0.35,
            },
            "weight_justification": "Budget & safety constrained preference.",
        },
    }
    dec_cost = client.post("/api/v1/decisions/compare", json=cost_payload)
    assert dec_cost.status_code == 201, dec_cost.text
    d2 = dec_cost.json()
    assert d2["preferred_option_id"] != "opt_std"

    # Infeasible optimization under strict budget + min benefit refuses HTTP 422 on /optimize
    infeas_payload = {
        **base_payload,
        "constraints": {"max_budget": 10.0, "min_practical_benefit": 5.0},
        "optimization_objective": "maximize_expected_utility",
    }
    opt_refused = client.post("/api/v1/decisions/optimize", json=infeas_payload)
    assert opt_refused.status_code == 422
    assert opt_refused.json()["error_code"] == "DECISION_REFUSED"

    # Domain prohibited intervention ('race' in healthcare) flagged in validation & marked infeasible
    prohibited_payload = {
        **base_payload,
        "options": [
            base_payload["options"][0],
            {**base_payload["options"][2], "option_id": "opt_bad", "intervention_variable": "race"},
        ],
    }
    val_proh = client.post("/api/v1/decisions/validate", json=prohibited_payload).json()
    assert val_proh["eligible"] is False
    assert len(val_proh["domain_constraint_flags"]) >= 1

    # Unsupported categorical outcome rejected HTTP 400
    cat_resp = client.post(
        "/api/v1/decisions/evaluate",
        json={**base_payload, "outcome_type": "categorical"},
    )
    assert cat_resp.status_code == 400


def test_stage13_abstention_blocks_stage14_on_reliability_failure_and_missing_costs(client: TestClient) -> None:
    # 1. Severe limited-overlap dataset -> Stage 10 unreliable -> Stage 13 ABSTAINS -> Stage 14 BLOCKED (422)
    bad_ctx = _build_full_upstream_artifacts(
        client,
        _make_limited_overlap_df(),
        filename="phase10_overlap_fail.csv",
        estimator="iptw",
    )
    dec_bad = client.post(
        "/api/v1/decisions/evaluate",
        json={
            "name": "Overlap Failure Decision",
            "domain_type": "finance",
            "target_population": "Credit applicants",
            "target_outcome": "outcome",
            "identification_id": bad_ctx["identification_id"],
            "reliability_id": bad_ctx["reliability_id"],
            "evidence_id": bad_ctx["evidence_id"],
            "options": [
                {"option_id": "base", "name": "Baseline", "is_baseline": True},
                {"option_id": "act", "name": "Intervention", "estimation_id": bad_ctx["estimation_id"]},
            ],
        },
    ).json()

    abs_bad = client.post(
        "/api/v1/abstention/evaluate",
        json={"decision_id": dec_bad["decision_id"]},
    )
    assert abs_bad.status_code == 201, abs_bad.text
    ab = abs_bad.json()
    assert ab["recommendation_permitted"] is False
    assert ab["status"] == "abstain_reliability_failure"
    assert len(ab["evidence_requests"]) >= 1

    # Attempting to bypass Stage 13 into Stage 14 MUST return HTTP 422 RECOMMENDATION_BLOCKED_BY_ABSTENTION
    rec_blocked = client.post(
        "/api/v1/recommendations/generate",
        json={"decision_id": dec_bad["decision_id"], "abstention_id": ab["abstention_id"]},
    )
    assert rec_blocked.status_code == 422
    assert rec_blocked.json()["error_code"] == "RECOMMENDATION_BLOCKED_BY_ABSTENTION"

    # 2. Missing required costs -> abstain_missing_information with structured evidence request
    clean_ctx = _build_full_upstream_artifacts(client, _make_clean_df(), filename="phase10_missing_cost.csv")
    dec_nocost = client.post(
        "/api/v1/decisions/evaluate",
        json={
            "name": "Missing Cost Decision",
            "domain_type": "business",
            "target_population": "Customers",
            "target_outcome": "outcome",
            "identification_id": clean_ctx["identification_id"],
            "utility": {"utility_type": "cost_benefit", "require_explicit_costs": True},
            "options": [
                {"option_id": "base", "name": "Baseline", "is_baseline": True},
                {"option_id": "act", "name": "Offer", "estimation_id": clean_ctx["estimation_id"]},
            ],
        },
    ).json()
    abs_miss = client.post(
        "/api/v1/abstention/evaluate",
        json={"decision_id": dec_nocost["decision_id"]},
    ).json()
    assert abs_miss["status"] == "abstain_missing_information"
    assert abs_miss["recommendation_permitted"] is False
    ev_reqs = client.get(f"/api/v1/abstention/results/{abs_miss['abstention_id']}/evidence-requests").json()
    assert any("cost" in r["missing_evidence"].lower() for r in ev_reqs)


def test_full_15_stage_pipeline_recommendation_feedback_monitoring_and_reassessment(client: TestClient) -> None:
    """Full synthetic workflow across Stages 1-15 verifying provenance, Stage 14 explanation,
    immutable human feedback, Stage 10 shift monitoring, reassessment, and Stage 15 -> Stage 2 trigger."""
    ctx = _build_full_upstream_artifacts(client, _make_clean_df(seed=202610, shift=0.0), filename="phase10_ref.csv")
    shifted_ds_id = _upload_csv(
        client,
        "phase10_shifted.csv",
        _make_clean_df(seed=99910, shift=2.5),
        domain="healthcare",
    )

    # Stage 12: Evaluate decision
    dec = client.post(
        "/api/v1/decisions/evaluate",
        json={
            "name": "Full Pipeline Clinical Intervention Decision",
            "domain_type": "healthcare",
            "target_population": "Synthetic adult study cohort",
            "target_outcome": "outcome",
            "desired_direction": "maximize",
            "dataset_id": ctx["dataset_id"],
            "graph_id": ctx["graph_id"],
            "scm_id": ctx["scm_id"],
            "identification_id": ctx["identification_id"],
            "reliability_id": ctx["reliability_id"],
            "evidence_id": ctx["evidence_id"],
            "explainability_id": ctx["explainability_id"],
            "utility": {
                "utility_type": "weighted",
                "benefit_weight": 1.0,
                "cost_weight": 0.001,
                "monetary_value_per_outcome_unit": 500.0,
                "weight_justification": "Explicit synthetic research weights.",
            },
            "options": [
                {
                    "option_id": "baseline",
                    "name": "Status Quo",
                    "is_baseline": True,
                    "baseline_outcome_reference": 10.0,
                    "direct_cost": 0.0,
                    "cost_source": "measured",
                },
                {
                    "option_id": "treat_std",
                    "name": "Standard Treatment",
                    "intervention_variable": "treatment",
                    "intervention_value": 1.0,
                    "estimation_id": ctx["estimation_id"],
                    "counterfactual_run_id": ctx["intervention_std_id"],
                    "direct_cost": 200.0,
                    "cost_source": "measured",
                    "expected_harm": 0.05,
                },
            ],
        },
    ).json()

    # Stage 13: Abstention evaluation -> permitted (with candidate-graph caveats)
    abs_rec = client.post(
        "/api/v1/abstention/evaluate",
        json={"decision_id": dec["decision_id"]},
    ).json()
    assert abs_rec["recommendation_permitted"] is True
    assert abs_rec["status"] in ("recommendation_permitted", "recommendation_permitted_with_caveats")

    # Stage 14: Validate & Generate Explainable Recommendation
    val_rec = client.post(
        "/api/v1/recommendations/validate",
        json={"decision_id": dec["decision_id"], "abstention_id": abs_rec["abstention_id"]},
    ).json()
    assert val_rec["permitted"] is True

    rec_resp = client.post(
        "/api/v1/recommendations/generate",
        json={
            "decision_id": dec["decision_id"],
            "abstention_id": abs_rec["abstention_id"],
            "explainability_id": ctx["explainability_id"],
        },
    )
    assert rec_resp.status_code == 201, rec_resp.text
    rec = rec_resp.json()
    assert rec["selected_option_id"] == "treat_std"
    assert rec["human_review_required"] is True
    assert Path(rec["storage_path"]).exists()
    original_rec_disk_before = Path(rec["storage_path"]).read_text(encoding="utf-8")

    # Verify 10-point explanation & exact upstream evidence links
    expl = client.get(f"/api/v1/recommendations/results/{rec['recommendation_id']}/explanation").json()
    linked_ids = {l["artifact_id"] for l in expl["evidence_links"]}
    assert ctx["identification_id"] in linked_ids
    assert ctx["estimation_id"] in linked_ids
    assert ctx["reliability_id"] in linked_ids
    assert ctx["evidence_id"] in linked_ids
    assert dec["decision_id"] in linked_ids
    assert abs_rec["abstention_id"] in linked_ids

    # Stage 15: Human Feedback (accept, reject, modify) — original recommendation MUST stay immutable!
    fb_mod = client.post(
        "/api/v1/monitoring/feedback",
        json={
            "recommendation_id": rec["recommendation_id"],
            "reviewer_id": "dr_reviewer_01",
            "human_decision": "modified",
            "modified_action": "Phased rollout with clinician oversight",
            "implementation_status": "in_progress",
            "feedback_category": "operational_constraint",
            "written_rationale": "Phased rollout preferred due to clinic capacity.",
        },
    )
    assert fb_mod.status_code == 201, fb_mod.text
    assert fb_mod.json()["original_recommendation_preserved"] is True

    # Stage 15: Record post-decision observed outcome with large deviation
    out_resp = client.post(
        "/api/v1/monitoring/outcomes",
        json={
            "recommendation_id": rec["recommendation_id"],
            "observed_outcome_mean": 8.0,
            "observed_sample_size": 120,
            "implementation_rate": 0.45,
            "missingness_rate": 0.14,
            "evaluation_dataset_id": shifted_ds_id,
        },
    )
    assert out_resp.status_code == 201, out_resp.text

    # Stage 15: Run monitoring with Stage 10 distribution-shift check -> alerts + reassessment + Stage 15->2 signal
    mon_resp = client.post(
        "/api/v1/monitoring/monitor",
        json={
            "recommendation_id": rec["recommendation_id"],
            "reference_dataset_id": ctx["dataset_id"],
            "evaluation_dataset_id": shifted_ds_id,
            "outcome_deviation_alert_threshold": 0.5,
            "auto_create_reassessment_on_alert": True,
        },
    )
    assert mon_resp.status_code == 201, mon_resp.text
    mon = mon_resp.json()
    assert len(mon["alerts_generated"]) >= 2
    assert mon["distribution_shift_reliability_id"] is not None
    assert mon["reassessment_event"] is not None
    assert mon["reassessment_event"]["previous_recommendation_marked_outdated"] is True
    assert mon["reassessment_event"]["automatic_retraining_performed"] is False
    assert mon["stage2_feedback_signal"] is not None
    assert mon["stage2_feedback_signal"]["source_stage"] == 15
    assert mon["stage2_feedback_signal"]["target_stage"] == 2
    assert mon["stage2_feedback_signal"]["mutates_raw_data"] is False

    # Original recommendation file on disk is byte-for-byte unchanged!
    assert Path(rec["storage_path"]).read_text(encoding="utf-8") == original_rec_disk_before

    # Recommendation list flags is_outdated=True via Stage 15 overlay
    recs_list = client.get("/api/v1/recommendations/results").json()
    rec_row = next(r for r in recs_list if r["recommendation_id"] == rec["recommendation_id"])
    assert rec_row["is_outdated"] is True

    # Complete Decision Audit Trail spanning Stages 12-15
    audit = client.get(f"/api/v1/monitoring/decisions/{dec['decision_id']}/audit").json()
    assert audit["decision_id"] == dec["decision_id"]
    assert len(audit["abstention_records"]) == 1
    assert len(audit["recommendation_records"]) == 1
    assert rec["recommendation_id"] in audit["outdated_recommendation_ids"]
    assert len(audit["human_feedback_records"]) == 1
    assert len(audit["observed_outcome_records"]) == 1
    assert len(audit["alerts"]) >= 2
    assert len(audit["reassessment_events"]) == 1
    assert len(audit["stage2_feedback_signals"]) == 1

    # Persisted JSON readable on disk
    assert json.loads(Path(mon["storage_path"]).read_text(encoding="utf-8"))["event_id"] == mon["event_id"]
