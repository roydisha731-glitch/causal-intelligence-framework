"""Stage 13 Abstain / Request More Evidence Service orchestrator."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from cif.abstention.abstention_engine import AbstentionEngine
from cif.abstention.diagnostics import AbstentionDiagnosticsBuilder
from cif.abstention.evidence_request import EvidenceRequestGenerator
from cif.abstention.evidence_sufficiency import EvidenceSufficiencyEvaluator
from cif.abstention.provenance import AbstentionProvenanceBuilder
from cif.abstention.registry import AbstentionGateRegistry
from cif.abstention.reliability_gates import ReliabilityGateEvaluator
from cif.abstention.result_manager import AbstentionResultManager
from cif.abstention.risk_gates import RiskGateEvaluator
from cif.abstention.validator import AbstentionValidator
from cif.causal_estimation.service import CausalEffectEstimationService
from cif.causal_identification.service import CausalIdentificationService
from cif.core.logging import get_logger
from cif.decision_engine.service import DecisionIntelligenceService
from cif.evidence_check.service import EvidenceCheckService
from cif.reliability.service import ReliabilityService
from cif.schemas.abstention import (
    AbstentionEvaluationRequest,
    AbstentionResultRecord,
    AbstentionStatus,
    AbstentionSummary,
    DecisionGateDescriptor,
    EvidenceRequestItem,
)
from cif.schemas.common import EpistemicStatus

logger = get_logger("abstention")


class AbstentionService:
    """Evaluates Stage 13 safety gates, resolves abstention status, and generates structured evidence requests."""

    def __init__(self, storage_dir: Path) -> None:
        self.storage_dir = storage_dir
        self.registry = AbstentionGateRegistry()
        self.result_manager = AbstentionResultManager(storage_dir)

    def list_gates(self) -> list[DecisionGateDescriptor]:
        return self.registry.list_gates()

    def evaluate(
        self,
        request: AbstentionEvaluationRequest,
        *,
        decision_service: DecisionIntelligenceService,
        identification_service: CausalIdentificationService,
        estimation_service: CausalEffectEstimationService,
        reliability_service: ReliabilityService,
        evidence_service: EvidenceCheckService,
    ) -> AbstentionResultRecord:
        t0 = time.perf_counter()
        AbstentionValidator.validate_request(request)

        decision = decision_service.get_result(request.decision_id) if request.decision_id else None

        # Auto-resolve upstream IDs linked on the Stage 12 decision if not explicitly overridden
        ident_id = request.identification_id or (decision.identification_id if decision else None)
        rel_id = request.reliability_id or (decision.reliability_id if decision else None)
        ev_id = request.evidence_id or (decision.evidence_id if decision else None)
        est_ids = list(
            dict.fromkeys(
                [
                    *request.estimation_ids,
                    *(decision.estimation_ids if decision else []),
                ]
            )
        )

        identification = identification_service.get_result(ident_id) if ident_id else None
        reliability = reliability_service.get_result(rel_id) if rel_id else None
        evidence = evidence_service.get_result(ev_id) if ev_id else None
        estimations = [estimation_service.get_result(eid) for eid in est_ids]

        missing_artifacts: list[str] = []
        if identification is None:
            missing_artifacts.append("stage6_identification")
        if reliability is None:
            missing_artifacts.append("stage10_reliability")
        if evidence is None:
            missing_artifacts.append("stage11_evidence")
        if decision is None:
            missing_artifacts.append("stage12_decision")

        gates = [
            EvidenceSufficiencyEvaluator.evaluate_identification_gate(identification, request.thresholds),
            *ReliabilityGateEvaluator.evaluate(reliability, estimations, request.thresholds),
            *EvidenceSufficiencyEvaluator.evaluate_evidence_gates(evidence, request.thresholds),
            *RiskGateEvaluator.evaluate(decision, request.thresholds),
        ]

        status, permitted, blocking_reasons, caveats = AbstentionEngine.resolve_status(gates)
        ev_requests = EvidenceRequestGenerator.generate(gates)
        diag = AbstentionDiagnosticsBuilder.build(gates, missing_artifacts)

        epistemic = (
            EpistemicStatus.ABSTAINED
            if not permitted
            else (
                EpistemicStatus.CAUSAL_IDENTIFIED
                if identification and identification.is_identifiable
                else EpistemicStatus.CAUSAL_HYPOTHESIZED
            )
        )

        if permitted:
            summary = (
                f"Stage 13 safety gates resolved to '{status.value}' ({diag.passed_gates_count} passed, "
                f"{diag.warning_gates_count} caveats, 0 blocking). Stage 14 recommendation generation permitted."
            )
        else:
            summary = (
                f"Stage 13 ABSTAINED with status '{status.value}' ({diag.blocking_gates_count} blocking gate(s)); "
                f"Stage 14 recommendation generation is strictly BLOCKED. Generated {len(ev_requests)} evidence request(s)."
            )

        abstention_id = f"abs-{uuid.uuid4().hex[:8]}"
        resolved_ids = {
            "decision_id": decision.decision_id if decision else None,
            "identification_id": ident_id,
            "estimation_ids": est_ids,
            "reliability_id": rel_id,
            "evidence_id": ev_id,
        }
        record = AbstentionResultRecord(
            abstention_id=abstention_id,
            status=status,
            recommendation_permitted=permitted,
            precedence_rule=AbstentionEngine.PRECEDENCE_RULE,
            epistemic_status=epistemic,
            summary=summary,
            decision_id=decision.decision_id if decision else None,
            identification_id=ident_id,
            estimation_ids=est_ids,
            reliability_id=rel_id,
            evidence_id=ev_id,
            gate_evaluations=gates,
            blocking_reasons=blocking_reasons,
            caveats=caveats,
            evidence_requests=ev_requests,
            diagnostics=diag,
            thresholds_used=request.thresholds.model_dump(mode="json"),
            provenance=AbstentionProvenanceBuilder.build(request, resolved_ids),
            library_versions=AbstentionProvenanceBuilder.library_versions(),
            execution_duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
        persisted = self.result_manager.save(record)
        logger.info("Stage 13 abstention evaluated", extra={"module_id": "abstention"})
        return persisted

    def get_result(self, abstention_id: str) -> AbstentionResultRecord:
        return self.result_manager.get(abstention_id)

    def get_evidence_requests(self, abstention_id: str) -> list[EvidenceRequestItem]:
        return self.get_result(abstention_id).evidence_requests

    def list_results(self) -> list[AbstentionSummary]:
        return [
            AbstentionSummary(
                abstention_id=r.abstention_id,
                decision_id=r.decision_id,
                status=r.status,
                recommendation_permitted=r.recommendation_permitted,
                blocking_gates_count=r.diagnostics.blocking_gates_count,
                evidence_requests_count=len(r.evidence_requests),
                summary=r.summary,
                evaluated_at=r.evaluated_at,
            )
            for r in self.result_manager.list_all()
        ]

    def list_by_decision(self, decision_id: str) -> list[AbstentionResultRecord]:
        return [r for r in self.result_manager.list_all() if r.decision_id == decision_id]
