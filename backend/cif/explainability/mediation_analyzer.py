"""Causal Mediation & Direct/Indirect Pathway Decomposition Analyzer (Stage 9).

Explicitly distinguishes:
- Descriptive candidate-pathway decomposition (when sequential ignorability or identification is absent,
  or multiple interdependent mediators create non-unique decompositions)
- Causally identified linear mediation under declared sequential ignorability & Stage 8 linear ANM assumptions
"""

from __future__ import annotations

from typing import Any

from cif.explainability.pathway_analyzer import CausalPathwayAnalyzer
from cif.schemas.causal_identification import IdentificationResultRecord
from cif.schemas.counterfactual import SCMModelRecord
from cif.schemas.explainability import CausalPathwayItem


class MediationAnalyzer:
    """Computes direct, mediator-specific indirect, and total effects with strict mediation guards."""

    def __init__(self, pathway_analyzer: CausalPathwayAnalyzer | None = None) -> None:
        self._pathways = pathway_analyzer or CausalPathwayAnalyzer()

    def analyze(
        self,
        scm: SCMModelRecord,
        treatment: str,
        outcome: str,
        *,
        requested_mediators: list[str] | None = None,
        identification: IdentificationResultRecord | None = None,
        assume_sequential_ignorability: bool = False,
    ) -> tuple[list[CausalPathwayItem], dict[str, Any], list[str]]:
        pathways, total_eff, direct_eff, indirect_eff = self._pathways.decompose_scm_pathways(
            scm, treatment, outcome
        )

        # Identify candidate mediators appearing as interior nodes on directed T -> ... -> Y paths
        all_interior_mediators = sorted(
            {node for p in pathways if p.pathway_type == "indirect_mediated" for node in p.nodes[1:-1]}
        )
        mediators_to_report = requested_mediators if requested_mediators is not None else all_interior_mediators

        warnings: list[str] = []
        mediator_contributions: dict[str, dict[str, Any]] = {}
        multi_mediator_overlap = False

        for med in mediators_to_report:
            med_paths = [
                p for p in pathways if p.pathway_type == "indirect_mediated" and med in p.nodes[1:-1]
            ]
            if not med_paths:
                warnings.append(
                    f"Declared mediator '{med}' does NOT lie on any directed path from '{treatment}' to '{outcome}' "
                    "in the SCM; downstream position alone does not make a variable a mediator."
                )
            contrib = sum(p.path_contribution or 0.0 for p in med_paths)
            mediator_contributions[med] = {
                "indirect_contribution": round(contrib, 6),
                "path_count": len(med_paths),
                "paths": [p.path_display for p in med_paths],
            }

        # Check whether multiple mediators share paths (serial mediation -> decomposition is non-unique)
        for p in pathways:
            if p.pathway_type == "indirect_mediated" and len(p.nodes) > 3:
                multi_mediator_overlap = True
                break

        if multi_mediator_overlap:
            warnings.append(
                "Multiple serial mediators appear along the same directed pathway (e.g., T -> M1 -> M2 -> Y). "
                "Per-mediator indirect sums overlap and do NOT yield a unique additive decomposition."
            )

        # Strict check for causally identified mediation vs descriptive candidate-pathway decomposition
        id_ok = identification is not None and identification.is_identifiable
        is_causally_identified_mediation = (
            assume_sequential_ignorability
            and id_ok
            and not scm.research_mode_unverified
            and not multi_mediator_overlap
        )

        if not assume_sequential_ignorability:
            warnings.append(
                "Sequential ignorability was NOT declared (assume_sequential_ignorability=False). "
                "Reporting descriptive candidate-pathway decomposition rather than causally identified mediation."
            )
        if not id_ok:
            warnings.append(
                "No verified Stage 6 identification linked; mediation decomposition is descriptive under SCM assumptions only."
            )

        prop_mediated = (
            round(indirect_eff / total_eff, 4)
            if abs(total_eff) > 1e-9 and (direct_eff * indirect_eff >= 0)
            else None
        )
        if prop_mediated is None and abs(total_eff) > 1e-9 and direct_eff * indirect_eff < 0:
            warnings.append(
                "Inconsistent mediation (suppression): direct and indirect effects have opposite signs; "
                "proportion mediated is omitted as mathematically misleading."
            )

        breakdown = {
            "mediation_classification": (
                "causally_identified_under_sequential_ignorability"
                if is_causally_identified_mediation
                else "descriptive_candidate_pathway_decomposition"
            ),
            "sequential_ignorability_declared": assume_sequential_ignorability,
            "stage6_identification_linked": id_ok,
            "treatment": treatment,
            "outcome": outcome,
            "total_effect_linear_scm": total_eff,
            "direct_effect_linear_scm": direct_eff,
            "total_indirect_effect_linear_scm": indirect_eff,
            "proportion_mediated": prop_mediated,
            "mediators_analyzed": mediators_to_report,
            "mediator_contributions": mediator_contributions,
            "multi_mediator_non_unique_decomposition": multi_mediator_overlap,
        }
        return pathways, breakdown, warnings
