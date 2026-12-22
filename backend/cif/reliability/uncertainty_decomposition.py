"""7-Component Separated Uncertainty Decomposition Builder (Stage 10, Sections 3 & 12).

Strictly separates:
1. Statistical uncertainty
2. Model uncertainty
3. Data uncertainty
4. Identification uncertainty
5. Structural uncertainty
6. Methodological uncertainty
7. Distribution-shift uncertainty

Never adds unlike uncertainty components together; marks unevaluated components explicitly unavailable.
"""

from __future__ import annotations

from cif.schemas.reliability import (
    UncertaintyComponentEntry,
    UncertaintyComponentType,
    UncertaintyDecompositionReport,
)


class UncertaintyDecompositionBuilder:
    """Builds complete, strictly separated 7-component uncertainty reports."""

    @staticmethod
    def build(
        overrides: dict[UncertaintyComponentType, UncertaintyComponentEntry] | None = None,
    ) -> UncertaintyDecompositionReport:
        overrides = overrides or {}
        components: list[UncertaintyComponentEntry] = []
        for comp_type in UncertaintyComponentType:
            if comp_type in overrides:
                components.append(overrides[comp_type])
            else:
                components.append(
                    UncertaintyComponentEntry(
                        component=comp_type,
                        evaluated=False,
                        available=False,
                        quantified_or_qualitative="unavailable",
                        method_used=None,
                        available_evidence="Not evaluated in this reliability request.",
                        result_summary=f"{comp_type.value.replace('_', ' ').title()} uncertainty was not evaluated (unavailable).",
                        numeric_estimate=None,
                        limitations=[
                            "Missing evaluation is reported explicitly as unavailable and must NEVER be treated as zero uncertainty."
                        ],
                    )
                )
        return UncertaintyDecompositionReport(components=components)
