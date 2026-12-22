"""Causal Query Manager for Stage 6: resolves dataset and candidate graph references."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from cif.core.exceptions import ResourceNotFoundError
from cif.schemas.causal_discovery import CandidateCausalGraph
from cif.schemas.causal_identification import CausalQuery
from cif.schemas.dataset import DatasetMetadata

if TYPE_CHECKING:
    from cif.causal_discovery.service import CausalDiscoveryService


class CausalQueryManager:
    """Normalizes causal queries and resolves referenced candidate causal graphs."""

    def __init__(self) -> None:
        self._query_history: list[CausalQuery] = []

    def resolve_graph(
        self,
        query: CausalQuery,
        discovery_service: CausalDiscoveryService | None = None,
    ) -> CandidateCausalGraph:
        if query.inline_graph is not None:
            return query.inline_graph
        if query.graph_id and discovery_service is not None:
            return discovery_service.get_graph(query.graph_id)
        raise ResourceNotFoundError("CandidateCausalGraph", query.graph_id or "none")

    def normalize_query(self, query: CausalQuery) -> CausalQuery:
        cleaned_instruments = list(dict.fromkeys(v.strip() for v in query.candidate_instruments if v.strip()))
        cleaned_unobserved = list(dict.fromkeys(v.strip() for v in query.unobserved_confounders if v.strip()))
        cleaned_limitations = [m.strip() for m in query.measurement_limitations if m.strip()]
        normalized = query.model_copy(
            update={
                "treatment": query.treatment.strip(),
                "outcome": query.outcome.strip(),
                "candidate_instruments": cleaned_instruments,
                "unobserved_confounders": cleaned_unobserved,
                "measurement_limitations": cleaned_limitations,
            }
        )
        return normalized

    def record_query(self, query: CausalQuery) -> None:
        self._query_history.append(query)

    def list_queries(self) -> list[CausalQuery]:
        return list(self._query_history)

    @staticmethod
    def summarize_variable_support(df: pd.DataFrame, column: str, dataset_meta: DatasetMetadata) -> dict[str, object]:
        if column not in df.columns:
            return {"present_in_dataset": False}
        series = df[column]
        non_null = series.dropna()
        feature_meta = next((f for f in dataset_meta.features if f.name == column), None)
        unique_count = int(non_null.nunique())
        is_numeric = bool(pd.api.types.is_numeric_dtype(series))
        is_binary = unique_count == 2 and is_numeric
        summary: dict[str, object] = {
            "present_in_dataset": True,
            "dtype": str(series.dtype),
            "declared_data_type": feature_meta.data_type.value if feature_meta else None,
            "declared_role": feature_meta.role.value if feature_meta else "unassigned",
            "non_null_count": int(len(non_null)),
            "missing_count": int(series.isna().sum()),
            "unique_values": unique_count,
            "is_numeric": is_numeric,
            "is_binary_numeric": is_binary,
        }
        if is_binary:
            vals = sorted(float(v) for v in non_null.unique())
            summary["binary_values"] = vals
        return summary
