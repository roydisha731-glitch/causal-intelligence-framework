# Data Directory

This directory manages domain datasets and schema descriptors for the **Causal Intelligence Framework (CIF)**.

## Subdirectories
- `raw/` — Immutable raw source datasets (never modified in place; ignored by Git).
- `processed/` — Reproducibly preprocessed datasets linked to explicit preprocessing configuration hashes (ignored by Git).
- `schemas/` — Version-controlled JSON/YAML `DatasetMetadata` declarations.

## Data Integrity Policy
1. **No Silent Imputation**: Missing or malformed values are never silently replaced. Every missingness handling choice must be declared via `MissingDataPolicy` and logged in provenance records.
2. **Provenance Preservation**: Every dataset artifact must declare its source URI, schema hash, domain identification, and collection assumptions.
3. **No Fabricated Data**: Phase 1 does not ship synthetic placeholder metrics or fabricated experimental datasets.
