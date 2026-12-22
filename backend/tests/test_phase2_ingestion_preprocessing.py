"""Phase 2 tests: CSV/Excel/JSON ingestion, quality engine, feature profiling, preprocessing, and provenance."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from cif.core.config import CIFSettings
from cif.core.registry import create_default_registry
from cif.main import create_app


def _sample_csv_bytes() -> bytes:
    csv_text = (
        "patient_id,treatment_flag,outcome_score,baseline_bmi,region,constant_flag,mixed_lab\n"
        "p01,1,82.5,24.1,north,active,10.5\n"
        "p02,0,70.0,,south,active,12.0\n"
        "p03,1,91.0,28.4,north,active,invalid_val\n"
        "p03,1,91.0,28.4,north,active,invalid_val\n"
        "p04,0,65.2,22.0,west,active,9.8\n"
        "p05,1,,26.5,,active,11.2\n"
    )
    return csv_text.encode("utf-8")


def _sample_excel_bytes() -> bytes:
    df = pd.DataFrame(
        {
            "student_id": ["s1", "s2", "s3", "s4"],
            "tutoring": [1, 0, 1, 0],
            "exam_score": [88.0, 74.5, 92.0, None],
            "prior_gpa": [3.4, 2.9, 3.6, 2.8],
            "campus": ["east", "west", "east", "north"],
        }
    )
    buf = io.BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")
    return buf.getvalue()


def _sample_json_bytes() -> bytes:
    records = [
        {"account_id": "a1", "rate_cut": 1, "defaulted": 0, "dti": 0.32, "segment": "prime"},
        {"account_id": "a2", "rate_cut": 0, "defaulted": 1, "dti": 0.48, "segment": "subprime"},
        {"account_id": "a3", "rate_cut": 1, "defaulted": 0, "dti": None, "segment": "prime"},
    ]
    return json.dumps(records).encode("utf-8")


def test_csv_upload_metadata_provenance_and_preview(client: TestClient) -> None:
    raw_bytes = _sample_csv_bytes()
    expected_sha = hashlib.sha256(raw_bytes).hexdigest()

    upload_resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("clinical_cohort.csv", raw_bytes, "text/csv")},
        data={
            "domain_type": "healthcare",
            "dataset_name": "Clinical Cohort Raw",
            "missing_data_policy": "flag_and_preserve",
            "treatment_column": "treatment_flag",
            "outcome_column": "outcome_score",
            "confounder_columns": "baseline_bmi,region",
        },
    )
    assert upload_resp.status_code == 201
    uploaded = upload_resp.json()
    dataset_id = uploaded["dataset_id"]

    assert uploaded["file_format"] == "csv"
    assert uploaded["file_size_bytes"] == len(raw_bytes)
    assert uploaded["sha256_checksum"] == expected_sha
    assert uploaded["record_state"] == "observed_raw"
    assert uploaded["provenance"]["config_hash"] == expected_sha
    assert uploaded["metadata"]["record_count"] == 6

    roles = {f["name"]: f["role"] for f in uploaded["metadata"]["features"]}
    assert roles["treatment_flag"] == "treatment"
    assert roles["outcome_score"] == "outcome"
    assert roles["baseline_bmi"] == "confounder"
    assert roles["region"] == "confounder"

    # Extended metadata endpoint
    meta_resp = client.get(f"/api/v1/datasets/{dataset_id}/metadata")
    assert meta_resp.status_code == 200
    meta = meta_resp.json()
    assert meta["has_tabular_data"] is True
    assert meta["sha256_checksum"] == expected_sha

    # Preview endpoint preserves nulls without fabricating values
    prev_resp = client.get(f"/api/v1/datasets/{dataset_id}/preview?limit=3&offset=0")
    assert prev_resp.status_code == 200
    preview = prev_resp.json()
    assert preview["total_rows"] == 6
    assert preview["total_columns"] == 7
    assert len(preview["rows"]) == 3
    assert preview["rows"][1]["baseline_bmi"] is None
    assert preview["record_state"] == "observed_raw"


def test_excel_and_json_ingestion(client: TestClient) -> None:
    xlsx_resp = client.post(
        "/api/v1/datasets/upload",
        files={
            "file": (
                "education_study.xlsx",
                _sample_excel_bytes(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
        data={
            "domain_type": "education",
            "treatment_column": "tutoring",
            "outcome_column": "exam_score",
            "confounder_columns": "prior_gpa",
        },
    )
    assert xlsx_resp.status_code == 201
    assert xlsx_resp.json()["file_format"] == "xlsx"
    assert xlsx_resp.json()["metadata"]["record_count"] == 4

    json_resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("credit_policy.json", _sample_json_bytes(), "application/json")},
        data={
            "domain_type": "finance",
            "treatment_column": "rate_cut",
            "outcome_column": "defaulted",
            "confounder_columns": "dti",
        },
    )
    assert json_resp.status_code == 201
    assert json_resp.json()["file_format"] == "json"
    assert json_resp.json()["metadata"]["record_count"] == 3


def test_invalid_file_format_and_size_validation(tmp_path: Path) -> None:
    settings = CIFSettings.from_yaml_and_env()
    # Configure tiny 50-byte upload limit to test size enforcement deterministically
    registry = create_default_registry(
        raw_storage_dir=tmp_path / "raw",
        processed_storage_dir=tmp_path / "processed",
        max_upload_size_bytes=50,
    )
    small_client = TestClient(create_app(settings=settings, registry=registry))

    bad_ext = small_client.post(
        "/api/v1/datasets/upload",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
        data={"domain_type": "business"},
    )
    assert bad_ext.status_code == 400
    assert bad_ext.json()["error_code"] == "UNSUPPORTED_FILE_FORMAT"

    empty_file = small_client.post(
        "/api/v1/datasets/upload",
        files={"file": ("empty.csv", b"", "text/csv")},
        data={"domain_type": "business"},
    )
    assert empty_file.status_code == 400
    assert empty_file.json()["error_code"] == "FILE_SIZE_LIMIT_ERROR"

    oversized = small_client.post(
        "/api/v1/datasets/upload",
        files={"file": ("big.csv", b"a,b\n" + b"1,2\n" * 30, "text/csv")},
        data={"domain_type": "business"},
    )
    assert oversized.status_code == 413
    assert oversized.json()["error_code"] == "FILE_SIZE_LIMIT_ERROR"


def test_data_quality_engine_missing_duplicates_constants_invalid_types_and_profiling(
    client: TestClient,
) -> None:
    upload_resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("clinical_cohort.csv", _sample_csv_bytes(), "text/csv")},
        data={
            "domain_type": "healthcare",
            "treatment_column": "treatment_flag",
            "outcome_column": "outcome_score",
            "confounder_columns": "baseline_bmi,region",
        },
    )
    dataset_id = upload_resp.json()["dataset_id"]

    qual_resp = client.get(f"/api/v1/datasets/{dataset_id}/quality")
    assert qual_resp.status_code == 200
    report = qual_resp.json()

    assert report["raw_data_modified"] is False
    assert report["record_state"] == "observed_raw"
    assert report["row_count"] == 6
    assert report["column_count"] == 7
    # 3 missing cells: baseline_bmi (row 2), outcome_score (row 6), region (row 6)
    assert report["total_missing_cells"] == 3
    # 1 exact duplicate row (p03 duplicated)
    assert report["duplicate_row_count"] == 1
    assert "constant_flag" in report["constant_columns"]
    # mixed_lab has 2 'invalid_val' strings among numeric entries
    assert report["invalid_type_columns"].get("mixed_lab") == 2

    profiles = {p["name"]: p for p in report["feature_profiles"]}
    assert profiles["baseline_bmi"]["numeric_stats"] is not None
    assert profiles["baseline_bmi"]["numeric_stats"]["mean"] is not None
    assert profiles["baseline_bmi"]["missing_count"] == 1
    assert profiles["region"]["categorical_stats"] is not None
    assert profiles["region"]["categorical_stats"]["unique_count"] == 3
    assert profiles["mixed_lab"]["invalid_type_count"] == 2
    assert "invalid_val" in profiles["mixed_lab"]["invalid_examples"]


def test_preprocessing_config_execution_audit_trail_and_raw_immutability(
    client: TestClient,
) -> None:
    raw_bytes = _sample_csv_bytes()
    upload_resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("clinical_cohort.csv", raw_bytes, "text/csv")},
        data={
            "domain_type": "healthcare",
            "treatment_column": "treatment_flag",
            "outcome_column": "outcome_score",
            "confounder_columns": "baseline_bmi,region",
        },
    )
    uploaded = upload_resp.json()
    dataset_id = uploaded["dataset_id"]
    raw_storage_path = Path(uploaded["raw_storage_path"])

    config_payload = {
        "duplicates": {"strategy": "drop_exact_duplicates"},
        "feature_selection": {
            "exclude_columns": ["mixed_lab"],
            "drop_constant_columns": True,
            "preserve_causal_roles": True,
        },
        "missing_values": {
            "strategy": "median_impute_explicit",
            "columns": ["baseline_bmi"],
            "add_missing_indicators": True,
        },
        "scaling": {
            "strategy": "standard_zscore",
            "columns": ["baseline_bmi"],
        },
        "encoding": {
            "strategy": "one_hot",
            "columns": ["region"],
            "drop_first": False,
        },
        "notes": "Phase 2 auditable preprocessing verification run.",
    }

    save_cfg = client.put(f"/api/v1/datasets/{dataset_id}/preprocessing/config", json=config_payload)
    assert save_cfg.status_code == 200
    saved_hash = save_cfg.json()["config_hash"]

    get_cfg = client.get(f"/api/v1/datasets/{dataset_id}/preprocessing/config")
    assert get_cfg.status_code == 200
    assert get_cfg.json()["config_hash"] == saved_hash

    run_resp = client.post(f"/api/v1/datasets/{dataset_id}/preprocess")
    assert run_resp.status_code == 201
    result = run_resp.json()

    assert result["record_state"] == "transformed_processed"
    assert result["raw_dataset_preserved"] is True
    assert result["rows_before"] == 6
    assert result["rows_after"] == 5  # 1 duplicate removed
    assert "constant_flag" not in result["output_columns"]
    assert "mixed_lab" not in result["output_columns"]
    assert "baseline_bmi__is_missing" in result["output_columns"]
    assert any(c.startswith("region__") for c in result["output_columns"])

    # Causal role declarations remain intact and tracked through encoding
    assert result["preserved_causal_roles"]["treatment"] == ["treatment_flag"]
    assert result["preserved_causal_roles"]["outcome"] == ["outcome_score"]
    assert "baseline_bmi" in result["preserved_causal_roles"]["confounder"]
    assert any(c.startswith("region__") for c in result["preserved_causal_roles"]["confounder"])

    # Every preprocessing step recorded its parameters & deltas
    steps = {s["step_name"]: s for s in result["steps_audit"]}
    assert steps["duplicates"]["parameters"]["rows_removed"] == 1
    assert "baseline_bmi" in steps["missing_values"]["parameters"]["column_imputations"]
    assert "baseline_bmi" in steps["scaling"]["parameters"]["fitted_scalers"]
    assert "region" in steps["encoding"]["parameters"]["encodings"]

    # Transformed output file persisted separately from raw file
    assert Path(result["output_storage_path"]).exists()
    assert raw_storage_path.read_bytes() == raw_bytes

    # Raw preview still has 6 rows & original null value (observed raw untouched!)
    raw_preview = client.get(f"/api/v1/datasets/{dataset_id}/preview?version=raw").json()
    assert raw_preview["total_rows"] == 6
    assert raw_preview["record_state"] == "observed_raw"
    assert raw_preview["rows"][1]["baseline_bmi"] is None

    # Processed preview has 5 rows and transformed record_state
    proc_id = result["processed_dataset_id"]
    proc_preview = client.get(f"/api/v1/datasets/{dataset_id}/preview?version={proc_id}").json()
    assert proc_preview["total_rows"] == 5
    assert proc_preview["record_state"] == "transformed_processed"

    processed_list = client.get(f"/api/v1/datasets/{dataset_id}/processed").json()
    assert len(processed_list) == 1
    assert processed_list[0]["processed_dataset_id"] == proc_id


def test_unsupported_preprocessing_operations_and_causal_role_protection(client: TestClient) -> None:
    upload_resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("clinical_cohort.csv", _sample_csv_bytes(), "text/csv")},
        data={
            "domain_type": "healthcare",
            "treatment_column": "treatment_flag",
            "outcome_column": "outcome_score",
            "confounder_columns": "baseline_bmi",
        },
    )
    dataset_id = upload_resp.json()["dataset_id"]

    # Attempting to exclude declared treatment column with preserve_causal_roles=True fails explicitly
    drop_treatment_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/preprocess",
        json={
            "feature_selection": {
                "exclude_columns": ["treatment_flag"],
                "preserve_causal_roles": True,
            }
        },
    )
    assert drop_treatment_resp.status_code == 400
    assert drop_treatment_resp.json()["error_code"] == "UNSUPPORTED_PREPROCESSING_OPERATION"

    # Attempting numerical scaling on categorical column fails explicitly
    bad_scale_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/preprocess",
        json={
            "scaling": {
                "strategy": "standard_zscore",
                "columns": ["region"],
            }
        },
    )
    assert bad_scale_resp.status_code == 400
    assert bad_scale_resp.json()["error_code"] == "UNSUPPORTED_PREPROCESSING_OPERATION"

    # Attempting mean imputation on categorical column fails explicitly
    bad_impute_resp = client.post(
        f"/api/v1/datasets/{dataset_id}/preprocess",
        json={
            "missing_values": {
                "strategy": "mean_impute_explicit",
                "columns": ["region"],
            }
        },
    )
    assert bad_impute_resp.status_code == 400
    assert bad_impute_resp.json()["error_code"] == "UNSUPPORTED_PREPROCESSING_OPERATION"
