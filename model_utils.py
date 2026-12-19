"""Utilitas inferensi, pembersihan data, pemetaan risiko, dan deteksi data drift.

Digunakan oleh aplikasi web Streamlit (produksi / Streamlit Community Cloud).
Mandiri penuh tanpa ketergantungan path eksternal.
"""

from __future__ import annotations

import io
import json
from typing import Any

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "multiple_deliveries",
    "Vehicle_condition",
]
CATEGORICAL_FEATURES = [
    "Weatherconditions",
    "Road_traffic_density",
    "Type_of_order",
    "Type_of_vehicle",
    "Festival",
    "City",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "Status_Pengiriman"
POSITIVE_LABEL = "Terlambat"
NEGATIVE_LABEL = "Tepat Waktu"

VALID_CATEGORIES: dict[str, list[str]] = {
    "Weatherconditions": ["Cloudy", "Fog", "Sandstorms", "Stormy", "Sunny", "Windy"],
    "Road_traffic_density": ["Low", "Medium", "High", "Jam"],
    "Type_of_order": ["Buffet", "Drinks", "Meal", "Snack"],
    "Type_of_vehicle": ["electric_scooter", "motorcycle", "scooter"],
    "Festival": ["No", "Yes"],
    "City": ["Metropolitian", "Semi-Urban", "Urban"],
}
VALID_VEHICLE_CONDITIONS = {0, 1, 2}
NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "Delivery_person_Age": (18.0, 65.0),
    "Delivery_person_Ratings": (1.0, 5.0),
    "multiple_deliveries": (0.0, 10.0),
}

# Hasil eksekusi aktual Workflow 1 & 2 di Altair AI Studio (seed=2026, max_depth=10)
ALTAIR_BENCHMARK: dict[str, Any] = {
    "workflow_eval": "01_modeling_evaluation.rmp",
    "workflow_scoring": "02_deployment_scoring.rmp",
    "model_name": "Decision Tree (information_gain, depth=10)",
    "test_rows": 8273,
    "accuracy": 0.9017,
    "precision": 0.8815,
    "recall": 0.7844,
    "f1_score": 0.8301,
    "tp": 1986,
    "tn": 5474,
    "fp": 267,
    "fn": 546,
    "batch_scored_rows": 10291,
    "batch_rejected_rows": 1108,
    "batch_predicted_late": 2870,
    "batch_predicted_late_pct": 27.89,
    "batch_predicted_on_time": 7421,
    "batch_predicted_on_time_pct": 72.11,
    "risk_counts": {"Rendah": 7067, "Sedang": 921, "Tinggi": 2303},
}


def read_uploaded_csv(file_obj: Any) -> pd.DataFrame:
    """Membaca file CSV unggahan pengguna (mendukung UTF-8/latin-1 dan pemisah ',' atau ';')."""
    raw_bytes = file_obj.getvalue()
    text: str | None = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError("Encoding file CSV tidak dapat dibaca. Gunakan UTF-8 atau Latin-1.")

    first_line = text.splitlines()[0] if text.splitlines() else ""
    sep = ";" if first_line.count(";") > first_line.count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=sep)


def clean_new_orders(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Membersihkan data pesanan baru, mengaudit missing value, anomali, dan schema drift."""
    missing_cols = [c for c in ALL_FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(
            "Kolom fitur wajib tidak ditemukan pada file input: " + ", ".join(missing_cols)
        )

    work = df.copy()
    has_id = "ID" in work.columns
    keep_cols = (["ID"] if has_id else []) + ALL_FEATURES
    work = work[keep_cols].copy()

    for col in work.select_dtypes(include=["object", "string"]).columns:
        s = work[col].astype("string").str.strip()
        if col == "Weatherconditions":
            s = s.str.replace(r"^conditions\s*", "", regex=True).str.strip()
        s = s.replace({"NaN": pd.NA, "nan": pd.NA, "None": pd.NA, "": pd.NA})
        work[col] = s

    for col in NUMERIC_FEATURES:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    total_rows = int(len(work))
    missing_by_col = {col: int(work[col].isna().sum()) for col in ALL_FEATURES}
    is_missing = work[ALL_FEATURES].isna().any(axis=1)

    age_bad = work["Delivery_person_Age"].notna() & (
        (work["Delivery_person_Age"] < NUMERIC_BOUNDS["Delivery_person_Age"][0])
        | (work["Delivery_person_Age"] > NUMERIC_BOUNDS["Delivery_person_Age"][1])
    )
    rating_bad = work["Delivery_person_Ratings"].notna() & (
        (work["Delivery_person_Ratings"] < NUMERIC_BOUNDS["Delivery_person_Ratings"][0])
        | (work["Delivery_person_Ratings"] > NUMERIC_BOUNDS["Delivery_person_Ratings"][1])
    )
    mult_bad = work["multiple_deliveries"].notna() & (
        (work["multiple_deliveries"] < NUMERIC_BOUNDS["multiple_deliveries"][0])
        | (work["multiple_deliveries"] > NUMERIC_BOUNDS["multiple_deliveries"][1])
    )
    is_anomaly = age_bad | rating_bad | mult_bad

    unseen_values: dict[str, dict[str, int]] = {}
    vc_series = work["Vehicle_condition"].dropna()
    vc_unseen = vc_series[~vc_series.isin(VALID_VEHICLE_CONDITIONS)]
    if len(vc_unseen) > 0:
        counts = vc_unseen.value_counts().sort_index()
        unseen_values["Vehicle_condition"] = {
            str(int(k) if float(k).is_integer() else k): int(v) for k, v in counts.items()
        }

    for col in CATEGORICAL_FEATURES:
        valid_set = set(VALID_CATEGORIES[col])
        s = work[col].dropna()
        unk = s[~s.isin(valid_set)]
        if len(unk) > 0:
            unseen_values[col] = {str(k): int(v) for k, v in unk.value_counts().items()}

    reject_mask = is_missing | is_anomaly
    rejected_df = work[reject_mask].copy()
    if len(rejected_df) > 0:
        reasons = []
        for idx in rejected_df.index:
            r = []
            if is_missing.loc[idx]:
                miss_cols = [c for c in ALL_FEATURES if pd.isna(work.loc[idx, c])]
                r.append("Missing: " + ", ".join(miss_cols))
            if age_bad.loc[idx]:
                r.append(f"Usia di luar batas ({work.loc[idx, 'Delivery_person_Age']})")
            if rating_bad.loc[idx]:
                r.append(f"Rating di luar batas ({work.loc[idx, 'Delivery_person_Ratings']})")
            if mult_bad.loc[idx]:
                r.append(f"multiple_deliveries tidak valid ({work.loc[idx, 'multiple_deliveries']})")
            reasons.append("; ".join(r))
        rejected_df["Alasan_Ditolak"] = reasons

    valid_df = work[~reject_mask].copy()
    for col in CATEGORICAL_FEATURES:
        valid_df[col] = valid_df[col].astype(str)
    for col in NUMERIC_FEATURES:
        valid_df[col] = valid_df[col].astype(float)

    drift_notes = pd.Series("", index=valid_df.index, dtype="object")
    vc_flag = ~valid_df["Vehicle_condition"].isin(VALID_VEHICLE_CONDITIONS)
    if vc_flag.any():
        vc_labels = valid_df.loc[vc_flag, "Vehicle_condition"].apply(
            lambda x: f"Vehicle_condition={int(x) if float(x).is_integer() else x}"
        )
        drift_notes.loc[vc_flag] = vc_labels
    for col in CATEGORICAL_FEATURES:
        valid_set = set(VALID_CATEGORIES[col])
        c_flag = ~valid_df[col].isin(valid_set)
        if c_flag.any():
            c_labels = valid_df.loc[c_flag, col].apply(lambda x: f"{col}={x}")
            existing = drift_notes.loc[c_flag]
            drift_notes.loc[c_flag] = np.where(existing == "", c_labels, existing + "; " + c_labels)
    valid_df["Catatan_Drift"] = np.where(drift_notes == "", "OK", "Nilai baru: " + drift_notes)

    audit: dict[str, Any] = {
        "total_rows": total_rows,
        "valid_rows": int(len(valid_df)),
        "rejected_rows": int(len(rejected_df)),
        "missing_rows": int(is_missing.sum()),
        "anomaly_rows": int(is_anomaly.sum()),
        "missing_by_col": missing_by_col,
        "missing_rate_pct": round((int(is_missing.sum()) / total_rows * 100.0) if total_rows else 0.0, 2),
        "unseen_values": unseen_values,
        "unseen_row_count": int((valid_df["Catatan_Drift"] != "OK").sum()),
    }
    return valid_df.reset_index(drop=True), rejected_df.reset_index(drop=True), audit


def classify_risk(prob_late: float) -> tuple[str, str, str]:
    """Mengelompokkan probabilitas keterlambatan menjadi tingkat risiko & rekomendasi."""
    if prob_late < 0.35:
        return (
            "Rendah",
            "Dispatcher: Alokasi kurir reguler & ETA standar.",
            "Restoran: Proses sesuai antrean normal.",
        )
    if prob_late < 0.65:
        return (
            "Sedang",
            "Dispatcher: Pantau progres kurir, hindari penambahan batching, beri buffer ETA +5–10 menit.",
            "Restoran: Jaga waktu persiapan agar tidak menahan kurir.",
        )
    return (
        "Tinggi",
        "Dispatcher: Prioritaskan kurir rating tinggi/kendaraan prima, batasi multiple deliveries (≤ 1), sesuaikan ETA proaktif ke pelanggan.",
        "Restoran: Prioritaskan antrean dapur agar pesanan siap sebelum kurir tiba.",
    )


def identify_risk_factors(row: dict[str, Any]) -> list[str]:
    """Mengidentifikasi faktor operasional pemicu risiko keterlambatan pada 1 pesanan."""
    factors: list[str] = []
    if str(row.get("Festival")) == "Yes":
        factors.append("Hari Festival (historis keterlambatan 100%)")
    try:
        md = float(row.get("multiple_deliveries", 0))
        if md >= 2:
            factors.append(f"Pengantaran ganda tinggi ({int(md)} pesanan tambahan)")
        elif md == 1:
            factors.append("Pengantaran ganda (1 pesanan tambahan)")
    except (TypeError, ValueError):
        pass
    traffic = str(row.get("Road_traffic_density"))
    if traffic == "Jam":
        factors.append("Lalu lintas macet total (Jam)")
    elif traffic == "High":
        factors.append("Lalu lintas padat (High)")
    weather = str(row.get("Weatherconditions"))
    if weather in {"Fog", "Cloudy"}:
        factors.append(f"Cuaca berisiko ({weather})")
    try:
        vc = float(row.get("Vehicle_condition", 2))
        if vc == 0:
            factors.append("Kondisi kendaraan rendah (skor 0)")
        elif vc not in VALID_VEHICLE_CONDITIONS:
            factors.append(f"Skor kendaraan baru di luar data latih ({int(vc) if vc.is_integer() else vc})")
    except (TypeError, ValueError):
        pass
    try:
        rating = float(row.get("Delivery_person_Ratings", 5.0))
        if rating < 4.5:
            factors.append(f"Rating kurir relatif rendah ({rating:.1f})")
    except (TypeError, ValueError):
        pass
    city = str(row.get("City"))
    if city == "Semi-Urban":
        factors.append("Wilayah Semi-Urban (sampel latih kecil, historis keterlambatan tinggi)")
    try:
        age = float(row.get("Delivery_person_Age", 25))
        if age >= 32:
            factors.append(f"Usia kurir ≥ 32 tahun ({int(age)} thn)")
    except (TypeError, ValueError):
        pass
    if str(row.get("Type_of_vehicle")) not in VALID_CATEGORIES["Type_of_vehicle"]:
        factors.append(f"Jenis kendaraan baru di luar data latih ({row.get('Type_of_vehicle')})")
    return factors


def compute_drift_report(
    baseline: dict[str, Any], new_df: pd.DataFrame, audit: dict[str, Any]
) -> dict[str, Any]:
    """Membandingkan distribusi data baru vs baseline data latih bersih."""
    numeric_rows: list[dict[str, Any]] = []
    for col in NUMERIC_FEATURES:
        b = baseline["numeric"][col]
        new_mean = float(new_df[col].astype(float).mean())
        new_std = float(new_df[col].astype(float).std(ddof=0))
        diff = new_mean - b["mean"]
        z_shift = abs(diff) / b["std"] if b["std"] > 0 else 0.0
        has_unseen = col in audit.get("unseen_values", {})
        if has_unseen:
            status = "Perlu Tindakan"
        elif z_shift >= 0.25:
            status = "Waspada"
        else:
            status = "Aman"
        numeric_rows.append(
            {
                "Fitur": col,
                "Mean Latih": round(b["mean"], 3),
                "Mean Baru": round(new_mean, 3),
                "Selisih Mean": round(diff, 3),
                "Pergeseran (SD)": round(z_shift, 3),
                "Std Baru": round(new_std, 3),
                "Nilai Baru / Drift Skema": (
                    json.dumps(audit["unseen_values"][col], ensure_ascii=False) if has_unseen else "-"
                ),
                "Status": status,
            }
        )

    cat_rows: list[dict[str, Any]] = []
    cat_distributions: dict[str, dict[str, dict[str, float]]] = {}
    for col in CATEGORICAL_FEATURES:
        base_dist = baseline["categorical"][col]
        new_dist = new_df[col].astype(str).value_counts(normalize=True).to_dict()
        keys = sorted(set(base_dist) | set(new_dist))
        abs_diffs = [abs(float(new_dist.get(k, 0.0)) - float(base_dist.get(k, 0.0))) for k in keys]
        tvd = 0.5 * sum(abs_diffs)
        max_shift_pct = max(abs_diffs) * 100.0 if abs_diffs else 0.0
        has_unseen = col in audit.get("unseen_values", {})
        if has_unseen or tvd >= 0.10:
            status = "Perlu Tindakan"
        elif tvd >= 0.05:
            status = "Waspada"
        else:
            status = "Aman"
        cat_rows.append(
            {
                "Fitur": col,
                "TVD": round(tvd, 4),
                "Pergeseran Maks (%)": round(max_shift_pct, 2),
                "Kategori Baru": (
                    json.dumps(audit["unseen_values"][col], ensure_ascii=False) if has_unseen else "-"
                ),
                "Status": status,
            }
        )
        cat_distributions[col] = {
            k: {
                "Latih (%)": round(float(base_dist.get(k, 0.0)) * 100.0, 2),
                "Baru (%)": round(float(new_dist.get(k, 0.0)) * 100.0, 2),
            }
            for k in keys
        }

    miss_pct = float(audit.get("missing_rate_pct", 0.0))
    if miss_pct > 10.0:
        miss_status = "Perlu Tindakan"
    elif miss_pct > 5.0:
        miss_status = "Waspada"
    else:
        miss_status = "Aman"

    return {
        "missing_rate_pct": miss_pct,
        "missing_status": miss_status,
        "has_schema_drift": len(audit.get("unseen_values", {})) > 0,
        "unseen_values": audit.get("unseen_values", {}),
        "numeric_table": numeric_rows,
        "categorical_table": cat_rows,
        "categorical_distributions": cat_distributions,
    }


def score_orders(model: Any, valid_df: pd.DataFrame) -> pd.DataFrame:
    """Menjalankan inferensi model + pemetaan risiko & rekomendasi pada baris valid."""
    probs = model.predict_proba(valid_df[ALL_FEATURES])[:, 1]
    preds = model.predict(valid_df[ALL_FEATURES])

    out = valid_df.copy()
    out["Status_Prediksi"] = np.where(preds == 1, POSITIVE_LABEL, NEGATIVE_LABEL)
    out["Probabilitas_Terlambat"] = np.round(probs * 100.0, 2)

    risks, disp_recs, rest_recs = zip(*(classify_risk(float(p)) for p in probs))
    out["Tingkat_Risiko"] = list(risks)
    out["Rekomendasi_Dispatcher"] = list(disp_recs)
    out["Rekomendasi_Restoran"] = list(rest_recs)
    return out
