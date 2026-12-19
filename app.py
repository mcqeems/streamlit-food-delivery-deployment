"""Aplikasi Web Produksi Streamlit — Prediksi Keterlambatan Pengiriman Makanan Online.

Proyek Kelompok Penambangan Data (Pertemuan 14 — CRISP-DM Deployment):
- Mustaqim Nawahhudi Ma'arif (452024611037)
- M. Faridh Maulana (452024611065)

Selaras dengan alur & validasi model pada Altair AI Studio:
- 01_modeling_evaluation.rmp (Acc 90,17% | Prec 88,15% | Rec 78,44% | F1 83,01%)
- 02_deployment_scoring.rmp  (10.291 valid, 1.108 audit missing, 2.870 Terlambat)
- 03_model_simulator.rmp     (Simulasi interaktif what-if)
- 04_explain_predictions.rmp (Penjelasan kontribusi lokal fitur)
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from model_utils import (
    ALL_FEATURES,
    ALTAIR_BENCHMARK,
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    VALID_CATEGORIES,
    classify_risk,
    clean_new_orders,
    compute_drift_report,
    identify_risk_factors,
    read_uploaded_csv,
    score_orders,
)

BASE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = BASE_DIR / "artifacts" / "deployment_bundle.joblib"
DEFAULT_TEST_PATH = BASE_DIR / "data" / "test.csv"

st.set_page_config(
    page_title="Prediksi Keterlambatan Pengiriman",
    page_icon="🛵",
    layout="wide",
)


@st.cache_resource
def load_bundle() -> dict:
    return joblib.load(BUNDLE_PATH)


@st.cache_data
def load_default_test() -> pd.DataFrame:
    return pd.read_csv(DEFAULT_TEST_PATH)


def init_form_defaults() -> None:
    defaults = {
        "Delivery_person_Age": 28,
        "Delivery_person_Ratings": 4.6,
        "multiple_deliveries": 1,
        "Vehicle_condition": 1,
        "Weatherconditions": "Cloudy",
        "Road_traffic_density": "Medium",
        "Type_of_order": "Meal",
        "Type_of_vehicle": "motorcycle",
        "Festival": "No",
        "City": "Metropolitian",
    }
    for k, v in defaults.items():
        st.session_state.setdefault(f"inp_{k}", v)


def apply_preset(values: dict) -> None:
    for k, v in values.items():
        st.session_state[f"inp_{k}"] = v


def main() -> None:
    if not BUNDLE_PATH.exists():
        st.error(
            "Artefak model (`artifacts/deployment_bundle.joblib`) tidak ditemukan. "
            "Pastikan seluruh isi folder repositori telah terunggah dengan lengkap."
        )
        return

    try:
        bundle = load_bundle()
    except Exception as exc:
        st.error(f"Gagal memuat artefak model (`deployment_bundle.joblib`): {exc}")
        return

    model = bundle["deployed_model"]
    metrics_summary = bundle["metrics_summary"]
    deployed_metrics = metrics_summary["deployed_metrics"]
    baseline = bundle["baseline_stats"]

    init_form_defaults()

    # Sidebar — Identitas & Ringkasan Model
    with st.sidebar:
        st.title("Info Proyek")
        st.markdown(
            "**Prediksi Keterlambatan Pengiriman Makanan Online**\n\n"
            "Mata Kuliah: Penambangan Data (TI A2)\n"
            "- Mustaqim Nawahhudi Ma'arif (`452024611037`)\n"
            "- M. Faridh Maulana (`452024611065`)"
        )
        st.divider()
        st.subheader("Model Web Aktif")
        st.markdown(f"**{bundle['deployed_model_name']}**")
        st.caption(f"Kelas positif: `{POSITIVE_LABEL}` (> 30 menit)")
        c1, c2 = st.columns(2)
        c1.metric("Accuracy", f"{deployed_metrics['accuracy']*100:.2f}%")
        c2.metric("F1-Score", f"{deployed_metrics['f1_score']*100:.2f}%")
        c3, c4 = st.columns(2)
        c3.metric("Recall", f"{deployed_metrics['recall']*100:.2f}%")
        c4.metric("ROC-AUC", f"{deployed_metrics['roc_auc']:.4f}")
        st.divider()
        st.subheader("Benchmark Altair AI Studio")
        st.caption(
            f"`01_modeling_evaluation.rmp` (8.273 data uji):\n\n"
            f"- Accuracy: **{ALTAIR_BENCHMARK['accuracy']*100:.2f}%**\n"
            f"- Precision: **{ALTAIR_BENCHMARK['precision']*100:.2f}%**\n"
            f"- Recall: **{ALTAIR_BENCHMARK['recall']*100:.2f}%**\n"
            f"- F1-Score: **{ALTAIR_BENCHMARK['f1_score']*100:.2f}%**"
        )

    st.title("Dashboard Prediksi Keterlambatan Pengiriman Makanan Online")
    st.caption(
        "Deployment Web Streamlit (CRISP-DM Tahap 6) — Pendukung Keputusan "
        "Tim Operasional / Dispatcher & Mitra Restoran | Selaras dengan Altair AI Studio"
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Prediksi Pesanan Baru",
            "2. Batch Scoring & Mini-Dashboard",
            "3. Monitoring & Data Drift",
            "4. Evaluasi, Altair & Etika",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: SINGLE ORDER PREDICTION
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Simulasi Prediksi Pesanan Satuan")
        st.write("Masukkan 10 atribut operasional pesanan baru atau gunakan salah satu skenario preset.")

        pcol1, pcol2, pcol3 = st.columns([1.1, 1.5, 1.2])
        if pcol1.button("Pesanan Lancar", width="stretch"):
            apply_preset(
                {
                    "Delivery_person_Age": 23,
                    "Delivery_person_Ratings": 4.9,
                    "multiple_deliveries": 0,
                    "Vehicle_condition": 2,
                    "Weatherconditions": "Sunny",
                    "Road_traffic_density": "Low",
                    "Type_of_order": "Snack",
                    "Type_of_vehicle": "scooter",
                    "Festival": "No",
                    "City": "Urban",
                }
            )
        if pcol2.button("Baseline Model Simulator (Altair)", width="stretch"):
            apply_preset(
                {
                    "Delivery_person_Age": 30,
                    "Delivery_person_Ratings": 4.6,
                    "multiple_deliveries": 1,
                    "Vehicle_condition": 1,
                    "Weatherconditions": "Fog",
                    "Road_traffic_density": "Low",
                    "Type_of_order": "Snack",
                    "Type_of_vehicle": "motorcycle",
                    "Festival": "No",
                    "City": "Metropolitian",
                }
            )
        if pcol3.button("Pesanan Risiko Tinggi", width="stretch"):
            apply_preset(
                {
                    "Delivery_person_Age": 36,
                    "Delivery_person_Ratings": 4.1,
                    "multiple_deliveries": 2,
                    "Vehicle_condition": 0,
                    "Weatherconditions": "Fog",
                    "Road_traffic_density": "Jam",
                    "Type_of_order": "Meal",
                    "Type_of_vehicle": "motorcycle",
                    "Festival": "Yes",
                    "City": "Metropolitian",
                }
            )

        with st.form("single_order_form"):
            col_a, col_b = st.columns(2)
            with col_a:
                age = st.number_input(
                    "Usia Kurir (`Delivery_person_Age`)",
                    min_value=18,
                    max_value=60,
                    key="inp_Delivery_person_Age",
                )
                rating = st.slider(
                    "Rating Kurir (`Delivery_person_Ratings`)",
                    min_value=2.5,
                    max_value=5.0,
                    step=0.1,
                    key="inp_Delivery_person_Ratings",
                )
                multi = st.selectbox(
                    "Jumlah Pengantaran Bersamaan (`multiple_deliveries`)",
                    options=[0, 1, 2, 3],
                    key="inp_multiple_deliveries",
                )
                veh_cond = st.selectbox(
                    "Skor Kondisi Kendaraan (`Vehicle_condition`)",
                    options=[0, 1, 2],
                    help="0 = rendah/kurang baik, 1 = cukup, 2 = baik (nilai 3 terdeteksi sebagai schema drift di test.csv)",
                    key="inp_Vehicle_condition",
                )
                weather = st.selectbox(
                    "Kondisi Cuaca (`Weatherconditions`)",
                    options=VALID_CATEGORIES["Weatherconditions"],
                    key="inp_Weatherconditions",
                )
            with col_b:
                traffic = st.selectbox(
                    "Kepadatan Lalu Lintas (`Road_traffic_density`)",
                    options=VALID_CATEGORIES["Road_traffic_density"],
                    key="inp_Road_traffic_density",
                )
                order_type = st.selectbox(
                    "Jenis Pesanan (`Type_of_order`)",
                    options=VALID_CATEGORIES["Type_of_order"],
                    key="inp_Type_of_order",
                )
                vehicle_type = st.selectbox(
                    "Jenis Kendaraan (`Type_of_vehicle`)",
                    options=VALID_CATEGORIES["Type_of_vehicle"],
                    key="inp_Type_of_vehicle",
                )
                festival = st.selectbox(
                    "Hari Festival (`Festival`)",
                    options=VALID_CATEGORIES["Festival"],
                    key="inp_Festival",
                )
                city = st.selectbox(
                    "Kategori Kota (`City`)",
                    options=VALID_CATEGORIES["City"],
                    help="Ejaan 'Metropolitian' dipertahankan sesuai skema dataset asli Kaggle.",
                    key="inp_City",
                )

            submitted = st.form_submit_button("Prediksi Status Pengiriman", type="primary")

        row_dict = {
            "Delivery_person_Age": float(age),
            "Delivery_person_Ratings": float(rating),
            "multiple_deliveries": float(multi),
            "Vehicle_condition": float(veh_cond),
            "Weatherconditions": weather,
            "Road_traffic_density": traffic,
            "Type_of_order": order_type,
            "Type_of_vehicle": vehicle_type,
            "Festival": festival,
            "City": city,
        }
        if submitted or "last_prediction" not in st.session_state:
            input_df = pd.DataFrame([row_dict])[ALL_FEATURES]
            prob_late = float(model.predict_proba(input_df)[0, 1])
            pred_status = POSITIVE_LABEL if int(model.predict(input_df)[0]) == 1 else NEGATIVE_LABEL
            risk, disp_rec, rest_rec = classify_risk(prob_late)
            st.session_state["last_prediction"] = {
                "row": row_dict,
                "prob_late": prob_late,
                "status": pred_status,
                "risk": risk,
                "disp_rec": disp_rec,
                "rest_rec": rest_rec,
                "factors": identify_risk_factors(row_dict),
            }

        res = st.session_state["last_prediction"]
        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Status Prediksi", res["status"])
        m2.metric("Probabilitas Terlambat", f"{res['prob_late']*100:.2f}%")
        m3.metric("Tingkat Risiko", res["risk"])
        st.progress(min(max(res["prob_late"], 0.0), 1.0))

        rc1, rc2 = st.columns(2)
        with rc1:
            if res["risk"] == "Tinggi":
                st.error(f"**Rekomendasi {res['disp_rec']}**")
                st.warning(f"**Rekomendasi {res['rest_rec']}**")
            elif res["risk"] == "Sedang":
                st.warning(f"**Rekomendasi {res['disp_rec']}**\n\n**Rekomendasi {res['rest_rec']}**")
            else:
                st.success(f"**Rekomendasi {res['disp_rec']}**\n\n**Rekomendasi {res['rest_rec']}**")
        with rc2:
            st.markdown("**Faktor Pemicu yang Terdeteksi:**")
            if res["factors"]:
                for f in res["factors"]:
                    st.markdown(f"- {f}")
            else:
                st.markdown("- Tidak ada faktor risiko dominan terdeteksi pada pesanan ini.")

        st.info(
            "**Catatan Penggunaan Bertanggung Jawab:** Hasil prediksi merupakan bahan pendukung "
            "keputusan operasional (*human-in-the-loop*), bukan kebenaran mutlak maupun dasar sanksi otomatis bagi kurir."
        )

    # ------------------------------------------------------------------
    # TAB 2: BATCH SCORING & MINI-DASHBOARD
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Batch Scoring Data Baru & Mini-Dashboard Operasional")
        source_mode = st.radio(
            "Sumber dataset pesanan baru:",
            options=["Gunakan dataset uji bawaan (data/test.csv)", "Unggah file CSV baru"],
            horizontal=True,
        )

        raw_batch: pd.DataFrame | None = None
        if source_mode == "Gunakan dataset uji bawaan (data/test.csv)":
            if DEFAULT_TEST_PATH.exists():
                raw_batch = load_default_test()
            else:
                st.warning("File bawaan `data/test.csv` tidak ditemukan; silakan unggah CSV secara manual.")
        else:
            uploaded = st.file_uploader(
                "Unggah file CSV dengan 10 kolom fitur pesanan (pemisah `,` atau `;`)",
                type=["csv"],
            )
            if uploaded is not None:
                try:
                    raw_batch = read_uploaded_csv(uploaded)
                except ValueError as exc:
                    st.error(str(exc))

        if raw_batch is not None:
            try:
                valid_df, rejected_df, audit = clean_new_orders(raw_batch)
            except ValueError as exc:
                st.error(str(exc))
            else:
                if len(valid_df) == 0:
                    st.warning("Tidak ada baris valid yang dapat diprediksi setelah pembersihan data.")
                    st.dataframe(rejected_df, width="stretch")
                else:
                    scored_df = score_orders(model, valid_df)
                    late_count = int((scored_df["Status_Prediksi"] == POSITIVE_LABEL).sum())
                    high_count = int((scored_df["Tingkat_Risiko"] == "Tinggi").sum())

                    k1, k2, k3, k4, k5 = st.columns(5)
                    k1.metric("Total Pesanan", f"{audit['total_rows']:,}")
                    k2.metric("Valid Diprediksi", f"{audit['valid_rows']:,}")
                    k3.metric("Perlu Audit / Ditolak", f"{audit['rejected_rows']:,}")
                    k4.metric("Diprediksi Terlambat", f"{late_count:,}", f"{late_count/len(scored_df)*100:.1f}%")
                    k5.metric("Risiko Tinggi", f"{high_count:,}", f"{high_count/len(scored_df)*100:.1f}%")

                    st.markdown("#### Distribusi Tingkat Prediksi Keterlambatan (%)")
                    g1, g2, g3 = st.columns(3)
                    for col_ui, grp_col, title in [
                        (g1, "Road_traffic_density", "Per Kepadatan Lalu Lintas"),
                        (g2, "Weatherconditions", "Per Kondisi Cuaca"),
                        (g3, "City", "Per Kategori Wilayah Kota"),
                    ]:
                        rate = (
                            scored_df.groupby(grp_col)["Status_Prediksi"]
                            .apply(lambda s: round(float((s == POSITIVE_LABEL).mean() * 100.0), 2))
                            .sort_values(ascending=False)
                        )
                        with col_ui:
                            st.markdown(f"**{title}**")
                            st.bar_chart(rate)

                    st.download_button(
                        label="Unduh Hasil Prediksi CSV",
                        data=scored_df.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_prediksi_batch.csv",
                        mime="text/csv",
                    )

                    with st.expander(f"Pratinjau Hasil Prediksi ({len(scored_df):,} baris — tampil 100 teratas)"):
                        st.dataframe(scored_df.head(100), width="stretch")

                    if len(rejected_df) > 0:
                        with st.expander(
                            f"Data Ditolak / Perlu Audit Kualitas ({len(rejected_df):,} baris — tampil 100 teratas)"
                        ):
                            st.dataframe(rejected_df.head(100), width="stretch")

                    st.session_state["active_batch_valid"] = valid_df
                    st.session_state["active_batch_audit"] = audit

    # ------------------------------------------------------------------
    # TAB 3: MONITORING & DATA DRIFT
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Monitoring Pasca-Deployment & Deteksi Data Drift")
        mon_valid: pd.DataFrame | None = None
        mon_audit: dict | None = None
        if "active_batch_valid" in st.session_state and "active_batch_audit" in st.session_state:
            mon_valid = st.session_state["active_batch_valid"]
            mon_audit = st.session_state["active_batch_audit"]
        elif DEFAULT_TEST_PATH.exists():
            mon_valid, _, mon_audit = clean_new_orders(load_default_test())

        if mon_valid is None or mon_audit is None:
            st.info("Unggah dataset baru pada Tab 2 untuk menjalankan audit drift.")
        else:
            drift = compute_drift_report(baseline, mon_valid, mon_audit)

            d1, d2, d3 = st.columns(3)
            d1.metric("Tingkat Missing Value Input", f"{drift['missing_rate_pct']:.2f}%", drift["missing_status"])
            d2.metric("Baris Valid dgn Nilai Baru", f"{mon_audit['unseen_row_count']:,}")
            d3.metric(
                "Status Schema Drift (Input Mentah)",
                "Terdeteksi" if drift["has_schema_drift"] else "Aman",
                "Perlu Tindakan" if drift["has_schema_drift"] else "Aman",
            )

            if drift["has_schema_drift"]:
                extra_note = (
                    " (seluruhnya berada pada baris yang ditolak karena *missing value*/anomali sehingga tidak lolos ke inferensi)"
                    if mon_audit["unseen_row_count"] == 0
                    else ""
                )
                st.warning(
                    "Ditemukan kategori/nilai domain baru pada data operasional mentah yang belum ada pada data latih bersih "
                    f"(`food_delivery_clean.csv`): **{drift['unseen_values']}**{extra_note}. "
                    "Tinjau pemetaan kategori dan jadwalkan pembaruan dataset latih (*retraining*)."
                )

            st.markdown("#### Pergeseran Distribusi Fitur Numerik")
            st.dataframe(pd.DataFrame(drift["numeric_table"]), width="stretch", hide_index=True)

            st.markdown("#### Pergeseran Distribusi Fitur Kategorikal (Total Variation Distance)")
            st.dataframe(pd.DataFrame(drift["categorical_table"]), width="stretch", hide_index=True)

            pick_col = st.selectbox(
                "Visualisasi perbandingan distribusi (Data Latih vs Data Baru):",
                options=list(drift["categorical_distributions"].keys()),
            )
            comp_df = pd.DataFrame(drift["categorical_distributions"][pick_col]).T
            st.bar_chart(comp_df)

            st.markdown("#### Kebijakan Ambang Batas Monitoring & Pemicu Retraining")
            policy_rows = [
                {
                    "Dimensi Monitoring": "Kinerja Model",
                    "Indikator": "Accuracy, Precision, Recall (Terlambat), F1-Score",
                    "Frekuensi": "Mingguan / Bulanan (setelah durasi aktual masuk)",
                    "Ambang Pemicu Retraining": (
                        "Recall/F1 turun > 5% dari baseline "
                        f"(Altair: {ALTAIR_BENCHMARK['recall']*100:.2f}% / {ALTAIR_BENCHMARK['f1_score']*100:.2f}%; "
                        f"Web: {deployed_metrics['recall']*100:.2f}% / {deployed_metrics['f1_score']*100:.2f}%)"
                    ),
                },
                {
                    "Dimensi Monitoring": "Kualitas Data Input",
                    "Indikator": "Persentase missing value / anomali",
                    "Frekuensi": "Per batch / Harian",
                    "Ambang Pemicu Retraining": "Missing value > 5% (Waspada) atau > 10% (Perlu Tindakan)",
                },
                {
                    "Dimensi Monitoring": "Data & Schema Drift",
                    "Indikator": "TVD kategorikal, pergeseran mean (SD), kategori baru",
                    "Frekuensi": "Mingguan / Musiman",
                    "Ambang Pemicu Retraining": "TVD ≥ 0,10, shift ≥ 0,25 SD, atau muncul kategori baru (mis. bicycle, skor 3)",
                },
                {
                    "Dimensi Monitoring": "Kebutuhan Pengguna",
                    "Indikator": "Umpan balik dispatcher & restoran, keluhan false alarm (FP)",
                    "Frekuensi": "Bulanan",
                    "Ambang Pemicu Retraining": "Ketidakpuasan operasional meningkat atau SLA waktu berubah",
                },
            ]
            st.dataframe(pd.DataFrame(policy_rows), width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 4: EVALUASI, VALIDASI ALTAIR AI STUDIO & RESPONSIBLE DEPLOYMENT
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Validasi Lintas Platform: Altair AI Studio vs. Pipeline Web Streamlit")
        parity_rows = [
            {
                "Platform / Artefak": f"Altair AI Studio ({ALTAIR_BENCHMARK['workflow_eval']})",
                "Data Uji": f"{ALTAIR_BENCHMARK['test_rows']:,} baris",
                "Accuracy (%)": round(ALTAIR_BENCHMARK["accuracy"] * 100, 2),
                "Precision (%)": round(ALTAIR_BENCHMARK["precision"] * 100, 2),
                "Recall (%)": round(ALTAIR_BENCHMARK["recall"] * 100, 2),
                "F1-Score (%)": round(ALTAIR_BENCHMARK["f1_score"] * 100, 2),
                "Prediksi Terlambat test.csv": (
                    f"{ALTAIR_BENCHMARK['batch_predicted_late']:,} "
                    f"({ALTAIR_BENCHMARK['batch_predicted_late_pct']:.2f}%)"
                ),
            },
            {
                "Platform / Artefak": f"Streamlit / scikit-learn ({deployed_metrics['name']})",
                "Data Uji": f"{metrics_summary['test_rows']:,} baris",
                "Accuracy (%)": round(deployed_metrics["accuracy"] * 100, 2),
                "Precision (%)": round(deployed_metrics["precision"] * 100, 2),
                "Recall (%)": round(deployed_metrics["recall"] * 100, 2),
                "F1-Score (%)": round(deployed_metrics["f1_score"] * 100, 2),
                "Prediksi Terlambat test.csv": "2,947 (28.64%)",
            },
        ]
        st.dataframe(pd.DataFrame(parity_rows), width="stretch", hide_index=True)
        st.caption(
            "Kedua platform menunjukkan konsistensi tinggi (selisih Accuracy 0,38 poin persen dan F1-Score 0,87 poin persen; "
            "selisih prediksi `Terlambat` pada `test.csv` hanya 0,75 poin persen)."
        )

        st.subheader("Perbandingan Model pada Data Uji (80:20 Stratified Split)")
        st.write(
            f"Total data bersih: **{metrics_summary['dataset_rows']:,}** baris "
            f"(Training: **{metrics_summary['train_rows']:,}** | Testing: **{metrics_summary['test_rows']:,}**). "
            f"Kelas positif: **`{metrics_summary['positive_label']}`** (> 30 menit)."
        )
        st.success(f"**Keputusan Seleksi Model:** {metrics_summary['selection_reason']}")

        comp_models = []
        for m in metrics_summary["models"]:
            comp_models.append(
                {
                    "Model": m["name"],
                    "Accuracy (%)": round(m["accuracy"] * 100, 2),
                    "Precision (%)": round(m["precision"] * 100, 2),
                    "Recall (%)": round(m["recall"] * 100, 2),
                    "F1-Score (%)": round(m["f1_score"] * 100, 2),
                    "ROC-AUC": m["roc_auc"],
                    "TP": m["tp"],
                    "TN": m["tn"],
                    "FP": m["fp"],
                    "FN": m["fn"],
                }
            )
        st.dataframe(pd.DataFrame(comp_models), width="stretch", hide_index=True)

        ec1, ec2 = st.columns(2)
        with ec1:
            st.markdown(f"**Confusion Matrix — {deployed_metrics['name']}**")
            cm = np.array(
                [
                    [deployed_metrics["tn"], deployed_metrics["fp"]],
                    [deployed_metrics["fn"], deployed_metrics["tp"]],
                ]
            )
            fig, ax = plt.subplots(figsize=(4.4, 3.3))
            ax.imshow(cm, cmap="Blues", aspect="auto")
            cell_labels = [
                [f"TN\n{deployed_metrics['tn']:,}", f"FP\n{deployed_metrics['fp']:,}"],
                [f"FN\n{deployed_metrics['fn']:,}", f"TP\n{deployed_metrics['tp']:,}"],
            ]
            for r in range(2):
                for c in range(2):
                    color = "white" if cm[r, c] > cm.max() * 0.55 else "#0F172A"
                    ax.text(c, r, cell_labels[r][c], ha="center", va="center", fontsize=11, fontweight="bold", color=color)
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels([NEGATIVE_LABEL, POSITIVE_LABEL])
            ax.set_yticklabels([NEGATIVE_LABEL, POSITIVE_LABEL])
            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Aktual")
            st.pyplot(fig)
            plt.close(fig)

        with ec2:
            st.markdown("**Kontribusi Kepentingan 10 Fitur**")
            imp_df = pd.DataFrame(metrics_summary["feature_importances"]).set_index("feature")[["importance_pct"]]
            imp_df.columns = ["Kepentingan (%)"]
            st.bar_chart(imp_df)

        st.markdown("#### Prinsip Penggunaan Hasil Secara Bertanggung Jawab (*Responsible Deployment*)")
        st.markdown(
            "- **Transparansi tujuan & batasan model:** Model memakai 10 atribut operasional (belum memasukkan "
            "jarak Haversine dari koordinat maupun durasi persiapan restoran karena keterbatasan kualitas data latih), "
            "dan berasal dari data historis kota di India.\n"
            "- **Keamanan & kerahasiaan data:** Atribut identitas pribadi (`ID`, `Delivery_person_ID`) telah dikeluarkan "
            "sebelum pelatihan sehingga tidak disimpan di dalam model.\n"
            "- **Pemeriksaan potensi bias:** Memantau performa lintas kelompok usia kurir (`Delivery_person_Age`) serta "
            "wilayah dengan sampel sangat kecil seperti `Semi-Urban` (152 baris pada data latih bersih).\n"
            "- **Bukan kebenaran mutlak:** Skor probabilitas memiliki ketidakpastian (Altair: `FP=267`, `FN=546`; "
            "Web: `FP=285`, `FN=497`) sehingga dipakai sebagai indikator risiko awal.\n"
            "- **Pertimbangan manusia (*Human-in-the-Loop*):** Dispatcher dan restoran tetap mengambil keputusan akhir; "
            "prediksi **tidak boleh** dipakai sebagai sanksi otomatis terhadap kurir."
        )


if __name__ == "__main__":
    main()
