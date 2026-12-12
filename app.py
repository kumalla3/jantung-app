import joblib
import numpy as np
import pandas as pd
import streamlit as st

JUDUL = "Sistem Peringatan Dini Risiko Penyakit Jantung"

st.set_page_config(page_title=JUDUL, page_icon="🫀", layout="centered")


@st.cache_resource
def muat_model():
    return joblib.load("model_jantung.joblib")


def prediksi(paket, baris: dict):
    X = pd.DataFrame([baris])[paket["fitur_numerik"] + paket["fitur_kategorik"]]
    return float(paket["model"].predict_proba(X)[0, 1])


def tingkat_risiko(proba, ambang):
    """Tiga level peringatan berdasarkan ambang hasil threshold tuning."""
    if proba >= ambang:
        return "TINGGI", "error"
    if proba >= ambang * 0.75:
        return "WASPADA", "warning"
    return "RENDAH", "success"


paket = muat_model()
o, r = paket["opsi_kategori"], paket["rentang_numerik"]
TIDAK_TAHU = "Tidak diketahui"

tab1, tab2 = st.tabs(["Cek Risiko", "Tentang Sistem"])

with tab1:
    st.title(f"🫀 {JUDUL}")
    st.caption("Skrining awal berbasis Machine Learning untuk memprioritaskan pasien yang perlu "
               "pemeriksaan lanjutan. Bukan pengganti diagnosis dokter.")

    def pilih(label, kunci):
        v = st.selectbox(label, [TIDAK_TAHU] + o[kunci])
        return np.nan if v == TIDAK_TAHU else v

    def angka(label, kunci, step=1.0, boleh_kosong=True):
        lo, hi, med = r[kunci]
        if boleh_kosong and st.checkbox(f"{label}: tidak diketahui", key=f"k_{kunci}"):
            return np.nan
        return st.number_input(label, min_value=float(lo), max_value=float(hi) * 1.5,
                               value=float(med), step=step)

    with st.form("form_pasien"):
        c1, c2 = st.columns(2)
        with c1:
            age = angka("Usia (tahun)", "age", boleh_kosong=False)
            sex = st.selectbox("Jenis kelamin", o["sex"])
            cp = pilih("Tipe nyeri dada", "cp")
            trestbps = angka("Tekanan darah istirahat (mm Hg)", "trestbps")
            chol = angka("Kolesterol (mg/dl)", "chol")
            fbs = pilih("Gula darah puasa > 120 mg/dl", "fbs")
        with c2:
            restecg = pilih("Hasil EKG istirahat", "restecg")
            thalch = angka("Detak jantung maksimum", "thalch")
            exang = pilih("Nyeri dada saat olahraga", "exang")
            oldpeak = angka("ST depression (oldpeak)", "oldpeak", step=0.1)
            slope = pilih("Slope segmen ST", "slope")
            ca = angka("Jumlah pembuluh darah (ca, 0-3)", "ca")
            thal = pilih("Thalassemia", "thal")
        kirim = st.form_submit_button("Hitung risiko", use_container_width=True)

    if kirim:
        baris = dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs, restecg=restecg,
                     thalch=thalch, exang=exang, oldpeak=oldpeak, slope=slope, ca=ca, thal=thal)
        proba = prediksi(paket, baris)
        level, gaya = tingkat_risiko(proba, paket["threshold"])

        st.divider()
        st.metric("Probabilitas penyakit jantung", f"{proba * 100:.1f}%")
        st.progress(min(max(proba, 0.0), 1.0))
        pesan = {
            "TINGGI": "PERINGATAN: risiko TINGGI. Disarankan segera dirujuk untuk pemeriksaan lanjutan oleh dokter.",
            "WASPADA": "WASPADA: risiko mendekati ambang. Disarankan pemantauan dan konsultasi dokter.",
            "RENDAH": "Risiko RENDAH. Tetap konsultasi bila ada keluhan.",
        }[level]
        getattr(st, gaya)(f"{pesan}  \nAmbang peringatan model: {paket['threshold']:.2f}")

        n_kosong = int(pd.Series(baris).isna().sum())
        if n_kosong:
            st.info(f"{n_kosong} data tidak diketahui; nilainya diisi otomatis oleh model (imputasi), "
                    "sehingga hasil kurang pasti.")

with tab2:
    st.header("Tentang Sistem")
    st.write(f"**Model:** {paket['nama_model']}  \n**Ambang peringatan:** {paket['threshold']:.2f}  \n"
             "**Dataset:** Heart Disease UCI (920 pasien, 4 rumah sakit)")
    st.subheader("Kinerja pada data uji")
    st.dataframe(pd.Series(paket["metrik_uji"]).round(3).rename("Nilai").to_frame())
    k = paket["konfusi"]
    st.write(pd.DataFrame([[k["TN"], k["FP"]], [k["FN"], k["TP"]]],
                          index=["Aktual: Sehat", "Aktual: Sakit"],
                          columns=["Prediksi: Sehat", "Prediksi: Sakit"]))
    st.caption("Alur: split data dulu, imputasi (median / kategori 'tidak_diketahui'), scaling, one-hot, "
               "lalu model; dikembangkan dengan CRISP-DM. Rujukan: Salehi et al. (2026), "
               "Health Informatics Journal 32(2).")
    st.warning("Model hanya alat bantu skrining, bukan diagnosis medis.")
