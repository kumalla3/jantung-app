import io
import joblib
import numpy as np
import pandas as pd
import streamlit as st

JUDUL = "Sistem Peringatan Dini Risiko Penyakit Jantung"
st.set_page_config(page_title=JUDUL, page_icon="🫀", layout="wide")

st.markdown("""
<style>
.block-container {max-width: 1150px; padding-top: 1.6rem;}
.banner {background: linear-gradient(135deg,#1e1b4b 0%,#3730a3 100%); border-radius: 14px;
         padding: 22px 28px; margin-bottom: 18px; color: #fff;}
.banner .tag {font-size: 11px; letter-spacing: .09em; color: #a5b4fc; font-weight: 700;}
.banner .ttl {font-size: 28px; font-weight: 800; margin: 6px 0 10px 0; color: #fff;}
.banner .sub {font-size: 13px; color: #e0e7ff;}
.chip {background:#4338ca; border-radius:6px; padding:2px 8px; font-family:monospace; font-size:12px; color:#fff;}
.sec {font-size: 12px; font-weight: 800; letter-spacing: .06em; color: #4338ca; margin: 14px 0 4px 0;}
.hasil {border-radius: 12px; padding: 16px 18px; border: 1px solid; color: #111827; margin-bottom: 12px;}
.hasil .st {font-size: 18px; font-weight: 800; margin-bottom: 4px;}
.hasil .pr {font-size: 13px;}
.rekom {background:#fffbeb; border:1px solid #fcd34d; border-radius:10px; padding:12px 16px; color:#78350f; font-size:13px;}
.rekom b {color:#78350f;}
.kartu {border:1px solid #e5e7eb; border-radius:10px; padding:12px 14px; background:#fff; color:#111827;}
.kartu .lb {font-size: 11px; color:#6b7280; font-weight:600;}
.kartu .vl {font-size: 24px; font-weight: 800; font-family: monospace;}
.bar-bg {background:#e5e7eb; border-radius:8px; height:12px; width:100%; margin:8px 0 12px 0;}
.bar-fg {height:12px; border-radius:8px;}
.tbl {border-collapse:collapse; width:100%; font-size:13px; color:#111827; background:#fff;}
.tbl th {background:#f3f4f6; text-align:left; padding:8px 10px; border-bottom:1px solid #e5e7eb;}
.tbl td {padding:8px 10px; border-bottom:1px solid #f3f4f6;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def muat_model():
    return joblib.load("model_jantung.joblib")


paket = muat_model()
FN, FK = paket["fitur_numerik"], paket["fitur_kategorik"]
OPSI, RENTANG, THR = paket["opsi_kategori"], paket["rentang_numerik"], paket["threshold"]
KOLOM = FN + FK
LABEL = {"age": "Usia (tahun)", "trestbps": "Tekanan darah istirahat (mm Hg)", "chol": "Kolesterol (mg/dl)",
         "thalch": "Detak jantung maksimum", "oldpeak": "ST depression (oldpeak)", "ca": "Jumlah pembuluh darah (ca, 0-3)",
         "sex": "Jenis kelamin", "cp": "Tipe nyeri dada", "fbs": "Gula darah puasa > 120 mg/dl",
         "restecg": "Hasil EKG istirahat", "exang": "Nyeri dada saat olahraga", "slope": "Slope segmen ST",
         "thal": "Thalassemia"}


# ---------- fungsi inti ----------
def bersihkan(df):
    """Aturan per-baris yang sama dengan saat pelatihan."""
    d = df.copy()
    for c in FN:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ["chol", "trestbps"]:
        d[c] = d[c].replace(0, np.nan)

    def ke_teks(v):
        if pd.isna(v):
            return np.nan
        if str(v).strip().lower() in ("true", "1", "1.0", "ya"):
            return "True"
        if str(v).strip().lower() in ("false", "0", "0.0", "tidak"):
            return "False"
        return np.nan
    for c in ["fbs", "exang"]:
        d[c] = d[c].map(ke_teks)
    return d[KOLOM]


def hitung(df):
    return paket["model"].predict_proba(bersihkan(df))[:, 1]


def level(p):
    if p >= THR:
        return "BERISIKO TINGGI", "#fef2f2", "#ef4444", "#dc2626"
    if p >= THR * 0.75:
        return "WASPADA", "#fffbeb", "#f59e0b", "#d97706"
    return "RISIKO RENDAH (AMAN)", "#f0fdf4", "#22c55e", "#16a34a"


def kartu(label, nilai, warna="#111827"):
    return f'<div class="kartu"><div class="lb">{label}</div><div class="vl" style="color:{warna}">{nilai}</div></div>'


REKOM = {
    "BERISIKO TINGGI": ["Rujuk segera ke dokter untuk pemeriksaan lanjutan (EKG stres, ekokardiografi, atau angiografi).",
                        "Jadwalkan konsultasi dengan dokter spesialis jantung dalam waktu dekat.",
                        "Pantau tekanan darah, kolesterol, dan gula darah; edukasi gaya hidup sehat."],
    "WASPADA": ["Jadwalkan kontrol ulang dan pemantauan berkala.",
                "Lengkapi data yang belum diketahui (ca, thal, slope) agar prediksi lebih pasti.",
                "Edukasi pola makan, aktivitas fisik, dan berhenti merokok."],
    "RISIKO RENDAH (AMAN)": ["Pertahankan gaya hidup sehat dan aktivitas fisik rutin.",
                             "Lakukan skrining berkala sesuai anjuran dokter.",
                             "Konsultasi tetap diperlukan jika muncul keluhan."],
}

# ---------- banner ----------
st.markdown(f"""
<div class="banner">
  <div class="tag">CRISP-DM FASE 6: DEPLOYMENT &amp; INTERACTIVE TESTING GUI</div>
  <div class="ttl">🫀 {JUDUL}</div>
  <div class="sub">Arsitektur Model: <span class="chip">Scikit-Learn Pipeline</span> &nbsp;•&nbsp;
  <span class="chip">{paket['nama_model']}</span> &nbsp;•&nbsp; {len(KOLOM)} Fitur Heart Disease UCI
  &nbsp;•&nbsp; Ambang peringatan {THR:.2f}</div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🧍 1. Testing Prediksi Individu", "📁 2. Batch Testing via Upload CSV",
                            "📊 3. Ringkasan Evaluasi Model"])

# ---------- TAB 1 ----------
with tab1:
    st.subheader("Simulasi Input Data Pasien Baru (Inferensi Langsung ke Pipeline)")
    st.caption("Data mentah otomatis melewati Imputasi → Scaling / One-Hot Encoding → Prediksi di dalam Pipeline. "
               "Centang \"tidak diketahui\" bila data tidak ada.")
    kiri, kanan = st.columns([3, 2], gap="large")

    def pilih(kunci):
        v = st.selectbox(LABEL[kunci], ["Tidak diketahui"] + OPSI[kunci], key=f"s_{kunci}")
        return np.nan if v == "Tidak diketahui" else v

    def angka(kunci, step=1.0, opsional=True, fmt="%.0f"):
        lo, hi, med = RENTANG[kunci]
        if opsional and st.checkbox(f"{LABEL[kunci]}: tidak diketahui", key=f"c_{kunci}"):
            return np.nan
        batas = 3.0 if kunci == "ca" else float(hi) * 1.5
        return st.number_input(LABEL[kunci], min_value=float(min(0.0, lo)), max_value=batas,
                               value=float(med), step=step, format=fmt, key=f"n_{kunci}")

    with kiri:
        with st.form("form_pasien"):
            st.markdown('<div class="sec">1. DEMOGRAFI (2 FITUR)</div>', unsafe_allow_html=True)
            a, b = st.columns(2)
            with a:
                age = angka("age", opsional=False)
            with b:
                sex = st.selectbox(LABEL["sex"], OPSI["sex"], key="s_sex")
            st.markdown('<div class="sec">2. KELUHAN &amp; PEMERIKSAAN DASAR (5 FITUR)</div>', unsafe_allow_html=True)
            a, b = st.columns(2)
            with a:
                cp = pilih("cp")
                trestbps = angka("trestbps")
                chol = angka("chol")
            with b:
                fbs = pilih("fbs")
                restecg = pilih("restecg")
            st.markdown('<div class="sec">3. HASIL UJI JANTUNG (6 FITUR)</div>', unsafe_allow_html=True)
            a, b = st.columns(2)
            with a:
                thalch = angka("thalch")
                oldpeak = angka("oldpeak", step=0.1, fmt="%.1f")
                ca = angka("ca")
            with b:
                exang = pilih("exang")
                slope = pilih("slope")
                thal = pilih("thal")
            kirim = st.form_submit_button("🔍 Jalankan Prediksi Risiko", use_container_width=True, type="primary")

    with kanan:
        st.markdown("##### Hasil Inferensi Model Pipeline")
        if not kirim:
            st.info("Isi data pasien di sebelah kiri, lalu klik **Jalankan Prediksi Risiko**.")
        else:
            baris = dict(age=age, sex=sex, cp=cp, trestbps=trestbps, chol=chol, fbs=fbs, restecg=restecg,
                         thalch=thalch, exang=exang, oldpeak=oldpeak, slope=slope, ca=ca, thal=thal)
            payload = pd.DataFrame([baris])
            p = float(hitung(payload)[0])
            nama, bg, garis, teks = level(p)
            st.markdown(f"""
            <div class="hasil" style="background:{bg}; border-color:{garis};">
              <div class="st" style="color:{teks}">{"✅" if nama.startswith("RISIKO RENDAH") else "⚠"} STATUS: {nama}</div>
              <div class="pr">Probabilitas Risiko: <b>{p*100:.1f}%</b> &nbsp;(Threshold: {THR*100:.0f}%)</div>
            </div>
            <div class="bar-bg"><div class="bar-fg" style="width:{min(p,1)*100:.0f}%; background:{garis}"></div></div>
            """, unsafe_allow_html=True)
            isi = "".join(f"<li>{r}</li>" for r in REKOM[nama])
            st.markdown(f'<div class="rekom"><b>Rekomendasi Tindakan (Business Action):</b><ul style="margin:6px 0 0 0">{isi}</ul></div>',
                        unsafe_allow_html=True)
            n_kosong = int(payload.isna().sum().sum())
            if n_kosong:
                st.caption(f"ℹ️ {n_kosong} data tidak diketahui; diisi otomatis oleh model (imputasi), hasil kurang pasti.")
            with st.expander("Lihat Payload Input Mentah (13 Fitur) yang Dikirim ke Pipeline"):
                st.dataframe(payload, use_container_width=True)

# ---------- TAB 2 ----------
with tab2:
    st.subheader("Pengujian Massal (Batch Prediction) untuk Banyak Pasien")
    st.caption("Unggah file CSV berisi data pasien baru, atau gunakan 10 sampel simulasi di bawah ini.")
    st.markdown("**Kolom yang dibutuhkan:** " + ", ".join(f"`{c}`" for c in KOLOM))
    c1, c2 = st.columns([3, 1])
    with c1:
        berkas = st.file_uploader("Unggah CSV", type=["csv"], label_visibility="collapsed")
    with c2:
        sampel = st.button("🎲 Gunakan 10 sampel simulasi", use_container_width=True)

    if "batch" not in st.session_state:
        st.session_state["batch"] = None
    if sampel:
        rng = np.random.default_rng()
        data = {}
        for c in FN:
            lo, hi, med = RENTANG[c]
            data[c] = np.round(rng.uniform(lo, hi, 10), 1 if c == "oldpeak" else 0)
        for c in FK:
            data[c] = rng.choice(OPSI[c], 10)
        st.session_state["batch"] = pd.DataFrame(data)
    if berkas is None:
        st.session_state["file_kunci"] = None
    else:
        kunci = (getattr(berkas, "name", None), getattr(berkas, "size", None))
        if st.session_state.get("file_kunci") != kunci:      # muat file hanya saat file baru diunggah
            st.session_state["file_kunci"] = kunci
            st.session_state["batch"] = pd.read_csv(berkas)

    df_b = st.session_state["batch"]
    if df_b is not None:
        hilang = [c for c in KOLOM if c not in df_b.columns]
        if hilang:
            st.error("Kolom berikut tidak ditemukan di file: " + ", ".join(hilang))
        else:
            prob = hitung(df_b)
            hasil = bersihkan(df_b).copy()
            hasil["Prob_Risiko (%)"] = np.round(prob * 100, 1)
            hasil["Status"] = ["Berisiko" if x >= THR else ("Waspada" if x >= THR * 0.75 else "Aman") for x in prob]
            tot, ris, was, aman = len(hasil), int((hasil.Status == "Berisiko").sum()), int((hasil.Status == "Waspada").sum()), int((hasil.Status == "Aman").sum())
            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(kartu("Total Pasien Diuji", f"{tot} pasien"), unsafe_allow_html=True)
            k2.markdown(kartu("Terdeteksi Berisiko", f"{ris} pasien", "#dc2626"), unsafe_allow_html=True)
            k3.markdown(kartu("Waspada", f"{was} pasien", "#d97706"), unsafe_allow_html=True)
            k4.markdown(kartu("Status Aman", f"{aman} pasien", "#16a34a"), unsafe_allow_html=True)
            st.write("")
            warna = {"Berisiko": "background-color:#fee2e2", "Waspada": "background-color:#fef3c7", "Aman": "background-color:#dcfce7"}
            fmt = {"age": "{:.0f}", "trestbps": "{:.0f}", "chol": "{:.0f}", "thalch": "{:.0f}", "oldpeak": "{:.1f}",
                   "ca": "{:.0f}", "Prob_Risiko (%)": "{:.1f}"}
            st.dataframe(hasil.style.apply(lambda r: [warna[r["Status"]]] * len(r), axis=1).format(fmt, na_rep="-"),
                         use_container_width=True)
            st.download_button("⬇️ Unduh hasil (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                               "hasil_prediksi.csv", "text/csv")
    else:
        st.info("Belum ada data. Unggah CSV atau klik tombol sampel simulasi.")

# ---------- TAB 3 ----------
with tab3:
    st.subheader("Verifikasi Kualitas Model (Pipeline + Threshold Tuning)")
    st.caption("Hasil pengujian pada 20% data uji (hold-out test set) yang tidak pernah dipakai untuk melatih atau memilih model.")
    mt, kf = paket["metrik_uji"], paket["konfusi"]
    cols = st.columns(5)
    for col, (lb, k) in zip(cols, [("Accuracy", "Accuracy"), ("Precision (Sakit)", "Precision"), ("Recall (Sakit)", "Recall"),
                                   ("F1-Score", "F1"), ("ROC-AUC", "ROC_AUC")]):
        col.markdown(kartu(lb, f"{mt[k]:.3f}", "#4338ca"), unsafe_allow_html=True)
    st.write("")
    kiri, kanan = st.columns(2, gap="large")
    TP, FP, FN_, TN = kf["TP"], kf["FP"], kf["FN"], kf["TN"]
    with kiri:
        st.markdown("**Confusion Matrix (Hold-Out Test Set)**")
        st.markdown(f"""
        <table class="tbl"><tr><th>Aktual \\ Prediksi</th><th>Prediksi: Sehat (0)</th><th>Prediksi: Sakit (1)</th></tr>
        <tr><td><b>Aktual: Sehat (0)</b></td><td style="background:#dcfce7"><b>{TN}</b> (TN)</td><td style="background:#fee2e2">{FP} (FP)</td></tr>
        <tr><td><b>Aktual: Sakit (1)</b></td><td style="background:#fee2e2">{FN_} (FN)</td><td style="background:#dcfce7"><b>{TP}</b> (TP)</td></tr></table>
        """, unsafe_allow_html=True)
        st.caption(f"False Negative (pasien sakit yang lolos) = {FN_} dari {TP + FN_} pasien sakit.")
    with kanan:
        st.markdown("**Classification Report Detail**")

        def bagi(a, b):
            return a / b if b else 0.0
        ps, rs = bagi(TN, TN + FN_), bagi(TN, TN + FP)
        pk, rk = bagi(TP, TP + FP), bagi(TP, TP + FN_)
        f_s, f_k = bagi(2 * ps * rs, ps + rs), bagi(2 * pk * rk, pk + rk)
        st.markdown(f"""
        <table class="tbl"><tr><th>Kelas</th><th>precision</th><th>recall</th><th>f1-score</th><th>support</th></tr>
        <tr><td>Sehat (0)</td><td>{ps:.3f}</td><td>{rs:.3f}</td><td>{f_s:.3f}</td><td>{TN + FP}</td></tr>
        <tr style="background:#eef2ff"><td><b>Sakit (1)</b></td><td>{pk:.3f}</td><td>{rk:.3f}</td><td>{f_k:.3f}</td><td>{TP + FN_}</td></tr>
        <tr><td>macro avg</td><td>{(ps + pk) / 2:.3f}</td><td>{(rs + rk) / 2:.3f}</td><td>{(f_s + f_k) / 2:.3f}</td><td>{TP + TN + FP + FN_}</td></tr></table>
        """, unsafe_allow_html=True)
    st.write("")
    st.markdown(f"""<div class="rekom"><b>Catatan metodologi:</b> alur <i>split dulu → Pipeline (imputasi, scaling, one-hot) → tuning</i>
    sehingga bebas kebocoran data (data leakage). Ambang keputusan {THR:.2f} (bukan 0,5) dipilih lewat threshold tuning pada
    data latih agar Recall pasien sakit tinggi. Model ini adalah alat bantu skrining, bukan diagnosis medis.</div>""",
                unsafe_allow_html=True)
