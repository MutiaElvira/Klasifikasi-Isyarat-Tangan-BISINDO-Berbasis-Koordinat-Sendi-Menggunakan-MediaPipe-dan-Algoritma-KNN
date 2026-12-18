"""Prototipe aplikasi: Klasifikasi Isyarat Tangan BISINDO (MediaPipe + KNN/SVM/RF)."""
from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import expected_hands, predict, train_model
from features import create_hands, extract_features

st.set_page_config(
    page_title="BISINDO Vision AI — Landmark Classifier",
    layout="wide",
    initial_sidebar_state="expanded",
)

GROUP_MEMBERS = [
    "Anggun Cahaya Adinda",
    "Asyajj Abdul Qais",
    "M. Zacky Pratama",
    "Mutia Putri Elvira",
    "Nazhiva Syauqi Ayera",
]

MODEL_METRICS = {
    "KNN": ("93,69%", "0,9218", "95,94%", "K=1, Manhattan, Uniform"),
    "SVM": ("94,59%", "0,9369", "97,07%", "Linear Kernel, C=1"),
    "RF": ("96,40%", "0,9481", "97,30%", "300 Trees, Gini"),
}

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap');

:root {
    --bg-primary: #F8FAFC;
    --bg-panel: rgba(255, 255, 255, 0.90);
    --border-hud: rgba(14, 165, 233, 0.28);
    --accent-blue: #0284C7;
    --accent-indigo: #4F46E5;
    --text-main: #0F172A;
    --text-dim: #475569;
}

.stApp {
    background:
        radial-gradient(circle at 8% 8%, rgba(56, 189, 248, 0.14), transparent 36%),
        radial-gradient(circle at 92% 12%, rgba(99, 102, 241, 0.11), transparent 38%),
        linear-gradient(180deg, #F8FAFC 0%, #EFF6FF 100%);
    color: var(--text-main);
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FFFFFF 0%, #F1F5F9 100%);
    border-right: 1px solid #CBD5E1;
}

section[data-testid="stSidebar"] * {
    color: var(--text-main);
}

.block-container {
    padding-top: 1.6rem;
    padding-bottom: 2rem;
    max-width: 1280px;
}

.hud-hero {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.96) 0%, rgba(240, 249, 255, 0.94) 100%);
    border: 1px solid rgba(14, 165, 233, 0.28);
    border-left: 5px solid var(--accent-blue);
    border-radius: 14px;
    padding: 1.4rem 1.7rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
}

.hud-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--accent-blue);
    margin-bottom: 0.35rem;
}

.hud-title {
    font-size: 1.95rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #0F172A;
    margin: 0 0 0.35rem 0;
}

.hud-sub {
    color: var(--text-dim);
    font-size: 0.94rem;
    margin: 0 0 0.9rem 0;
}

.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}

.hud-pill {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.28rem 0.7rem;
    border-radius: 999px;
    background: rgba(14, 165, 233, 0.10);
    border: 1px solid rgba(14, 165, 233, 0.28);
    color: #0369A1;
}

.hud-card {
    background: var(--bg-panel);
    border: 1px solid #CBD5E1;
    border-radius: 14px;
    padding: 1.15rem 1.3rem;
    margin-bottom: 1rem;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
}

.hud-section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--accent-blue);
    margin-bottom: 0.65rem;
}

.pred-stage {
    background: linear-gradient(135deg, #FFFFFF 0%, #E0F2FE 100%);
    border: 1px solid rgba(14, 165, 233, 0.40);
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.9rem;
    box-shadow: 0 8px 24px rgba(14, 165, 233, 0.10);
}

.pred-letter {
    font-family: 'JetBrains Mono', monospace;
    font-size: 4.1rem;
    font-weight: 700;
    line-height: 1;
    color: #0369A1;
}

.pred-meta {
    text-align: right;
}

.pred-meta-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-dim);
}

.pred-meta-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.18rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 0.35rem;
}

.status-badge-ok {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.25rem 0.65rem;
    border-radius: 6px;
    background: #DCFCE7;
    border: 1px solid #86EFAC;
    color: #166534;
}

.status-badge-warn {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    font-weight: 600;
    padding: 0.25rem 0.65rem;
    border-radius: 6px;
    background: #FEF3C7;
    border: 1px solid #FCD34D;
    color: #92400E;
}

.cand-row {
    margin-bottom: 0.58rem;
}

.cand-head {
    display: flex;
    justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    font-weight: 600;
    margin-bottom: 0.22rem;
    color: #1E293B;
}

.cand-track {
    width: 100%;
    height: 9px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
}

.cand-fill-top {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #0284C7, #38BDF8);
}

.cand-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #4F46E5, #818CF8);
}

.pipe-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.9rem;
    margin-top: 0.8rem;
}

.pipe-step {
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    padding: 0.95rem 1rem;
}

.pipe-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--accent-blue);
    margin-bottom: 0.25rem;
}

.pipe-name {
    font-weight: 600;
    font-size: 0.95rem;
    color: #0F172A;
    margin-bottom: 0.25rem;
}

.pipe-desc {
    font-size: 0.82rem;
    color: var(--text-dim);
}

.credits-panel {
    margin-top: 2rem;
    background: linear-gradient(135deg, #FFFFFF 0%, #EEF2FF 100%);
    border: 1px solid rgba(99, 102, 241, 0.28);
    border-radius: 14px;
    padding: 1.15rem 1.45rem;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.04);
}

.credits-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.65rem;
    margin-top: 0.7rem;
}

.member-chip {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 9px;
    padding: 0.55rem 0.7rem;
    text-align: center;
    font-size: 0.82rem;
    font-weight: 600;
    color: #1E293B;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
}

@media (max-width: 900px) {
    .pipe-grid { grid-template-columns: 1fr; }
    .credits-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

.sidebar-box {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 10px;
    padding: 0.8rem 0.9rem;
    margin-bottom: 0.8rem;
    font-size: 0.84rem;
    color: #1E293B;
}

.metric-mini-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.5rem;
    margin: 0.6rem 0 0.8rem 0;
}

.metric-mini {
    background: #FFFFFF;
    border: 1px solid #BAE6FD;
    border-radius: 9px;
    padding: 0.6rem 0.7rem;
}

.metric-mini-lbl {
    font-size: 0.70rem;
    font-weight: 600;
    color: var(--text-dim);
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace;
}

.metric-mini-val {
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--accent-blue);
    font-family: 'JetBrains Mono', monospace;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_model(name):
    return train_model(name)[0]


@st.cache_resource
def get_hands():
    return create_hands(static_image_mode=True, max_num_hands=2)


def analyze(img_bgr):
    import mediapipe as mp

    res = get_hands().process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    out = img_bgr.copy()
    hands = res.multi_hand_landmarks
    if hands:
        lm_style = mp.solutions.drawing_utils.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=3)
        conn_style = mp.solutions.drawing_utils.DrawingSpec(color=(220, 125, 15), thickness=2)
        for h in hands:
            mp.solutions.drawing_utils.draw_landmarks(
                out, h, mp.solutions.hands.HAND_CONNECTIONS, lm_style, conn_style
            )
    return res, out


# --- Sidebar Control Deck ---
with st.sidebar:
    st.markdown('<div class="hud-section-label">Model Configuration</div>', unsafe_allow_html=True)
    name = st.selectbox("Pilih Algoritma Klasifikasi", ["KNN", "SVM", "Random Forest"])
    key = {"Random Forest": "RF"}.get(name, name)
    acc_test, f1_test, acc_cv, param_note = MODEL_METRICS[key]

    st.markdown(
        f"""
        <div class="metric-mini-grid">
            <div class="metric-mini">
                <div class="metric-mini-lbl">Akurasi Uji</div>
                <div class="metric-mini-val">{acc_test}</div>
            </div>
            <div class="metric-mini">
                <div class="metric-mini-lbl">Macro F1</div>
                <div class="metric-mini-val">{f1_test}</div>
            </div>
        </div>
        <div class="sidebar-box">
            <div><strong>5-Fold CV:</strong> {acc_cv} (443 data latih)</div>
            <div><strong>Data Uji:</strong> 111 sampel (split 80:20)</div>
            <div><strong>Konfigurasi:</strong> {param_note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="hud-section-label">Kelas Target (11 Huruf)</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sidebar-box">
            <div><strong>Satu Tangan (4):</strong> C, E, I, L</div>
            <div><strong>Dua Tangan (7):</strong> A, B, D, F, G, H, K</div>
            <div style="color:#475569;margin-top:4px;font-size:0.78rem;">Huruf J dikecualikan karena bersifat dinamis.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="hud-section-label">Panduan Pengambilan</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sidebar-box">
            Jarak kamera 40–60 cm, cahaya dari depan, kedua pergelangan tangan masuk utuh ke bingkai, dan kamera tidak di-mirror.
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- Hero Header ---
st.markdown(
    f"""
    <div class="hud-hero">
        <div class="hud-kicker">BISINDO VISION AI // GEOMETRIC KEYPOINT PIPELINE</div>
        <h1 class="hud-title">Klasifikasi Isyarat Tangan BISINDO</h1>
        <p class="hud-sub">
            Ekstraksi 21 titik sendi 3D MediaPipe Hands, normalisasi vektor 128 dimensi, dan klasifikasi berbasis StandardScaler + {name}.
        </p>
        <div class="pill-row">
            <span class="hud-pill">11 HURUF STATIS (A–L TANPA J)</span>
            <span class="hud-pill">128 FITUR TERNORMALISASI</span>
            <span class="hud-pill">554 SAMPEL BERSIH</span>
            <span class="hud-pill">ACTIVE MODEL: {name.upper()}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Input Console ---
st.markdown('<div class="hud-section-label">01 // Visual Input Console</div>', unsafe_allow_html=True)
src = st.radio("Sumber gambar", ["Unggah foto", "Kamera"], horizontal=True, label_visibility="collapsed")
file = (
    st.file_uploader("Pilih berkas gambar (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])
    if src == "Unggah foto"
    else st.camera_input("Ambil citra langsung dari kamera")
)

if file is None:
    st.markdown(
        """
        <div class="hud-card">
            <div class="hud-section-label">System Standby — Menunggu Citra Masukan</div>
            <div style="color:#334155;font-size:0.93rem;">
                Unggah foto atau aktifkan kamera di atas untuk memulai deteksi sendi tangan dan klasifikasi huruf BISINDO secara real-time.
            </div>
            <div class="pipe-grid">
                <div class="pipe-step">
                    <div class="pipe-num">STAGE 01</div>
                    <div class="pipe-name">MediaPipe Keypoints</div>
                    <div class="pipe-desc">Mendeteksi maksimal 2 tangan dan memetakan 21 koordinat sendi (x, y, z) per tangan.</div>
                </div>
                <div class="pipe-step">
                    <div class="pipe-num">STAGE 02</div>
                    <div class="pipe-name">128-Dim Normalization</div>
                    <div class="pipe-desc">Translasi terhadap pergelangan, skala bidang (x, y), pengurutan kiri-ke-kanan, dan selisih (dx, dy).</div>
                </div>
                <div class="pipe-step">
                    <div class="pipe-num">STAGE 03</div>
                    <div class="pipe-name">AI Classification</div>
                    <div class="pipe-desc">StandardScaler + model KNN, SVM, atau Random Forest menampilkan huruf beserta top-5 kandidat.</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    img = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("Berkas gambar gagal dibaca. Gunakan format JPG atau PNG yang valid.")
    else:
        res, annotated = analyze(img)
        n = len(res.multi_hand_landmarks or [])

        c1, c2 = st.columns([1.05, 1.0], gap="large")
        with c1:
            st.markdown('<div class="hud-section-label">02 // Telemetry Landmarks (21 Titik/Tangan)</div>', unsafe_allow_html=True)
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)

        with c2:
            st.markdown('<div class="hud-section-label">03 // Classification Output</div>', unsafe_allow_html=True)
            if n == 0:
                st.markdown(
                    """
                    <div class="hud-card" style="border-color:#FDA4AF;background:#FFF1F2;">
                        <div class="status-badge-warn" style="color:#9F1239;border-color:#FDA4AF;background:#FFE4E6;">
                            NO HANDS DETECTED
                        </div>
                        <p style="margin-top:0.75rem;color:#334155;font-size:0.92rem;">
                            Tidak ada tangan terdeteksi oleh MediaPipe. Pastikan telapak dan pergelangan tangan masuk utuh ke bingkai dengan cahaya cukup.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                feat = extract_features(res.multi_hand_landmarks)
                label, score, per_class, kind = predict(get_model(key), feat)
                req_hands = expected_hands(label)
                is_hand_ok = n == req_hands
                score_txt = f"{score:.4f}" if kind == "jarak" else f"{score * 100:.2f}%"
                score_lbl = "Jarak Manhattan Terdekat" if kind == "jarak" else "Probabilitas Keyakinan"
                badge_html = (
                    f'<span class="status-badge-ok">VALID // {n}/{req_hands} TANGAN SESUAI</span>'
                    if is_hand_ok
                    else f'<span class="status-badge-warn">PERINGATAN // BUTUH {req_hands} TANGAN (TERDETEKSI {n})</span>'
                )

                st.markdown(
                    f"""
                    <div class="pred-stage">
                        <div>
                            <div class="pred-meta-label">Prediksi Huruf BISINDO</div>
                            <div class="pred-letter">{label}</div>
                        </div>
                        <div class="pred-meta">
                            <div class="pred-meta-label">{score_lbl}</div>
                            <div class="pred-meta-val">{score_txt}</div>
                            {badge_html}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if not is_hand_ok:
                    st.warning(
                        f"Huruf {label} seharusnya {req_hands} tangan, tetapi terdeteksi {n} tangan. "
                        "Hasil kurang dapat dipercaya; silakan posisikan ulang dan foto kembali."
                    )
                elif kind == "probabilitas" and score < 0.5:
                    st.warning("Model kurang yakin (probabilitas di bawah 50%). Coba ulangi dengan pencahayaan lebih jelas.")

                top = pd.Series(per_class).sort_values(ascending=(kind == "jarak")).head(5)
                subtitle = (
                    "Skor jarak terdekat — semakin kecil semakin mirip"
                    if kind == "jarak"
                    else "Skor probabilitas — semakin besar semakin yakin"
                )
                st.markdown(
                    f'<div class="hud-section-label" style="margin-top:0.6rem;">Top-5 Kandidat Huruf ({subtitle})</div>',
                    unsafe_allow_html=True,
                )

                if kind == "jarak":
                    max_d = max(float(top.max()), 1e-6)
                    bars_html = []
                    for idx_r, (cls_lbl, val) in enumerate(top.items()):
                        pct = max(8.0, min(100.0, (1.0 - float(val) / (max_d * 1.15)) * 100.0))
                        fill_cls = "cand-fill-top" if idx_r == 0 else "cand-fill"
                        bars_html.append(
                            f'<div class="cand-row">'
                            f'<div class="cand-head"><span>#{idx_r + 1} HURUF {cls_lbl}</span><span>dist = {val:.4f}</span></div>'
                            f'<div class="cand-track"><div class="{fill_cls}" style="width:{pct:.1f}%"></div></div>'
                            f'</div>'
                        )
                else:
                    bars_html = []
                    for idx_r, (cls_lbl, val) in enumerate(top.items()):
                        pct = max(3.0, min(100.0, float(val) * 100.0))
                        fill_cls = "cand-fill-top" if idx_r == 0 else "cand-fill"
                        bars_html.append(
                            f'<div class="cand-row">'
                            f'<div class="cand-head"><span>#{idx_r + 1} HURUF {cls_lbl}</span><span>{val * 100:.2f}%</span></div>'
                            f'<div class="cand-track"><div class="{fill_cls}" style="width:{pct:.1f}%"></div></div>'
                            f'</div>'
                        )

                st.markdown(f'<div class="hud-card">{"".join(bars_html)}</div>', unsafe_allow_html=True)

# --- Group Credits Footer ---
members_html = "".join(f'<div class="member-chip">{m}</div>' for m in GROUP_MEMBERS)
st.markdown(
    f"""
    <div class="credits-panel">
        <div class="hud-section-label" style="margin-bottom:0.2rem;">Project Team // UAS Kecerdasan Buatan</div>
        <div style="color:#475569;font-size:0.83rem;">
            Teknik Informatika • Fakultas Sains dan Teknologi • UIN Sultan Syarif Kasim Riau • 2026
        </div>
        <div class="credits-grid">{members_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)
