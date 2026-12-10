import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import requests
from io import BytesIO
from PIL import Image
from ultralytics import YOLO

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Deteksi Anomali V2 (SOP)", page_icon="🔍", layout="wide")

# --- 1. MUAT MODEL YOLO DARI SUPABASE ---
@st.cache_resource(show_spinner="Mengunduh model AI...")
def load_yolo():
    # URL sudah disesuaikan dengan bucket barumu
    url_model = "https://zwetzowqctenqplfpqlj.supabase.co/storage/v1/object/public/model-anomali-v2/best.pt"
    
    response = requests.get(url_model)
    if response.status_code != 200:
        st.error(f"Gagal mengunduh model (Status: {response.status_code}). Pastikan bucket Public dan URL benar.")
        return None
        
    with open("best.pt", "wb") as f:
        f.write(response.content)
    return YOLO("best.pt")

model_yolo = load_yolo()

# --- 2. INISIALISASI MEDIAPIPE ---
mp_face = mp.solutions.face_detection
face_detection = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.5)

# --- 3. FUNGSI SOP 3 LAPISAN ---
def cek_anomali(image_bytes):
    img_array = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None: return "ANOMALI: Gambar Rusak"

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 🔴 LAPISAN 1: VALIDASI KUALITAS DASAR (OpenCV)
    if np.mean(gray) < 20: 
        return "ANOMALI: Foto Blank/Gelap"
    
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 80: 
        return "ANOMALI: Foto Buram"

    # 🟡 LAPISAN 2: VALIDASI WAJAH (MediaPipe)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = face_detection.process(img_rgb)
    
    if not results.detections:
        return "ANOMALI: Tidak Ada Wajah Manusia"
    
    wajah_valid = False
    for detection in results.detections:
        bbox = detection.location_data.relative_bounding_box
        face_area = bbox.width * bbox.height
        if face_area > 0.15: 
            wajah_valid = True
            break
            
    if not wajah_valid:
        return "ANOMALI: Wajah Terlalu Kecil/Kepotong"

    # 🔵 LAPISAN 3: VALIDASI SUMBER FOTO (YOLO)
    if model_yolo is not None:
        yolo_results = model_yolo(img)
        for r in yolo_results:
            for box in r.boxes:
                if model_yolo.names[int(box.cls[0])] == "foto_layar":
                    return "ANOMALI: Foto dari Layar Komputer"

    return "NORMAL: Foto Nasabah Valid"

# --- 4. UI STREAMLIT ---
st.markdown('<p style="font-size: 2.5rem; font-weight: bold; color: #1E88E5;">🔍 Sistem Deteksi Anomali V2 (SOP)</p>', unsafe_allow_html=True)
st.markdown('<p style="font-size: 1.2rem; color: #555;">Menggunakan OpenCV + MediaPipe + YOLO</p>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload Foto Nasabah", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Foto yang Diupload", use_container_width=True)
    
    with st.spinner("Menganalisis foto dengan 3 lapisan SOP..."):
        hasil = cek_anomali(uploaded_file.getvalue())
        
    st.divider()
    if "NORMAL" in hasil:
        st.success(f"✅ {hasil}")
    else:
        st.error(f"❌ {hasil}")

    # --- 5. FITUR KOREKSI (Hanya Simpan ke Tabel, Belum Training) ---
    st.markdown("#### 💡 Koreksi Manual")
    st.write("Jika AI salah memprediksi, tandai foto ini untuk dilatih ulang minggu depan.")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Tandai Foto Ini NORMAL"):
            st.info("Fitur koreksi akan diaktifkan setelah tabel Supabase dibuat.")
            
    with col2:
        if st.button("Tandai Foto Ini ANOMALI"):
            st.info("Fitur koreksi akan diaktifkan setelah tabel Supabase dibuat.")
