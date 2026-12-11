import streamlit as st
import pandas as pd
import cv2
import numpy as np
import requests
from io import BytesIO
from ultralytics import YOLO

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Deteksi Anomali V2 (SOP)", page_icon="🔍", layout="wide")

# --- 1. MUAT MODEL YOLO (LAYAR & WAJAH) DARI SUPABASE ---
@st.cache_resource(show_spinner="Mengunduh model AI...")
def load_models():
    url_model_layar = "https://zwetzowqctenqplfpqlj.supabase.co/storage/v1/object/public/model-anomali-v2/best.pt"
    url_model_wajah = "https://zwetzowqctenqplfpqlj.supabase.co/storage/v1/object/public/model-anomali-v2/yolov8n-face.pt"
    
    r1 = requests.get(url_model_layar)
    with open("best.pt", "wb") as f:
        f.write(r1.content)
    
    r2 = requests.get(url_model_wajah)
    with open("yolov8n-face.pt", "wb") as f:
        f.write(r2.content)
        
    return YOLO("best.pt"), YOLO("yolov8n-face.pt")

model_layar, model_wajah = load_models()

# --- 2. FUNGSI SOP 3 LAPISAN ---
def cek_anomali(image_bytes):
    img_array = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None: return "ANOMALI: Gambar Rusak"

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # 🔴 LAPISAN 1: VALIDASI KUALITAS DASAR (OpenCV)
    if np.mean(gray) < 20: 
        return "ANOMALI: Foto Blank/Gelap"
    
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 80: 
        return "ANOMALI: Foto Buram"

    # 🟡 LAPISAN 2: VALIDASI WAJAH (YOLO Face)
    wajah_results = model_wajah(img, verbose=False)
    ada_wajah_valid = False
    
    for r in wajah_results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            face_area = (x2 - x1) * (y2 - y1)
            if face_area / (w * h) > 0.15:
                ada_wajah_valid = True
                break
                
    if not wajah_results[0].boxes:
        return "ANOMALI: Tidak Ada Wajah Manusia"
    elif not ada_wajah_valid:
        return "ANOMALI: Wajah Terlalu Kecil/Kepotong"

    # 🔵 LAPISAN 3: VALIDASI SUMBER FOTO (YOLO Layar)
    yolo_results = model_layar(img, verbose=False)
    for r in yolo_results:
        for box in r.boxes:
            if model_layar.names[int(box.cls[0])] == "foto_layar":
                return "ANOMALI: Foto dari Layar Komputer"

    return "NORMAL: Foto Nasabah Valid"

# --- 3. UI STREAMLIT ---
st.markdown('<p style="font-size: 2.5rem; font-weight: bold; color: #1E88E5;">🔍 Sistem Deteksi Anomali V2 (SOP)</p>', unsafe_allow_html=True)
st.markdown('<p style="font-size: 1.2rem; color: #555;">Upload file Excel, sistem akan memeriksa setiap foto nasabah pada kolom "Foto Nasabah".</p>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload File Excel (BOOKING HANDIL.xlsx)", type=["xlsx"])

if uploaded_file is not None:
    df = pd.read_excel(uploaded_file)
    st.write(f"Berhasil membaca {len(df)} baris data.")
    
    kolom_foto = "Foto Nasabah"
    
    if kolom_foto not in df.columns:
        st.error(f"Kolom '{kolom_foto}' tidak ditemukan di file Excel.")
    else:
        st.info(f"Menggunakan kolom '{kolom_foto}' untuk memeriksa foto.")
        
        if st.button("🚀 Mulai Analisis Semua Foto"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            hasil_analisis = []
            
            for index, row in df.iterrows():
                status_app = str(row.get("Status Aplikasi", "")).strip().lower()
                
                # 🟢 FILTER: Lewati jika status "extend"
                if "extend" in status_app:
                    hasil_analisis.append("DIABAIKAN (Extend)")
                else:
                    url_foto = str(row[kolom_foto])
                    status_text.text(f"Menganalisis baris {index+1} dari {len(df)}...")
                    
                    if url_foto == "" or url_foto.lower() == "nan":
                        hasil_analisis.append("ANOMALI: Link Foto Kosong")
                    else:
                        try:
                            response = requests.get(url_foto, timeout=10)
                            hasil = cek_anomali(response.content)
                            hasil_analisis.append(hasil)
                        except Exception as e:
                            hasil_analisis.append("ANOMALI: Gagal Mengunduh Foto")
                
                progress_bar.progress((index + 1) / len(df))
            
            df["Status Foto"] = hasil_analisis
            st.success("Analisis Selesai!")
            st.dataframe(df[["Nama Customer", kolom_foto, "Status Foto"]])
            
            # Fitur Download
            output = BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                df.to_excel(writer, index=False)
            st.download_button(
                label="📥 Download Hasil Analisis (Excel)",
                data=output.getvalue(),
                file_name="Hasil_Analisis_Anomali.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
