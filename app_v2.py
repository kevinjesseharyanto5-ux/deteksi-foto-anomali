import streamlit as st
import pandas as pd
import cv2
import numpy as np
import requests
from io import BytesIO
from PIL import Image
from ultralytics import YOLO
from supabase import create_client

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Deteksi Anomali V2 (SOP)", page_icon="🔍", layout="wide")

# --- INISIALISASI SUPABASE ---
@st.cache_resource
def init_supabase():
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])

supabase = init_supabase()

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

# --- 2. FUNGSI SOP 3 LAPISAN (VERSI BERSIH) ---
def cek_anomali(image_bytes):
    img_array = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None: return "ANOMALI: Gambar Rusak"

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if np.mean(gray) < 20: 
        return "ANOMALI: Foto Blank/Gelap"
    
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    if blur_score < 15: 
        return f"ANOMALI: Foto Buram Parah (Skor: {blur_score:.2f})"

    wajah_results = model_wajah(img, verbose=False)
    if not wajah_results[0].boxes:
        return "ANOMALI: Tidak Ada Wajah Manusia"

    yolo_results = model_layar(img, verbose=False)
    for r in yolo_results:
        for box in r.boxes:
            if model_layar.names[int(box.cls[0])] == "foto_layar":
                return "ANOMALI: Foto dari Layar Komputer"

    return "NORMAL: Foto Nasabah Valid"

# --- 3. UI STREAMLIT ---
st.markdown('<p style="font-size: 2.5rem; font-weight: bold; color: #1E88E5;">🔍 Sistem Deteksi Anomali V2 (SOP)</p>', unsafe_allow_html=True)

with st.sidebar:
    st.header("📤 Upload & Filter")
    uploaded_file = st.file_uploader("Upload File Excel", type=["xlsx"])
    
    if uploaded_file is not None:
        filter_status = st.radio(
            "Filter Status:",
            ["Semua", "Anomali Saja", "Normal Saja", "Diabaikan (Extend)"]
        )

if uploaded_file is not None:
    df = pd.read_excel(uploaded_file)
    kolom_foto = "Foto Nasabah"
    
    if kolom_foto not in df.columns:
        st.error(f"Kolom '{kolom_foto}' tidak ditemukan di file Excel.")
    else:
        if st.button("🚀 Mulai Analisis Semua Foto"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            hasil_analisis = []
            
            for index, row in df.iterrows():
                status_app = str(row.get("Status Aplikasi", "")).strip().lower()
                
                if "extend" in status_app:
                    hasil_analisis.append("DIABAIKAN (Extend)")
                else:
                    url_foto = str(row[kolom_foto])
                    status_text.text(f"Menganalisis baris {index+1} dari {len(df)}...")
                    
                    if url_foto == "" or url_foto.lower() == "nan" or url_foto.lower() == "none":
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
            st.session_state.df_hasil = df
            st.success("Analisis Selesai!")

if 'df_hasil' in st.session_state:
    df = st.session_state.df_hasil
    st.divider()
    current_filter = filter_status if 'filter_status' in locals() else "Semua"
    st.header(f"📊 Hasil Analisis: {current_filter}")
    
    df_filtered = df.copy()
    if current_filter == "Anomali Saja":
        df_filtered = df[df["Status Foto"].str.contains("ANOMALI", na=False)]
    elif current_filter == "Normal Saja":
        df_filtered = df[df["Status Foto"].str.contains("NORMAL", na=False)]
    elif current_filter == "Diabaikan (Extend)":
        df_filtered = df[df["Status Foto"].str.contains("DIABAIKAN", na=False)]
        
    st.write(f"Menampilkan {len(df_filtered)} baris data.")
    
    df_filtered["Preview"] = df_filtered[kolom_foto].apply(
        lambda x: x if pd.notna(x) and str(x).strip().lower() not in ["", "nan", "none"] else "Tidak Ada Foto"
    )

    # --- LOGIKA KOREKSI DINAMIS ---
    if current_filter == "Anomali Saja":
        df_filtered["Koreksi"] = ""
        edited_df = st.data_editor(
            df_filtered[["Nama Customer", "Preview", "Status Foto", "Status Aplikasi", "Koreksi"]],
            column_config={
                "Preview": st.column_config.ImageColumn("Preview Foto", width="medium"),
                "Status Foto": st.column_config.TextColumn("Status AI", width="medium"),
                "Koreksi": st.column_config.SelectboxColumn(
                    "Tandai Jika Normal",
                    options=["", "NORMAL"],
                    required=False
                )
            },
            hide_index=True,
            use_container_width=True,
            key="editor_koreksi_anomali"
        )
        
        if st.button("💾 Simpan Koreksi (Anomali -> Normal)"):
            baris_dikoreksi = edited_df[edited_df["Koreksi"] != ""]
            if len(baris_dikoreksi) == 0:
                st.warning("Belum ada data yang dikoreksi.")
            else:
                berhasil = 0
                for index, row in baris_dikoreksi.iterrows():
                    url = row["Preview"]
                    if url and url != "Tidak Ada Foto":
                        supabase.table("koreksi_foto").insert({
                            "url_foto": url,
                            "label_benar": "NORMAL"
                        }).execute()
                        berhasil += 1
                st.success(f"Berhasil menyimpan {berhasil} koreksi ke Supabase!")
                st.rerun()

    elif current_filter == "Normal Saja":
        df_filtered["Koreksi"] = ""
        edited_df = st.data_editor(
            df_filtered[["Nama Customer", "Preview", "Status Foto", "Status Aplikasi", "Koreksi"]],
            column_config={
                "Preview": st.column_config.ImageColumn("Preview Foto", width="medium"),
                "Status Foto": st.column_config.TextColumn("Status AI", width="medium"),
                "Koreksi": st.column_config.SelectboxColumn(
                    "Tandai Jika Anomali",
                    options=["", "ANOMALI"],
                    required=False
                )
            },
            hide_index=True,
            use_container_width=True,
            key="editor_koreksi_normal"
        )
        
        if st.button("💾 Simpan Koreksi (Normal -> Anomali)"):
            baris_dikoreksi = edited_df[edited_df["Koreksi"] != ""]
            if len(baris_dikoreksi) == 0:
                st.warning("Belum ada data yang dikoreksi.")
            else:
                berhasil = 0
                for index, row in baris_dikoreksi.iterrows():
                    url = row["Preview"]
                    if url and url != "Tidak Ada Foto":
                        supabase.table("koreksi_foto").insert({
                            "url_foto": url,
                            "label_benar": "ANOMALI"
                        }).execute()
                        berhasil += 1
                st.success(f"Berhasil menyimpan {berhasil} koreksi ke Supabase!")
                st.rerun()
    
    else:
        st.data_editor(
            df_filtered[["Nama Customer", "Preview", "Status Foto", "Status Aplikasi"]],
            column_config={
                "Preview": st.column_config.ImageColumn("Preview Foto", width="medium"),
                "Status Foto": st.column_config.TextColumn("Status AI", width="medium"),
            },
            hide_index=True,
            use_container_width=True,
            disabled=True
        )
    
    # Fitur Download
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False)
    st.download_button(
        label="📥 Download Hasil Analisis Lengkap (Excel)",
        data=output.getvalue(),
        file_name="Hasil_Analisis_Anomali.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="download_excel_hasil"
    )
