import streamlit as st
import pandas as pd
import requests
import cv2
import numpy as np
from io import BytesIO
import tensorflow as tf
from tensorflow.keras.models import load_model
import os
import gdown
import random
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="AI Deteksi Anomali Foto", page_icon="🔍", layout="wide")

# --- KONFIGURASI MODEL & DRIVE ---
GDRIVE_MODEL_ID = "1whizQYpbOhyvsPejGwb9i2iW6u3Q6iAl"
MODEL_PATH = "model_percobaan.h5"
FOLDER_ID = "1JKEXzZaqoCR-BZEvSqwQ-UwUIczmql0" # ID Folder Model_AI di Google Drive

@st.cache_resource
def download_and_load_model():
    if not os.path.exists(MODEL_PATH):
        url = f'https://drive.google.com/uc?id={GDRIVE_MODEL_ID}'
        gdown.download(url, MODEL_PATH, quiet=False)
    try:
        return load_model(MODEL_PATH)
    except Exception as e:
        st.error(f"Gagal memuat model: {e}")
        return None

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .main-header { font-size: 2.5rem; color: #1E88E5; font-weight: bold; margin-bottom: 0px; }
    .sub-header { font-size: 1.2rem; color: #555; margin-bottom: 20px; }
    .stButton>button { background-color: #1E88E5; color: white; border-radius: 8px; border: none; padding: 10px 24px; font-weight: bold; }
    .stButton>button:hover { background-color: #1565C0; }
    </style>
""", unsafe_allow_html=True)

model_cnn = download_and_load_model()

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3972/3972347.png", width=100)
    st.markdown("### Panel Kontrol")
    st.info("Aplikasi ini menggunakan AI (CNN) untuk mendeteksi anomali foto nasabah.")
    st.divider()
    st.markdown("**Status Sistem:**")
    if model_cnn:
        st.success("✅ AI Model Aktif")
    else:
        st.error("❌ AI Model Gagal Dimuat")

# --- KONTEN UTAMA ---
st.markdown('<p class="main-header">🔍 Sistem Deteksi Anomali Foto Nasabah</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Mendeteksi foto Blank, Buram, dan Re-photo (Layar) menggunakan Kecerdasan Buatan.</p>', unsafe_allow_html=True)

if 'df_hasil' not in st.session_state:
    st.session_state.df_hasil = None

with st.container():
    st.markdown("#### 📂 Upload Data")
    uploaded_file = st.file_uploader("Pilih file Excel (REPORT BOOKING.xlsx)", type=["xlsx"], label_visibility="collapsed")

if uploaded_file:
    if st.button("🚀 Mulai Analisis AI"):
        df = pd.read_excel(uploaded_file)
        
        # PERBAIKAN: Hanya mencari kolom yang mengandung "Foto Nasabah"
        kolom_foto = next((c for c in df.columns if "Foto Nasabah" in str(c) or ("Foto" in str(c) and "Nasabah" in str(c))), None)
        
        if not kolom_foto:
            st.error("Kolom 'Foto Nasabah' tidak ditemukan di file Excel Anda. Pastikan nama kolomnya persis 'Foto Nasabah'.")
        else:
            kolom_status = next((c for c in df.columns if "Status" in str(c) and "Aplikasi" in str(c)), None)
            kolom_kode = next((c for c in df.columns if "Kode" in str(c) and "Produk" in str(c)), "Kode Produk")
            kolom_nama = next((c for c in df.columns if "Nama" in str(c) and "Customer" in str(c)), "Nama Customer")
            
            results = []
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for index, row in df.iterrows():
                status_text.text(f"Menganalisis foto {index + 1} dari {len(df)}...")
                status_app = str(row[kolom_status]).lower() if kolom_status else ""
                if "extend" in status_app:
                    results.append("DIABAIKAN (Extend)")
                else:
                    try:
                        response = requests.get(row[kolom_foto], timeout=5)
                        img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
                        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                        img_resized = cv2.resize(img, (224, 224))
                        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                        img_array = np.expand_dims(img_rgb, axis=0)
                        pred = model_cnn.predict(img_array, verbose=0)[0][0]
                        results.append("ANOMALI" if pred < 0.5 else "NORMAL")
                    except:
                        results.append("ERROR")
                
                progress_bar.progress((index + 1) / len(df))
            
            df["Status Foto"] = results
            st.session_state.df_hasil = df
            status_text.text("Analisis Selesai!")
            st.success("Analisis berhasil diselesaikan.")

if st.session_state.df_hasil is not None:
    df = st.session_state.df_hasil
    
    kolom_foto = next((c for c in df.columns if "Foto Nasabah" in str(c) or ("Foto" in str(c) and "Nasabah" in str(c))), "Foto Nasabah")
    kolom_kode = next((c for c in df.columns if "Kode" in str(c) and "Produk" in str(c)), "Kode Produk")
    kolom_nama = next((c for c in df.columns if "Nama" in str(c) and "Customer" in str(c)), "Nama Customer")
    
    st.divider()
    
    total_data = len(df)
    total_anomali = len(df[df["Status Foto"] == "ANOMALI"])
    total_normal = len(df[df["Status Foto"] == "NORMAL"])
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Foto Diperiksa", total_data)
    col2.metric("Foto Normal", total_normal, delta="Aman", delta_color="normal")
    col3.metric("Foto Anomali", total_anomali, delta="Perlu Cek", delta_color="inverse")
    
    st.divider()
    st.markdown("### ⚠️ Daftar Baris yang Anomali & Koreksi")
    
    df_anomali = df[(df["Status Foto"] != "NORMAL") & (df["Status Foto"] != "DIABAIKAN (Extend)")].copy()
    
    if len(df_anomali) == 0:
        st.success("Luar biasa! Tidak ada foto anomali yang terdeteksi. 🎉")
    else:
        df_anomali["Pilih Normal"] = False
        
        edited_df = st.data_editor(
            df_anomali[[kolom_kode, kolom_nama, kolom_foto, "Status Foto", "Pilih Normal"]],
            column_config={
                kolom_foto: st.column_config.ImageColumn("Preview Foto", width="medium"),
                "Status Foto": st.column_config.TextColumn("Status AI", width="medium"),
                "Pilih Normal": st.column_config.CheckboxColumn("✅ Tandai Normal", default=False)
            },
            hide_index=True,
            use_container_width=True
        )
        
        st.markdown("---")
        if st.button("💾 Simpan Koreksi & Update Model ke Google Drive"):
            baris_normal = edited_df[edited_df["Pilih Normal"] == True]
            
            if len(baris_normal) > 0:
                os.makedirs('Dataset_Foto/Normal', exist_ok=True)
                
                for _, row in baris_normal.iterrows():
                    url = row[kolom_foto]
                    response = requests.get(url)
                    with open(f"Dataset_Foto/Normal/foto_{random.randint(1000,9999)}.jpg", 'wb') as f:
                        f.write(response.content)
                
                st.info("Melatih ulang AI dengan data baru... (Mohon tunggu)")
                
                train_ds = tf.keras.utils.image_dataset_from_directory(
                  'Dataset_Foto',
                  image_size=(224, 224),
                  batch_size=8
                )
                
                model_cnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
                for images, labels in train_ds.take(1):
                    model_cnn.fit(images, labels, epochs=1, verbose=0)
                
                st.info("Mengunggah model baru ke Google Drive...")
                try:
                    local_model_path = "model_percobaan.h5"
                    model_cnn.save(local_model_path)
                    
                    creds_dict = dict(st.secrets["gcp_service_account"])
                    creds = service_account.Credentials.from_service_account_info(
                        creds_dict, scopes=['https://www.googleapis.com/auth/drive']
                    )
                    service = build('drive', 'v3', credentials=creds)
                    
                    # 1. Buat file baru di folder Model_AI (ID: FOLDER_ID)
                    file_metadata = {'name': 'model_percobaan.h5', 'parents': [FOLDER_ID]}
                    media = MediaFileUpload(local_model_path, mimetype='application/octet-stream')
                    new_file = service.files().create(body=file_metadata, media_body=media, fields='id').execute()
                    
                    # 2. Hapus file lama berdasarkan ID (jika ada) agar tidak duplikat
                    try:
                        service.files().delete(fileId=GDRIVE_MODEL_ID).execute()
                    except:
                        pass # Abaikan jika file lama sudah tidak ada
                    
                    st.success(f"✅ Model BARU berhasil disimpan permanen ke Google Drive! (ID Baru: {new_file['id']})")
                except Exception as e:
                    st.error(f"❌ Gagal menyimpan ke Drive: {e}")
            else:
                st.warning("Belum ada data yang dicentang.")
                    
    st.divider()
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False)
    st.download_button(
        label="📥 Download Excel Hasil",
        data=output.getvalue(),
        file_name="Hasil_Deteksi_AI.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary"
    )
