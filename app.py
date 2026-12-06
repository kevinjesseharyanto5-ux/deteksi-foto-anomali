import streamlit as st
import pandas as pd
import requests
import cv2
import numpy as np
from io import BytesIO
import tensorflow as tf
from tensorflow.keras.models import load_model
import os
import random
from supabase import create_client
import time

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="AI Deteksi Anomali Foto", page_icon="🔍", layout="wide")

# --- KONFIGURASI SUPABASE ---
SUPABASE_URL = st.secrets["SUPABASE_URL"]
SUPABASE_KEY = st.secrets["SUPABASE_KEY"]
BUCKET_NAME = "model-ai"
FILE_NAME = "model_percobaan.h5"

supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

@st.cache_resource
def download_and_load_model():
    try:
        res = supabase.storage.from_(BUCKET_NAME).download(FILE_NAME)
        with open(FILE_NAME, 'wb') as f:
            f.write(res)
        return load_model(FILE_NAME)
    except Exception as e:
        st.error(f"Gagal memuat model dari Supabase: {e}. Pastikan model sudah diunggah ke bucket.")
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

# --- INISIALISASI SESSION STATE (PENTING) ---
if 'df_hasil' not in st.session_state:
    st.session_state.df_hasil = None
if 'df_anomali_data' not in st.session_state:
    st.session_state.df_anomali_data = None
if 'df_tebus_gadai' not in st.session_state:
    st.session_state.df_tebus_gadai = None

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3972/3972347.png", width=100)
    st.markdown("### Panel Kontrol")
    st.info("Aplikasi ini mendeteksi anomali foto (CNN), anomali data transaksi, dan indikasi tebus gadai fiktif.")
    st.divider()
    st.markdown("**Status Sistem:**")
    if model_cnn:
        st.success("✅ AI Model Aktif (dari Supabase)")
    else:
        st.error("❌ AI Model Gagal Dimuat")

# --- KONTEN UTAMA ---
st.markdown('<p class="main-header">🔍 Sistem Deteksi Anomali Foto Nasabah</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Mendeteksi anomali foto, data transaksi, dan indikasi tebus gadai.</p>', unsafe_allow_html=True)

with st.container():
    st.markdown("#### 📂 Upload Data")
    uploaded_file = st.file_uploader("Pilih file Excel (REPORT BOOKING.xlsx atau BOOKING RINGROAD.xlsx)", type=["xlsx"], label_visibility="collapsed")

if uploaded_file:
    if st.button("🚀 Mulai Analisis"):
        df = pd.read_excel(uploaded_file)
        
        # --- 1. CEK ANOMALI DATA (Rule-Based) ---
        anomali_data = []
        for index, row in df.iterrows():
            alasan = []
            
            try:
                ltv = float(row.get("LTV", 0))
                if ltv > 90: alasan.append(f"LTV Tinggi ({ltv}%)")
            except: pass
            
            try:
                ovd = float(row.get("OVD", 0))
                if ovd > 0: alasan.append(f"Tunggakan ({ovd} hari)")
                elif ovd < -365: alasan.append(f"OVD Tidak Wajar ({ovd} hari)")
            except: pass
            
            try:
                tgl_register = pd.to_datetime(row.get("Tgl Register"), errors='coerce')
                tgl_cair = pd.to_datetime(row.get("Tgl Cair"), errors='coerce')
                tgl_lunas = pd.to_datetime(row.get("Tgl Pelunasan"), errors='coerce')
                if pd.notna(tgl_register) and pd.notna(tgl_cair) and tgl_cair < tgl_register:
                    alasan.append("Tgl Cair < Tgl Register")
                if pd.notna(tgl_cair) and pd.notna(tgl_lunas) and tgl_lunas < tgl_cair:
                    alasan.append("Tgl Pelunasan < Tgl Cair")
            except: pass
            
            try:
                status = str(row.get("Status Aplikasi", "")).strip()
                if status == "" or status.lower() == "nan":
                    alasan.append("Status Aplikasi Kosong")
            except: pass
                
            try:
                foto = str(row.get("Foto Nasabah", "")).strip()
                if foto == "" or foto.lower() == "nan":
                    alasan.append("Foto Nasabah Kosong")
            except: pass
            
            if alasan:
                anomali_data.append({
                    "Baris": index + 2,
                    "Nama Customer": row.get("Nama Customer", "-"),
                    "Kode Produk": row.get("Kode Produk", "-"),
                    "Alasan Anomali Data": ", ".join(alasan)
                })
        
        df_anomali_data = pd.DataFrame(anomali_data)
        
        # --- 2. CEK TEBUS GADAI (Optimized) ---
        tebus_gadai = []
        if "Tgl Pelunasan" in df.columns and "Tgl Cair" in df.columns and "Karat" in df.columns and "Berat" in df.columns:
            df['Tgl Pelunasan_dt'] = pd.to_datetime(df['Tgl Pelunasan'], errors='coerce')
            df['Tgl Cair_dt'] = pd.to_datetime(df['Tgl Cair'], errors='coerce')
            
            for date, group_lunas in df.groupby('Tgl Pelunasan_dt'):
                if pd.isna(date): continue
                
                group_cair = df[df['Tgl Cair_dt'] == date]
                
                for _, row_lunas in group_lunas.iterrows():
                    for _, row_cair in group_cair.iterrows():
                        try:
                            karat_lunas = float(row_lunas.get("Karat", 0))
                            berat_lunas = float(row_lunas.get("Berat", 0))
                            karat_cair = float(row_cair.get("Karat", 0))
                            berat_cair = float(row_cair.get("Berat", 0))
                            
                            if abs(karat_lunas - karat_cair) < 0.1 and abs(berat_lunas - berat_cair) < 0.1:
                                status_cair = str(row_cair.get("Status Aplikasi", "")).strip().lower()
                                if "extend" not in status_cair:
                                    tebus_gadai.append({
                                        "Baris Lunas": row_lunas.name + 2,
                                        "Nama Customer Lunas": row_lunas.get("Nama Customer", "-"),
                                        "Baris Cair Baru": row_cair.name + 2,
                                        "Nama Customer Cair Baru": row_cair.get("Nama Customer", "-"),
                                        "Tanggal": date.date(),
                                        "Karat": karat_lunas,
                                        "Berat": berat_lunas,
                                        "Status Baru": status_cair
                                    })
                        except: pass
        
        df_tebus_gadai = pd.DataFrame(tebus_gadai)
        
        # --- 3. CEK ANOMALI FOTO (AI CNN) ---
        kolom_foto = next((c for c in df.columns if "Foto Nasabah" in str(c) or ("Foto" in str(c) and "Nasabah" in str(c))), None)
        kolom_status = next((c for c in df.columns if "Status" in str(c) and "Aplikasi" in str(c)), None)
        
        if not kolom_foto:
            st.error("Kolom 'Foto Nasabah' tidak ditemukan di file Excel Anda.")
        else:
            results = []
            progress_bar = st.progress(0)
            status_text = st.empty()
            time_text = st.empty()
            
            start_time = time.time()
            
            # Batasi analisis foto agar tidak terlalu lama (misal 50 foto pertama)
            MAX_FOTO = 50
            total_dianalisis = min(len(df), MAX_FOTO)
            
            for index, row in df.iterrows():
                if index >= MAX_FOTO:
                    results.append("TIDAK DIANALISIS (Batas)")
                    continue
                
                status_text.text(f"Menganalisis foto {index + 1} dari {total_dianalisis}...")
                
                elapsed_time = time.time() - start_time
                if index > 0:
                    avg_time = elapsed_time / (index + 1)
                    remaining = (total_dianalisis - (index + 1)) * avg_time
                    time_text.text(f"Estimasi sisa waktu: {remaining:.0f} detik")
                
                status_app = str(row[kolom_status]).lower() if kolom_status else ""
                if "extend" in status_app:
                    results.append("DIABAIKAN (Extend)")
                else:
                    try:
                        response = requests.get(row[kolom_foto], timeout=3)
                        img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
                        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                        img_resized = cv2.resize(img, (224, 224))
                        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                        img_array = np.expand_dims(img_rgb, axis=0)
                        pred = model_cnn.predict(img_array, verbose=0)[0][0]
                        results.append("ANOMALI" if pred < 0.5 else "NORMAL")
                    except:
                        results.append("ERROR")
                
                progress_bar.progress((index + 1) / total_dianalisis)
            
            status_text.text("Analisis Selesai!")
            time_text.empty()
            df["Status Foto"] = results
            st.session_state.df_hasil = df
            st.session_state.df_anomali_data = df_anomali_data
            st.session_state.df_tebus_gadai = df_tebus_gadai
            st.success("Analisis berhasil diselesaikan.")

# --- MENAMPILKAN HASIL ---
if st.session_state.df_hasil is not None:
    df = st.session_state.df_hasil
    df_anomali_data = st.session_state.df_anomali_data
    df_tebus_gadai = st.session_state.df_tebus_gadai
    kolom_foto = next((c for c in df.columns if "Foto Nasabah" in str(c) or ("Foto" in str(c) and "Nasabah" in str(c))), "Foto Nasabah")
    kolom_kode = next((c for c in df.columns if "Kode" in str(c) and "Produk" in str(c)), "Kode Produk")
    kolom_nama = next((c for c in df.columns if "Nama" in str(c) and "Customer" in str(c)), "Nama Customer")
    
    # --- TAB 1: HASIL ANALISIS FOTO ---
    st.header("📊 Hasil Analisis Foto")
    total_data = len(df)
    total_anomali = len(df[df["Status Foto"] == "ANOMALI"])
    total_normal = len(df[df["Status Foto"] == "NORMAL"])
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Foto Diperiksa", total_data)
    col2.metric("Foto Normal", total_normal, delta="Aman", delta_color="normal")
    col3.metric("Foto Anomali", total_anomali, delta="Perlu Cek", delta_color="inverse")
    
    st.divider()
    st.subheader("⚠️ Daftar Baris Foto yang Anomali & Koreksi")
    
    df_anomali = df[(df["Status Foto"] != "NORMAL") & (df["Status Foto"] != "DIABAIKAN (Extend)") & (df["Status Foto"] != "TIDAK DIANALISIS (Batas)")].copy()
    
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
        if st.button("💾 Simpan Koreksi & Update Model ke Cloud"):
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
                
                st.info("Mengunggah model baru ke Supabase...")
                try:
                    local_model_path = "model_percobaan.h5"
                    model_cnn.save(local_model_path)
                    
                    with open(local_model_path, 'rb') as f:
                        supabase.storage.from_(BUCKET_NAME).upload(
                            path=FILE_NAME,
                            file=f,
                            file_options={"upsert": "true"}
                        )
                    
                    st.success("✅ Model BARU berhasil disimpan permanen ke Supabase!")
                except Exception as e:
                    st.error(f"❌ Gagal menyimpan ke Supabase: {e}")
            else:
                st.warning("Belum ada data yang dicentang.")
    
    st.divider()
    
    # --- TAB 2: HASIL ANALISIS DATA ---
    st.header("📋 Hasil Analisis Data (Anomali Transaksi)")
    if df_anomali_data is None or len(df_anomali_data) == 0:
        st.success("Tidak ada anomali data transaksi yang terdeteksi. 🎉")
    else:
        st.warning(f"Ditemukan {len(df_anomali_data)} baris dengan anomali data transaksi.")
        st.dataframe(df_anomali_data, use_container_width=True)

    # --- TAB 3: HASIL CEK TEBUS GADAI ---
    st.divider()
    st.header("🔄 Hasil Cek Tebus Gadai (Fiktif)")
    if df_tebus_gadai is None or len(df_tebus_gadai) == 0:
        st.success("Tidak ada indikasi tebus gadai fiktif yang terdeteksi. 🎉")
    else:
        st.warning(f"Ditemukan {len(df_tebus_gadai)} indikasi tebus gadai fiktif.")
        st.dataframe(df_tebus_gadai, use_container_width=True)

    # Tombol Download
    st.divider()
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Hasil_Analisis')
        if df_anomali_data is not None:
            df_anomali_data.to_excel(writer, index=False, sheet_name='Anomali_Data')
        if df_tebus_gadai is not None:
            df_tebus_gadai.to_excel(writer, index=False, sheet_name='Tebus_Gadai')
    st.download_button(
        label="📥 Download Excel Hasil (Foto, Data, Tebus Gadai)",
        data=output.getvalue(),
        file_name="Hasil_Deteksi_AI.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary"
    )
