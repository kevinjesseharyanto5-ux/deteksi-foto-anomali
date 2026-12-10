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

# =====================================================================
# 🔥 PERUBAHAN ADA DI SINI: Menggunakan URL Publik, bukan API Supabase
# =====================================================================
@st.cache_resource(show_spinner="Sedang mengunduh model AI...")
def download_and_load_model():
    try:
        # URL Publik langsung ke file model kamu
        url_model = f"{SUPABASE_URL}/storage/v1/object/public/{BUCKET_NAME}/{FILE_NAME}"
        
        # Unduh menggunakan requests (lebih ringan & tidak kena timeout database)
        response = requests.get(url_model, timeout=60)
        response.raise_for_status() 
        
        with open(FILE_NAME, 'wb') as f:
            f.write(response.content)
            
        return load_model(FILE_NAME)
        
    except Exception as e:
        st.error(f"Gagal memuat model dari Supabase: {e}. Pastikan bucket berstatus PUBLIC dan file ada.")
        return None
# =====================================================================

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

# --- INISIALISASI SESSION STATE ---
if 'df_hasil' not in st.session_state:
    st.session_state.df_hasil = None
if 'df_anomali_data' not in st.session_state:
    st.session_state.df_anomali_data = None
if 'df_tebus_gadai' not in st.session_state:
    st.session_state.df_tebus_gadai = None
if 'menu' not in st.session_state:
    st.session_state.menu = "Upload & Mulai Analisis"
if 'editor_anomali_state' not in st.session_state:
    st.session_state.editor_anomali_state = None

# --- SIDEBAR (Hanya Tombol Navigasi) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3972/3972347.png", width=100)
    st.markdown("---")
    
    if st.button("📂 Upload & Mulai Analisis", use_container_width=True):
        st.session_state.menu = "Upload & Mulai Analisis"
    if st.button("📊 Hasil Analisis Foto", use_container_width=True):
        st.session_state.menu = "Hasil Analisis Foto"
    if st.button("📋 Anomali Data", use_container_width=True):
        st.session_state.menu = "Anomali Data"
    if st.button("🔄 Tebus Gadai Fiktif", use_container_width=True):
        st.session_state.menu = "Tebus Gadai Fiktif"

# --- KONTEN UTAMA ---
st.markdown('<p class="main-header">🔍 Sistem Deteksi Anomali Foto Nasabah</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Mendeteksi anomali foto, data transaksi, dan indikasi tebus gadai.</p>', unsafe_allow_html=True)

if st.session_state.menu == "Upload & Mulai Analisis":
    with st.container():
        st.markdown("#### 📂 Upload Data")
        uploaded_file = st.file_uploader("Pilih file Excel (REPORT BOOKING.xlsx atau BOOKING RINGROAD.xlsx)", type=["xlsx"], label_visibility="collapsed")

    if uploaded_file:
        if st.button("🚀 Mulai Analisis"):
            df = pd.read_excel(uploaded_file)
            st.session_state.editor_anomali_state = None # Reset koreksi
            
            # --- 1. CEK ANOMALI DATA ---
            st.info("⏳ Tahap 1: Cek Anomali Data...")
            t1_start = time.time()
            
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
            t1_end = time.time()
            st.success(f"✅ Tahap 1 Selesai dalam {t1_end - t1_start:.2f} detik.")
            
            # --- 2. CEK TEBUS GADAI ---
            st.info("⏳ Tahap 2: Cek Tebus Gadai (Fiktif)...")
            t2_start = time.time()
            
            tebus_gadai = []
            if "Tgl Pelunasan" in df.columns and "Tgl Cair" in df.columns and "Karat" in df.columns and "Berat" in df.columns:
                df_lunas = df[['Tgl Pelunasan', 'Karat', 'Berat', 'Nama Customer', 'Status Aplikasi', 'Foto Nasabah']].copy()
                df_lunas.columns = ['Tgl', 'Karat_Lunas', 'Berat_Lunas', 'Nama_Lunas', 'Status_Lunas', 'Foto_Lunas']
                
                df_cair = df[['Tgl Cair', 'Karat', 'Berat', 'Nama Customer', 'Status Aplikasi', 'Foto Nasabah']].copy()
                df_cair.columns = ['Tgl', 'Karat_Cair', 'Berat_Cair', 'Nama_Cair', 'Status_Cair', 'Foto_Cair']
                
                merged = pd.merge(df_lunas, df_cair, on='Tgl')
                
                anomali = merged[
                    (abs(merged['Karat_Lunas'] - merged['Karat_Cair']) < 0.1) & 
                    (abs(merged['Berat_Lunas'] - merged['Berat_Cair']) < 0.1) &
                    (~merged['Status_Cair'].str.lower().str.contains("extend", na=False))
                ]
                
                for idx, row in anomali.iterrows():
                    tebus_gadai.append({
                        "No": idx + 1,
                        "Tanggal": row['Tgl'],
                        "Karat": row['Karat_Lunas'],
                        "Berat": row['Berat_Lunas'],
                        "Foto Barang (Lunas)": row['Foto_Lunas'],
                        "Foto Barang (Gadai Baru)": row['Foto_Cair']
                    })
            
            df_tebus_gadai = pd.DataFrame(tebus_gadai)
            t2_end = time.time()
            st.success(f"✅ Tahap 2 Selesai dalam {t2_end - t2_start:.2f} detik.")
            
            # --- 3. CEK ANOMALI FOTO ---
            st.info("⏳ Tahap 3: Analisis Foto Nasabah dengan AI (CNN)...")
            t3_start = time.time()
            
            kolom_foto_list = [c for c in df.columns if "Foto Nasabah" in str(c)]
            if not kolom_foto_list:
                kolom_foto_list = [c for c in df.columns if "Foto" in str(c) and "Nasabah" in str(c)]
            
            kolom_foto = kolom_foto_list[-1] if kolom_foto_list else None
            kolom_status = next((c for c in df.columns if "Status" in str(c) and "Aplikasi" in str(c)), None)
            
            if not kolom_foto:
                st.error("Kolom 'Foto Nasabah' tidak ditemukan di file Excel Anda.")
            else:
                results = []
                progress_bar = st.progress(0)
                status_text = st.empty()
                time_text = st.empty()
                
                start_time = time.time()
                total_foto = len(df)
                
                for index, row in df.iterrows():
                    nama = row.get("Nama Customer", "-")
                    status_text.text(f"Menganalisis foto {index + 1}/{total_foto}: {nama}...")
                    
                    elapsed_time = time.time() - start_time
                    if index > 0:
                        avg_time = elapsed_time / (index + 1)
                        remaining = (total_foto - (index + 1)) * avg_time
                        time_text.text(f"Estimasi sisa waktu: {remaining:.0f} detik")
                    
                    status_app = str(row[kolom_status]).lower() if kolom_status else ""
                    if "extend" in status_app:
                        results.append("DIABAIKAN (Extend)")
                    else:
                        try:
                            url_foto = str(row[kolom_foto]).strip()
                            if url_foto == "" or url_foto.lower() == "nan":
                                results.append("FOTO KOSONG")
                                continue
                                
                            response = requests.get(url_foto, timeout=5)
                            img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
                            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                            img_resized = cv2.resize(img, (224, 224))
                            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
                            img_array = np.expand_dims(img_rgb, axis=0)
                            pred = model_cnn.predict(img_array, verbose=0)[0][0]
                            results.append("ANOMALI" if pred < 0.5 else "NORMAL")
                        except Exception as e:
                            results.append("ERROR")
                    
                    progress_bar.progress((index + 1) / total_foto)
                    time.sleep(0.5) # Jeda anti-blokir S3
                
                status_text.text("Analisis Selesai!")
                time_text.empty()
                df["Status Foto"] = results
                st.session_state.df_hasil = df
                st.session_state.df_anomali_data = df_anomali_data
                st.session_state.df_tebus_gadai = df_tebus_gadai
                
                t3_end = time.time()
                st.success(f"✅ Tahap 3 Selesai dalam {t3_end - t3_start:.2f} detik.")
                
                total_time = (t1_end - t1_start) + (t2_end - t2_start) + (t3_end - t3_start)
                st.balloons()
                st.success(f"🎉 Seluruh Analisis Selesai dalam {total_time:.2f} detik!")

elif st.session_state.menu == "Hasil Analisis Foto":
    if st.session_state.df_hasil is None:
        st.warning("Silakan lakukan analisis terlebih dahulu di halaman 'Upload & Mulai Analisis'.")
    else:
        df = st.session_state.df_hasil
        kolom_foto_list = [c for c in df.columns if "Foto Nasabah" in str(c)]
        if not kolom_foto_list:
            kolom_foto_list = [c for c in df.columns if "Foto" in str(c) and "Nasabah" in str(c)]
        kolom_foto = kolom_foto_list[-1] if kolom_foto_list else "Foto Nasabah"
        
        kolom_kode = next((c for c in df.columns if "Kode" in str(c) and "Produk" in str(c)), "Kode Produk")
        kolom_nama = next((c for c in df.columns if "Nama" in str(c) and "Customer" in str(c)), "Nama Customer")
        kolom_sbg = next((c for c in df.columns if "SBG" in str(c)), "No SBG")
        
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
        
        df_anomali = df[(df["Status Foto"] != "NORMAL") & (df["Status Foto"] != "DIABAIKAN (Extend)")].copy()
        
        if len(df_anomali) == 0:
            st.success("Luar biasa! Tidak ada foto anomali yang terdeteksi. 🎉")
        else:
            if st.session_state.editor_anomali_state is None:
                df_anomali["Pilih Normal"] = False
                st.session_state.editor_anomali_state = df_anomali
            else:
                df_anomali = st.session_state.editor_anomali_state
            
            edited_df = st.data_editor(
                df_anomali[[kolom_kode, kolom_sbg, kolom_nama, kolom_foto, "Status Foto", "Pilih Normal"]],
                column_config={
                    kolom_foto: st.column_config.ImageColumn("Preview Foto", width="medium"),
                    "Status Foto": st.column_config.TextColumn("Status AI", width="medium"),
                    "Pilih Normal": st.column_config.CheckboxColumn("✅ Tandai Normal", default=False)
                },
                hide_index=True,
                use_container_width=True,
                key="editor_anomali"
            )
            
            st.markdown("---")
            if st.button("💾 Simpan Koreksi & Update Model ke Cloud"):
                if "editor_anomali" in st.session_state:
                    edited_df = st.session_state["editor_anomali"]
                    baris_normal = edited_df[edited_df["Pilih Normal"] == True]
                else:
                    baris_normal = pd.DataFrame()
                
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

elif st.session_state.menu == "Anomali Data":
    if st.session_state.df_anomali_data is None:
        st.warning("Silakan lakukan analisis terlebih dahulu di halaman 'Upload & Mulai Analisis'.")
    else:
        st.header("📋 Hasil Analisis Data (Anomali Transaksi)")
        df_anomali_data = st.session_state.df_anomali_data
        if len(df_anomali_data) == 0:
            st.success("Tidak ada anomali data transaksi yang terdeteksi. 🎉")
        else:
            st.warning(f"Ditemukan {len(df_anomali_data)} baris dengan anomali data transaksi.")
            st.dataframe(df_anomali_data, use_container_width=True)

elif st.session_state.menu == "Tebus Gadai Fiktif":
    if st.session_state.df_tebus_gadai is None:
        st.warning("Silakan lakukan analisis terlebih dahulu di halaman 'Upload & Mulai Analisis'.")
    else:
        st.header("🔄 Hasil Cek Tebus Gadai (Fiktif)")
        df_tebus_gadai = st.session_state.df_tebus_gadai
        if len(df_tebus_gadai) == 0:
            st.success("Tidak ada indikasi tebus gadai fiktif yang terdeteksi. 🎉")
        else:
            st.warning(f"Ditemukan {len(df_tebus_gadai)} indikasi tebus gadai fiktif.")
            st.dataframe(
                df_tebus_gadai,
                column_config={
                    "Foto Barang (Lunas)": st.column_config.ImageColumn("Foto Lunas"),
                    "Foto Barang (Gadai Baru)": st.column_config.ImageColumn("Foto Gadai Baru")
                },
                use_container_width=True
            )

# Tombol Download (Hanya muncul jika data sudah ada)
if st.session_state.df_hasil is not None:
    st.divider()
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        st.session_state.df_hasil.to_excel(writer, index=False, sheet_name='Hasil_Analisis')
        if st.session_state.df_anomali_data is not None:
            st.session_state.df_anomali_data.to_excel(writer, index=False, sheet_name='Anomali_Data')
        if st.session_state.df_tebus_gadai is not None:
            st.session_state.df_tebus_gadai.to_excel(writer, index=False, sheet_name='Tebus_Gadai')
    st.download_button(
        label="📥 Download Excel Hasil (Foto, Data, Tebus Gadai)",
        data=output.getvalue(),
        file_name="Hasil_Deteksi_AI.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary"
    )
