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

# --- KONFIGURASI ---
# GANTI DENGAN ID FILE GOOGLE DRIVE ANDA (Lihat petunjuk di bawah)
GDRIVE_MODEL_ID = "1whizQYpbOhyvsPejGwb9i2iW6u3Q6iAl" 
MODEL_PATH = "model_percobaan.h5"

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

model_cnn = download_and_load_model()

st.title("🔍 AI Cloud - Deteksi Anomali Foto Nasabah")
st.write("Aplikasi berjalan permanen di Streamlit Cloud. Model tersimpan di Google Drive.")

if 'df_hasil' not in st.session_state:
    st.session_state.df_hasil = None

uploaded_file = st.file_uploader("Upload File Excel (REPORT BOOKING.xlsx)", type=["xlsx"])

def analyze_photo(url, model):
    try:
        response = requests.get(url, timeout=10)
        img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        img_resized = cv2.resize(img, (224, 224))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_array = np.expand_dims(img_rgb, axis=0)
        pred = model.predict(img_array, verbose=0)[0][0]
        return "ANOMALI" if pred < 0.5 else "NORMAL"
    except:
        return "ERROR"

if uploaded_file:
    if st.button("Mulai Analisis"):
        df = pd.read_excel(uploaded_file)
        kolom_foto = next((c for c in df.columns if "Foto Nasabah" in str(c)), None)
        kolom_status = next((c for c in df.columns if "Status Aplikasi" in str(c)), None)
        
        results = []
        progress_bar = st.progress(0)
        for index, row in df.iterrows():
            status_app = str(row[kolom_status]).lower() if kolom_status else ""
            if "extend" in status_app:
                results.append("DIABAIKAN (Extend)")
            else:
                results.append(analyze_photo(row[kolom_foto], model_cnn))
            progress_bar.progress((index + 1) / len(df))
        
        df["Status Foto"] = results
        st.session_state.df_hasil = df

if st.session_state.df_hasil is not None:
    df = st.session_state.df_hasil
    kolom_foto = next((c for c in df.columns if "Foto Nasabah" in str(c)), None)
    
    st.subheader("Daftar Anomali & Koreksi")
    df_anomali = df[(df["Status Foto"] != "NORMAL") & (df["Status Foto"] != "DIABAIKAN (Extend)")].copy()
    
    if len(df_anomali) > 0:
        df_anomali["Pilih Normal"] = False
        
        edited_df = st.data_editor(
            df_anomali[["Kode Produk", "Nama Customer", kolom_foto, "Status Foto", "Pilih Normal"]],
            column_config={
                kolom_foto: st.column_config.ImageColumn("Preview Foto", width="medium"),
                "Pilih Normal": st.column_config.CheckboxColumn("Tandai Normal", default=False)
            },
            hide_index=True,
            use_container_width=True
        )
        
        if st.button("💾 Simpan & Latih Ulang AI (Sementara)"):
            baris_normal = edited_df[edited_df["Pilih Normal"] == True]
            
            if len(baris_normal) > 0:
                os.makedirs('Dataset_Foto/Normal', exist_ok=True)
                os.makedirs('Dataset_Foto/Anomali', exist_ok=True)
                
                for _, row in baris_normal.iterrows():
                    url = row[kolom_foto]
                    response = requests.get(url)
                    with open(f"Dataset_Foto/Normal/foto_{random.randint(1000,9999)}.jpg", 'wb') as f:
                        f.write(response.content)
                
                st.write("Melatih ulang AI dengan data baru... (Mohon tunggu)")
                
                train_ds = tf.keras.utils.image_dataset_from_directory(
                  'Dataset_Foto',
                  image_size=(224, 224),
                  batch_size=8
                )
                
                model_cnn.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
                for images, labels in train_ds.take(1):
                    model_cnn.fit(images, labels, epochs=1, verbose=0)
                
                st.success("AI berhasil dilatih ulang! (Model baru aktif selama aplikasi berjalan).")
            else:
                st.warning("Tidak ada foto yang dicentang.")

    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False)
    st.download_button("📥 Download Excel Hasil", data=output.getvalue(), file_name="Hasil_AI.xlsx")
