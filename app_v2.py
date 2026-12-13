import streamlit as st
import pandas as pd
import cv2
import numpy as np
import requests
from io import BytesIO
from PIL import Image
from ultralytics import YOLO
from supabase import create_client
import torch
import torchvision.transforms as transforms
import torchvision.models as models
from huggingface_hub import hf_hub_download

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Deteksi Anomali V3 (ConvNeXt)", page_icon="🔍", layout="wide")

# --- INISIALISASI SUPABASE ---
@st.cache_resource
def init_supabase():
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])

supabase = init_supabase()

# --- 1. MUAT MODEL (YOLO WAJAH + CONVNEXT LAYAR) ---
@st.cache_resource(show_spinner="Mengunduh model AI (ConvNeXt & YOLO)...")
def load_models():
    # A. Unduh & Muat YOLO Wajah dari Supabase
    url_model_wajah = "https://zwetzowqctenqplfpqlj.supabase.co/storage/v1/object/public/model-anomali-v2/yolov8n-face.pt"
    r_wajah = requests.get(url_model_wajah)
    with open("yolov8n-face.pt", "wb") as f:
        f.write(r_wajah.content)
    model_wajah = YOLO("yolov8n-face.pt")

    # B. Unduh & Muat ConvNeXt-Tiny dari Hugging Face Hub
    try:
        model_path = hf_hub_download(
            repo_id="Kevin1611/Model-Layar-ConvNext", 
            filename="best_model (1).pth"
        )
        
        # Inisialisasi arsitektur ConvNeXt-Tiny
        model_layar = models.convnext_tiny(weights=None)
        
        # Sesuaikan layer terakhir untuk 2 kelas (0: Direct, 1: Screen)
        num_ftrs = model_layar.classifier[2].in_features
        model_layar.classifier[2] = torch.nn.Linear(num_ftrs, 2) 
        
        # Muat checkpoint
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
        state_dict = checkpoint['model_state_dict']
        
        # --- PERBAIKAN: Membersihkan prefix nama layer ---
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('model.'):
                new_state_dict[k[6:]] = v
            elif k.startswith('module.'):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
                
        model_layar.load_state_dict(new_state_dict)
        model_layar.eval() # Mode prediksi
    except Exception as e:
        st.error(f"Gagal memuat model ConvNeXt: {e}")
        model_layar = None

    return model_wajah, model_layar

model_wajah, model_convnext = load_models()

# --- 2. FUNGSI SOP 4 LAPISAN ---
def cek_anomali(image_bytes):
    img_array = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    img_bgr = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img_bgr is None: return "ANOMALI: Gambar Rusak"

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Lapisan 1: Deteksi Gelap
    if np.mean(gray) < 20: 
        return "ANOMALI: Foto Blank/Gelap"
    
    # Lapisan 2: Deteksi Buram
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    if blur_score < 15: 
        return f"ANOMALI: Foto Buram Parah (Skor: {blur_score:.2f})"

    # Lapisan 3: Deteksi Wajah (YOLO)
    wajah_results = model_wajah(img_bgr, verbose=False)
    if not wajah_results[0].boxes:
        return "ANOMALI: Tidak Ada Wajah Manusia"

    # Lapisan 4: Deteksi Foto Layar (CONVNEXT-TINY)
    if model_convnext is not None:
        # Konversi BGR (OpenCV) ke RGB (PIL)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        
        # Preprocessing standar ConvNeXt
        preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        img_tensor = preprocess(img_pil).unsqueeze(0)
        
        with torch.no_grad():
            outputs = model_convnext(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            
            # Kelas 0: Direct, Kelas 1: Screen. Kita cek probabilitas kelas 1
            skor_layar = probabilities[1].item()

        # Jika probabilitas foto layar > 50%, anggap ANOMALI
        if skor_layar > 0.50: 
            return f"ANOMALI: Foto Layar (ConvNeXt: {skor_layar*100:.1f}%)"

    return "NORMAL: Foto Nasabah Valid"

# --- 3. UI STREAMLIT ---
st.markdown('<p style="font-size: 2.5rem; font-weight: bold; color: #1E88E5;">🔍 Sistem Deteksi Anomali V3 (ConvNeXt)</p>', unsafe_allow_html=True)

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

    if current_filter in ["Anomali Saja", "Normal Saja"]:
        df_filtered["Koreksi"] = ""
        
        edited_df = st.data_editor(
            df_filtered[["Nama Customer", "Preview", "Status Foto", "Status Aplikasi", "Koreksi"]],
            column_config={
                "Preview": st.column_config.ImageColumn("Preview Foto", width="medium"),
                "Status Foto": st.column_config.TextColumn("Status AI", width="medium"),
                "Koreksi": st.column_config.SelectboxColumn(
                    "Koreksi Manual",
                    help="Pilih label yang benar",
                    options=["", "NORMAL", "ANOMALI"],
                    required=False
                )
            },
            hide_index=True,
            use_container_width=True,
            key=f"editor_koreksi_{current_filter}"
        )
        
        if st.button(f"💾 Simpan Koreksi ({current_filter})"):
            baris_dikoreksi = edited_df[edited_df["Koreksi"] != ""]
            
            if len(baris_dikoreksi) == 0:
                st.warning("Belum ada data yang dikoreksi.")
            else:
                berhasil = 0
                urls_dikoreksi = []
                
                for index, row in baris_dikoreksi.iterrows():
                    url = row["Preview"]
                    label = row["Koreksi"]
                    if url and url != "Tidak Ada Foto":
                        try:
                            supabase.table("koreksi_foto").insert({
                                "url_foto": url,
                                "label_benar": label
                            }).execute()
                            berhasil += 1
                            urls_dikoreksi.append(url)
                        except Exception as e:
                            st.error(f"Gagal menyimpan baris {index}: {e}")
                
                if berhasil > 0:
                    st.success(f"Berhasil menyimpan {berhasil} koreksi ke Supabase!")
                    st.session_state.df_hasil = df[~df[kolom_foto].isin(urls_dikoreksi)]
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
