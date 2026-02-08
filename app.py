import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- 1. Load Model & Scaler ---
# Menggunakan cache agar data tidak diload berulang kali
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('model_catboost.pkl')
        scaler = joblib.load('scaler.pkl')
        
        # --- PERBAIKAN PENTING (FIX ERROR) ---
        # Kita matikan pengecekan nama fitur pada scaler.
        # Ini mencegah error "ValueError: The feature names should match..."
        # yang sering terjadi karena beda versi Scikit-Learn.
        if hasattr(scaler, 'feature_names_in_'):
            scaler.feature_names_in_ = None
            
        return model, scaler
    except Exception as e:
        st.error(f"Error loading files: {e}")
        return None, None

model, scaler = load_assets()

# --- 2. Judul Halaman ---
st.set_page_config(page_title="Prediksi Diabetes", page_icon="🩺")
st.title("🩺 Sistem Prediksi Risiko Diabetes (CatBoost)")
st.write("Masukkan data klinis pasien di bawah ini untuk melihat prediksi risiko diabetes.")

# --- 3. Form Input User ---
col1, col2 = st.columns(2)

with col1:
    # Input Gender (Langsung diubah ke angka)
    gender_opt = st.selectbox("Jenis Kelamin", ["Perempuan", "Laki-laki"])
    gender = 0 if gender_opt == "Perempuan" else 1
    
    age = st.number_input("Usia", min_value=0, max_value=120, value=30)
    
    # Hipertensi & Jantung
    hypertension = st.radio("Hipertensi?", ["Tidak", "Ya"], horizontal=True)
    hyp_val = 1 if hypertension == "Ya" else 0
    
    heart = st.radio("Riwayat Sakit Jantung?", ["Tidak", "Ya"], horizontal=True)
    heart_val = 1 if heart == "Ya" else 0

with col2:
    # Input Smoking (Mapping harus SESUAI dengan saat training)
    smoke_label = st.selectbox("Riwayat Merokok", 
                               ["Tidak Pernah (never)", "Tidak Ada Info", "Sedang Merokok (current)", 
                                "Mantan Perokok (former)", "Pernah (ever)", "Bukan Perokok Aktif (not current)"])
    
    smoke_map = {
        "Tidak Pernah (never)": 0, "Tidak Ada Info": 1, "Sedang Merokok (current)": 2,
        "Mantan Perokok (former)": 3, "Pernah (ever)": 4, "Bukan Perokok Aktif (not current)": 5
    }
    smoke_val = smoke_map[smoke_label]
    
    bmi = st.number_input("BMI (Indeks Massa Tubuh)", value=25.0)
    hba1c = st.number_input("HbA1c Level", value=5.5)
    glucose = st.number_input("Gula Darah (Blood Glucose)", value=100)

# --- 4. Proses Prediksi ---
if st.button("🔍 Cek Prediksi", type="primary"):
    if model is not None and scaler is not None:
        # Susun data input ke dalam DataFrame
        # Urutan kolom harus SAMA PERSIS dengan urutan saat training
        input_data = pd.DataFrame([[gender, age, hyp_val, heart_val, smoke_val, bmi, hba1c, glucose]],
                                  columns=['gender', 'age', 'hypertension', 'heart_disease', 
                                           'smoking_history', 'bmi', 'HbA1c_level', 'blood_glucose_level'])
        
        # --- PROSES SCALING ---
        cols_to_scale = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
        
        # Copy data agar aman
        final_data = input_data.copy()
        
        try:
            # Karena kita sudah set feature_names_in_ = None di atas,
            # scaler akan menerima data ini tanpa protes soal nama kolom.
            final_data[cols_to_scale] = scaler.transform(input_data[cols_to_scale])
            
            # --- PREDIKSI ---
            prediksi = model.predict(final_data)
            probabilitas = model.predict_proba(final_data)
            
            # --- TAMPILAN HASIL ---
            st.markdown("---")
            if prediksi[0] == 1:
                st.error(f"⚠️ **TERDETEKSI BERISIKO DIABETES**")
                st.metric("Tingkat Keyakinan (Probabilitas)", f"{probabilitas[0][1]*100:.2f}%")
                st.warning("Saran: Segera konsultasikan dengan dokter untuk pemeriksaan lebih lanjut.")
            else:
                st.success(f"✅ **TIDAK BERISIKO DIABETES**")
                st.metric("Tingkat Keyakinan (Probabilitas)", f"{probabilitas[0][0]*100:.2f}%")
                st.info("Saran: Tetap jaga pola makan dan olahraga teratur.")
                
        except Exception as e:
            st.error(f"Terjadi kesalahan saat memproses data: {e}")
            st.write("Detail error untuk debugging:", e)
