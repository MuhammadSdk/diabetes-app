import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- 1. Load Model & Scaler ---
# Fungsi ini agar model hanya diload sekali saja biar ringan
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('model_catboost.pkl')
        scaler = joblib.load('scaler.pkl')
        return model, scaler
    except Exception as e:
        st.error(f"Error loading files: {e}")
        return None, None

model, scaler = load_assets()

# --- 2. Judul Halaman ---
st.title("🩺 Prediksi Risiko Diabetes (CatBoost)")
st.write("Masukkan data klinis pasien di bawah ini untuk melihat prediksi risiko.")

# --- 3. Form Input User ---
# Kita buat 2 kolom agar rapi
col1, col2 = st.columns(2)

with col1:
    # Input Gender (Langsung diubah ke angka sesuai encoding di notebook)
    # 0: Female, 1: Male (Asumsi encoding Anda seperti ini)
    gender_opt = st.selectbox("Jenis Kelamin", ["Perempuan", "Laki-laki"])
    gender = 0 if gender_opt == "Perempuan" else 1
    
    age = st.number_input("Usia", min_value=0, max_value=120, value=30)
    
    # Hipertensi & Jantung
    hypertension = st.radio("Hipertensi?", ["Tidak", "Ya"], horizontal=True)
    hyp_val = 1 if hypertension == "Ya" else 0
    
    heart = st.radio("Sakit Jantung?", ["Tidak", "Ya"], horizontal=True)
    heart_val = 1 if heart == "Ya" else 0

with col2:
    # Input Smoking (Mapping harus SESUAI dengan saat training)
    # Asumsi: never=0, No Info=1, current=2, former=3, ever=4, not current=5
    # Sesuaikan urutan list ini dengan urutan encoding di notebook Anda!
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
if st.button("🔍 Cek Prediksi"):
    if model is not None:
        # Susun data sesuai urutan kolom saat training
        # Urutan: gender, age, hypertension, heart_disease, smoking_history, bmi, HbA1c_level, blood_glucose_level
        input_data = pd.DataFrame([[gender, age, hyp_val, heart_val, smoke_val, bmi, hba1c, glucose]],
                                  columns=['gender', 'age', 'hypertension', 'heart_disease', 
                                           'smoking_history', 'bmi', 'HbA1c_level', 'blood_glucose_level'])
        
        # Lakukan Scaling (Wajib karena pakai MinMaxScaler saat training)
        cols_to_scale = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
        # Kita copy agar aman
        final_data = input_data.copy()
        final_data[cols_to_scale] = scaler.transform(input_data[cols_to_scale].to_numpy())
        
        # Prediksi
        prediksi = model.predict(final_data)
        probabilitas = model.predict_proba(final_data)
        
        st.markdown("---")
        if prediksi[0] == 1:
            st.error(f"⚠️ **TERDETEKSI BERISIKO DIABETES**")
            st.write(f"Tingkat Keyakinan Model: {probabilitas[0][1]*100:.2f}%")
        else:
            st.success(f"✅ **TIDAK BERISIKO DIABETES**")

            st.write(f"Tingkat Keyakinan Model: {probabilitas[0][0]*100:.2f}%")
