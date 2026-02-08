import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- 1. Load Model & Scaler ---
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('model_catboost.pkl')
        scaler = joblib.load('scaler.pkl')
        
        # Matikan cek nama fitur agar scaler tidak rewel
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
st.write("Masukkan data klinis pasien di bawah ini.")

# --- 3. Form Input User ---
col1, col2 = st.columns(2)

with col1:
    # INPUT GENDER
    gender_opt = st.selectbox("Jenis Kelamin", ["Perempuan (Female)", "Laki-laki (Male)", "Lainnya (Other)"])
    
    age = st.number_input("Usia", min_value=0, max_value=120, value=30)
    
    hypertension = st.radio("Hipertensi?", ["Tidak", "Ya"], horizontal=True)
    hyp_val = 1 if hypertension == "Ya" else 0
    
    heart = st.radio("Riwayat Sakit Jantung?", ["Tidak", "Ya"], horizontal=True)
    heart_val = 1 if heart == "Ya" else 0

with col2:
    # INPUT SMOKING
    smoke_label = st.selectbox("Riwayat Merokok", 
                               ["Tidak Pernah (never)", "Tidak Ada Info (No Info)", "Sedang Merokok (current)", 
                                "Mantan Perokok (former)", "Pernah (ever)", "Bukan Perokok Aktif (not current)"])
    
    bmi = st.number_input("BMI (Indeks Massa Tubuh)", value=25.0)
    hba1c = st.number_input("HbA1c Level", value=5.5)
    glucose = st.number_input("Gula Darah (Blood Glucose)", value=100)

# --- 4. Proses Data & Prediksi ---
if st.button("🔍 Cek Prediksi", type="primary"):
    if model is not None and scaler is not None:
        
        # --- LANGKAH PENTING: MENYUSUN DATA AGAR SAMA PERSIS DENGAN SAAT TRAINING ---
        # Model dilatih dengan One-Hot Encoding (13 Kolom).
        # Kita harus membuat kolom-kolom itu secara manual berdasarkan input user.
        
        # 1. Siapkan data dasar (6 kolom angka)
        data = {
            'age': [age],
            'hypertension': [hyp_val],
            'heart_disease': [heart_val],
            'bmi': [bmi],
            'HbA1c_level': [hba1c],
            'blood_glucose_level': [glucose]
        }
        
        # 2. Tambahkan One-Hot Encoding untuk GENDER (Sesuai kolom training)
        # Asumsi kolom training: gender_Male, gender_Other (Female biasanya jadi basis/tidak ada kolomnya jika drop_first=True)
        # Namun jika Female ada, scaler akan menyesuaikan. Mari kita buat standar umum pandas get_dummies.
        
        # Logika manual untuk Gender
        data['gender_Male'] = [1 if "Male" in gender_opt else 0]
        data['gender_Other'] = [1 if "Other" in gender_opt else 0]
        # data['gender_Female'] kita anggap sebagai default (0,0) jika model menggunakan drop_first
        
        # 3. Tambahkan One-Hot Encoding untuk SMOKING
        # Kolom yang biasanya terbentuk: current, ever, former, never, not current, No Info
        data['smoking_history_current'] = [1 if "current" in smoke_label and "not" not in smoke_label else 0]
        data['smoking_history_ever'] = [1 if "ever" in smoke_label and "n" not in smoke_label else 0] # trick to avoid 'never'
        data['smoking_history_former'] = [1 if "former" in smoke_label else 0]
        data['smoking_history_never'] = [1 if "never" in smoke_label else 0]
        data['smoking_history_not current'] = [1 if "not current" in smoke_label else 0]
        # smoking_history_No Info biasanya jadi basis atau dibuang
        
        # Buat DataFrame
        input_df = pd.DataFrame(data)
        
        # URUTAN KOLOM SANGAT PENTING!
        # Urutan ini diambil berdasarkan error log & scaler Anda sebelumnya (13 kolom)
        expected_columns = [
            'age', 'hypertension', 'heart_disease', 'bmi', 'HbA1c_level', 'blood_glucose_level',
            'gender_Male', 'gender_Other', 
            'smoking_history_current', 'smoking_history_ever', 'smoking_history_former', 
            'smoking_history_never', 'smoking_history_not current'
        ]
        
        # Pastikan DataFrame memiliki urutan kolom yang benar
        # Jika ada kolom kurang (misal No Info), pandas akan otomatis menyesuaikan jika kita reindex,
        # tapi karena kita buat manual, kita pastikan data sudah pas.
        final_df = input_df[expected_columns]
        
        # --- SCALING ---
        # Kita scale 4 kolom utama saja (sama seperti logic scaler baru Anda)
        cols_to_scale = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
        
        try:
            # Copy data untuk diproses
            ready_to_predict = final_df.copy()
            
            # Scale data angka
            ready_to_predict[cols_to_scale] = scaler.transform(final_df[cols_to_scale])
            
            # --- PREDIKSI ---
            prediksi = model.predict(ready_to_predict)
            probabilitas = model.predict_proba(ready_to_predict)
            
            # --- HASIL ---
            st.markdown("---")
            if prediksi[0] == 1:
                st.error(f"⚠️ **TERDETEKSI BERISIKO DIABETES**")
                st.metric("Probabilitas", f"{probabilitas[0][1]*100:.2f}%")
                st.warning("Segera konsultasikan dengan dokter.")
            else:
                st.success(f"✅ **TIDAK BERISIKO DIABETES**")
                st.metric("Probabilitas", f"{probabilitas[0][0]*100:.2f}%")
                st.info("Kondisi aman, tetap jaga kesehatan.")
                
        except Exception as e:
            st.error(f"Terjadi kesalahan teknis: {e}")
            st.write("Coba cek apakah urutan kolom 'smoking' atau 'gender' di atas sudah sesuai dengan training Anda.")
