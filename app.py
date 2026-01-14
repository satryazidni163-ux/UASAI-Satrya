import streamlit as st
import pandas as pd
import pickle
import os

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(page_title="HeartGuard AI", page_icon="❤️")

# --- 2. FUNGSI LOAD DATA (DIPERBAIKI) ---
def load_resources():
    resources = {}
    try:
        # List file yang dibutuhkan
        files_to_load = {
            'model': 'heart_model.pkl',
            'Sex': 'le_Sex.pkl',
            'ChestPainType': 'le_ChestPainType.pkl',
            'RestingECG': 'le_RestingECG.pkl',
            'ExerciseAngina': 'le_ExerciseAngina.pkl',
            'ST_Slope': 'le_ST_Slope.pkl'
        }
        
        for key, filename in files_to_load.items():
            if os.path.exists(filename):
                with open(filename, 'rb') as f:
                    resources[key] = pickle.load(f)
            else:
                st.error(f"❌ File **{filename}** tidak ditemukan di folder!")
                return None # Berhenti jika ada file kurang
        return resources
    except Exception as e:
        st.error(f"Error saat loading: {e}")
        return None

# Panggil fungsi load
res = load_resources()

# --- 3. TAMPILAN UI (HANYA MUNCUL JIKA RES BERHASIL DI-LOAD) ---
st.title("❤️ HeartGuard: Sistem Prediksi Gagal Jantung")

if res is None:
    st.warning("Aplikasi tidak dapat berjalan karena file model/.pkl tidak lengkap di folder VS Code Anda.")
    st.info("Pastikan semua file .pkl hasil download dari Colab sudah dipindahkan ke folder yang sama dengan app.py")
else:
    st.markdown("Aplikasi Machine Learning untuk menganalisis risiko penyakit jantung.")
    
    st.sidebar.header("Input Data Pasien")

    # Form Input
    age = st.sidebar.number_input("Usia", 1, 100, 40)
    resting_bp = st.sidebar.number_input("Tekanan Darah (Resting BP)", 50, 250, 120)
    cholesterol = st.sidebar.number_input("Kolesterol", 0, 600, 200)
    fasting_bs = st.sidebar.selectbox("Gula Darah Puasa > 120 mg/dl?", [0, 1], format_func=lambda x: "Ya" if x == 1 else "Tidak")
    max_hr = st.sidebar.number_input("Detak Jantung Maksimal", 50, 220, 150)
    oldpeak = st.sidebar.number_input("Oldpeak (Depresi ST)", 0.0, 6.0, 0.0)

    # Input Kategorikal menggunakan data dari Encoder
    sex = st.sidebar.selectbox("Jenis Kelamin", res['Sex'].classes_)
    cp_type = st.sidebar.selectbox("Tipe Nyeri Dada", res['ChestPainType'].classes_)
    rest_ecg = st.sidebar.selectbox("Hasil ECG", res['RestingECG'].classes_)
    angina = st.sidebar.selectbox("Angina Akibat Olahraga", res['ExerciseAngina'].classes_)
    slope = st.sidebar.selectbox("Kemiringan ST (ST Slope)", res['ST_Slope'].classes_)

    if st.button("Analisis Risiko Sekarang"):
        # Transformasi input
        input_data = pd.DataFrame([{
            'Age': age,
            'Sex': res['Sex'].transform([sex])[0],
            'ChestPainType': res['ChestPainType'].transform([cp_type])[0],
            'RestingBP': resting_bp,
            'Cholesterol': cholesterol,
            'FastingBS': fasting_bs,
            'RestingECG': res['RestingECG'].transform([rest_ecg])[0],
            'MaxHR': max_hr,
            'ExerciseAngina': res['ExerciseAngina'].transform([angina])[0],
            'Oldpeak': oldpeak,
            'ST_Slope': res['ST_Slope'].transform([slope])[0]
        }])

        prediction = res['model'].predict(input_data)[0]
        prob = res['model'].predict_proba(input_data)[0][1]

        st.divider()
        if prediction == 1:
            st.error(f"### ⚠️ RISIKO TINGGI ({prob:.1%})")
            st.write("Disarankan konsultasi ke dokter spesialis jantung.")
        else:
            st.success(f"### ✅ RISIKO RENDAH ({prob:.1%})")
            st.write("Jantung terpantau dalam kondisi normal.")

st.info("Catatan: Hanya untuk tujuan edukasi.")