import streamlit as st
import pandas as pd
import joblib

# 1. Konfigurasi Halaman
st.set_page_config(page_title="Titanic Survival Prediction", page_icon="🚢", layout="centered")

# 2. Header Aplikasi
st.title("🚢 Titanic Survival Prediction App")
st.write("""
Aplikasi web sederhana ini memprediksi kemungkinan keselamatan penumpang kapal Titanic.
Silakan masukkan data penumpang pada form di bawah ini.
""")

st.markdown("---")

# 3. Load Model (menggunakan cache agar tidak diload berulang kali setiap ada interaksi)
@st.cache_resource
def load_model():
    # Load model pipeline yang sudah di-training
    return joblib.load('model.joblib')

model = load_model()

# 4. Form Input Data
st.subheader("📝 Masukkan Data Penumpang")

# Menggunakan kolom agar tampilan form lebih rapi
col1, col2 = st.columns(2)

with col1:
    # Input Kategori & Pclass
    pclass = st.selectbox(
        "Ticket Class (Pclass)", 
        options=[1, 2, 3], 
        help="1 = 1st Class, 2 = 2nd Class, 3 = 3rd Class"
    )
    sex = st.selectbox(
        "Sex", 
        options=["male", "female"]
    )
    embarked = st.selectbox(
        "Port of Embarkation (Embarked)", 
        options=["S", "C", "Q"], 
        help="S = Southampton, C = Cherbourg, Q = Queenstown"
    )

with col2:
    # Input Numerik
    sibsp = st.number_input(
        "Number of Siblings/Spouses (SibSp)", 
        min_value=0, max_value=10, value=0, step=1
    )
    parch = st.number_input(
        "Number of Parents/Children (Parch)", 
        min_value=0, max_value=10, value=0, step=1
    )
    fare = st.number_input(
        "Passenger Fare (Fare)", 
        min_value=0.0, max_value=1000.0, value=32.20, step=0.1
    )

st.markdown("---")

# 5. Tombol Prediksi dan Logikanya
if st.button("🔮 Prediksi Keselamatan", use_container_width=True):
    # Menyusun data input menjadi DataFrame dengan nama kolom persis seperti saat training
    input_df = pd.DataFrame({
        'Pclass': [pclass],
        'Sex': [sex],
        'SibSp': [sibsp],
        'Parch': [parch],
        'Fare': [fare],
        'Embarked': [embarked]
    })
    
    # Menampilkan loading spinner saat memprediksi (opsional tapi bagus untuk UI)
    with st.spinner('Menganalisis data...'):
        # Melakukan prediksi
        prediction = model.predict(input_df)
        
    # Menampilkan hasil
    st.subheader("Hasil Prediksi:")
    if prediction[0] == 1:
        st.success("🎉 Penumpang diprediksi **SELAMAT** (Survived)!")
        st.balloons()
    else:
        st.error("💀 Penumpang diprediksi **TIDAK SELAMAT** (Did not survive).")