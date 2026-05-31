import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Set page layout agar tampilan lebar dan profesional
st.set_page_config(page_title="SPK AHP - HR Analytics", layout="wide")

# ==========================================
# 1. LOAD & PREPROCESS DATA
# ==========================================
@st.cache_data
def load_data():
    # Membaca data langsung dari file dataset verbatim
    df = pd.read_csv("aug_train.csv")
    
    # Mengambil sampel 300 data teratas (Memenuhi ketentuan minimal 250 baris data)
    df_sample = df.head(300).copy()
    
    # Pemetaan Kategori ke Nilai Numerik (Skoring Kriteria Alternatif)
    df_sample['C1'] = df_sample['city_development_index']
    df_sample['C2'] = df_sample['relevent_experience'].map({'Has relevent experience': 1.0, 'No relevent experience': 0.5})
    df_sample['C3'] = df_sample['education_level'].map({'PhD': 1.0, 'Masters': 0.8, 'Graduate': 0.6, 'High School': 0.4, 'Primary School': 0.2}).fillna(0.5)
    
    # Pembersihan kolom pengalaman kerja
    def clean_exp(val):
        if pd.isna(val): return 2.0
        if '>' in str(val): return 21.0
        if '<' in str(val): return 0.5
        return float(val)
    df_sample['C4'] = df_sample['experience'].apply(clean_exp)
    df_sample['C5'] = df_sample['training_hours'] # Sifat kriteria: COST
    
    return df_sample

# Load dataset ke dalam aplikasi
df_clean = load_data()
kriteria_list = ["City Dev (C1)", "Rel Experience (C2)", "Edu Level (C3)", "Experience (C4)", "Training Hours (C5)"]

# ==========================================
# 2. NAVIGASI LAYOUT (SIDEBAR / TABS)
# ==========================================
st.sidebar.title("Navigasi Menu")
menu = st.sidebar.radio("Pilih Halaman:", ["Profil Kelompok", "Halaman Data", "Hitung SPK AHP"])

# ==========================================
# HALAMAN 1: PROFIL KELOMPOK
# ==========================================
if menu == "Profil Kelompok":
    st.title("Anggota Kelompok")
    st.markdown("---")
    
    col1, col2,col3 = st.columns(3)
    with col1:
        st.subheader("Anggota 1")
        st.info("**Nama:** Aqbil Wildan\n\n**NIM:** 12324045")
    with col2:
        st.subheader("Anggota 2")
        st.info("**Nama:** Davi Kembaren\n\n**NIM:** 12324")
    with col3:
        st.subheader("Anggota 3")
        st.info("**Nama:** Muhammad Zaky \n\n**NIM:** 123240222")
        

# ==========================================
# HALAMAN 2: HALAMAN DATA
# ==========================================
elif menu == "Halaman Data":
    st.title("Dataset- HR Analytics")
    st.write("Menampilkan dataset ter-preprocess dari file `aug_train.csv.csv`.")
    
    # Menampilkan dataset mentah dalam bentuk tabel interaktif sesuai ketentuan teknis
    st.dataframe(df_clean[['enrollee_id', 'city_development_index', 'relevent_experience', 'education_level', 'experience', 'training_hours']], use_container_width=True)
    st.caption(f"Menampilkan total {len(df_clean)} baris data kandidat (Syarat minimal 250 baris terpenuhi)[cite: 1].")

# ==========================================
# HALAMAN 3: HITUNG SPK AHP
# ==========================================
elif menu == "Hitung SPK AHP":
    st.title("Perhitungan Eksplisit Metode AHP")
    st.write("Silakan tentukan nilai perbandingan tingkat kepentingan antar-kriteria di bawah ini (Skala 1-9 Saaty):")
    
    # Sediakan minimal 3 input widget interaktif dinamis (Di sini kita siapkan 10 kombinasi pasang untuk n=5)
    st.subheader("Input Perbandingan Berpasangan Kriteria")
    col1, col2 = st.columns(2)
    
    with col1:
        v12 = st.slider("Seberapa penting City Dev (C1) dibanding Rel Experience (C2)?", 1.0, 9.0, 1.0, step=1.0)
        v13 = st.slider("Seberapa penting City Dev (C1) dibanding Edu Level (C3)?", 1.0, 9.0, 2.0, step=1.0)
        v14 = st.slider("Seberapa penting City Dev (C1) dibanding Experience (C4)?", 1.0, 9.0, 3.0, step=1.0)
        v15 = st.slider("Seberapa penting City Dev (C1) dibanding Training Hours (C5)?", 1.0, 9.0, 4.0, step=1.0)
        v23 = st.slider("Seberapa penting Rel Experience (C2) dibanding Edu Level (C3)?", 1.0, 9.0, 1.0, step=1.0)
    with col2:
        v24 = st.slider("Seberapa penting Rel Experience (C2) dibanding Experience (C4)?", 1.0, 9.0, 2.0, step=1.0)
        v25 = st.slider("Seberapa penting Rel Experience (C2) dibanding Training Hours (C5)?", 1.0, 9.0, 3.0, step=1.0)
        v34 = st.slider("Seberapa penting Edu Level (C3) dibanding Experience (C4)?", 1.0, 9.0, 1.0, step=1.0)
        v35 = st.slider("Seberapa penting Edu Level (C3) dibanding Training Hours (C5)?", 1.0, 9.0, 2.0, step=1.0)
        v45 = st.slider("Seberapa penting Experience (C4) dibanding Training Hours (C5)?", 1.0, 9.0, 1.0, step=1.0)

    # Membentuk Matriks Perbandingan Berpasangan (Ukuran 5x5)
    A = np.ones((5, 5))
    A[0, 1], A[0, 2], A[0, 3], A[0, 4] = v12, v13, v14, v15
    A[1, 2], A[1, 3], A[1, 4] = v23, v24, v25
    A[2, 3], A[2, 4] = v34, v35
    A[3, 4] = v45
    
    # Mengisi nilai kebalikan/reciprocal pada matriks (segitiga bawah)
    for i in range(5):
        for j in range(5):
            if i > j:
                A[i, j] = 1 / A[j, i]

    # Menampilkan Proses SPK: Matriks Perbandingan Berpasangan (Wajib Syarat AHP)
    st.markdown("---")
    st.subheader("🔢 Matriks Perbandingan Berpasangan Kriteria")
    df_matriks = pd.DataFrame(A, columns=kriteria_list, index=kriteria_list)
    st.dataframe(df_matriks.style.format("{:.3f}"), use_container_width=True)

    # --- MATEMATIKA PERHITUNGAN AHP & NILAI CR ---
    kolom_sum = A.sum(axis=0)
    matriks_normalisasi = A / kolom_sum
    bobot_kriteria = matriks_normalisasi.mean(axis=1) # Hasil Nilai Bobot Eigenvector Kriteria
    
    # Hitung Rasio Konsistensi (Consistency Ratio)
    lambda_max = np.sum(kolom_sum * bobot_kriteria)
    n = 5
    CI = (lambda_max - n) / (n - 1)
    RI = 1.12 # Ketetapan baku tabel Random Index untuk n=5
    CR = CI / RI

    # Menampilkan Nilai Consistency Ratio (CR) di UI (Wajib Syarat AHP)
    st.subheader("🔍 Uji Validitas Konsistensi")
    col_cr1, col_cr2 = st.columns(2)
    with col_cr1:
        st.metric(label="Consistency Ratio (CR)", value=f"{CR:.4f}")
    with col_cr2:
        if CR < 0.10:
            st.success("Status: KONSISTEN! Tombol kalkulasi perangkingan di bawah aktif.")
            is_disabled = False
        else:
            st.error("Status: TIDAK KONSISTEN! Silakan atur kembali kombinasi nilai slider di atas hingga CR < 0.10.")
            is_disabled = True

    # Tombol Eksekusi Perhitungan SPK (Proses tidak berjalan otomatis sebelum dipicu tombol)
    st.markdown("---")
    if st.button("🚀 Hitung & Tampilkan Perangkingan Akhir", type="primary", disabled=is_disabled):
        
        # Tampilkan Prioritas Bobot Kriteria Hasil AHP
        st.subheader("💡 Bobot Prioritas Kriteria Hasil AHP")
        df_bobot = pd.DataFrame({"Kriteria": kriteria_list, "Bobot Akhir (Eigenvector)": bobot_kriteria})
        st.dataframe(df_bobot.style.format({"Bobot Akhir (Eigenvector)": "{:.4f}"}), use_container_width=True)
        
        # --- SINTESIS/NORMALISASI ALTERNATIF DAN PERANGKINGAN ---
        matrix_alt = df_clean[['enrollee_id', 'C1', 'C2', 'C3', 'C4', 'C5']].copy()
        
        # Normalisasi (C1, C2, C3, C4 = Benefit; C5 = Cost)
        matrix_alt['N1'] = matrix_alt['C1'] / matrix_alt['C1'].max()
        matrix_alt['N2'] = matrix_alt['C2'] / matrix_alt['C2'].max()
        matrix_alt['N3'] = matrix_alt['C3'] / matrix_alt['C3'].max()
        matrix_alt['N4'] = matrix_alt['C4'] / matrix_alt['C4'].max()
        matrix_alt['N5'] = matrix_alt['C5'].min() / matrix_alt['C5'] # Rumus pembagian Cost
        
        # Perkalian nilai matriks alternatif ternormalisasi dengan bobot kriteria hasil perhitungan AHP
        matrix_alt['Skor_Akhir'] = (
            (matrix_alt['N1'] * bobot_kriteria[0]) +
            (matrix_alt['N2'] * bobot_kriteria[1]) +
            (matrix_alt['N3'] * bobot_kriteria[2]) +
            (matrix_alt['N4'] * bobot_kriteria[3]) +
            (matrix_alt['N5'] * bobot_kriteria[4])
        )
        
        # Tabel Hasil Perangkingan (Diurutkan dari Peringkat 1 tertinggi ke terendah)
        st.subheader("🏆 Hasil Perangkingan Kandidat Terbaik (Top 15)")
        hasil_ranking = matrix_alt[['enrollee_id', 'Skor_Akhir']].sort_values(by='Skor_Akhir', ascending=False).reset_index(drop=True)
        hasil_ranking.index += 1 # Mengubah index baris agar dimulai dari angka 1 (Peringkat 1)
        
        st.dataframe(hasil_ranking.head(15), use_container_width=True)
        
      # ==========================================
        # VISUALISASI GRAFIK (Hanya Menggunakan Matplotlib Murni)
        # ==========================================
        st.subheader("📊 Visualisasi Grafik Hasil Akhir")
        top_10 = hasil_ranking.head(10)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        
        # Sumbu X (posisi bar)
        x_pos = np.arange(len(top_10))
        
        # Membuat bar chart kustom menggunakan Matplotlib murni
        bars = ax.bar(
            x_pos, 
            top_10['Skor_Akhir'], 
            color='#1f77b4', # Warna biru formal
            edgecolor='black', 
            alpha=0.8
        )
        
        # Labeling dan Penamaan Judul Grafik
        ax.set_title("Top 10 Kandidat Data Scientist Terbaik Berdasarkan AHP", fontsize=14, fontweight='bold', pad=15)
        ax.set_xlabel("Enrollee ID", fontsize=11, labelpad=10)
        ax.set_ylabel("Skor Akhir SPK", fontsize=11, labelpad=10)
        
        # Memperbaiki set_xticks agar tidak error/warning di Matplotlib terbaru
        ax.set_xticks(x_pos)
        ax.set_xticklabels(top_10['enrollee_id'].astype(str), rotation=45)
        
        # 🔥 KUNCI PERBAIKAN: Mengatur batas sumbu Y dinamis berdasarkan data Top 10
        min_score = top_10['Skor_Akhir'].min()
        max_score = top_10['Skor_Akhir'].max()
        # Berikan sedikit ruang (padding) di bawah nilai min dan di atas nilai max
        ax.set_ylim(min_score - 0.02, max_score + 0.02)
        
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        
        # Memunculkan label teks presisi skor di atas setiap batang grafik
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), 
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        st.pyplot(fig) # Tampilkan visualisasi grafik tunggal ke UI Streamlit sesuai ketentuan AHP