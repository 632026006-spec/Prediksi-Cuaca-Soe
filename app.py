import os
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import streamlit as st

st.set_page_config(
    page_title='Prediksi Cuaca Soe - NTT', page_icon='🌤️', layout='wide'
)


@st.cache_data
def load_data():
  base_dir = os.path.dirname(os.path.abspath(__file__))
  file_path = os.path.join(base_dir, 'data', 'cuaca_soe.csv')
  return pd.read_csv(file_path).dropna()


@st.cache_resource
def train_and_load_model(df):
  fitur = ['suhu_min', 'suhu_max', 'kelembapan', 'kecepatan_angin', 'curah_hujan']
  X = df[fitur]
  y = df['kondisi_cuaca']

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42
  )
  model = RandomForestClassifier(n_estimators=100, random_state=42)
  model.fit(X_train, y_train)

  y_pred = model.predict(X_test)
  return {
      'model': model,
      'fitur': fitur,
      'akurasi': accuracy_score(y_test, y_pred),
      'cm': confusion_matrix(y_test, y_pred),
      'report': classification_report(y_test, y_pred, output_dict=True),
      'classes': model.classes_,
  }


df = load_data()
artefak = train_and_load_model(df)
model = artefak['model']

# --- NAVIGASI SIDEBAR ---
st.sidebar.markdown('# 🌤️ Cuaca Soe, NTT')
st.sidebar.caption('📍 Kabupaten Timor Tengah Selatan')
st.sidebar.markdown('---')

menu = st.sidebar.radio(
    '🧭 Menu Navigasi:',
    [
        '🏠 Home',
        '📊 Dataset',
        '🔍 Exploration',
        '⚙️ Modeling',
        '📈 Evaluation',
        '🔮 Prediction',
        '📝 Conclusion',
    ],
)

st.sidebar.markdown('---')
st.sidebar.info(
    '💡 **Info Wilayah:**\nKota Soe berada di ketinggian ±856 mdpl dengan'
    ' iklim dataran tinggi yang sejuk.'
)

# --- HALAMAN 1: HOME ---
if menu == '🏠 Home':
  st.title('🌤️ Sistem Prediksi Cuaca Kota Soe (NTT)')
  st.markdown('##### Berbasis Machine Learning (Random Forest Classifier)')
  st.markdown('---')

  col1, col2, col3, col4 = st.columns(4)
  col1.metric('📍 Lokasi', 'Kota Soe, TTS', '856 mdpl')
  col2.metric('📅 Rentang Data', '2021 – 2026', f'{len(df)} Hari')
  col3.metric('🤖 Algoritma', 'Random Forest', '100 Trees')
  col4.metric('🎯 Akurasi Model', f"{artefak['akurasi']:.1%}", 'Data Uji')

  st.markdown('---')

  col_kiri, col_kanan = st.columns([1.3, 1])
  with col_kiri:
    st.subheader('📖 Latar Belakang')
    st.write(
        'Kota Soe merupakan ibu kota Kabupaten Timor Tengah Selatan (TTS),'
        ' Provinsi Nusa Tenggara Timur, yang terletak di wilayah pegunungan'
        ' Pulau Timor. Karakteristik topografi dataran tinggi membuat perubahan'
        ' suhu udara, kelembapan, serta intensitas curah hujan harian di'
        ' wilayah ini sangat dinamis dibandingkan daerah pesisir NTT lainnya.'
    )

    st.subheader('🎯 Tujuan Sistem')
    st.markdown("""
        * 🔍 **Eksplorasi Data:** Menganalisis pola cuaca historis harian Kota Soe tahun 2021–2026.
        * ⚙️ **Pemodelan:** Membangun model klasifikasi kondisi cuaca (*Cerah*, *Berawan*, *Hujan*).
        * 🔮 **Prediksi:** Menyediakan simulasi prediksi cuaca interaktif berbasis parameter meteorologi.
        """)

  with col_kanan:
    st.subheader('🌦️ Ringkasan Kondisi Cuaca Soe')
    fig_home = px.pie(
        df,
        names='kondisi_cuaca',
        hole=0.45,
        color='kondisi_cuaca',
        color_discrete_map={
            'Cerah': '#FDB813',
            'Berawan': '#90A4AE',
            'Hujan': '#29B6F6',
        },
    )
    fig_home.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=300)
    st.plotly_chart(fig_home, use_container_width=True)

# --- HALAMAN 2: DATASET ---
elif menu == '📊 Dataset':
  st.title('📊 Dataset Cuaca Kota Soe (2021–2026)')
  col1, col2, col3 = st.columns(3)
  col1.metric('Jumlah Data Harian', f'{df.shape[0]} Hari')
  col2.metric('Jumlah Variabel', f'{df.shape[1]} Kolom')
  col3.metric('Rentang Tahun', '2021 – 2026')

  st.subheader('📋 Pratinjau 50 Data Pertama')
  st.dataframe(df.head(50), use_container_width=True)

  st.subheader('📐 Statistik Deskriptif')
  st.dataframe(df.describe(), use_container_width=True)

# --- HALAMAN 3: EXPLORATION ---
elif menu == '🔍 Exploration':
  st.title('🔍 Eksplorasi Data Cuaca (EDA)')

  col1, col2 = st.columns(2)
  with col1:
    st.subheader('Proporsi Kondisi Cuaca')
    fig_pie = px.pie(
        df,
        names='kondisi_cuaca',
        title='Distribusi Cuaca di Kota Soe',
        hole=0.4,
        color='kondisi_cuaca',
        color_discrete_map={
            'Cerah': '#FDB813',
            'Berawan': '#90A4AE',
            'Hujan': '#29B6F6',
        },
    )
    st.plotly_chart(fig_pie, use_container_width=True)

  with col2:
    st.subheader('Hubungan Suhu Maksimum & Kelembapan')
    fig_scatter = px.scatter(
        df,
        x='suhu_max',
        y='kelembapan',
        color='kondisi_cuaca',
        title='Suhu Maksimum (°C) vs Kelembapan (%)',
        color_discrete_map={
            'Cerah': '#FDB813',
            'Berawan': '#90A4AE',
            'Hujan': '#29B6F6',
        },
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

  st.subheader('Tren Curah Hujan Harian')
  fig_line = px.line(
      df.tail(365),
      x='tanggal',
      y='curah_hujan',
      title='Curah Hujan 1 Tahun Terakhir (mm)',
  )
  st.plotly_chart(fig_line, use_container_width=True)

# --- HALAMAN 4: MODELING ---
elif menu == '⚙️ Modeling':
  st.title('⚙️ Arsitektur & Pemodelan Machine Learning')
  st.markdown("""
    ### 🌲 Algoritma: Random Forest Classifier
    Aplikasi ini menggunakan algoritma **Random Forest**, yaitu metode *ensemble learning* yang menggabungkan hasil dari 100 pohon keputusan (*Decision Trees*) untuk menentukan kategori cuaca paling akurat.
    
    ### 🛠️ Rincian Konfigurasi
    * **Variabel Input (X):** Suhu Minimum, Suhu Maksimum, Kelembapan Udara, Kecepatan Angin, Curah Hujan.
    * **Variabel Target (y):** Kondisi Cuaca (`Cerah`, `Berawan`, `Hujan`).
    * **Pembagian Data:** 80% Data Latih (*Training*) dan 20% Data Uji (*Testing*).
    """)

  st.subheader('📊 Faktor Cuaca Paling Berpengaruh (Feature Importance)')
  imp_df = pd.DataFrame({
      'Parameter Cuaca': artefak['fitur'],
      'Tingkat Pengaruh': model.feature_importances_,
  }).sort_values(by='Tingkat Pengaruh', ascending=True)

  fig_imp = px.bar(
      imp_df,
      x='Tingkat Pengaruh',
      y='Parameter Cuaca',
      orientation='h',
      title='Kontribusi Setiap Variabel terhadap Prediksi',
  )
  st.plotly_chart(fig_imp, use_container_width=True)

# --- HALAMAN 5: EVALUATION ---
elif menu == '📈 Evaluation':
  st.title('📈 Evaluasi Performa Model')
  st.metric(
      label='🎯 Akurasi Model pada Data Uji', value=f"{artefak['akurasi']:.2%}"
  )

  col1, col2 = st.columns(2)
  with col1:
    st.subheader('Confusion Matrix')
    fig_cm = px.imshow(
        artefak['cm'],
        text_auto=True,
        x=artefak['classes'],
        y=artefak['classes'],
        labels=dict(x='Hasil Prediksi Model', y='Kondisi Aktual'),
        color_continuous_scale='Blues',
    )
    st.plotly_chart(fig_cm, use_container_width=True)

  with col2:
    st.subheader('Metrik Klasifikasi (Precision, Recall, F1)')
    report_df = pd.DataFrame(artefak['report']).transpose()
    st.dataframe(report_df.round(3), use_container_width=True)

# --- HALAMAN 6: PREDICTION ---
elif menu == '🔮 Prediction':
  st.title('🔮 Simulasi Prediksi Cuaca Kota Soe')
  st.write(
      'Masukkan nilai parameter cuaca di bawah ini untuk memprediksi kondisi'
      ' cuaca:'
  )

  with st.form('form_prediksi'):
    col1, col2 = st.columns(2)
    with col1:
      suhu_min = st.number_input(
          '🌡️ Suhu Minimum (°C)', min_value=10.0, max_value=30.0, value=18.5
      )
      suhu_max = st.number_input(
          '☀️ Suhu Maksimum (°C)', min_value=15.0, max_value=38.0, value=26.5
      )
      kelembapan = st.slider(
          '💧 Kelembapan Udara (%)', min_value=30, max_value=100, value=82
      )
    with col2:
      angin = st.number_input(
          '💨 Kecepatan Angin (km/jam)',
          min_value=0.0,
          max_value=80.0,
          value=14.0,
      )
      hujan = st.number_input(
          '🌧️ Curah Hujan (mm)', min_value=0.0, max_value=200.0, value=0.0
      )

    tombol = st.form_submit_button('🔍 Prediksi Cuaca Sekarang')

  if tombol:
    input_user = np.array([[suhu_min, suhu_max, kelembapan, angin, hujan]])
    hasil = model.predict(input_user)[0]
    keyakinan = np.max(model.predict_proba(input_user)) * 100

    ikon_cuaca = {'Cerah': '☀️', 'Berawan': '⛅', 'Hujan': '🌧️'}.get(
        hasil, '🌤️'
    )
    st.success(f'### Hasil Prediksi Cuaca: {ikon_cuaca} **{hasil}**')
    st.info(f'Tingkat Keyakinan Model: **{keyakinan:.1f}%**')

# --- HALAMAN 7: CONCLUSION ---
elif menu == '📝 Conclusion':
  st.title('📝 Kesimpulan & Saran Pengembangan')
  akurasi_persen = f"{artefak['akurasi']:.2%}"
  st.subheader('✅ Kesimpulan')
  st.write(
      '1. Sistem prediksi cuaca untuk wilayah dataran tinggi Kota Soe, NTT'
      ' berhasil dibangun menggunakan algoritma Random Forest Classifier'
      f' dengan tingkat akurasi pengujian sebesar {akurasi_persen}.'
  )
  st.write(
      '2. Variabel curah hujan dan kelembapan udara merupakan indikator paling'
      ' dominan dalam membedakan kondisi cuaca Cerah, Berawan, dan Hujan di'
      ' Kabupaten Timor Tengah Selatan.'
  )
  st.write(
      '3. Aplikasi interaktif berbasis Streamlit memudahkan pengguna melakukan'
      ' eksplorasi data historis hingga simulasi prediksi cuaca secara'
      ' langsung.'
  )

  st.subheader('🚀 Saran Pengembangan')
  st.write(
      '- Integrasi Data Real-Time: Menghubungkan aplikasi dengan API prakiraan'
      ' cuaca harian BMKG untuk pembaruan otomatis.'
  )
  st.write(
      '- Penambahan Parameter: Menambahkan variabel tekanan udara dan radiasi'
