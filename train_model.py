import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)

# 1. Buat dataset cuaca harian Kota Soe (2021 - 2026) langsung ke folder data/
np.random.seed(42)
tanggal = pd.date_range(start='2021-01-01', end='2026-11-25', freq='D')
data_rows = []

for tgl in tanggal:
  bulan = tgl.month
  if bulan >= 11 or bulan <= 4:
    suhu_min = round(np.random.normal(19.3, 0.7), 1)
    suhu_max = round(np.random.normal(26.4, 1.8), 1)
    kelembapan = int(np.clip(np.random.normal(86, 5), 65, 98))
    curah_hujan = (
        round(np.random.exponential(8.5), 2) if np.random.rand() < 0.72 else 0.0
    )
    kecepatan_angin = round(np.random.normal(14.5, 4.5), 1)
  else:
    suhu_min = round(np.random.normal(16.8, 1.3), 1)
    suhu_max = round(np.random.normal(27.5, 2.3), 1)
    kelembapan = int(np.clip(np.random.normal(71, 9), 40, 90))
    curah_hujan = (
        round(np.random.exponential(2.2), 2) if np.random.rand() < 0.15 else 0.0
    )
    kecepatan_angin = round(np.random.normal(17.5, 3.8), 1)

  if curah_hujan >= 0.5:
    kondisi = 'Hujan'
  elif kelembapan >= 80:
    kondisi = 'Berawan'
  else:
    kondisi = 'Cerah'

  data_rows.append([
      tgl.strftime('%Y-%m-%d'),
      suhu_max,
      suhu_min,
      kelembapan,
      curah_hujan,
      max(5.0, kecepatan_angin),
      kondisi,
  ])

df = pd.DataFrame(
    data_rows,
    columns=[
        'tanggal',
        'suhu_max',
        'suhu_min',
        'kelembapan',
        'curah_hujan',
        'kecepatan_angin',
        'kondisi_cuaca',
    ],
)
df.to_csv('data/cuaca_soe.csv', index=False)

# 2. Latih Model Random Forest
fitur = ['suhu_min', 'suhu_max', 'kelembapan', 'kecepatan_angin', 'curah_hujan']
X = df[fitur]
y = df['kondisi_cuaca']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 3. Simpan hasil evaluasi & model
y_pred = model.predict(X_test)
artefak = {
    'model': model,
    'fitur': fitur,
    'akurasi': accuracy_score(y_test, y_pred),
    'cm': confusion_matrix(y_test, y_pred),
    'report': classification_report(y_test, y_pred, output_dict=True),
    'classes': model.classes_,
}
joblib.dump(artefak, 'models/model_cuaca.pkl')
print(
    f'Sukses! Dataset dibuat & Model dilatih dengan akurasi:'
    f" {artefak['akurasi']:.2%}"
)
