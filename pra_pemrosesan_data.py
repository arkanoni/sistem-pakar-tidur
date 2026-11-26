import pandas as pd

col_names = [
    'id',
    'nama_responden',
    'gejala_terpilih',
    'hasil_diagnosis',
    'persentase_keyakinan',
    'waktu'
]

df_raw = pd.read_csv(
    'data_raw.csv',
    header=None,
    names=col_names,
    engine='python',
    on_bad_lines='skip',
    dtype=str
)

df = df_raw.copy()
df['persentase_keyakinan_num'] = pd.to_numeric(df['persentase_keyakinan'], errors='coerce')

df = df.dropna(subset=['nama_responden', 'gejala_terpilih', 'hasil_diagnosis', 'persentase_keyakinan_num'])
df = df[df['persentase_keyakinan_num'].between(0, 100)]

df['nama_responden'] = df['nama_responden'].astype(str).str.strip()
df['hasil_diagnosis'] = df['hasil_diagnosis'].astype(str).str.strip()
df['gejala_terpilih'] = df['gejala_terpilih'].apply(
    lambda x: ', '.join(sorted({g.strip() for g in str(x).split(',') if g.strip()}))
)

df = df[(df['nama_responden'] != '') & (df['gejala_terpilih'] != '') & (df['hasil_diagnosis'] != '')]

kolom_tanpa_id = ['nama_responden', 'gejala_terpilih', 'hasil_diagnosis', 'persentase_keyakinan_num']
df_clean = df.drop_duplicates(subset=kolom_tanpa_id, keep='first').copy()

df_clean['persentase_keyakinan'] = df_clean['persentase_keyakinan_num']
df_clean = df_clean[['nama_responden', 'gejala_terpilih', 'hasil_diagnosis', 'persentase_keyakinan']].reset_index(drop=True)

df_clean.to_csv('data_clean.csv', index=False)
df_clean.to_excel('data_clean.xlsx', index=False)

print(f"Baris mentah terbaca : {len(df_raw)}")
print(f"Baris valid awal     : {len(df)}")
print(f"Baris bersih unik    : {len(df_clean)}")