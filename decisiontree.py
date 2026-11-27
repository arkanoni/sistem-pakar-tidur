import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from dempster_shafter import proses_dari_decision_tree

SYMPTOMS = ["G01", "G02", "G03", "G04", "G05", "G06", "G07"]


def map_diagnosis_ke_kelas(diag):
    teks = str(diag).strip()
    punya_h1 = "Kualitas Tidur Baik" in teks
    punya_h2 = "Insomnia Akut" in teks
    punya_h3 = "Gangguan Tidur Kronis" in teks

    kode = []
    if punya_h1:
        kode.append("H1")
    if punya_h2:
        kode.append("H2")
    if punya_h3:
        kode.append("H3")

    if not kode:
        return "H2_H3"
    return "_".join(kode)


def gejala_ke_fitur(df_clean):
    rows = []
    for teks_gejala in df_clean["gejala_terpilih"]:
        terpilih = {g.strip().upper() for g in str(teks_gejala).split(",") if g.strip()}
        rows.append([1 if s in terpilih else 0 for s in SYMPTOMS])
    return pd.DataFrame(rows, columns=SYMPTOMS)


def jalankan_decision_tree(clean_csv="data_clean.csv", output_dt_csv="hasil_klasifikasi_dt.csv"):
    df_clean = pd.read_csv(clean_csv)
    if df_clean.empty:
        raise ValueError("data_clean.csv kosong. Jalankan pra_pemrosesan_data.py terlebih dahulu.")

    X = gejala_ke_fitur(df_clean)
    y = df_clean["hasil_diagnosis"].apply(map_diagnosis_ke_kelas)

    # Evaluasi train-test split jika jumlah data mencukupi
    if len(df_clean) >= 20:
        counts = y.value_counts()
        bisa_stratify = (counts >= 2).all()
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y if bisa_stratify else None,
        )
        model_eval = DecisionTreeClassifier(max_depth=5, random_state=42)
        model_eval.fit(X_train, y_train)
        y_test_pred = model_eval.predict(X_test)
        acc_test = accuracy_score(y_test, y_test_pred) * 100
        print(f"Akurasi Decision Tree (Data Uji / Test Split): {acc_test:.2f}% ({len(X_test)} data uji)")

    # Latih model penuh untuk menghasilkan klasifikasi seluruh data
    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(X, y)

    prediksi_kelas = model.predict(X)
    prob_matrix = model.predict_proba(X)
    prob_maks = prob_matrix.max(axis=1)

    df_hasil_dt = df_clean.copy()
    df_hasil_dt["kelas_aktual"] = y.values
    df_hasil_dt["prediksi_dt"] = prediksi_kelas
    df_hasil_dt["probabilitas_dt"] = [round(float(p), 4) for p in prob_maks]

    df_hasil_dt.to_csv(output_dt_csv, index=False)
    print(f"Hasil klasifikasi Decision Tree disimpan ke: {output_dt_csv}")

    # Kirim hasil klasifikasi Decision Tree ke dempster_shafter.py
    return proses_dari_decision_tree(df_hasil_dt)


if __name__ == "__main__":
    jalankan_decision_tree()