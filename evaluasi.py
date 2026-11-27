import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from decisiontree import jalankan_decision_tree
from pra_pemrosesan_data import jalankan_pra_pemrosesan


def jalankan_evaluasi_lengkap():
    jalankan_pra_pemrosesan()
    df_final = jalankan_decision_tree()

    y_true = df_final["kelas_aktual"]
    y_pred_dt = df_final["prediksi_dt"]
    y_pred_ds = df_final["prediksi_ds"]

    print("\n=== EVALUASI DECISION TREE (SELURUH DATA BERSIH) ===")
    print(f"Akurasi DT : {accuracy_score(y_true, y_pred_dt) * 100:.2f}%")
    print(confusion_matrix(y_true, y_pred_dt))
    print(classification_report(y_true, y_pred_dt, zero_division=0))

    print("=== EVALUASI DEMPSTER-SHAFER (SETELAH DECISION TREE) ===")
    print(f"Akurasi DS : {accuracy_score(y_true, y_pred_ds) * 100:.2f}%")
    print(confusion_matrix(y_true, y_pred_ds))
    print(classification_report(y_true, y_pred_ds, zero_division=0))


if __name__ == "__main__":
    jalankan_evaluasi_lengkap()