import pandas as pd

COL_NAMES = [
    "id",
    "nama_responden",
    "gejala_terpilih",
    "hasil_diagnosis",
    "persentase_keyakinan",
    "waktu",
]


def normalisasi_gejala(teks_gejala):
    if pd.isna(teks_gejala):
        return ""
    gejala_unik = {g.strip().upper() for g in str(teks_gejala).split(",") if g.strip()}
    return ", ".join(sorted(gejala_unik))


def jalankan_pra_pemrosesan(raw_path="data_raw.csv", clean_csv="data_clean.csv", clean_xlsx="data_clean.xlsx"):
    df_raw = pd.read_csv(
        raw_path,
        header=None,
        names=COL_NAMES,
        engine="python",
        on_bad_lines="skip",
        dtype=str,
    )

    df = df_raw.copy()
    df["persentase_keyakinan_num"] = pd.to_numeric(df["persentase_keyakinan"], errors="coerce")

    df = df.dropna(subset=["nama_responden", "gejala_terpilih", "hasil_diagnosis", "persentase_keyakinan_num"])
    df = df[df["persentase_keyakinan_num"].between(0, 100)]

    df["nama_responden"] = df["nama_responden"].astype(str).str.strip()
    df["hasil_diagnosis"] = df["hasil_diagnosis"].astype(str).str.strip()
    df["gejala_terpilih"] = df["gejala_terpilih"].apply(normalisasi_gejala)

    df = df[
        (df["nama_responden"] != "")
        & (df["gejala_terpilih"] != "")
        & (df["hasil_diagnosis"] != "")
    ]

    kolom_unik = ["nama_responden", "gejala_terpilih", "hasil_diagnosis", "persentase_keyakinan_num"]
    df_clean = df.drop_duplicates(subset=kolom_unik, keep="first").copy()
    df_clean["persentase_keyakinan"] = df_clean["persentase_keyakinan_num"].round(2)
    df_clean = df_clean[["nama_responden", "gejala_terpilih", "hasil_diagnosis", "persentase_keyakinan"]].reset_index(drop=True)

    df_clean.to_csv(clean_csv, index=False)
    try:
        df_clean.to_excel(clean_xlsx, index=False)
    except Exception as exc:
        print(f"Catatan: gagal menyimpan {clean_xlsx} ({exc})")

    print(f"Baris mentah terbaca : {len(df_raw)}")
    print(f"Baris valid awal     : {len(df)}")
    print(f"Baris bersih unik    : {len(df_clean)}")
    return df_clean


if __name__ == "__main__":
    jalankan_pra_pemrosesan()