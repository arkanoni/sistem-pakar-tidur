# ini buat dempster-shafter

import pandas as pd

ALL_SET = frozenset(["H1", "H2", "H3"])

SYMPTOMS_DB = {
    "G01": {"hypotheses": ["H2", "H3"], "belief": 0.65},
    "G02": {"hypotheses": ["H3"], "belief": 0.80},
    "G03": {"hypotheses": ["H2"], "belief": 0.60},
    "G04": {"hypotheses": ["H2", "H3"], "belief": 0.70},
    "G05": {"hypotheses": ["H3"], "belief": 0.75},
    "G06": {"hypotheses": ["H2", "H3"], "belief": 0.72},
    "G07": {"hypotheses": ["H1"], "belief": 0.85},
}

LABEL_MAP = {
    "H1": "Kualitas Tidur Baik & Stres Akademik Ringan (Normal)",
    "H2": "Insomnia Akut / Gangguan Tidur Ringan & Stres Sedang",
    "H3": "Gangguan Tidur Kronis (Sleep Deprivation) & Stres Berat",
}


def buat_massa(hypotheses, belief):
    b = max(0.0, min(0.99, float(belief)))
    unc = round(1.0 - b, 4)
    hset = frozenset(hypotheses)
    massa = {hset: round(b, 4)}
    if unc > 0:
        massa[ALL_SET] = round(massa.get(ALL_SET, 0.0) + unc, 4)
    return massa


def gabungkan_dua_massa(m1, m2):
    hasil = {}
    konflik = 0.0

    for h1, v1 in m1.items():
        for h2, v2 in m2.items():
            irisan = h1.intersection(h2)
            produk = v1 * v2
            if len(irisan) == 0:
                konflik += produk
            else:
                hasil[irisan] = hasil.get(irisan, 0.0) + produk

    if konflik >= 1.0:
        return {ALL_SET: 1.0}, round(konflik, 4)

    normalisasi = 1.0 - konflik
    hasil_norm = {k: round(v / normalisasi, 4) for k, v in hasil.items()}
    return hasil_norm, round(konflik, 4)


def kode_kelas_ke_hset(kode_kelas):
    potongan = [p.strip() for p in str(kode_kelas).split("_") if p.strip() in {"H1", "H2", "H3"}]
    if not potongan:
        return frozenset(["H2", "H3"])
    return frozenset(potongan)


def inferensi_dempster_shafer(prediksi_dt, probabilitas_dt, gejala_terpilih):
    # 1. Bukti utama berasal dari hasil klasifikasi Decision Tree
    hset_dt = kode_kelas_ke_hset(prediksi_dt)
    massa_dt = buat_massa(hset_dt, float(probabilitas_dt) * 0.85)

    daftar_massa = [massa_dt]
    total_konflik = 0.0

    # 2. Gabungkan dengan bukti gejala terpilih
    gejala_list = [g.strip().upper() for g in str(gejala_terpilih).split(",") if g.strip() in SYMPTOMS_DB]
    for kode_gejala in gejala_list:
        info = SYMPTOMS_DB[kode_gejala]
        massa_gejala = buat_massa(info["hypotheses"], info["belief"])
        gabungan, konflik = gabungkan_dua_massa(daftar_massa[-1], massa_gejala)
        daftar_massa.append(gabungan)
        total_konflik = max(total_konflik, konflik)

    massa_akhir = daftar_massa[-1]
    kandidat = {k: v for k, v in massa_akhir.items() if k != ALL_SET}
    if not kandidat:
        kandidat = massa_akhir

    hipotesis_terbaik = max(kandidat, key=kandidat.get)
    nilai_keyakinan = round(kandidat[hipotesis_terbaik] * 100, 2)
    kode_ds = "_".join(sorted(list(hipotesis_terbaik)))
    teks_diagnosis = " / ".join(LABEL_MAP[h] for h in sorted(list(hipotesis_terbaik)))

    return {
        "prediksi_ds": kode_ds,
        "diagnosis_ds": teks_diagnosis,
        "keyakinan_ds_persen": nilai_keyakinan,
        "konflik_ds": total_konflik,
    }


def proses_dari_decision_tree(df_dt, output_ds_csv="hasil_dempster_shafer.csv"):
    hasil_rows = []
    for row in df_dt.itertuples(index=False):
        res = inferensi_dempster_shafer(
            prediksi_dt=row.prediksi_dt,
            probabilitas_dt=row.probabilitas_dt,
            gejala_terpilih=row.gejala_terpilih,
        )
        hasil_rows.append(res)

    df_final = pd.concat([df_dt.reset_index(drop=True), pd.DataFrame(hasil_rows)], axis=1)
    df_final.to_csv(output_ds_csv, index=False)
    print(f"Hasil akhir Dempster-Shafer disimpan ke: {output_ds_csv}")
    return df_final


if __name__ == "__main__":
    df_dt_existing = pd.read_csv("hasil_klasifikasi_dt.csv")
    proses_dari_decision_tree(df_dt_existing)