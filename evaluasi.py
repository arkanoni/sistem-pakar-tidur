import pandas as pd

SYMPTOMS_DB = {
    "G01": {"hypotheses": ["H2", "H3"], "belief": 0.65},
    "G02": {"hypotheses": ["H3"], "belief": 0.80},
    "G03": {"hypotheses": ["H2"], "belief": 0.60},
    "G04": {"hypotheses": ["H2", "H3"], "belief": 0.70},
    "G05": {"hypotheses": ["H3"], "belief": 0.75},
    "G06": {"hypotheses": ["H2", "H3"], "belief": 0.72},
    "G07": {"hypotheses": ["H1"], "belief": 0.85}
}
ALL_SET = frozenset(["H1", "H2", "H3"])

LABEL_MAP = {
    "H1": "Kualitas Tidur Baik & Stres Akademik Ringan (Normal)",
    "H2": "Insomnia Akut / Gangguan Tidur Ringan & Stres Sedang",
    "H3": "Gangguan Tidur Kronis (Sleep Deprivation) & Stres Berat",
}

def combine_two_masses(m1, m2):
    combined = {}
    conflict = 0.0
    for h1, val1 in m1.items():
        for h2, val2 in m2.items():
            intersection = h1.intersection(h2)
            product = val1 * val2
            if len(intersection) == 0:
                conflict += product
            else:
                combined[intersection] = combined.get(intersection, 0.0) + product
    if conflict >= 1.0:
        return {ALL_SET: 1.0}
    norm = 1.0 - conflict
    for h in combined:
        combined[h] = round(combined[h] / norm, 4)
    return combined

def predict_diagnosis(selected_codes):
    if not selected_codes:
        return LABEL_MAP["H1"]
    first = SYMPTOMS_DB[selected_codes[0]]
    current = {frozenset(first["hypotheses"]): first["belief"], ALL_SET: round(1.0 - first["belief"], 4)}

    for code in selected_codes[1:]:
        nxt = SYMPTOMS_DB[code]
        next_mass = {frozenset(nxt["hypotheses"]): nxt["belief"], ALL_SET: round(1.0 - nxt["belief"], 4)}
        current = combine_two_masses(current, next_mass)

    specific = {k: v for k, v in current.items() if k != ALL_SET}
    if not specific:
        specific = current
    best_set = max(specific, key=specific.get)
    return " / ".join(LABEL_MAP[h] for h in sorted(list(best_set)))

df_uji = pd.read_csv("data_clean.csv")

tp = 0
total_data = len(df_uji)

print("--- HASIL PENGUJIAN DATA UJI SISTEM PAKAR ---")
for i, row in enumerate(df_uji.itertuples(index=False), 1):
    symptoms = [g.strip() for g in str(row.gejala_terpilih).split(",") if g.strip()]
    actual = str(row.hasil_diagnosis).strip()

    predicted = predict_diagnosis(symptoms)
    is_match = (predicted == actual)
    if is_match:
        tp += 1

    print(f"Data ke-{i}: Gejala {symptoms} | Aktual: {actual} | Prediksi Sistem: {predicted} | Status: {'BENAR' if is_match else 'SALAH'}")

accuracy = (tp / total_data) * 100 if total_data > 0 else 0

print("\n--- RINGKASAN METRIK EVALUASI ---")
print(f"Total Data Uji  : {total_data}")
print(f"Prediksi Benar  : {tp}")
print(f"Prediksi Salah  : {total_data - tp}")
print(f"Akurasi Model   : {accuracy:.2f}%")