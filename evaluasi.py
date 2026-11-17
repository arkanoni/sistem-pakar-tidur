# Evaluasi Model Dempster-Shafer menggunakan Confusion Matrix Sederhana

# 1. Basis Pengetahuan Gejala (Sama seperti di app.py)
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
        return "H1"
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
    # Kembalikan hipotesis prioritas pertama dari set terbaik
    return sorted(list(best_set))[0]

# 2. Simulasi Dataset Uji (Test Set: Kombinasi Gejala -> Label Asli Pakar)
test_dataset = [
    {"symptoms": ["G07"], "actual": "H1"},
    {"symptoms": ["G01", "G03"], "actual": "H2"},
    {"symptoms": ["G02", "G05"], "actual": "H3"},
    {"symptoms": ["G01", "G04", "G06"], "actual": "H3"},
    {"symptoms": ["G03"], "actual": "H2"},
    {"symptoms": ["G07"], "actual": "H1"},
    {"symptoms": ["G02", "G06"], "actual": "H3"},
    {"symptoms": ["G01", "G03", "G04"], "actual": "H2"},
    {"symptoms": ["G05", "G06"], "actual": "H3"},
    {"symptoms": ["G07"], "actual": "H1"},
]

# 3. Proses Pengujian & Hitung Confusion Matrix Sederhana
tp = 0
total_data = len(test_dataset)
print("--- HASIL PENGUJIAN DATA UJI SISTEM PAKAR ---")
for i, data in enumerate(test_dataset, 1):
    predicted = predict_diagnosis(data["symptoms"])
    actual = data["actual"]
    is_match = predicted == actual
    if is_match:
        tp += 1
    print(f"Data ke-{i}: Gejala {data['symptoms']} | Aktual: {actual} | Prediksi Sistem: {predicted} | Status: {'BENAR' if is_match else 'SALAH'}")

accuracy = (tp / total_data) * 100

print("\n--- RINGKASAN METRIK EVALUASI ---")
print(f"Total Data Uji  : {total_data}")
print(f"Prediksi Benar  : {tp}")
print(f"Prediksi Salah  : {total_data - tp}")
print(f"Akurasi Model   : {accuracy:.2f}%")