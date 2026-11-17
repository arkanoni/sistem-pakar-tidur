from flask import Flask, render_template, request, jsonify
import time
import sqlite3

app = Flask(__name__)
DB_NAME = "sistem_pakar.db"

# 1. Inisialisasi Database SQLite
def init_db():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS riwayat_skrining (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nama_responden TEXT,
            gejala_terpilih TEXT,
            hasil_diagnosis TEXT,
            persentase_keyakinan REAL,
            waktu TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# 2. Daftar Hipotesis & Basis Pengetahuan Gejala
HYPOTHESES = {
    "H1": "Kualitas Tidur Baik & Stres Akademik Ringan (Normal)",
    "H2": "Insomnia Akut / Gangguan Tidur Ringan & Stres Sedang",
    "H3": "Gangguan Tidur Kronis (Sleep Deprivation) & Stres Berat"
}

ALL_SET = frozenset(["H1", "H2", "H3"])

SYMPTOMS_DB = {
    "G01": {"name": "Sulit memulai tidur lebih dari 30 menit (Latensi Tidur PSQI)", "hypotheses": ["H2", "H3"], "belief": 0.65},
    "G02": {"name": "Durasi tidur efektif kurang dari 5 jam per malam (Durasi PSQI)", "hypotheses": ["H3"], "belief": 0.80},
    "G03": {"name": "Sering terbangun di tengah malam atau dini hari (Gangguan Tidur PSQI)", "hypotheses": ["H2"], "belief": 0.60},
    "G04": {"name": "Mengantuk berat & sulit fokus saat kuliah siang hari (Disfungsi Siang PSQI)", "hypotheses": ["H2", "H3"], "belief": 0.70},
    "G05": {"name": "Mengonsumsi obat tidur atau kafein berlebih agar tetap terjaga", "hypotheses": ["H3"], "belief": 0.75},
    "G06": {"name": "Cemas berlebihan memikirkan tugas/ujian menjelang tidur", "hypotheses": ["H2", "H3"], "belief": 0.72},
    "G07": {"name": "Tidur nyenyak tanpa terbangun dan bangun terasa segar", "hypotheses": ["H1"], "belief": 0.85}
}

# 3. Mesin Inferensi Dempster-Shafer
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

def run_dempster_shafer(selected_codes):
    start_time = time.perf_counter()
    if not selected_codes:
        return None, 0.0

    first = SYMPTOMS_DB[selected_codes[0]]
    current_mass = {frozenset(first["hypotheses"]): first["belief"], ALL_SET: round(1.0 - first["belief"], 4)}

    for code in selected_codes[1:]:
        nxt = SYMPTOMS_DB[code]
        next_mass = {frozenset(nxt["hypotheses"]): nxt["belief"], ALL_SET: round(1.0 - nxt["belief"], 4)}
        current_mass = combine_two_masses(current_mass, next_mass)

    specific = {k: v for k, v in current_mass.items() if k != ALL_SET}
    if not specific:
        specific = current_mass

    best_set = max(specific, key=specific.get)
    best_score = specific[best_set]
    elapsed_ms = round((time.perf_counter() - start_time) * 1000, 3)

    formatted_details = [
        {
            "hypotheses": sorted(list(k)),
            "label": " / ".join([HYPOTHESES[h] for h in sorted(list(k))]),
            "probability": round(v * 100, 2)
        }
        for k, v in sorted(current_mass.items(), key=lambda item: item[1], reverse=True)
    ]

    return {
        "top_diagnosis_codes": sorted(list(best_set)),
        "top_diagnosis_label": " / ".join([HYPOTHESES[h] for h in sorted(list(best_set))]),
        "confidence_percent": round(best_score * 100, 2),
        "all_distributions": formatted_details
    }, elapsed_ms

# 4. Routing Web & API
@app.route("/")
def index():
    return render_template("index.html", symptoms=SYMPTOMS_DB)

@app.route("/api/diagnose", methods=["POST"])
def diagnose():
    data = request.get_json()
    nama = data.get("nama", "Responden Anonim")
    selected = data.get("symptoms", [])
    valid_selected = [s for s in selected if s in SYMPTOMS_DB]

    if not valid_selected:
        return jsonify({"error": "Pilih minimal satu gejala terlebih dahulu."}), 400

    result, latency_ms = run_dempster_shafer(valid_selected)

    # Simpan ke Database SQLite
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO riwayat_skrining (nama_responden, gejala_terpilih, hasil_diagnosis, persentase_keyakinan, waktu)
        VALUES (?, ?, ?, ?, datetime('localtime'))
    ''', (nama, ", ".join(valid_selected), result["top_diagnosis_label"], result["confidence_percent"]))
    conn.commit()
    conn.close()

    return jsonify({
        "result": result,
        "latency_ms": latency_ms
    })

if __name__ == "__main__":
    app.run(debug=True)