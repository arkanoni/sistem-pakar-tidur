import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

SYMPTOMS = ["G01", "G02", "G03", "G04", "G05", "G06", "G07"]
ALL_SET = frozenset(["H1", "H2", "H3"])

def map_to_hset(diag):
    diag = str(diag).strip()
    if "Kualitas Tidur Baik" in diag:
        return frozenset(["H1"])
    elif "Gangguan Tidur Kronis" in diag and "Insomnia Akut" not in diag:
        return frozenset(["H3"])
    elif "Insomnia Akut" in diag and "Gangguan Tidur Kronis" not in diag:
        return frozenset(["H2"])
    return frozenset(["H2", "H3"])

def hset_to_label(hset):
    return "_".join(sorted(list(hset)))

def combine_two_masses(m1, m2):
    combined = {}
    conflict = 0.0
    for h1, v1 in m1.items():
        for h2, v2 in m2.items():
            inter = h1.intersection(h2)
            prod = v1 * v2
            if len(inter) == 0:
                conflict += prod
            else:
                combined[inter] = combined.get(inter, 0.0) + prod
    if conflict >= 1.0:
        return {ALL_SET: 1.0}
    norm = 1.0 - conflict
    return {k: round(v / norm, 4) for k, v in combined.items()}

def dt_to_ds_predict(dt_model, symptoms_list):
    x_row = pd.DataFrame(
        [[1 if s in symptoms_list else 0 for s in SYMPTOMS]],
        columns=SYMPTOMS
    )
    probs = dt_model.predict_proba(x_row)[0]
    evidences = []
    for cls_name, p in zip(dt_model.classes_, probs):
        if p > 0:
            hset = frozenset(cls_name.split("_"))
            belief = round(float(p) * 0.85, 4)
            uncertainty = round(max(0.0, 1.0 - belief), 4)
            mass = {hset: belief}
            if uncertainty > 0:
                mass[ALL_SET] = mass.get(ALL_SET, 0.0) + uncertainty
            evidences.append(mass)
    current = evidences[0]
    for nxt in evidences[1:]:
        current = combine_two_masses(current, nxt)
    specific = {k: v for k, v in current.items() if k != ALL_SET}
    if not specific:
        specific = current
    best_set = max(specific, key=specific.get)
    return hset_to_label(best_set)

col_names = ["id", "nama_responden", "gejala_terpilih", "hasil_diagnosis", "persentase_keyakinan", "waktu"]
df = pd.read_csv("data_raw.csv", header=None, names=col_names, engine="python", on_bad_lines="skip", dtype=str)
df["conf_num"] = pd.to_numeric(df["persentase_keyakinan"], errors="coerce")
df = df.dropna(subset=["nama_responden", "gejala_terpilih", "hasil_diagnosis", "conf_num"])
df["gejala_terpilih"] = df["gejala_terpilih"].apply(
    lambda x: ", ".join(sorted({g.strip() for g in str(x).split(",") if g.strip()}))
)
df_clean = df.drop_duplicates(
    subset=["nama_responden", "gejala_terpilih", "hasil_diagnosis", "conf_num"],
    keep="first"
).reset_index(drop=True)
df_clean["target_label"] = df_clean["hasil_diagnosis"].apply(map_to_hset).apply(hset_to_label)

X = pd.DataFrame(
    [[1 if s in {g.strip() for g in r.gejala_terpilih.split(",") if g.strip()} else 0 for s in SYMPTOMS]
     for r in df_clean.itertuples(index=False)],
    columns=SYMPTOMS
)
y = df_clean["target_label"].values

dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
dt_model.fit(X, y)

y_pred = [
    dt_to_ds_predict(dt_model, [g.strip() for g in s.split(",") if g.strip()])
    for s in df_clean["gejala_terpilih"]
]

acc = accuracy_score(y, y_pred) * 100
labels = sorted(df_clean["target_label"].unique())
cm = pd.DataFrame(
    confusion_matrix(y, y_pred, labels=labels),
    index=[f"Actual_{l}" for l in labels],
    columns=[f"Pred_{l}" for l in labels]
)

print(f"Akurasi: {acc:.2f}%")
print("\nConfusion Matrix:")
print(cm)