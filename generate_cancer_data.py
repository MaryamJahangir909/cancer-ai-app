import sqlite3
import numpy as np
import random
import os

np.random.seed(42)
random.seed(42)

DB_PATH = "cancer_data.db"

if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

cursor.executescript("""
PRAGMA foreign_keys = OFF;

CREATE TABLE cancer_types (
type_id         INTEGER PRIMARY KEY,
cancer_name     TEXT NOT NULL,
category        TEXT NOT NULL,
severity_level  TEXT NOT NULL,
survival_rate   REAL NOT NULL,
description     TEXT NOT NULL
);

CREATE TABLE risk_factors (
factor_id       INTEGER PRIMARY KEY,
factor_name     TEXT NOT NULL,
category        TEXT NOT NULL,
risk_level      TEXT NOT NULL,
description     TEXT NOT NULL
);

CREATE TABLE patients (
patient_id          INTEGER PRIMARY KEY,
age                 INTEGER NOT NULL,
gender              TEXT NOT NULL,
city                TEXT NOT NULL,
smoking_habit       TEXT NOT NULL,
alcohol_consumption TEXT NOT NULL,
family_history      INTEGER NOT NULL DEFAULT 0,
bmi                 REAL NOT NULL,
exercise_frequency  TEXT NOT NULL,
diet_type           TEXT NOT NULL,
radiation_exposure  INTEGER NOT NULL DEFAULT 0,
stress_level        TEXT NOT NULL
);

CREATE TABLE symptoms (
symptom_id      INTEGER PRIMARY KEY,
symptom_name    TEXT NOT NULL,
category        TEXT NOT NULL,
severity_scale  INTEGER NOT NULL
);

CREATE TABLE diagnoses (
diagnosis_id    INTEGER PRIMARY KEY,
patient_id      INTEGER NOT NULL,
type_id         INTEGER NOT NULL,
symptom_id      INTEGER NOT NULL,
severity        INTEGER NOT NULL,
duration_months REAL NOT NULL,
diagnosed_stage TEXT NOT NULL,
FOREIGN KEY (patient_id) REFERENCES patients(patient_id),
FOREIGN KEY (type_id) REFERENCES cancer_types(type_id),
FOREIGN KEY (symptom_id) REFERENCES symptoms(symptom_id)
);

CREATE TABLE treatments (
treatment_id    INTEGER PRIMARY KEY,
diagnosis_id    INTEGER NOT NULL,
treatment_type  TEXT NOT NULL,
success_rate    REAL NOT NULL,
duration_weeks  INTEGER NOT NULL,
cost_pkr        REAL NOT NULL,
FOREIGN KEY (diagnosis_id) REFERENCES diagnoses(diagnosis_id)
);
""")
conn.commit()

print("Creating cancer types...")
cancer_types_data = [
(1, "Breast Cancer", "Solid Tumor", "High", 0.89, "Cancer forming in breast tissue"),
(2, "Lung Cancer", "Solid Tumor", "Very High", 0.21, "Cancer that begins in the lungs"),
(3, "Skin Cancer", "Solid Tumor", "Low", 0.99, "Abnormal growth of skin cells"),
(4, "Blood Cancer (Leukemia)", "Liquid Tumor", "High", 0.65, "Cancer affecting blood-forming tissues"),
(5, "Colon Cancer", "Solid Tumor", "Medium", 0.64, "Cancer of the large intestine"),
(6, "Liver Cancer", "Solid Tumor", "Very High", 0.20, "Cancer beginning in liver cells"),
(7, "Stomach Cancer", "Solid Tumor", "High", 0.32, "Cancer developing in stomach lining"),
(8, "Thyroid Cancer", "Endocrine", "Low", 0.98, "Cancer in thyroid gland"),
(9, "Prostate Cancer", "Solid Tumor", "Medium", 0.98, "Cancer in prostate gland"),
(10, "Brain Tumor", "Solid Tumor", "Very High", 0.36, "Abnormal cell growth in brain tissue")
]
cursor.executemany("INSERT INTO cancer_types VALUES (?,?,?,?,?,?)", cancer_types_data)
conn.commit()
print(f"  → {len(cancer_types_data)} cancer types inserted.")

print("Creating risk factors...")
risk_factors_data = [
(1, "Smoking", "Lifestyle", "Very High", "Tobacco use increases cancer risk"),
(2, "Alcohol", "Lifestyle", "High", "Excessive alcohol linked to cancers"),
(3, "Obesity", "Lifestyle", "High", "High BMI associated with 13+ cancer types"),
(4, "Family History", "Genetic", "Very High", "Inherited gene mutations increase risk"),
(5, "UV Radiation", "Environmental", "High", "Sun exposure causes skin cell damage"),
(6, "Air Pollution", "Environmental", "Medium", "Pollutants contain carcinogenic compounds"),
(7, "Poor Diet", "Lifestyle", "Medium", "Low fruit/vegetable intake reduces defenses"),
(8, "Sedentary Life", "Lifestyle", "Medium", "Lack of exercise weakens immune response"),
(9, "Radiation Therapy", "Medical", "High", "Previous radiation increases risk"),
(10, "Chronic Stress", "Psychological", "Low", "Long-term stress may weaken immunity"),
(11, "HPV Infection", "Medical", "High", "HPV linked to several cancers"),
(12, "Hepatitis B/C", "Medical", "High", "Viral hepatitis increases liver cancer risk")
]
cursor.executemany("INSERT INTO risk_factors VALUES (?,?,?,?,?)", risk_factors_data)
conn.commit()
print(f"  → {len(risk_factors_data)} risk factors inserted.")

print("Creating symptoms...")
symptoms_data = [
(1, "Unexplained Weight Loss", "General", 8),
(2, "Persistent Fatigue", "General", 6),
(3, "Fever (Persistent)", "General", 5),
(4, "Night Sweats", "General", 4),
(5, "Lump or Mass", "Physical", 9),
(6, "Skin Changes", "Physical", 7),
(7, "Persistent Cough", "Respiratory", 6),
(8, "Difficulty Breathing", "Respiratory", 8),
(9, "Coughing Blood", "Respiratory", 10),
(10, "Abnormal Bleeding", "Physical", 9),
(11, "Difficulty Swallowing", "Digestive", 7),
(12, "Persistent Indigestion", "Digestive", 5),
(13, "Changes in Bowel Habits", "Digestive", 6),
(14, "Blood in Stool", "Digestive", 9),
(15, "Jaundice (Yellow Skin)", "Physical", 8),
(16, "Severe Headaches", "Neurological", 8),
(17, "Vision Changes", "Neurological", 6),
(18, "Seizures", "Neurological", 10),
(19, "Bone Pain", "Physical", 7),
(20, "Swollen Lymph Nodes", "Physical", 6),
(21, "Nipple Discharge", "Physical", 8),
(22, "Breast Lump", "Physical", 10),
(23, "Mole Changes", "Physical", 9),
(24, "Non-healing Sore", "Physical", 8),
(25, "Abdominal Pain", "Digestive", 7)
]
cursor.executemany("INSERT INTO symptoms VALUES (?,?,?,?)", symptoms_data)
conn.commit()
print(f"  → {len(symptoms_data)} symptoms inserted.")

print("Creating patients...")
CITIES = ["Karachi", "Lahore", "Islamabad", "Rawalpindi", "Peshawar", "Quetta", "Multan", "Faisalabad"]
GENDERS = ["Male", "Female"]
SMOKING = ["Never", "Former", "Current"]
ALCOHOL = ["None", "Light", "Moderate", "Heavy"]
EXERCISE = ["Never", "Rarely", "Sometimes", "Regularly"]
DIETS = ["Standard", "Vegetarian", "High-Fat", "Low-Fiber", "Balanced"]
STRESS = ["Low", "Moderate", "High", "Very High"]

patients_rows = []
for patient_id in range(1, 501):
    age = int(np.random.randint(18, 85))
    gender = str(np.random.choice(GENDERS, p=[0.52, 0.48]))
    city = str(np.random.choice(CITIES))
    smoking = str(np.random.choice(SMOKING, p=[0.50, 0.20, 0.30]))
    alcohol = str(np.random.choice(ALCOHOL, p=[0.40, 0.30, 0.20, 0.10]))
    family_history = int(np.random.choice([0, 1], p=[0.65, 0.35]))
    bmi = round(float(np.random.normal(26, 5)), 1)
    bmi = max(15.0, min(45.0, bmi))
    exercise = str(np.random.choice(EXERCISE, p=[0.20, 0.25, 0.30, 0.25]))
    diet = str(np.random.choice(DIETS, p=[0.30, 0.15, 0.20, 0.15, 0.20]))
    radiation = int(np.random.choice([0, 1], p=[0.85, 0.15]))
    stress = str(np.random.choice(STRESS, p=[0.25, 0.35, 0.25, 0.15]))
    patients_rows.append((patient_id, age, gender, city, smoking, alcohol, family_history, bmi, exercise, diet, radiation, stress))

cursor.executemany("INSERT INTO patients VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", patients_rows)
conn.commit()
print(f"  → {len(patients_rows)} patients inserted.")

print("Creating diagnoses...")
CANCER_SYMPTOMS = {
1: [5, 21, 22, 2, 1, 20],
2: [7, 8, 9, 2, 1, 3],
3: [6, 23, 24, 1],
4: [2, 3, 4, 20, 1, 19],
5: [13, 14, 25, 1, 2, 11],
6: [15, 25, 1, 2, 12],
7: [11, 12, 25, 1, 2],
8: [5, 2, 1, 6],
9: [19, 5, 13, 2],
10: [16, 17, 18, 2, 3]
}

diagnoses_rows = []
diagnosis_id = 1

for patient_id in range(1, 501):
    patient = patients_rows[patient_id - 1]
    age = patient[1]
    gender = patient[2]
    smoking = patient[4]
    family_history = patient[6]

    num_cancers = int(np.random.choice([1, 2, 3], p=[0.70, 0.20, 0.10]))

    cancer_weights = np.ones(10) * 0.1
    if smoking == "Current":
       cancer_weights[1] *= 3.0
    if family_history == 1:
       cancer_weights[0] *= 2.0
       cancer_weights[3] *= 1.8
    if age > 50:
       cancer_weights[4] *= 1.5
       cancer_weights[8] *= 2.0
       cancer_weights[0] *= 1.5
    if gender == "Female":
       cancer_weights[0] *= 2.5
    else:
       cancer_weights[8] *= 2.5

    cancer_weights /= cancer_weights.sum()
    selected_cancers = np.random.choice(range(1, 11), size=num_cancers, p=cancer_weights, replace=False)

    for type_id in selected_cancers:
        possible_symptoms = CANCER_SYMPTOMS[int(type_id)]
        num_symptoms = int(np.random.choice([2, 3, 4], p=[0.30, 0.45, 0.25]))
        selected_symptoms = np.random.choice(possible_symptoms, size=min(num_symptoms, len(possible_symptoms)), replace=False)

        stages = ["Stage I", "Stage II", "Stage III", "Stage IV"]
        stage_weights = [0.25, 0.35, 0.25, 0.15]

        for symptom_id in selected_symptoms:
            severity = int(np.random.randint(3, 11))
            duration = round(float(np.random.uniform(0.5, 24.0)), 1)
            stage = str(np.random.choice(stages, p=stage_weights))
            diagnoses_rows.append((diagnosis_id, patient_id, int(type_id), int(symptom_id), severity, duration, stage))
            diagnosis_id += 1

cursor.executemany("INSERT INTO diagnoses VALUES (?,?,?,?,?,?,?)", diagnoses_rows)
conn.commit()
print(f"  → {len(diagnoses_rows)} diagnoses inserted.")

print("Creating treatments...")
TREATMENT_TYPES = ["Chemotherapy", "Radiation Therapy", "Surgery", "Immunotherapy", "Targeted Therapy", "Hormone Therapy"]
CANCER_TREATMENTS = {
1: ["Surgery", "Chemotherapy", "Radiation Therapy", "Hormone Therapy"],
2: ["Surgery", "Chemotherapy", "Radiation Therapy", "Targeted Therapy"],
3: ["Surgery", "Immunotherapy"],
4: ["Chemotherapy", "Immunotherapy", "Targeted Therapy"],
5: ["Surgery", "Chemotherapy", "Radiation Therapy"],
6: ["Surgery", "Targeted Therapy", "Immunotherapy"],
7: ["Surgery", "Chemotherapy", "Radiation Therapy"],
8: ["Surgery", "Targeted Therapy"],
9: ["Surgery", "Radiation Therapy", "Hormone Therapy"],
10: ["Surgery", "Radiation Therapy", "Chemotherapy"]
}

TREATMENT_SUCCESS = {
"Chemotherapy": (0.45, 0.25),
"Radiation Therapy": (0.55, 0.20),
"Surgery": (0.70, 0.20),
"Immunotherapy": (0.60, 0.25),
"Targeted Therapy": (0.65, 0.20),
"Hormone Therapy": (0.50, 0.20)
}

treatments_rows = []
for treatment_id, diag in enumerate(diagnoses_rows, start=1):
    diag_id = diag[0]
    type_id = diag[2]
    stage = diag[6]
    available = CANCER_TREATMENTS[type_id]
    treatment = str(np.random.choice(available))
    base_success, variance = TREATMENT_SUCCESS[treatment]
    stage_adjust = {"Stage I": 0.20, "Stage II": 0.10, "Stage III": -0.10, "Stage IV": -0.25}
    success = base_success + stage_adjust[stage] + float(np.random.normal(0, variance))
    success = max(0.15, min(0.95, success))
    duration = int(np.random.randint(4, 52))
    cost = round(float(np.random.uniform(50000, 800000)), 0)
    treatments_rows.append((treatment_id, diag_id, treatment, round(success, 2), duration, cost))

cursor.executemany("INSERT INTO treatments VALUES (?,?,?,?,?,?)", treatments_rows)
conn.commit()
print(f"  → {len(treatments_rows)} treatments inserted.")

print("\n" + "=" * 50)
print("  Cancer AI Dataset — Generation Complete")
print("=" * 50)

tables = ["cancer_types", "risk_factors", "patients", "symptoms", "diagnoses", "treatments"]
for table in tables:
    cursor.execute(f"SELECT COUNT(*) FROM {table}")
    count = cursor.fetchone()[0]
    print(f"  {table:<15} : {count:>7,} rows")

print("=" * 50)
print(f"  Database saved to: {os.path.abspath(DB_PATH)}")
print("=" * 50)

conn.close()
