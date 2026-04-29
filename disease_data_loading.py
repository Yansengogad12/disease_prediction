import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────────────────────
# LOAD ALL 4 DATASETS
# ─────────────────────────────────────────────
medicine     = pd.read_csv("Desktop/ML/disease_prediction/disease_medicine.csv")
precaution   = pd.read_csv("Desktop/ML/disease_prediction/disease_precaution.csv")
risk_factors = pd.read_csv("Desktop/ML/disease_prediction/disease_riskFactors.csv")
symptoms     = pd.read_csv("Desktop/ML/disease_prediction/disease_symptoms.csv")

# ─────────────────────────────────────────────
# BASIC EXPLORATION — ALL 4 DATASETS
# ─────────────────────────────────────────────

print("=" * 60)
print("MEDICINE DATASET")
print("=" * 60)
print("Shape          :", medicine.shape)
print("Columns        :", medicine.columns.tolist())
print("First 5 rows:\n", medicine.head())
print("Missing values:\n", medicine.isnull().sum())
print("Data types:\n", medicine.dtypes)

print("\n" + "=" * 60)
print("PRECAUTION DATASET")
print("=" * 60)
print("Shape          :", precaution.shape)
print("Columns        :", precaution.columns.tolist())
print("First 5 rows:\n", precaution.head())
print("Missing values:\n", precaution.isnull().sum())
print("Data types:\n", precaution.dtypes)

print("\n" + "=" * 60)
print("RISK FACTORS DATASET")
print("=" * 60)
print("Shape          :", risk_factors.shape)
print("Columns        :", risk_factors.columns.tolist())
print("First 5 rows:\n", risk_factors.head())
print("Missing values:\n", risk_factors.isnull().sum())
print("Data types:\n", risk_factors.dtypes)

print("\n" + "=" * 60)
print("SYMPTOMS DATASET")
print("=" * 60)
print("Shape          :", symptoms.shape)
print("Columns        :", symptoms.columns.tolist())
print("First 5 rows:\n", symptoms.head())
print("Missing values:\n", symptoms.isnull().sum())
print("Data types:\n", symptoms.dtypes)

# ─────────────────────────────────────────────
# STANDARDIZE DISEASE COLUMN ACROSS ALL DATASETS
# Prevents lookup failures from spacing/casing mismatches
# ─────────────────────────────────────────────
def standardize_disease(df, col='Disease'):
    df[col] = (df[col]
               .astype(str)
               .str.strip()
               .str.lower()
               .str.title())
    return df

medicine     = standardize_disease(medicine)
precaution   = standardize_disease(precaution)
risk_factors = standardize_disease(risk_factors)
symptoms     = standardize_disease(symptoms)

print("\n[OK] Disease column standardized across all 4 datasets.")

# ─────────────────────────────────────────────
# CHECK DISEASE NAME CONSISTENCY ACROSS DATASETS
# ─────────────────────────────────────────────
diseases_symptoms    = set(symptoms['Disease'].unique())
diseases_medicine    = set(medicine['Disease'].unique())
diseases_precaution  = set(precaution['Disease'].unique())
diseases_risk        = set(risk_factors['Disease'].unique())

print("\n" + "=" * 60)
print("DISEASE NAME CONSISTENCY CHECK")
print("=" * 60)
print("Unique diseases in symptoms    :", len(diseases_symptoms))
print("Unique diseases in medicine    :", len(diseases_medicine))
print("Unique diseases in precaution  :", len(diseases_precaution))
print("Unique diseases in risk factors:", len(diseases_risk))

# Diseases in symptoms but missing from lookup datasets
missing_from_medicine    = diseases_symptoms - diseases_medicine
missing_from_precaution  = diseases_symptoms - diseases_precaution
missing_from_risk        = diseases_symptoms - diseases_risk

print("\nDiseases in symptoms but MISSING from medicine    :", missing_from_medicine)
print("Diseases in symptoms but MISSING from precaution  :", missing_from_precaution)
print("Diseases in symptoms but MISSING from risk factors:", missing_from_risk)

# ─────────────────────────────────────────────
# CLASS DISTRIBUTION — SYMPTOMS DATASET
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("CLASS DISTRIBUTION — SYMPTOMS DATASET")
print("=" * 60)
print(symptoms['Disease'].value_counts())

plt.figure(figsize=(14, 5))
symptoms['Disease'].value_counts().plot(kind='bar', color='steelblue', edgecolor='white')
plt.title('Disease Class Distribution (Symptoms Dataset)')
plt.xlabel('Disease')
plt.ylabel('Number of Records')
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig('class_distribution.png', dpi=150)
plt.show()
print("[OK] Class distribution chart saved as class_distribution.png")

# ─────────────────────────────────────────────
# MISSING VALUES HEATMAP — ALL 4 DATASETS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Missing Values Heatmap — All 4 Datasets', fontsize=14)

datasets = {
    'Medicine'    : medicine,
    'Precaution'  : precaution,
    'Risk Factors': risk_factors,
    'Symptoms'    : symptoms
}

for ax, (name, df) in zip(axes.flatten(), datasets.items()):
    sns.heatmap(df.isnull(), ax=ax, cbar=False,
                yticklabels=False, cmap='viridis')
    ax.set_title(name)
    ax.set_xlabel('Columns')

plt.tight_layout()
plt.savefig('missing_values_heatmap.png', dpi=150)
plt.show()
print("[OK] Missing values heatmap saved as missing_values_heatmap.png")

# ─────────────────────────────────────────────
# SUMMARY TABLE
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
summary = pd.DataFrame({
    'Dataset'       : ['Medicine', 'Precaution', 'Risk Factors', 'Symptoms'],
    'Rows'          : [medicine.shape[0], precaution.shape[0],
                       risk_factors.shape[0], symptoms.shape[0]],
    'Columns'       : [medicine.shape[1], precaution.shape[1],
                       risk_factors.shape[1], symptoms.shape[1]],
    'Missing Values': [medicine.isnull().sum().sum(),
                       precaution.isnull().sum().sum(),
                       risk_factors.isnull().sum().sum(),
                       symptoms.isnull().sum().sum()],
    'Unique Diseases': [medicine['Disease'].nunique(),
                        precaution['Disease'].nunique(),
                        risk_factors['Disease'].nunique(),
                        symptoms['Disease'].nunique()]
})
print(summary.to_string(index=False))
