from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
from difflib import get_close_matches

app = FastAPI(title="Disease Intelligence API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model      = joblib.load('disease_model.pkl')
le_disease = joblib.load('le_disease.pkl')
features   = sorted(list(joblib.load('features.pkl')))

def load_and_clean():
    precautions = pd.read_csv('disease_precaution.csv',  encoding='latin-1')
    riskfactors = pd.read_csv('disease_riskFactors.csv', encoding='latin-1')
    medicine    = pd.read_csv('disease_medicine.csv',    encoding='latin-1')

    precautions['Disease'] = (precautions['Disease']
                               .astype(str).str.strip()
                               .str.lower().str.title())
    precautions['Disease'] = precautions['Disease'].replace({
        'Osteoarthristis'                        : 'Osteoarthritis',
        'Peptic Ulcer Diseae'                    : 'Peptic Ulcer',
        'Paralysis (Brain Hemorrhage)'           : 'Brain Hemorrhage',
        'Dimorphic Hemmorhoids(Piles)'           : 'Piles',
        '(Vertigo) Paroymsal  Positional Vertigo': 'Paroxysmal Positional Vertigo',
        'Bronchial Asthma'                       : 'Asthma',
        'Drug Reaction'                          : 'Drug Allergy',
        'Allergy'                                : 'Food Allergy',
    })

    riskfactors = riskfactors.rename(columns={
        'DID'    : 'Disease_ID', 'DNAME'  : 'Disease',
        'PRECAU' : 'Precaution', 'OCCUR'  : 'Occurrence',
        'RISKFAC': 'Risk_Factor'
    })
    riskfactors['Disease'] = (riskfactors['Disease']
                               .astype(str).str.strip()
                               .str.lower().str.title())

    ghost_cols = [c for c in medicine.columns if 'Unnamed' in c]
    medicine   = medicine.drop(columns=ghost_cols)
    id_map     = riskfactors[['Disease_ID', 'Disease']].drop_duplicates()
    medicine   = medicine.merge(id_map, on='Disease_ID', how='left')

    return precautions, riskfactors, medicine

precautions, riskfactors, medicine = load_and_clean()

def get_disease_info(disease_name: str) -> dict:
    name   = str(disease_name).strip().title()
    result = {
        'precautions' : [],
        'risk_factors': [],
        'medicines'   : [],
        'warnings'    : []
    }

    def fuzzy(df):
        choices = df['Disease'].unique().tolist()
        matches = get_close_matches(name, choices, n=1, cutoff=0.85)
        return matches[0] if matches else None

    # Precautions
    row = precautions[precautions['Disease'] == name]
    if row.empty:
        match = fuzzy(precautions)
        if match:
            row = precautions[precautions['Disease'] == match]
            result['warnings'].append(
                f"Precautions: using closest match '{match}'")
    if not row.empty:
        cols = ['Precaution_1','Precaution_2',
                'Precaution_3','Precaution_4']
        result['precautions'] = [
            str(row[c].values[0]).strip()
            for c in cols if pd.notna(row[c].values[0])
        ]

    # Risk factors
    row = riskfactors[riskfactors['Disease'] == name]
    if row.empty:
        match = fuzzy(riskfactors)
        if match:
            row = riskfactors[riskfactors['Disease'] == match]
            result['warnings'].append(
                f"Risk factors: using closest match '{match}'")
    if not row.empty:
        result['risk_factors'] = row['Risk_Factor'].dropna().tolist()

    # Medicines
    row = medicine[medicine['Disease'] == name]
    if row.empty:
        match = fuzzy(medicine)
        if match:
            row = medicine[medicine['Disease'] == match]
            result['warnings'].append(
                f"Medicines: using closest match '{match}'")
    if not row.empty:
        result['medicines'] = row['Medicine_Name'].dropna().tolist()

    return result

class SymptomsInput(BaseModel):
    symptoms: list[str]

@app.get("/")
def root():
    return {"message": "Disease Intelligence API is running"}

@app.get("/symptoms")
def get_symptoms():
    display = [s.replace('_', ' ').title() for s in features]
    return {"symptoms": display, "features": features}

@app.post("/predict")
def predict(data: SymptomsInput):
    input_vector = np.array([[
        1 if f in data.symptoms else 0
        for f in features
    ]])

    pred_encoded = model.predict(input_vector)[0]
    confidence   = float(model.predict_proba(input_vector).max())
    disease      = le_disease.inverse_transform([pred_encoded])[0]
    info         = get_disease_info(disease)

    return {
        "disease"       : disease,
        "confidence_pct": round(confidence * 100, 1),
        "precautions"   : info['precautions'],
        "risk_factors"  : info['risk_factors'],
        "medicines"     : info['medicines'],
        "warnings"      : info['warnings'],
    }