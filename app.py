import streamlit as st
import joblib
import numpy as np
import pandas as pd
from difflib import get_close_matches

# ── Page config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Disease Intelligence System",
    page_icon="🏥",
    layout="wide"
)

# ── Load model artifacts ─────────────────────────────────────────────
@st.cache_resource
def load_model_artifacts():
    model      = joblib.load('disease_model.pkl')
    le_disease = joblib.load('le_disease.pkl')
    features   = joblib.load('features.pkl')
    return model, le_disease, features

# ── Load lookup datasets ─────────────────────────────────────────────
@st.cache_resource
def load_lookup_datasets():
    precautions = pd.read_csv('disease_precaution.csv',  encoding='latin-1')
    riskfactors = pd.read_csv('disease_riskFactors.csv', encoding='latin-1')
    medicine    = pd.read_csv('disease_medicine.csv',    encoding='latin-1')

    # Clean precautions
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

    # Clean riskfactors
    riskfactors = riskfactors.rename(columns={
        'DID'    : 'Disease_ID', 'DNAME'  : 'Disease',
        'PRECAU' : 'Precaution', 'OCCUR'  : 'Occurrence',
        'RISKFAC': 'Risk_Factor'
    })
    riskfactors['Disease'] = (riskfactors['Disease']
                               .astype(str).str.strip()
                               .str.lower().str.title())

    # Clean medicine
    ghost_cols = [c for c in medicine.columns if 'Unnamed' in c]
    medicine   = medicine.drop(columns=ghost_cols)
    id_map     = riskfactors[['Disease_ID', 'Disease']].drop_duplicates()
    medicine   = medicine.merge(id_map, on='Disease_ID', how='left')

    return precautions, riskfactors, medicine

model, le_disease, features     = load_model_artifacts()
precautions, riskfactors, medicine = load_lookup_datasets()

# ── Lookup function ───────────────────────────────────────────────────
def get_disease_info(disease_name):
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

# ── UI ────────────────────────────────────────────────────────────────
st.title("🏥 Disease Intelligence System")
st.write("Select your symptoms and the system will predict your disease "
         "and provide precautions, risk factors, and medicines.")

st.sidebar.header("🔍 Select Symptoms")

# Clean symptom names for display
display_symptoms = [s.replace('_', ' ').title() for s in features]
symptom_map      = dict(zip(display_symptoms, features))

selected_display = st.sidebar.multiselect(
    "What symptoms are you experiencing?",
    options=sorted(display_symptoms)
)

selected_features = [symptom_map[s] for s in selected_display]

if st.sidebar.button("Predict Disease", type="primary"):
    if len(selected_features) == 0:
        st.warning("Please select at least one symptom.")
    else:
        # Build binary feature vector
        input_vector = np.array([[
            1 if f in selected_features else 0
            for f in features
        ]])

        # Predict
        pred_encoded = model.predict(input_vector)[0]
        confidence   = model.predict_proba(input_vector).max()
        disease      = le_disease.inverse_transform([pred_encoded])[0]

        # Confidence banner
        st.markdown("---")
        if confidence >= 0.80:
            st.success(f"Predicted Disease: **{disease}** "
                       f"({confidence*100:.1f}% confidence)")
        elif confidence >= 0.60:
            st.warning(f"Predicted Disease: **{disease}** "
                       f"({confidence*100:.1f}% confidence) — moderate certainty")
        else:
            st.error(f"Predicted Disease: **{disease}** "
                     f"({confidence*100:.1f}% confidence) — low certainty")

        st.progress(float(confidence))

        # Lookup all 3 datasets
        info = get_disease_info(disease)

        # Show warnings
        if info['warnings']:
            with st.expander("⚠ Data warnings"):
                for w in info['warnings']:
                    st.caption(f"⚠ {w}")

        st.markdown("---")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("🛡️ Precautions")
            if info['precautions']:
                for p in info['precautions']:
                    st.write(f"- {p}")
            else:
                st.caption("No precaution data available.")

        with col2:
            st.subheader("⚠️ Risk Factors")
            if info['risk_factors']:
                for r in info['risk_factors']:
                    st.write(f"- {r}")
            else:
                st.caption("No risk factor data available.")

        with col3:
            st.subheader("💊 Medicines")
            if info['medicines']:
                for m in info['medicines']:
                    st.write(f"- {m}")
            else:
                st.caption("No medicine data available.")

        st.markdown("---")
        st.caption(
            "⚕ This is not a substitute for professional medical advice. "
            "Always consult a qualified doctor."
        )

        # Model performance
        with st.expander("📊 Model Performance"):
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Model",    "Naive Bayes")
            mc2.metric("Accuracy", "99.38%")
            mc3.metric("F1 Score", "99.37%")
            mc4.metric("Diseases", "40")