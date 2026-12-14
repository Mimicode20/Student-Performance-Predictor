import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")

# ---------- LOAD SAVED MODEL ARTIFACTS ----------
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    artifact = joblib.load("artifact.pkl")
    return model, scaler, artifact

model, scaler, artifact = load_artifacts()
feature_columns = artifact["feature_columns"]
numeric_columns = artifact["numeric_columns"]
binary_maps = artifact["binary_maps"]
multi_cat_cols = artifact["multi_cat_cols"]
multi_cat_options = artifact["multi_cat_options"]

LABELS = {
    'school': 'School', 'sex': 'Sex', 'address': 'Home Address Type',
    'famsize': 'Family Size', 'Pstatus': "Parents' Cohabitation Status",
    'schoolsup': 'Extra Educational School Support', 'famsup': 'Family Educational Support',
    'paid': 'Extra Paid Classes', 'activities': 'Extra-curricular Activities',
    'nursery': 'Attended Nursery School', 'higher': 'Wants Higher Education',
    'internet': 'Internet Access at Home', 'romantic': 'In a Romantic Relationship',
}
OPTION_LABELS = {
    'school': {'GP': 'Gabriel Pereira', 'MS': 'Mousinho da Silveira'},
    'sex': {'F': 'Female', 'M': 'Male'},
    'address': {'U': 'Urban', 'R': 'Rural'},
    'famsize': {'LE3': '3 or fewer', 'GT3': 'More than 3'},
    'Pstatus': {'T': 'Living together', 'A': 'Living apart'},
}
for b in ['schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic']:
    OPTION_LABELS[b] = {'no': 'No', 'yes': 'Yes'}

# ---------- HEADER ----------
st.title("🎓 Student Performance Predictor")
st.markdown(
    "Predicts a student's **final grade (G3, on a 0–20 scale)** using a Linear Regression "
    "model trained on the UCI Student Performance dataset (649 records). "
    "Fill in the student's details below and click **Predict**."
)
st.divider()

with st.form("prediction_form"):
    st.subheader("👤 Personal & Demographic")
    c1, c2, c3 = st.columns(3)
    with c1:
        school = st.selectbox("School", ['GP', 'MS'], format_func=lambda x: OPTION_LABELS['school'][x])
        sex = st.selectbox("Sex", ['F', 'M'], format_func=lambda x: OPTION_LABELS['sex'][x])
    with c2:
        age = st.slider("Age", 15, 22, 17)
        address = st.selectbox("Home Address", ['U', 'R'], format_func=lambda x: OPTION_LABELS['address'][x])
    with c3:
        famsize = st.selectbox("Family Size", ['LE3', 'GT3'], format_func=lambda x: OPTION_LABELS['famsize'][x])
        Pstatus = st.selectbox("Parents' Status", ['T', 'A'], format_func=lambda x: OPTION_LABELS['Pstatus'][x])

    st.subheader("👨‍👩‍👧 Family Background")
    c1, c2, c3 = st.columns(3)
    with c1:
        Medu = st.selectbox("Mother's Education (0=none, 4=higher)", [0, 1, 2, 3, 4], index=2)
        Mjob = st.selectbox("Mother's Job", multi_cat_options['Mjob'])
    with c2:
        Fedu = st.selectbox("Father's Education (0=none, 4=higher)", [0, 1, 2, 3, 4], index=2)
        Fjob = st.selectbox("Father's Job", multi_cat_options['Fjob'])
    with c3:
        guardian = st.selectbox("Guardian", multi_cat_options['guardian'])
        reason = st.selectbox("Reason for Choosing School", multi_cat_options['reason'])

    st.subheader("📚 Academic History")
    c1, c2, c3 = st.columns(3)
    with c1:
        studytime = st.selectbox("Weekly Study Time", [1, 2, 3, 4],
                                  format_func=lambda x: ['<2 hrs', '2-5 hrs', '5-10 hrs', '>10 hrs'][x-1])
        failures = st.selectbox("Past Class Failures", [0, 1, 2, 3])
    with c2:
        traveltime = st.selectbox("Travel Time to School", [1, 2, 3, 4],
                                   format_func=lambda x: ['<15 min', '15-30 min', '30-60 min', '>60 min'][x-1])
        absences = st.slider("Number of Absences", 0, 32, 4)
    with c3:
        G1 = st.slider("First Period Grade (G1)", 0, 20, 12)
        G2 = st.slider("Second Period Grade (G2)", 0, 20, 12)

    st.subheader("🏫 School Support")
    c1, c2, c3 = st.columns(3)
    with c1:
        schoolsup = st.selectbox("School Support", ['no', 'yes'], format_func=lambda x: OPTION_LABELS['schoolsup'][x])
        famsup = st.selectbox("Family Support", ['no', 'yes'], format_func=lambda x: OPTION_LABELS['famsup'][x])
    with c2:
        paid = st.selectbox("Extra Paid Classes", ['no', 'yes'], format_func=lambda x: OPTION_LABELS['paid'][x])
        activities = st.selectbox("Extra-curricular Activities", ['no', 'yes'], format_func=lambda x: OPTION_LABELS['activities'][x])
    with c3:
        nursery = st.selectbox("Attended Nursery", ['no', 'yes'], format_func=lambda x: OPTION_LABELS['nursery'][x])
        higher = st.selectbox("Wants Higher Education", ['no', 'yes'], format_func=lambda x: OPTION_LABELS['higher'][x])

    st.subheader("🎯 Behavioural & Social")
    c1, c2, c3 = st.columns(3)
    with c1:
        internet = st.selectbox("Internet Access", ['no', 'yes'], format_func=lambda x: OPTION_LABELS['internet'][x])
        romantic = st.selectbox("Romantic Relationship", ['no', 'yes'], format_func=lambda x: OPTION_LABELS['romantic'][x])
        famrel = st.slider("Family Relationship Quality (1-5)", 1, 5, 4)
    with c2:
        freetime = st.slider("Free Time After School (1-5)", 1, 5, 3)
        goout = st.slider("Going Out with Friends (1-5)", 1, 5, 3)
    with c3:
        Dalc = st.slider("Weekday Alcohol Use (1-5)", 1, 5, 1)
        Walc = st.slider("Weekend Alcohol Use (1-5)", 1, 5, 1)
        health = st.slider("Current Health Status (1-5)", 1, 5, 4)

    submitted = st.form_submit_button("🔮 Predict Final Grade", use_container_width=True, type="primary")

# ---------- PREDICTION ----------
if submitted:
    raw = {
        'school': school, 'sex': sex, 'age': age, 'address': address, 'famsize': famsize,
        'Pstatus': Pstatus, 'Medu': Medu, 'Fedu': Fedu, 'Mjob': Mjob, 'Fjob': Fjob,
        'reason': reason, 'guardian': guardian, 'traveltime': traveltime, 'studytime': studytime,
        'failures': failures, 'schoolsup': schoolsup, 'famsup': famsup, 'paid': paid,
        'activities': activities, 'nursery': nursery, 'higher': higher, 'internet': internet,
        'romantic': romantic, 'famrel': famrel, 'freetime': freetime, 'goout': goout,
        'Dalc': Dalc, 'Walc': Walc, 'health': health, 'absences': absences, 'G1': G1, 'G2': G2,
    }
    input_df = pd.DataFrame([raw])

    # Apply the exact same preprocessing used during training
    for col, mapping in binary_maps.items():
        input_df[col] = input_df[col].map(mapping)

    input_df = pd.get_dummies(input_df, columns=multi_cat_cols)
    # Ensure every column the model expects exists (missing dummy columns = 0)
    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[feature_columns]  # exact column order

    input_scaled = input_df.copy()
    input_scaled[numeric_columns] = scaler.transform(input_df[numeric_columns])

    prediction = model.predict(input_scaled)[0]
    prediction_clipped = float(np.clip(prediction, 0, 20))

    st.divider()
    st.subheader("📊 Prediction Result")
    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric("Predicted Final Grade (G3)", f"{prediction_clipped:.1f} / 20")
    with col2:
        pct = prediction_clipped / 20
        if pct >= 0.7:
            st.success("Strong predicted performance.")
        elif pct >= 0.5:
            st.info("Moderate predicted performance — some support may help.")
        else:
            st.warning("Predicted performance suggests this student may benefit from early academic intervention.")
        st.progress(pct)

    st.caption(
        "This prediction comes from a Linear Regression model (R² = 0.853, RMSE = 1.331 on the "
        "held-out test set) trained on the UCI Student Performance dataset. It is a decision-support "
        "estimate, not a certainty — actual outcomes depend on many factors not captured here."
    )

st.divider()
st.caption("Final Year Project — Student Performance Predictive Model | Alawode Maryam Ayomide | Department of Computer Science")
