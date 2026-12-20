import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import date, datetime, timedelta
from database import (
    initialize_database, add_patient, get_patients,
    add_checkup, get_checkups
)
from models.model_utils import (
    load_dataset, evaluate_models, train_final_models,
    predict_one, FEATURES
)
from models.genetic_algorithm import genetic_feature_selection

BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "diabetes_prediction_dataset.csv"

st.set_page_config(
    page_title="Diabetes AI | Patient Intelligence",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)
initialize_database()

# ----------------------------- DESIGN SYSTEM -----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root {
    --navy: #142B4A;
    --blue: #2864DC;
    --teal: #0D9488;
    --mint: #DDF7F1;
    --pale-blue: #EAF1FF;
    --ink: #172B4D;
    --muted: #64748B;
}
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: linear-gradient(135deg, #F4F8FF 0%, #F8FBFC 55%, #F1FAF8 100%); }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #142B4A 0%, #1C416B 100%);
}
[data-testid="stSidebar"] * { color: #F5F8FF !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: rgba(255,255,255,.07);
    border-radius: 10px;
    padding: 7px 10px;
    margin: 3px 0;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(255,255,255,.16);
}
h1, h2, h3 { color: var(--navy); font-family: 'Manrope', sans-serif; }
h1 { font-weight: 800; letter-spacing: -1px; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px; }
div[data-testid="stMetric"] {
    background: white; border: 1px solid #E3EAF4;
    padding: 17px 18px; border-radius: 15px;
    box-shadow: 0 5px 18px rgba(20,43,74,.055);
}
div[data-testid="stMetricLabel"] { color: #64748B; font-weight: 600; }
div[data-testid="stMetricValue"] { color: #142B4A; font-weight: 800; }
div[data-testid="stForm"] {
    background: white; padding: 22px; border: 1px solid #E3EAF4;
    border-radius: 16px; box-shadow: 0 5px 18px rgba(20,43,74,.04);
}
.stButton > button, .stFormSubmitButton > button, [data-testid="stDownloadButton"] button {
    background: linear-gradient(90deg, #2864DC, #0D9488);
    color: white; border: 0; border-radius: 10px;
    font-weight: 700; padding: .55rem 1.1rem;
}
.stButton > button:hover, .stFormSubmitButton > button:hover,
[data-testid="stDownloadButton"] button:hover {
    color: white; border: 0; filter: brightness(1.07);
}
div[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stDataFrame"] { border: 1px solid #E3EAF4; border-radius: 12px; overflow: hidden; }
.section-kicker {
    color: #2864DC; text-transform: uppercase; letter-spacing: 1.6px;
    font-size: 11px; font-weight: 800; margin-bottom: 5px;
}
.hero {
    background: linear-gradient(115deg, #142B4A 0%, #2457A6 62%, #0D9488 100%);
    color: white; border-radius: 20px; padding: 28px 30px;
    margin-bottom: 22px; box-shadow: 0 12px 28px rgba(20,43,74,.14);
}
.hero h1 { color: white; margin: 0 0 8px 0; font-size: 31px; }
.hero p { color: #E4EEFF; margin: 0; font-size: 15px; }
.small-note { color: #64748B; font-size: 12px; }
</style>
""", unsafe_allow_html=True)

# ----------------------------- DATA / CACHING -----------------------------
@st.cache_data
def get_data():
    return load_dataset(DATA_PATH)

@st.cache_data
def cv_results():
    return evaluate_models(get_data())

@st.cache_resource
def fitted_models():
    return train_final_models(get_data())

@st.cache_data
def ga_results():
    return genetic_feature_selection(get_data())

def page_header(kicker, title, subtitle=None):
    st.markdown(f'<div class="section-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    if subtitle:
        st.caption(subtitle)

def hero(title, subtitle):
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True
    )

def get_patient_labels(patients):
    return {
        f"{r.full_name}  |  Patient ID {int(r.patient_id)}": int(r.patient_id)
        for r in patients.itertuples()
    }

def generate_demo_patient_records():
    """Create clearly labelled synthetic profiles with synthetic dated checkups."""
    existing = get_patients()
    if not existing.empty and existing["full_name"].astype(str).str.startswith("Demo Patient ").any():
        return 0

    demo_profiles = [
        # name, age, gender, BMI start, HbA1c start, glucose start, hypertension, heart disease, smoking
        ("Demo Patient 01", 29, "Female", 23.8, 5.2, 94, 0, 0, "never"),
        ("Demo Patient 02", 46, "Male", 29.4, 6.1, 118, 1, 0, "former"),
        ("Demo Patient 03", 54, "Female", 31.2, 7.4, 162, 1, 0, "never"),
        ("Demo Patient 04", 38, "Male", 26.1, 5.8, 106, 0, 0, "current"),
        ("Demo Patient 05", 62, "Female", 33.5, 8.0, 184, 1, 1, "not current"),
        ("Demo Patient 06", 33, "Male", 24.7, 5.5, 99, 0, 0, "No Info"),
    ]
    today = date.today()
    # Changes between visits are illustrative only, not clinical trajectories.
    visit_changes = [
        (0.0, 0.0, 0),
        (0.2, 0.1, 4),
        (-0.3, -0.1, -3),
    ]

    for index, profile in enumerate(demo_profiles):
        name, age, gender, bmi, hba1c, glucose, hypertension, heart, smoking = profile
        birth_year = today.year - age
        try:
            dob = date(birth_year, today.month, today.day)
        except ValueError:
            dob = date(birth_year, today.month, 28)
        patient_id = add_patient(name, dob.isoformat(), gender, "DEMO-RECORD")
        for visit_index, (bmi_change, hba1c_change, glucose_change) in enumerate(visit_changes):
            checkup_day = today - timedelta(days=(2 - visit_index) * 90)
            values = {
                "checkup_date": checkup_day.isoformat(),
                "age": float(age),
                "gender": gender,
                "hypertension": hypertension,
                "heart_disease": heart,
                "smoking_history": smoking,
                "bmi": round(bmi + bmi_change, 1),
                "HbA1c_level": round(hba1c + hba1c_change, 1),
                "blood_glucose_level": float(glucose + glucose_change),
                "notes": "SYNTHETIC DEMO DATA — not a real patient or medical record."
            }
            add_checkup(patient_id, values)
    return len(demo_profiles)

def chart_bar(data, x, y, title, color="#2864DC"):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(data[x].astype(str), data[y], color=color, width=0.62)
    ax.set_title(title, color="#142B4A", fontsize=13, pad=14, weight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

def chart_line(history, col, title, color="#0D9488"):
    plot_data = history.copy()
    plot_data["checkup_date"] = pd.to_datetime(plot_data["checkup_date"], errors="coerce")
    fig, ax = plt.subplots(figsize=(8, 3.1))
    ax.plot(plot_data["checkup_date"], plot_data[col], marker="o",
            linewidth=2.5, markersize=6, color=color)
    ax.fill_between(plot_data["checkup_date"], plot_data[col], alpha=.10, color=color)
    ax.set_title(title, color="#142B4A", fontsize=13, pad=12, weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.18)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ----------------------------- SIDEBAR -----------------------------
st.sidebar.markdown(
    "<div style='padding:8px 4px 18px 4px'>"
    "<div style='font-size:11px;letter-spacing:2px;color:#9FC5FF;font-weight:800'>HEALTH ANALYTICS</div>"
    "<div style='font-size:22px;font-weight:800;line-height:1.25;color:white'>Diabetes AI<br>Patient System</div>"
    "<div style='font-size:11px;color:#C6D8F2;margin-top:8px'>Machine learning and longitudinal records</div>"
    "</div>", unsafe_allow_html=True
)
pages = [
    "Overview", "Patient Directory", "Register Patient", "Record Checkup",
    "Patient History", "AI Prediction", "Model Performance",
    "Genetic Feature Selection", "Dataset Explorer", "Export Center"
]
page = st.sidebar.radio("WORKSPACE", pages, label_visibility="visible")
st.sidebar.markdown("---")
st.sidebar.caption("Academic prototype only. Not intended for diagnosis or treatment.")
st.sidebar.caption("Version 2.0")

try:
    data = get_data()
except Exception as e:
    st.error(f"Could not load the training dataset: {e}")
    st.stop()

patients = get_patients()

# ----------------------------- OVERVIEW -----------------------------
if page == "Overview":
    hero("Diabetes Risk Analytics", "A patient-history workspace with machine-learning demonstrations and model evaluation.")
    total_checkups = 0
    for pid in patients["patient_id"].tolist() if not patients.empty else []:
        total_checkups += len(get_checkups(int(pid)))
    positive = int(data["diabetes"].sum())
    negative = int((data["diabetes"] == 0).sum())
    a, b, c, d = st.columns(4)
    a.metric("Training records", f"{len(data):,}")
    b.metric("Registered patients", f"{len(patients):,}")
    c.metric("Recorded checkups", f"{total_checkups:,}")
    d.metric("Diabetes-positive records", f"{positive:,}", f"{positive/len(data):.1%} of dataset")
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Training dataset distribution")
        distribution = pd.DataFrame({
            "Class": ["No diabetes", "Diabetes"],
            "Records": [negative, positive]
        })
        chart_bar(distribution, "Class", "Records", "Target class balance", "#2864DC")
    with right:
        st.subheader("Project components")
        st.markdown("""
        - **KNN:** similarity-based classification
        - **Logistic Regression:** probability-based classification
        - **Cross-Validation:** repeated model evaluation
        - **Genetic Algorithm:** feature-subset optimization
        """)
        st.info("The public CSV is used to train and evaluate models. Registered patient records and checkups are stored separately in the local SQLite database.")
    st.subheader("Recent patient registrations")
    if patients.empty:
        st.info("No patients have been registered yet.")
    else:
        st.dataframe(patients.sort_values("created_at", ascending=False).head(5),
                     use_container_width=True, hide_index=True)
    st.warning("This is an educational software demonstration. Model probabilities are not clinically validated risk estimates.")

# ----------------------------- PATIENT DIRECTORY -----------------------------
elif page == "Patient Directory":
    page_header("PATIENT MANAGEMENT", "Patient Directory", "Search and review locally registered patient profiles.")
    patients = get_patients()
    st.info("Demo records help you explore the system. They use fictional patient names and synthetic checkup dates/measurements; they are not real medical records.")
    has_demo_records = (not patients.empty and patients["full_name"].astype(str).str.startswith("Demo Patient ").any())
    demo_col1, demo_col2 = st.columns([1, 2])
    with demo_col1:
        if st.button("Generate 6 demo patients", disabled=has_demo_records, use_container_width=True):
            count = generate_demo_patient_records()
            if count:
                st.success(f"Created {count} demo patient profiles, each with 3 synthetic checkups.")
            else:
                st.warning("Demo patient records already exist. No duplicate records were added.")
            st.rerun()
    with demo_col2:
        if has_demo_records:
            st.caption("Demo records have already been generated in this local database. They will remain available when you reopen the app.")
        else:
            st.caption("Select the button to populate the directory with 6 sample profiles and 18 dated checkups.")
    if patients.empty:
        st.info("No patient profiles are available yet. Generate demo records or register a patient manually.")
    else:
        query = st.text_input("Search by patient name, phone number or patient ID")
        view = patients.copy()
        if query.strip():
            q = query.strip().lower()
            mask = (
                view["full_name"].astype(str).str.lower().str.contains(q, na=False)
                | view["phone"].astype(str).str.lower().str.contains(q, na=False)
                | view["patient_id"].astype(str).str.contains(q, na=False)
            )
            view = view[mask]
        st.caption(f"{len(view)} matching patient profile(s)")
        st.dataframe(view, use_container_width=True, hide_index=True)
        if not view.empty:
            labels = get_patient_labels(view)
            selected = st.selectbox("Open patient profile", list(labels))
            pid = labels[selected]
            profile = view[view["patient_id"] == pid].iloc[0]
            history = get_checkups(pid)
            x1, x2, x3 = st.columns(3)
            x1.metric("Patient ID", str(pid))
            x2.metric("Total checkups", len(history))
            x3.metric("Last checkup", str(history["checkup_date"].max()) if not history.empty else "No checkup")
            if not history.empty:
                st.subheader("Latest recorded measurements")
                latest = history.sort_values(["checkup_date", "checkup_id"]).iloc[-1]
                m1, m2, m3 = st.columns(3)
                m1.metric("Blood glucose", f"{latest['blood_glucose_level']:.1f}")
                m2.metric("HbA1c", f"{latest['HbA1c_level']:.1f}")
                m3.metric("BMI", f"{latest['bmi']:.1f}")

# ----------------------------- REGISTER PATIENT -----------------------------
elif page == "Register Patient":
    page_header("PATIENT MANAGEMENT", "Register a Patient", "Create a local patient profile before adding medical checkups.")
    with st.form("patient_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Full name *")
            dob = st.date_input("Date of birth", value=date(2000, 1, 1),
                                min_value=date(1900, 1, 1), max_value=date.today())
        with col2:
            gender = st.selectbox("Gender", ["Female", "Male", "Other"])
            phone = st.text_input("Phone number", placeholder="Optional")
        submitted = st.form_submit_button("Save patient profile")
    if submitted:
        if not name.strip():
            st.error("Please enter the patient's full name.")
        else:
            pid = add_patient(name.strip(), dob.isoformat(), gender, phone.strip())
            st.success(f"Patient profile saved. Patient ID: {pid}")
            st.cache_data.clear()

# ----------------------------- RECORD CHECKUP -----------------------------
elif page == "Record Checkup":
    page_header("PATIENT RECORDS", "Record a Medical Checkup", "Save dated measurements to a patient's longitudinal history.")
    patients = get_patients()
    if patients.empty:
        st.warning("Register at least one patient before recording a checkup.")
    else:
        labels = get_patient_labels(patients)
        choice = st.selectbox("Select patient", list(labels))
        st.markdown("#### Checkup information")
        with st.form("checkup_form"):
            col1, col2 = st.columns(2)
            with col1:
                check_date = st.date_input("Checkup date", value=date.today(), max_value=date.today())
                age = st.number_input("Age (years)", min_value=0.0, max_value=120.0, value=30.0, step=1.0)
                gender = st.selectbox("Gender", ["Female", "Male", "Other"])
                smoking = st.selectbox("Smoking history", ["No Info", "never", "former", "current", "not current", "ever"])
            with col2:
                hypertension = st.selectbox("Hypertension", ["No", "Yes"])
                heart = st.selectbox("Heart disease", ["No", "Yes"])
                bmi = st.number_input("BMI", min_value=5.0, max_value=100.0, value=25.0, step=0.1)
                hba1c = st.number_input("HbA1c level", min_value=2.0, max_value=20.0, value=5.5, step=0.1)
                glucose = st.number_input("Blood glucose level", min_value=30.0, max_value=600.0, value=100.0, step=1.0)
            notes = st.text_area("Clinical notes / observations", placeholder="Optional notes entered by the user...")
            submitted = st.form_submit_button("Save checkup record")
        if submitted:
            vals = {
                "checkup_date": check_date.isoformat(), "age": age, "gender": gender,
                "hypertension": int(hypertension == "Yes"),
                "heart_disease": int(heart == "Yes"), "smoking_history": smoking,
                "bmi": bmi, "HbA1c_level": hba1c,
                "blood_glucose_level": glucose, "notes": notes
            }
            add_checkup(labels[choice], vals)
            st.success("Checkup saved to the selected patient's history.")
            st.cache_data.clear()

# ----------------------------- PATIENT HISTORY -----------------------------
elif page == "Patient History":
    page_header("PATIENT RECORDS", "Patient Medical History", "Review checkups and changes in recorded measurements over time.")
    patients = get_patients()
    if patients.empty:
        st.info("No patient profiles are available.")
    else:
        labels = get_patient_labels(patients)
        choice = st.selectbox("Choose patient", list(labels))
        pid = labels[choice]
        history = get_checkups(pid)
        st.subheader(choice)
        if history.empty:
            st.info("No checkups have been recorded for this patient.")
        else:
            history = history.sort_values(["checkup_date", "checkup_id"])
            latest = history.iloc[-1]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total checkups", len(history))
            c2.metric("Latest glucose", f"{latest['blood_glucose_level']:.1f}")
            c3.metric("Latest HbA1c", f"{latest['HbA1c_level']:.1f}")
            c4.metric("Latest BMI", f"{latest['bmi']:.1f}")
            st.subheader("Measurement trends")
            left, right = st.columns(2)
            with left:
                chart_line(history, "blood_glucose_level", "Blood glucose trend", "#2864DC")
                chart_line(history, "bmi", "BMI trend", "#7C3AED")
            with right:
                chart_line(history, "HbA1c_level", "HbA1c trend", "#0D9488")
            st.subheader("All checkup records")
            st.dataframe(history, use_container_width=True, hide_index=True)
            st.download_button(
                "Download this patient's history (CSV)",
                history.to_csv(index=False).encode("utf-8"),
                file_name=f"patient_{pid}_history.csv",
                mime="text/csv"
            )

# ----------------------------- AI PREDICTION -----------------------------
elif page == "AI Prediction":
    page_header("MACHINE LEARNING", "AI Diabetes Prediction", "Compare predictions from the two trained classification models.")
    st.warning("Educational demonstration only. This is not a diagnosis, screening result, or treatment recommendation.")
    _, model_objects, _ = fitted_models()
    patients = get_patients()
    source = st.radio("Input source", ["Enter measurements manually", "Use a saved patient checkup"], horizontal=True)
    values = None
    if source == "Use a saved patient checkup":
        if patients.empty:
            st.info("No patients are registered. Choose manual input or register a patient first.")
        else:
            labels = get_patient_labels(patients)
            choice = st.selectbox("Select patient", list(labels))
            pid = labels[choice]
            history = get_checkups(pid)
            if history.empty:
                st.info("This patient has no saved checkups.")
            else:
                history = history.sort_values(["checkup_date", "checkup_id"], ascending=False)
                row_options = {
                    f"Checkup {r.checkup_date} (record {int(r.checkup_id)})": r
                    for r in history.itertuples()
                }
                selected_row = st.selectbox("Select checkup", list(row_options))
                row = row_options[selected_row]
                values = {feature: getattr(row, feature) for feature in FEATURES}
                st.dataframe(pd.DataFrame([values]), use_container_width=True, hide_index=True)
    else:
        with st.form("prediction_form"):
            c1, c2 = st.columns(2)
            with c1:
                age = st.number_input("Age", min_value=0.0, max_value=120.0, value=35.0)
                gender = st.selectbox("Gender", ["Female", "Male", "Other"])
                hypertension = st.selectbox("Hypertension", ["No", "Yes"])
                heart = st.selectbox("Heart disease", ["No", "Yes"])
            with c2:
                smoking = st.selectbox("Smoking history", ["No Info", "never", "former", "current", "not current", "ever"])
                bmi = st.number_input("BMI", min_value=5.0, max_value=100.0, value=25.0)
                hba1c = st.number_input("HbA1c level", min_value=2.0, max_value=20.0, value=5.5)
                glucose = st.number_input("Blood glucose level", min_value=30.0, max_value=600.0, value=100.0)
            submitted = st.form_submit_button("Compare model predictions")
        if submitted:
            values = {
                "age": age, "gender": gender,
                "hypertension": int(hypertension == "Yes"),
                "heart_disease": int(heart == "Yes"), "smoking_history": smoking,
                "bmi": bmi, "HbA1c_level": hba1c, "blood_glucose_level": glucose
            }
    if values is not None:
        st.subheader("Prediction comparison")
        columns = st.columns(2)
        prediction_rows = []
        for col, (name, model) in zip(columns, model_objects.items()):
            pred, prob = predict_one(model, values)
            col.metric(name, "Positive class" if pred == 1 else "Negative class",
                       f"Model probability: {prob:.1%}")
            prediction_rows.append({"Model": name, "Predicted class": pred, "Positive-class probability": prob})
        st.dataframe(pd.DataFrame(prediction_rows).style.format({"Positive-class probability": "{:.1%}"}),
                     use_container_width=True, hide_index=True)
        st.caption("These probabilities reflect models trained on the supplied dataset and are not clinically validated individual risk estimates.")

# ----------------------------- MODEL PERFORMANCE -----------------------------
elif page == "Model Performance":
    page_header("MODEL ANALYTICS", "Model Performance", "Cross-validation metrics and a separate holdout-test comparison.")
    st.markdown("#### Stratified 5-fold cross-validation")
    with st.spinner("Evaluating KNN and Logistic Regression across five folds..."):
        results, n = cv_results()
    st.caption(f"Evaluation sample: {n:,} records. Values are mean scores across five folds.")
    st.dataframe(results.style.format({c: "{:.3f}" for c in results.columns if c != "Model"}),
                 use_container_width=True, hide_index=True)
    metric_cols = [c for c in results.columns if c != "Model"]
    if "ROC_AUC" in results.columns:
        chart_bar(results, "Model", "ROC_AUC", "Cross-validation ROC-AUC", "#0D9488")
    st.markdown("#### Holdout test-set results")
    test_results, _, _ = fitted_models()
    st.caption("A separate stratified 80/20 train-test split is used by the final model training function.")
    st.dataframe(test_results.style.format({c: "{:.3f}" for c in test_results.columns if c != "Model"}),
                 use_container_width=True, hide_index=True)
    st.info("The dataset has an imbalanced target. Review precision, recall, F1-score and ROC-AUC together; accuracy alone is not sufficient.")

# ----------------------------- GENETIC ALGORITHM -----------------------------
elif page == "Genetic Feature Selection":
    page_header("OPTIMIZATION", "Genetic Algorithm Feature Selection", "Search for feature subsets using a cross-validation fitness score.")
    st.write("The genetic algorithm uses selection, crossover and mutation to explore combinations of input features.")
    st.caption("This is an optimization technique, not a separate diabetes classification model. Fitness is evaluated with Logistic Regression and 3-fold cross-validation.")
    with st.spinner("Running genetic feature selection..."):
        selected, score, history, n = ga_results()
    a, b = st.columns(2)
    a.metric("Best CV ROC-AUC", f"{score:.3f}")
    b.metric("Search sample", f"{n:,} records")
    st.subheader("Selected input features")
    st.write(", ".join(selected))
    history_df = pd.DataFrame(history)
    st.subheader("Generation progress")
    st.dataframe(history_df, use_container_width=True, hide_index=True)
    st.line_chart(history_df.set_index("Generation")["Best CV ROC-AUC"])

# ----------------------------- DATASET EXPLORER -----------------------------
elif page == "Dataset Explorer":
    page_header("DATA INSIGHTS", "Training Dataset Explorer", "Explore the supplied training CSV and its data quality.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{len(data):,}")
    c2.metric("Input features", len(FEATURES))
    c3.metric("Missing cells", f"{int(data.isna().sum().sum()):,}")
    st.subheader("Filter records")
    target_choice = st.selectbox("Target class", ["All records", "No diabetes (0)", "Diabetes (1)"])
    filtered = data.copy()
    if target_choice == "No diabetes (0)":
        filtered = filtered[filtered["diabetes"] == 0]
    elif target_choice == "Diabetes (1)":
        filtered = filtered[filtered["diabetes"] == 1]
    st.caption(f"Showing {len(filtered):,} record(s)")
    st.dataframe(filtered.head(1000), use_container_width=True, hide_index=True)
    st.caption("The table is limited to the first 1,000 matching records for display.")
    st.subheader("Numeric feature summary")
    st.dataframe(data.select_dtypes(include="number").describe().T, use_container_width=True)
    st.subheader("Missing values by column")
    missing_df = data.isna().sum().rename("Missing values").reset_index(names="Column")
    st.dataframe(missing_df, use_container_width=True, hide_index=True)

# ----------------------------- EXPORT CENTER -----------------------------
elif page == "Export Center":
    page_header("DATA EXPORT", "Export Center", "Download local patient records and model-training data.")
    patients = get_patients()
    if patients.empty:
        st.info("No patient profiles are available to export yet.")
    else:
        st.subheader("Patient directory")
        st.dataframe(patients, use_container_width=True, hide_index=True)
        st.download_button("Download patient directory (CSV)",
                           patients.to_csv(index=False).encode("utf-8"),
                           file_name="patient_directory.csv", mime="text/csv")
        checkup_frames = []
        for pid in patients["patient_id"].tolist():
            frame = get_checkups(int(pid))
            if not frame.empty:
                checkup_frames.append(frame)
        all_checkups = pd.concat(checkup_frames, ignore_index=True) if checkup_frames else pd.DataFrame()
        st.subheader("Checkup records")
        if all_checkups.empty:
            st.info("No checkups have been recorded yet.")
        else:
            st.dataframe(all_checkups, use_container_width=True, hide_index=True)
            st.download_button("Download all checkups (CSV)",
                               all_checkups.to_csv(index=False).encode("utf-8"),
                               file_name="all_patient_checkups.csv", mime="text/csv")
    st.subheader("Training dataset")
    st.download_button("Download training dataset (CSV)",
                       data.to_csv(index=False).encode("utf-8"),
                       file_name="diabetes_training_dataset.csv", mime="text/csv")
    st.caption("Exports may contain personal information entered into this local prototype. Store and share them carefully.")
