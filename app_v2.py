import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Cancer Symptom Checker — Pro Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS — Clean & Non-Destructive
# ─────────────────────────────────────────────
st.markdown("""
<style>
    /* KPI Cards */
    .kpi-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 16px;
        padding: 24px;
        color: white;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }
    .kpi-card.red { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); }
    .kpi-card.green { background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); }
    .kpi-card.orange { background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); }
    .kpi-card.dark { background: linear-gradient(135deg, #a18cd1 0%, #fbc2eb 100%); }
    .kpi-value { font-size: 2.5rem; font-weight: 800; margin: 0; color: white; }
    .kpi-label { font-size: 0.85rem; font-weight: 400; color: rgba(255,255,255,0.9); margin-top: 4px; text-transform: uppercase; letter-spacing: 1px; }
    .kpi-icon { font-size: 2rem; position: absolute; right: 20px; top: 20px; opacity: 0.3; color: white; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# DATABASE CONNECTION
# ─────────────────────────────────────────────
DB_PATH = "cancer_data.db"

@st.cache_data(ttl=60)
def run_query(sql: str) -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(sql, conn)
    conn.close()
    return df

# ─────────────────────────────────────────────
# HELPER: KPI Card HTML
# ─────────────────────────────────────────────
def kpi_card(value, label, icon, color_class=""):
    return f"""
    <div class="kpi-card {color_class}" style="position:relative;">
        <div class="kpi-icon">{icon}</div>
        <p class="kpi-value">{value}</p>
        <p class="kpi-label">{label}</p>
    </div>
    """

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/hospital.png", width=60)
    st.title("AI Cancer Checker")
    st.caption("Symptom Checker Pro Dashboard")

    st.divider()

    student_name = st.text_input("Your Name", placeholder="Enter your name")
    roll_no = st.text_input("Roll Number", placeholder="e.g., 16")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Data Explorer",
            "Geographic View",
            "ML Model Lab",
            "Live Prediction",
            "AI Insights",
            "Quiz"
        ],
        label_visibility="collapsed"
    )

    st.divider()
    if student_name:
        st.success(f"Student: {student_name}")
    if roll_no:
        st.caption(f"Roll No: {roll_no}")

# ─────────────────────────────────────────────
# PAGE 1: DASHBOARD
# ─────────────────────────────────────────────
if page == "Dashboard":
    st.title("AI Cancer Dashboard")
    st.caption("Real-time overview of cancer data and AI model performance")
    st.divider()

    # Load data
    patients = run_query("SELECT * FROM patients")
    diagnoses = run_query("SELECT * FROM diagnoses")
    cancer_types = run_query("SELECT * FROM cancer_types")
    treatments = run_query("SELECT * FROM treatments")

    # KPI Cards
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.markdown(kpi_card(f"{len(patients):,}", "Total Patients", "👥", ""), unsafe_allow_html=True)
    with col2:
        st.markdown(kpi_card(len(cancer_types), "Cancer Types", "🎗️", "red"), unsafe_allow_html=True)
    with col3:
        st.markdown(kpi_card(f"{len(diagnoses):,}", "Total Diagnoses", "📋", "green"), unsafe_allow_html=True)
    with col4:
        avg_sev = diagnoses['severity'].mean()
        st.markdown(kpi_card(f"{avg_sev:.1f}/10", "Avg Severity", "⚠️", "orange"), unsafe_allow_html=True)
    with col5:
        avg_success = treatments['success_rate'].mean()
        st.markdown(kpi_card(f"{avg_success:.0%}", "Avg Treatment Success", "💊", "dark"), unsafe_allow_html=True)

    st.divider()

    # Row 1: Cancer Distribution + Severity
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Cancer Type Distribution")
        cancer_dist = run_query("""
            SELECT ct.cancer_name, COUNT(DISTINCT d.patient_id) as patient_count,
                   ROUND(AVG(d.severity), 1) as avg_severity
            FROM diagnoses d JOIN cancer_types ct ON d.type_id = ct.type_id
            GROUP BY ct.cancer_name ORDER BY patient_count DESC
        """)
        fig = px.pie(
            cancer_dist, values="patient_count", names="cancer_name",
            hole=0.4, color_discrete_sequence=px.colors.qualitative.Set3,
            hover_data=["avg_severity"]
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Severity by Cancer Type")
        severity_data = run_query("""
            SELECT ct.cancer_name, AVG(d.severity) as avg_severity
            FROM diagnoses d JOIN cancer_types ct ON d.type_id = ct.type_id
            GROUP BY ct.cancer_name ORDER BY avg_severity DESC
        """)
        fig = px.bar(
            severity_data, x="cancer_name", y="avg_severity",
            color="avg_severity", color_continuous_scale="Reds",
            labels={"avg_severity": "Avg Severity"}
        )
        fig.update_layout(height=400, xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Row 2: Age + Gender + Smoking
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Age Distribution")
        fig = px.histogram(patients, x="age", nbins=30, color_discrete_sequence=["#667eea"])
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Gender Split")
        gender_counts = patients['gender'].value_counts().reset_index()
        gender_counts.columns = ['gender', 'count']
        fig = px.pie(gender_counts, values="count", names="gender",
                     color_discrete_sequence=["#667eea", "#f093fb"])
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col3:
        st.subheader("Smoking Habits")
        smoking_counts = patients['smoking_habit'].value_counts().reset_index()
        smoking_counts.columns = ['habit', 'count']
        fig = px.bar(smoking_counts, x="habit", y="count",
                     color="count", color_continuous_scale="Oranges")
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Row 3: Treatment Success + Cost
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Treatment Success Rates")
        treatment_success = run_query("""
            SELECT t.treatment_type, ROUND(AVG(t.success_rate), 2) as avg_success, COUNT(*) as cnt
            FROM treatments t GROUP BY t.treatment_type ORDER BY avg_success DESC
        """)
        fig = px.funnel(
            treatment_success, y="treatment_type", x="avg_success",
            color="treatment_type",
            labels={"avg_success": "Success Rate"}
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Treatment Cost Analysis")
        cost_data = run_query("""
            SELECT t.treatment_type, AVG(t.cost_pkr) as avg_cost
            FROM treatments t GROUP BY t.treatment_type ORDER BY avg_cost DESC
        """)
        fig = px.bar(
            cost_data, x="treatment_type", y="avg_cost",
            color="avg_cost", color_continuous_scale="Blues",
            labels={"avg_cost": "Avg Cost (PKR)"}
        )
        fig.update_layout(height=400, xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
# PAGE 2: DATA EXPLORER
# ─────────────────────────────────────────────
elif page == "Data Explorer":
    st.title("Interactive Data Explorer")
    st.caption("Explore cancer data with filters, charts, and SQL queries")
    st.divider()

    # Load all data
    all_data = run_query("""
        SELECT p.patient_id, p.age, p.gender, p.city, p.smoking_habit, p.bmi,
               p.family_history, p.stress_level,
               ct.cancer_name, ct.severity_level, ct.survival_rate,
               d.severity, d.duration_months, d.diagnosed_stage
        FROM diagnoses d
        JOIN patients p ON d.patient_id = p.patient_id
        JOIN cancer_types ct ON d.type_id = ct.type_id
        WHERE p.age IS NOT NULL
    """)

    # Filters
    st.subheader("Filters")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        age_min = int(all_data['age'].min()) if len(all_data) > 0 else 18
        age_max = int(all_data['age'].max()) if len(all_data) > 0 else 85
        age_range = st.slider("Age Range", age_min, age_max, (age_min, age_max))
    with col2:
        gender_filter = st.selectbox("Gender", ["All", "Male", "Female"])
    with col3:
        smoking_filter = st.selectbox("Smoking", ["All", "Never", "Former", "Current"])
    with col4:
        cities = sorted(all_data['city'].unique().tolist())
        city_filter = st.selectbox("City", ["All"] + cities)

    # Apply filters
    filtered = all_data.copy()
    filtered = filtered[(filtered['age'] >= age_range[0]) & (filtered['age'] <= age_range[1])]
    if gender_filter != "All":
        filtered = filtered[filtered['gender'] == gender_filter]
    if smoking_filter != "All":
        filtered = filtered[filtered['smoking_habit'] == smoking_filter]
    if city_filter != "All":
        filtered = filtered[filtered['city'] == city_filter]

    st.info(f"Showing {len(filtered):,} records matching your filters")
    st.divider()

    if len(filtered) > 0:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Cancer Distribution")
            fig = px.treemap(
                filtered, path=["cancer_name"],
                color="severity", color_continuous_scale="RdYlGn_r"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Stage Distribution")
            stage_counts = filtered['diagnosed_stage'].value_counts().reset_index()
            stage_counts.columns = ['stage', 'count']
            stage_order = ["Stage I", "Stage II", "Stage III", "Stage IV"]
            stage_counts['stage'] = pd.Categorical(stage_counts['stage'], categories=stage_order, ordered=True)
            stage_counts = stage_counts.sort_values('stage')
            fig = px.bar(stage_counts, x="stage", y="count",
                         color="count", color_continuous_scale="Purples")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        st.divider()

        st.subheader("BMI vs Severity (Bubble Chart)")
        fig = px.scatter(
            filtered, x="bmi", y="severity",
            color="cancer_name", size="duration_months",
            hover_data=["age", "gender", "city"],
            opacity=0.7
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.subheader("Filtered Data")
        st.dataframe(filtered, use_container_width=True, hide_index=True)
    else:
        st.warning("No records match your filters. Try adjusting them.")

    st.divider()
    st.subheader("Write Your Own SQL Query")
    user_query = st.text_area("Enter SQL query:", height=120,
                              placeholder="SELECT * FROM patients WHERE age > 50 LIMIT 10;")
    if st.button("Run Query", type="primary"):
        if user_query.strip():
            try:
                result = run_query(user_query)
                st.dataframe(result, use_container_width=True, hide_index=True)
                st.success(f"Query returned {len(result)} rows")
            except Exception as e:
                st.error(f"Error: {str(e)}")
        else:
            st.warning("Please write a query first!")

# ─────────────────────────────────────────────
# PAGE 3: GEOGRAPHIC VIEW
# ─────────────────────────────────────────────
elif page == "Geographic View":
    st.title("Geographic Cancer Distribution")
    st.caption("Visualizing cancer data across cities in Pakistan")
    st.divider()

    city_stats = run_query("""
        SELECT p.city,
               COUNT(DISTINCT p.patient_id) as patient_count,
               ROUND(AVG(d.severity), 1) as avg_severity,
               ROUND(AVG(p.age), 1) as avg_age,
               ROUND(SUM(CASE WHEN p.smoking_habit = 'Current' THEN 1 ELSE 0 END) * 100.0 / COUNT(DISTINCT p.patient_id), 1) as smoking_pct
        FROM diagnoses d
        JOIN patients p ON d.patient_id = p.patient_id
        GROUP BY p.city ORDER BY patient_count DESC
    """)

    city_coords = {
        "Karachi": (24.8607, 67.0011), "Lahore": (31.5204, 74.3587),
        "Islamabad": (33.6844, 73.0479), "Rawalpindi": (33.5651, 73.0169),
        "Peshawar": (34.0151, 71.5249), "Quetta": (30.1798, 66.9750),
        "Multan": (30.1575, 71.5249), "Faisalabad": (31.4504, 73.1350)
    }
    city_stats['lat'] = city_stats['city'].map(lambda x: city_coords.get(x, (0, 0))[0])
    city_stats['lon'] = city_stats['city'].map(lambda x: city_coords.get(x, (0, 0))[1])

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Patient Count by City (Map)")
        fig = px.scatter_geo(
            city_stats, lat="lat", lon="lon",
            size="patient_count", color="patient_count",
            hover_name="city", color_continuous_scale="Reds",
            scope="asia"
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Severity by City")
        fig = px.bar(city_stats, x="city", y="avg_severity",
                     color="avg_severity", color_continuous_scale="OrRd")
        fig.update_layout(height=500, xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("City Comparison")
    fig = px.scatter(
        city_stats, x="avg_age", y="avg_severity",
        size="patient_count", color="smoking_pct",
        hover_name="city", text="city",
        color_continuous_scale="Viridis"
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(height=450)
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
# PAGE 4: ML MODEL LAB
# ─────────────────────────────────────────────
elif page == "ML Model Lab":
    st.title("Machine Learning Model Lab")
    st.caption("Train, evaluate, and visualize a cancer classification model")
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Feature Selection")
        features = st.multiselect(
            "Select features for prediction:",
            ["age", "gender_male", "bmi", "is_smoker", "family_history", "high_stress", "severity", "duration_months"],
            default=["age", "is_smoker", "family_history", "severity"]
        )
        n_estimators = st.slider("Number of Trees", 50, 500, 100, step=50)

    with col2:
        st.subheader("Training Data Preview")
        training_data = run_query("""
            SELECT p.age,
                   CASE WHEN p.gender = 'Male' THEN 1 ELSE 0 END as gender_male,
                   p.bmi,
                   CASE WHEN p.smoking_habit = 'Current' THEN 1 ELSE 0 END as is_smoker,
                   p.family_history,
                   CASE WHEN p.stress_level IN ('High', 'Very High') THEN 1 ELSE 0 END as high_stress,
                   d.severity, d.duration_months,
                   CAST(d.type_id AS INTEGER) as cancer_type
            FROM diagnoses d JOIN patients p ON d.patient_id = p.patient_id
        """)
        st.dataframe(training_data.head(), use_container_width=True, hide_index=True)
        st.caption(f"Total: {len(training_data)} records")

    st.divider()

    if st.button("Train Model", type="primary", use_container_width=True):
        if not features:
            st.error("Select at least one feature!")
        else:
            with st.spinner("Training Random Forest Classifier..."):
                df = training_data
                X = df[features]
                y = df["cancer_type"].astype(int)
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                accuracy = accuracy_score(y_test, y_pred)

                st.session_state["model"] = model
                st.session_state["X_test"] = X_test
                st.session_state["y_test"] = y_test
                st.session_state["y_pred"] = y_pred
                st.session_state["features"] = features
                st.session_state["accuracy"] = accuracy

            st.success(f"Model trained! Accuracy: {accuracy:.2%}")
            st.divider()

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Accuracy", f"{accuracy:.2%}")
            with col2:
                st.metric("Total Predictions", len(y_test))
            with col3:
                correct = (y_pred == y_test.values).sum()
                st.metric("Correct", correct)

            st.divider()

            st.subheader("Feature Importance")
            importance_df = pd.DataFrame({
                "Feature": features,
                "Importance": model.feature_importances_
            }).sort_values("Importance", ascending=True)
            fig = px.bar(
                importance_df, x="Importance", y="Feature",
                orientation="h", color="Importance",
                color_continuous_scale="Viridis", text_auto=".4f"
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

            st.divider()
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred)
            fig = px.imshow(
                cm, labels=dict(x="Predicted", y="Actual", color="Count"),
                x=list(range(1, 11)), y=list(range(1, 11)),
                color_continuous_scale="Blues", text_auto=True
            )
            fig.update_xaxes(side="bottom")
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)

            st.divider()
            st.subheader("Classification Report")
            report = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df, use_container_width=True)

# ─────────────────────────────────────────────
# PAGE 5: LIVE PREDICTION
# ─────────────────────────────────────────────
elif page == "Live Prediction":
    st.title("Live Cancer Prediction")
    st.caption("Input patient details and get instant AI predictions")
    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Patient Information")
        age = st.slider("Age", 18, 85, 45)
        gender = st.selectbox("Gender", ["Male", "Female"])
        bmi = st.slider("BMI", 15.0, 45.0, 25.0, step=0.1)
        smoking = st.selectbox("Smoking Habit", ["Never", "Former", "Current"])

    with col2:
        st.subheader("Risk Factors & Symptoms")
        family_history = st.checkbox("Family History of Cancer")
        stress_level = st.selectbox("Stress Level", ["Low", "Moderate", "High", "Very High"])
        severity = st.slider("Symptom Severity (1-10)", 1, 10, 5)
        duration = st.slider("Duration (months)", 0.5, 24.0, 6.0, step=0.5)

    st.divider()

    if st.button("Predict Cancer Type", type="primary", use_container_width=True):
        training_data = run_query("""
            SELECT p.age,
                   CASE WHEN p.gender = 'Male' THEN 1 ELSE 0 END as gender_male,
                   p.bmi,
                   CASE WHEN p.smoking_habit = 'Current' THEN 1 ELSE 0 END as is_smoker,
                   p.family_history,
                   CASE WHEN p.stress_level IN ('High', 'Very High') THEN 1 ELSE 0 END as high_stress,
                   d.severity, d.duration_months,
                   CAST(d.type_id AS INTEGER) as cancer_type
            FROM diagnoses d JOIN patients p ON d.patient_id = p.patient_id
        """)

        feat_list = ["age", "gender_male", "bmi", "is_smoker", "family_history", "high_stress", "severity", "duration_months"]
        X = training_data[feat_list]
        y = training_data["cancer_type"].astype(int)
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)

        input_data = pd.DataFrame({
            "age": [age], "gender_male": [1 if gender == "Male" else 0],
            "bmi": [bmi], "is_smoker": [1 if smoking == "Current" else 0],
            "family_history": [1 if family_history else 0],
            "high_stress": [1 if stress_level in ["High", "Very High"] else 0],
            "severity": [severity], "duration_months": [duration]
        })

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        cancer_types = run_query("SELECT type_id, cancer_name, severity_level, survival_rate FROM cancer_types")
        cancer_map = {row[0]: (row[1], row[2], row[3]) for row in cancer_types.itertuples(index=False)}

        predicted_name = cancer_map.get(prediction, ("Unknown", "N/A", 0))[0]
        severity_level = cancer_map.get(prediction, ("Unknown", "N/A", 0))[1]
        survival_rate = cancer_map.get(prediction, ("Unknown", "N/A", 0))[2]

        st.divider()
        st.subheader("AI Prediction Results")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class="kpi-card red" style="position:relative;">
                <div class="kpi-icon">🎗️</div>
                <p class="kpi-value">{predicted_name}</p>
                <p class="kpi-label">Predicted Cancer Type</p>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="kpi-card orange" style="position:relative;">
                <div class="kpi-icon">⚠️</div>
                <p class="kpi-value">{severity_level}</p>
                <p class="kpi-label">Severity Level</p>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="kpi-card green" style="position:relative;">
                <div class="kpi-icon">💊</div>
                <p class="kpi-value">{survival_rate:.0%}</p>
                <p class="kpi-label">Survival Rate</p>
            </div>
            """, unsafe_allow_html=True)

        st.divider()
        st.subheader("Prediction Confidence")

        prob_df = pd.DataFrame({
            "Cancer Type": [cancer_map.get(i, ("Unknown",))[0] for i in range(1, 11)],
            "Probability": probabilities
        }).sort_values("Probability", ascending=True)

        fig = px.bar(
            prob_df, x="Probability", y="Cancer Type",
            orientation="h", color="Probability",
            color_continuous_scale="RdYlGn_r", text_auto=".2%"
        )
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)

        top_prob = probabilities.max()
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=top_prob * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': f"Confidence: {top_prob:.1%}"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#667eea"},
                'steps': [
                    {'range': [0, 30], 'color': "#ff6b6b"},
                    {'range': [30, 60], 'color': "#ffd93d"},
                    {'range': [60, 100], 'color': "#6bcb77"}
                ],
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
# PAGE 6: AI INSIGHTS
# ─────────────────────────────────────────────
elif page == "AI Insights":
    st.title("AI-Powered Insights")
    st.caption("Deep analysis and recommendations from the AI model")
    st.divider()

    training_data = run_query("""
        SELECT p.age,
               CASE WHEN p.gender = 'Male' THEN 1 ELSE 0 END as gender_male,
               p.bmi,
               CASE WHEN p.smoking_habit = 'Current' THEN 1 ELSE 0 END as is_smoker,
               p.family_history,
               CASE WHEN p.stress_level IN ('High', 'Very High') THEN 1 ELSE 0 END as high_stress,
               d.severity, d.duration_months,
               CAST(d.type_id AS INTEGER) as cancer_type
        FROM diagnoses d JOIN patients p ON d.patient_id = p.patient_id
    """)

    feat_list = ["age", "gender_male", "bmi", "is_smoker", "family_history", "high_stress", "severity", "duration_months"]
    X = training_data[feat_list]
    y = training_data["cancer_type"].astype(int)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    st.subheader("Risk Factor Analysis")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Smoking Impact on Cancer Types**")
        smoking_impact = run_query("""
            SELECT ct.cancer_name,
                   ROUND(SUM(CASE WHEN p.smoking_habit = 'Current' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) as smoker_pct
            FROM diagnoses d
            JOIN patients p ON d.patient_id = p.patient_id
            JOIN cancer_types ct ON d.type_id = ct.type_id
            GROUP BY ct.cancer_name ORDER BY smoker_pct DESC
        """)
        fig = px.bar(smoking_impact, x="cancer_name", y="smoker_pct",
                     color="smoker_pct", color_continuous_scale="Reds")
        fig.update_layout(height=400, xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("**Family History Impact**")
        family_impact = run_query("""
            SELECT ct.cancer_name,
                   ROUND(SUM(CASE WHEN p.family_history = 1 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) as family_pct
            FROM diagnoses d
            JOIN patients p ON d.patient_id = p.patient_id
            JOIN cancer_types ct ON d.type_id = ct.type_id
            GROUP BY ct.cancer_name ORDER BY family_pct DESC
        """)
        fig = px.bar(family_impact, x="cancer_name", y="family_pct",
                     color="family_pct", color_continuous_scale="Purples")
        fig.update_layout(height=400, xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("What Matters Most?")
    importance_df = pd.DataFrame({
        "Feature": feat_list,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(importance_df, x="Feature", y="Importance",
                     color="Importance", color_continuous_scale="Viridis", text_auto=".4f")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.pie(importance_df, values="Importance", names="Feature",
                     color_discrete_sequence=px.colors.qualitative.Pastel)
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("AI Recommendations")
    top_feature = importance_df.iloc[0]['Feature']
    st.info(f"""
    **Based on the AI model analysis:**

    1. **Most Important Factor:** `{top_feature}` has the highest influence on cancer type prediction
    2. **Screening Priority:** Patients should be screened based on the top 3 risk factors
    3. **Model Confidence:** The Random Forest model achieves good accuracy with these features
    4. **Improvement Areas:** Add genetic markers, lab test results, and lifestyle data for better predictions

    **Clinical Takeaway:** Early detection combined with risk factor analysis can significantly improve patient outcomes.
    """)

# ─────────────────────────────────────────────
# PAGE 7: QUIZ
# ─────────────────────────────────────────────
elif page == "Quiz":
    st.title("Knowledge Check Quiz")
    st.caption("Test your understanding of AI and cancer data concepts")
    st.divider()

    score = 0

    questions = [
        {"q": "Which SQL clause groups rows with same values?",
         "options": ["WHERE", "GROUP BY", "ORDER BY", "HAVING"], "answer": "GROUP BY"},
        {"q": "What does a confusion matrix show?",
         "options": ["Model training time", "Correct vs incorrect predictions", "Feature importance", "Data size"],
         "answer": "Correct vs incorrect predictions"},
        {"q": "In healthcare AI, which metric is most critical?",
         "options": ["Accuracy", "Precision", "Recall", "Training Speed"], "answer": "Recall"},
        {"q": "What is a Random Forest?",
         "options": ["A single decision tree", "An ensemble of many decision trees", "A neural network", "A clustering algorithm"],
         "answer": "An ensemble of many decision trees"},
        {"q": "What does 'feature importance' tell us?",
         "options": ["How long training takes", "Which features most influence predictions", "How much data we have", "Model accuracy"],
         "answer": "Which features most influence predictions"}
    ]

    for i, q in enumerate(questions, 1):
        st.markdown(f"**Q{i}:** {q['q']}")
        answer = st.radio("Select one:", q["options"], key=f"q{i}", horizontal=True)
        if answer == q["answer"]:
            score += 4
            st.success("Correct!")
        else:
            st.error(f"Incorrect. Answer: **{q['answer']}**")
        st.divider()

    st.markdown(f"### Your Score: **{score}/20**")

    if score >= 16:
        st.success("Excellent! You have a strong understanding of AI concepts!")
    elif score >= 12:
        st.warning("Good effort! Review the activities to improve further.")
    else:
        st.error("Please revisit the activities and try again.")

    st.divider()
    if st.button("Submit Results", type="primary", use_container_width=True):
        if student_name and roll_no:
            st.success(f"Results submitted by **{student_name}** (Roll No: **{roll_no}**)")
            st.balloons()
        else:
            st.error("Please enter your name and roll number in the sidebar!")
