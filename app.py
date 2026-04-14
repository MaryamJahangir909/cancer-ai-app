import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Cancer Symptom Checker",
    page_icon="🏥",
    layout="wide",
)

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
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 20px 0;'>
        <div style='font-size:1.8rem; font-weight:800; color:#ff6b6b;'>🏥 AI Cancer</div>
        <div style='font-size:0.75rem; color:#6666aa; letter-spacing:0.1em;'>SYMPTOM CHECKER</div>
    </div>
    """, unsafe_allow_html=True)
    
    student_name = st.text_input("👤 Your Name:", placeholder="Enter your name")
    roll_no = st.text_input("📝 Roll Number:", placeholder="e.g., 16")
    
    st.divider()
    
    page = st.radio(
        "Navigation",
        [
            "🏠 Home & Instructions",
            "📊 Activity 1: Data Exploration",
            "🤖 Activity 2: ML Model Training",
            "📈 Activity 3: Model Evaluation",
            "💡 Activity 4: AI Insights",
            "✅ Activity 5: Quiz & Submission"
        ],
        label_visibility="collapsed"
    )
    
    st.divider()
    st.caption(f"Student: {student_name if student_name else 'Not entered'}")
    st.caption(f"Roll No: {roll_no if roll_no else 'Not entered'}")

# ─────────────────────────────────────────────
# PAGE 1: HOME
# ─────────────────────────────────────────────
if page == "🏠 Home & Instructions":
    st.title("🏥 AI Cancer Symptom Checker")
    st.markdown("### Activity-Based Exam: Learn AI with Healthcare Data")
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("""
        **📋 Exam Instructions:**
        
        1. Complete all 5 activities in order
        2. Each activity has tasks to complete
        3. Answer quiz questions at the end
        4. Submit your results before time ends
        
        **⏰ Time Allowed:** As per exam schedule
        
        **📊 Total Marks:** 100
        """)
    
    with col2:
        st.success("""
        **🎯 Learning Objectives:**
        
        ✅ Understand healthcare data exploration
        
        ✅ Train a Machine Learning classifier
        
        ✅ Evaluate model with confusion matrix
        
        ✅ Interpret AI-generated insights
        
        ✅ Apply AI concepts to real healthcare
        """)
    
    st.divider()
    st.markdown("### 📊 Grading Rubric")
    
    grading_df = pd.DataFrame({
        "Activity": [
            "Activity 1: Data Exploration",
            "Activity 2: ML Model Training",
            "Activity 3: Model Evaluation",
            "Activity 4: AI Insights",
            "Activity 5: Quiz & Submission"
        ],
        "Marks": [20, 25, 20, 15, 20],
        "Focus": [
            "SQL queries & data understanding",
            "Model training & feature selection",
            "Confusion matrix & accuracy",
            "AI prompt engineering",
            "Conceptual understanding"
        ]
    })
    
    st.dataframe(grading_df, use_container_width=True, hide_index=True)
    
    st.divider()
    st.markdown("### 🚀 Dataset Overview")
    
    st.markdown("""
    **Cancer Database** contains:
    - 🎗️ **10 cancer types** (Breast, Lung, Skin, Blood, etc.)
    - ⚠️ **12 risk factors** (Smoking, Genetics, Lifestyle)
    - 🏥 **500 patients** with demographics
    - 🤒 **25 symptoms** across different categories
    - 📋 **1500+ diagnoses** linking patients to cancers
    - 💊 **Treatments** with success rates and costs
    """)
    
    if st.button("▶️ Start Exam"):
        st.session_state["exam_started"] = True

# ─────────────────────────────────────────────
# PAGE 2: ACTIVITY 1 - DATA EXPLORATION
# ─────────────────────────────────────────────
elif page == "📊 Activity 1: Data Exploration":
    st.title("📊 Activity 1: Data Exploration")
    st.markdown("**Marks:** 20 | **Task:** Explore the cancer database using SQL")
    st.divider()
    
    st.markdown("### 🎯 Task 1.1: View Available Tables")
    
    if st.button("Show Tables"):
        tables = run_query("SELECT name FROM sqlite_master WHERE type='table';")
        st.dataframe(tables, use_container_width=True, hide_index=True)
        st.success("✅ These are the tables in our database!")
    
    st.divider()
    st.markdown("### 🎯 Task 1.2: Explore Cancer Types")
    
    if st.button("Show All Cancer Types"):
        cancer_types = run_query("SELECT * FROM cancer_types;")
        st.dataframe(cancer_types, use_container_width=True)
    
    st.divider()
    st.markdown("### 🎯 Task 1.3: Write Your Own Query")
    
    st.markdown("**Question:** Find the number of patients diagnosed with each cancer type")
    
    query_hint = """
    SELECT ct.cancer_name, COUNT(DISTINCT d.patient_id) as patient_count
    FROM diagnoses d
    JOIN cancer_types ct ON d.type_id = ct.type_id
    GROUP BY ct.cancer_name
    ORDER BY patient_count DESC;
    """
    
    with st.expander("💡 Show Hint"):
        st.code(query_hint, language="sql")
    
    user_query = st.text_area("Write your SQL query here:", height=150)
    
    if st.button("Run My Query"):
        if user_query.strip():
            try:
                result = run_query(user_query)
                st.dataframe(result, use_container_width=True)
                st.success("✅ Query executed successfully!")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
        else:
            st.warning("⚠️ Please write a query first!")
    
    st.divider()
    st.markdown("### 🎯 Task 1.4: Data Statistics")
    
    if st.button("Show Dataset Statistics"):
        stats = run_query("""
            SELECT 
                COUNT(DISTINCT patient_id) as total_patients,
                COUNT(*) as total_diagnoses,
                ROUND(AVG(severity), 2) as avg_severity,
                ROUND(AVG(duration_months), 2) as avg_duration_months
            FROM diagnoses
        """)
        st.dataframe(stats, use_container_width=True, hide_index=True)
    
    st.divider()
    st.info("📝 **Remember:** You'll be asked about these queries in the quiz!")

# ─────────────────────────────────────────────
# PAGE 3: ACTIVITY 2 - ML MODEL TRAINING
# ─────────────────────────────────────────────
elif page == "🤖 Activity 2: ML Model Training":
    st.title("🤖 Activity 2: Machine Learning Model Training")
    st.markdown("**Marks:** 25 | **Task:** Build a cancer type classifier")
    st.divider()
    
    st.markdown("### 🎯 Task 2.1: Load Training Data")
    
    if st.button("Load Data for Training"):
        training_data = run_query("""
            SELECT
                p.age,
                CASE WHEN p.gender = 'Male' THEN 1 ELSE 0 END as gender_male,
                p.bmi,
                CASE WHEN p.smoking_habit = 'Current' THEN 1 ELSE 0 END as is_smoker,
                p.family_history,
                CASE WHEN p.stress_level IN ('High', 'Very High') THEN 1 ELSE 0 END as high_stress,
                d.severity,
                d.duration_months,
                CAST(d.type_id AS INTEGER) as cancer_type
            FROM diagnoses d
            JOIN patients p ON d.patient_id = p.patient_id
        """)
        
        st.session_state["training_data"] = training_data
        st.dataframe(training_data.head(), use_container_width=True)
        st.success(f"✅ Loaded {len(training_data)} records for training!")
    
    st.divider()
    st.markdown("### 🎯 Task 2.2: Select Features")
    
    st.markdown("**Question:** Which features should we use to predict cancer type?")
    
    features = st.multiselect(
        "Select features for prediction:",
        ["age", "gender_male", "bmi", "is_smoker", "family_history", "high_stress", "severity", "duration_months"],
        default=["age", "is_smoker", "family_history", "severity"]
    )
    
    st.divider()
    st.markdown("### 🎯 Task 2.3: Train the Model")
    
    if st.button("🚀 Train Random Forest Classifier"):
        if "training_data" not in st.session_state:
            st.error("❌ Please load data first!")
        elif not features:
            st.error("❌ Please select at least one feature!")
        else:
            with st.spinner("Training model..."):
                df = st.session_state["training_data"]
                
                X = df[features]
                y = df["cancer_type"].astype(int)
                
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )
                
                model = RandomForestClassifier(n_estimators=100, random_state=42)
                model.fit(X_train, y_train)
                
                st.session_state["model"] = model
                st.session_state["X_test"] = X_test
                st.session_state["y_test"] = y_test
                st.session_state["features"] = features
                
                st.success("✅ Model trained successfully!")
                
                st.markdown("### 📊 Feature Importance:")
                importance_df = pd.DataFrame({
                    "Feature": features,
                    "Importance": model.feature_importances_
                }).sort_values("Importance", ascending=False)
                
                fig = px.bar(
                    importance_df, x="Importance", y="Feature",
                    orientation="h",
                    color="Importance",
                    color_continuous_scale="Reds",
                    title="Feature Importance in Cancer Classification"
                )
                st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────
# PAGE 4: ACTIVITY 3 - MODEL EVALUATION
# ─────────────────────────────────────────────
elif page == "📈 Activity 3: Model Evaluation":
    st.title("📈 Activity 3: Model Evaluation")
    st.markdown("**Marks:** 20 | **Task:** Evaluate model performance")
    st.divider()
    
    if "model" not in st.session_state:
        st.warning("⚠️ Please train a model first in Activity 2!")
    else:
        model = st.session_state["model"]
        X_test = st.session_state["X_test"]
        y_test = st.session_state["y_test"]
        features = st.session_state["features"]
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        st.markdown("### 🎯 Task 3.1: Calculate Accuracy")
        
        if st.button("Calculate Model Accuracy"):
            st.metric("Accuracy", f"{accuracy:.2%}")
            st.info(f"The model correctly predicts cancer type {accuracy:.2%} of the time!")
        
        st.divider()
        st.markdown("### 🎯 Task 3.2: Confusion Matrix")
        
        if st.button("Show Confusion Matrix"):
            cm = confusion_matrix(y_test, y_pred)
            
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            ax.set_title('Confusion Matrix - Cancer Type Classification')
            
            st.pyplot(fig)
            
            st.markdown("""
            **How to read this:**
            - Diagonal (top-left to bottom-right) = Correct predictions
            - Off-diagonal = Incorrect predictions
            - Darker blue = More predictions in that cell
            """)
        
        st.divider()
        st.markdown("### 🎯 Task 3.3: Classification Report")
        
        if st.button("Show Classification Report"):
            report = classification_report(y_test, y_pred, output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df, use_container_width=True)
            
            st.markdown("""
            **Key Metrics:**
            - **Precision:** Of all predicted as type X, how many were actually X?
            - **Recall:** Of all actual type X, how many did we correctly predict?
            - **F1-Score:** Harmonic mean of precision and recall
            """)
        
        st.divider()
        st.markdown("### 🎯 Task 3.4: Interpret Results")
        
        st.markdown("**Questions to Answer:**")
        st.markdown(f"""
        1. Is accuracy of {accuracy:.2%} good enough for medical diagnosis?
        2. Which cancer types does the model confuse most often?
        3. Why is recall important more than precision in healthcare?
        """)
        
        with st.expander("💡 Show Interpretation Guide"):
            st.markdown("""
            **Accuracy Interpretation:**
            - 0.9-1.0: Excellent for medical use
            - 0.7-0.9: Good, needs improvement
            - 0.5-0.7: Moderate, not reliable
            - <0.5: Poor, needs more features/data
            
            **In Healthcare:**
            - High RECALL is critical (don't miss actual cases)
            - False negatives are more dangerous than false positives
            """)

# ─────────────────────────────────────────────
# PAGE 5: ACTIVITY 4 - AI INSIGHTS
# ─────────────────────────────────────────────
elif page == "💡 Activity 4: AI Insights":
    st.title("💡 Activity 4: AI-Powered Insights")
    st.markdown("**Marks:** 15 | **Task:** Use AI to interpret results")
    st.divider()
    
    st.markdown("### 🎯 Task 4.1: AI Prompt Engineering")
    
    st.markdown("**Learn how to write effective prompts for AI:**")
    
    prompt_template = """
    You are an AI assistant analyzing a cancer classification model.
    
    Model Details:
    - Algorithm: Random Forest Classifier
    - Features: {features}
    - Accuracy: {accuracy}
    
    Please provide:
    1. Model performance interpretation
    2. Most important risk factors
    3. Recommendations for improvement
    4. Clinical applicability assessment
    """
    
    st.code(prompt_template, language="python")
    
    st.divider()
    st.markdown("### 🎯 Task 4.2: Generate AI Insights")
    
    if "model" in st.session_state:
        model = st.session_state["model"]
        features = st.session_state["features"]
        
        if st.button("🤖 Generate AI Insights"):
            st.markdown("### 📊 Model Analysis Report")
            
            st.markdown(f"**Features Used:** {', '.join(features)}")
            
            importance_df = pd.DataFrame({
                "Feature": features,
                "Importance": model.feature_importances_
            }).sort_values("Importance", ascending=False)
            
            st.markdown("**Feature Importance Ranking:**")
            for i, row in importance_df.iterrows():
                st.markdown(f"{row['Feature']}: {row['Importance']:.4f}")
            
            st.markdown("""
            
            **📝 AI Interpretation Template:**
            
            Based on the trained model:
            
            1. **Most Important Feature:** Higher importance = stronger predictor
            2. **Clinical Relevance:** Features with high importance should be prioritized in screening
            3. **Model Confidence:** Random Forest provides probability estimates
            4. **Improvement Areas:** Add more features (genetic markers, lab tests)
            """)
            
            st.success("✅ Use this template to write your own AI prompt!")
    
    st.divider()
    st.markdown("### 🎯 Task 4.3: Write Your Own AI Prompt")
    
    user_prompt = st.text_area(
        "Write a prompt for AI to analyze your model:",
        placeholder="Example: Analyze my cancer classification model and suggest improvements...",
        height=100
    )
    
    if st.button("Execute My Prompt"):
        if user_prompt.strip():
            st.info("📝 In a real AI-integrated app, this would send your prompt to an AI API!")
            st.markdown("**Expected AI Response Structure:**")
            st.markdown("""
            1. ✅ Model performance summary
            2. 📊 Feature importance analysis
            3. 💡 Improvement suggestions
            4. 🎯 Clinical recommendations
            """)
        else:
            st.warning("⚠️ Please write a prompt first!")

# ─────────────────────────────────────────────
# PAGE 6: ACTIVITY 5 - QUIZ & SUBMISSION
# ─────────────────────────────────────────────
elif page == "✅ Activity 5: Quiz & Submission":
    st.title("✅ Activity 5: Quiz & Submission")
    st.markdown("**Marks:** 20 | **Task:** Test your understanding")
    st.divider()
    
    st.markdown("### 📝 Quiz: Answer the following questions")
    
    score = 0
    
    # Question 1
    st.markdown("**Q1:** Which SQL clause groups rows with same values?")
    q1 = st.radio("Select one:", ["WHERE", "GROUP BY", "ORDER BY", "HAVING"], key="q1")
    if q1 == "GROUP BY":
        score += 4
        st.success("✅ Correct!")
    else:
        st.error("❌ Incorrect. Answer: GROUP BY")
    
    st.divider()
    
    # Question 2
    st.markdown("**Q2:** What does a confusion matrix show?")
    q2 = st.radio(
        "Select one:",
        ["Model training time", "Correct vs incorrect predictions", "Feature importance", "Data size"],
        key="q2"
    )
    if q2 == "Correct vs incorrect predictions":
        score += 4
        st.success("✅ Correct!")
    else:
        st.error("❌ Incorrect. Answer: Correct vs incorrect predictions")
    
    st.divider()
    
    # Question 3
    st.markdown("**Q3:** In healthcare AI, which metric is most critical?")
    q3 = st.radio("Select one:", ["Accuracy", "Precision", "Recall", "Training Speed"], key="q3")
    if q3 == "Recall":
        score += 4
        st.success("✅ Correct! Missing actual cases (false negatives) is dangerous in healthcare.")
    else:
        st.error("❌ Incorrect. Answer: Recall (we must catch all actual cases)")
    
    st.divider()
    
    # Question 4
    st.markdown("**Q4:** What is a Random Forest?")
    q4 = st.radio(
        "Select one:",
        ["A single decision tree", "An ensemble of many decision trees", 
         "A neural network", "A clustering algorithm"],
        key="q4"
    )
    if q4 == "An ensemble of many decision trees":
        score += 4
        st.success("✅ Correct!")
    else:
        st.error("❌ Incorrect. Answer: An ensemble of many decision trees")
    
    st.divider()
    
    # Question 5
    st.markdown("**Q5:** What does 'feature importance' tell us?")
    q5 = st.radio(
        "Select one:",
        ["How long training takes", "Which features most influence predictions", 
         "How much data we have", "Model accuracy"],
        key="q5"
    )
    if q5 == "Which features most influence predictions":
        score += 4
        st.success("✅ Correct!")
    else:
        st.error("❌ Incorrect. Answer: Which features most influence predictions")
    
    st.divider()
    st.markdown(f"### 📊 Your Score: **{score}/20**")
    
    if score >= 16:
        st.success("🎉 Excellent! You have a strong understanding of AI concepts!")
    elif score >= 12:
        st.warning("👍 Good effort! Review the activities to improve further.")
    else:
        st.error("📚 Please revisit the activities and try again.")
    
    st.divider()
    st.markdown("### 📤 Submission")
    
    if st.button("Submit Exam Results"):
        if student_name and roll_no:
            st.success(f"✅ Exam submitted by {student_name} (Roll No: {roll_no})")
            st.balloons()
        else:
            st.error("❌ Please enter your name and roll number in the sidebar!")
