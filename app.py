import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Import configuration constants
import config as cfg

# ----------------------------
# 1. Page Configuration
# ----------------------------
st.set_page_config(
    page_title=cfg.APP_NAME,
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------
# 2. Custom CSS Injection (Loaded from style.css)
# ----------------------------
def load_css(file_name=cfg.CSS_PATH):
    try:
        with open(file_name) as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except FileNotFoundError:
        st.warning(f"`{file_name}` not found. Running with default styles.")

load_css(cfg.CSS_PATH)

# ----------------------------
# 3. Load Dataset & Model Safely
# ----------------------------
@st.cache_data
def load_data():
    return pd.read_csv(cfg.DATASET_PATH)

@st.cache_resource
def load_model():
    return joblib.load(cfg.MODEL_PATH)

try:
    df = load_data()
    model = load_model()
except Exception as e:
    st.error(f"Error loading required files (`{cfg.DATASET_PATH}` or `{cfg.MODEL_PATH}`): {e}")
    st.stop()

target = df.columns[-1]

# Explicit list for categorical feature checks
EXPLICIT_CATEGORICAL = ["Sex", "ChestPainType", "FastingBS", "RestingECG", "ExerciseAngina", "ST_Slope"]

# ----------------------------
# 4. Sidebar Navigation
# ----------------------------
st.sidebar.title("❤️ Heart Disease")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📊 Dataset",
        "📈 Visualization",
        "🤖 Prediction",
        "ℹ️ About"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(f"""
**{cfg.APP_NAME}**

**Algorithm:** {cfg.MODEL_NAME}

**Version:** {cfg.VERSION}

**Branch:** {cfg.BRANCH}
""")

# ======================================================
# HOME PAGE
# ======================================================
if page == "🏠 Home":
    st.markdown(f'<p class="main-title">❤️ {cfg.APP_NAME}</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">AI Powered Healthcare Dashboard</p>', unsafe_allow_html=True)
    st.success("Welcome to the Heart Disease Prediction Dashboard!")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Patients", len(df))
    col2.metric("Features", len(df.columns) - 1)
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.markdown("---")

    st.subheader("📌 Project Overview")
    st.write(f"""
This application predicts whether a patient is likely to have heart disease
using a Machine Learning model ({cfg.MODEL_NAME}) trained on medical data.

**The dashboard provides:**
- Dataset Explorer
- Interactive Charts
- Machine Learning Prediction
- Professional Healthcare Dashboard
""")

    st.markdown("---")
    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

# ======================================================
# DATASET PAGE
# ======================================================
elif page == "📊 Dataset":
    st.title("📊 Dataset Explorer")
    st.dataframe(df, use_container_width=True)

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Shape")
        st.write(df.shape)

    with c2:
        st.subheader("Columns")
        st.write(df.columns.tolist())

    st.markdown("---")
    st.subheader("Statistical Summary")
    st.dataframe(df.describe(include="all"), use_container_width=True)

    csv = df.to_csv(index=False)
    st.download_button(
        label="⬇ Download Dataset",
        data=csv,
        file_name=cfg.DATASET_PATH,
        mime="text/csv"
    )

# ======================================================
# VISUALIZATION PAGE
# ======================================================
elif page == "📈 Visualization":
    st.title("📈 Interactive Visualizations")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if target in numeric_cols:
        numeric_cols.remove(target)

    selected = st.selectbox("Select Numeric Feature", numeric_cols)

    fig = px.histogram(
        df,
        x=selected,
        color=target,
        marginal="box",
        title=f"{selected} Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    fig2 = px.pie(
        df,
        names=target,
        title="Heart Disease Distribution"
    )
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    corr = df.select_dtypes(include="number").corr()
    fig3 = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        title="Correlation Heatmap"
    )
    st.plotly_chart(fig3, use_container_width=True)

# ======================================================
# PREDICTION PAGE
# ======================================================
elif page == "🤖 Prediction":
    st.title("🤖 Heart Disease Prediction")
    st.write("Fill in the patient's medical information below.")

    user_data = {}
    feature_columns = [c for c in df.columns if c != target]

    col1, col2 = st.columns(2)

    for i, col in enumerate(feature_columns):
        is_categorical = col in EXPLICIT_CATEGORICAL or df[col].dtype == "object"

        if not is_categorical:
            numeric = pd.to_numeric(df[col], errors="coerce")
            target_col = col1 if i % 2 == 0 else col2
            with target_col:
                value = st.number_input(
                    label=col,
                    min_value=float(numeric.min()),
                    max_value=float(numeric.max()),
                    value=float(numeric.mean())
                )
        else:
            options = sorted(list(df[col].unique()))
            target_col = col1 if i % 2 == 0 else col2
            with target_col:
                value = st.selectbox(col, options)

        user_data[col] = value

    input_df = pd.DataFrame([user_data])

    st.markdown("---")

    if st.button("❤️ Predict Heart Disease", use_container_width=True):
        try:
            prediction = model.predict(input_df)[0]
            try:
                probability = model.predict_proba(input_df)[0]
                confidence = max(probability) * 100
            except Exception:
                confidence = None

            st.subheader("Prediction Result")

            if prediction == 1:
                st.error("⚠️ High Risk of Heart Disease")
                st.markdown("""
### Recommendation
- Consult a Cardiologist
- Maintain Healthy Diet
- Exercise Regularly
- Avoid Smoking
- Monitor Blood Pressure
""")
            else:
                st.success("✅ Low Risk of Heart Disease")
                st.markdown("""
### Recommendation
- Continue Healthy Lifestyle
- Exercise Regularly
- Eat Balanced Diet
- Schedule Regular Checkups
""")

            if confidence is not None:
                st.info(f"Prediction Confidence : {confidence:.2f}%")

            st.markdown("---")
            st.subheader("Input Summary")
            st.dataframe(input_df, use_container_width=True)

            # Download Result
            result = input_df.copy()
            result["Prediction"] = prediction

            csv = result.to_csv(index=False)
            st.download_button(
                label="⬇ Download Prediction",
                data=csv,
                file_name="prediction.csv",
                mime="text/csv",
                use_container_width=True
            )

            # Save History
            try:
                try:
                    history = pd.read_csv(cfg.HISTORY_PATH)
                except Exception:
                    history = pd.DataFrame()

                history = pd.concat([history, result], ignore_index=True)
                history.to_csv(cfg.HISTORY_PATH, index=False)
            except Exception:
                st.caption("ℹ️ Local history saving skipped (Read-only environment).")

        except Exception as err:
            st.error(f"Error during prediction: {err}")

    st.markdown("---")

    # Prediction History Section
    st.subheader("📜 Prediction History")
    try:
        history = pd.read_csv(cfg.HISTORY_PATH)
        st.dataframe(history, use_container_width=True)

        csv = history.to_csv(index=False)
        st.download_button(
            label="⬇ Download History",
            data=csv,
            file_name=cfg.HISTORY_PATH,
            mime="text/csv",
            use_container_width=True
        )
    except Exception:
        st.info("No prediction history recorded yet.")

    st.markdown("---")

    # Batch Prediction Section
    st.subheader("📂 Batch Prediction")
    uploaded = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            batch_inputs = batch[[c for c in feature_columns if c in batch.columns]]
            preds = model.predict(batch_inputs)

            batch["Prediction"] = preds
            st.dataframe(batch, use_container_width=True)

            csv = batch.to_csv(index=False)
            st.download_button(
                label="⬇ Download Batch Result",
                data=csv,
                file_name="batch_prediction.csv",
                mime="text/csv",
                use_container_width=True
            )
        except Exception as err:
            st.error(f"Failed to process batch CSV. Error details: {err}")

# ======================================================
# ABOUT PAGE
# ======================================================
elif page == "ℹ️ About":
    st.title("👨‍💻 About This Project")

    st.markdown(f"""
# ❤️ {cfg.APP_NAME}

Welcome to the **{cfg.APP_NAME}**, an AI-powered healthcare application built using **Machine Learning** and **Streamlit**.

This application predicts whether a patient is at risk of heart disease based on medical parameters and presents the results through an interactive dashboard.

---
""")

    st.subheader("👨‍🎓 Developer Information")
    c1, c2 = st.columns(2)

    with c1:
        st.info(f"""
**Name**
{cfg.AUTHOR}

**College**
{cfg.COLLEGE}

**Branch**
{cfg.BRANCH}

**Academic Project**
Machine Learning using Streamlit (Version {cfg.VERSION})
""")

    with c2:
        st.success(f"""
### Technologies Used
- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Joblib

**Machine Learning Algorithm**
{cfg.MODEL_NAME}
""")

    st.markdown("---")

    st.subheader("🎯 Project Objective")
    st.write("""
The objective of this project is to develop an intelligent web application
that predicts the possibility of heart disease using Machine Learning.

The dashboard demonstrates how Artificial Intelligence can support
healthcare by providing fast and interactive predictions.
""")

    st.markdown("---")

    st.subheader("✨ Features")
    features = [
        "🏠 Interactive Dashboard",
        "📊 Dataset Explorer",
        "📈 Interactive Data Visualization",
        "🤖 Heart Disease Prediction",
        "📂 Batch CSV Prediction",
        "📜 Prediction History",
        "📥 Download Prediction Report",
        "📱 Responsive Streamlit Interface"
    ]
    for feature in features:
        st.write(feature)

    st.markdown("---")

    st.subheader("📊 Dataset Information")
    st.write(f"Total Records : **{len(df)}**")
    st.write(f"Total Features : **{len(df.columns)-1}**")
    st.write(f"Target Column : **{target}**")

    st.markdown("---")

    st.subheader("📋 Workflow")
    st.write(f"""
1. Load Heart Disease Dataset (`{cfg.DATASET_PATH}`)
2. Preprocess Patient Data
3. Train {cfg.MODEL_NAME} Model
4. Save Trained Model (`{cfg.MODEL_PATH}`)
5. Predict Heart Disease
6. Display Results on Streamlit Dashboard
""")

    st.markdown("---")

    st.subheader("🚀 Future Improvements")
    st.write("""
- Deep Learning Model
- Login Authentication
- Cloud Database Integration
- Doctor Recommendation System
- PDF Report Generation
- Email Notification
- Mobile Application
""")

    st.markdown("---")

    st.warning("""
**Disclaimer**
This application is developed for educational purposes only.
The prediction generated by this system should not be considered a medical diagnosis.
Always consult a qualified healthcare professional.
""")

    st.markdown("---")
    st.success("Thank you for visiting the Heart Disease Prediction Dashboard ❤️")

# ======================================================
# FOOTER
# ======================================================
st.markdown("---")
st.markdown(
    f"""
    <div style='text-align:center; color:gray; font-size:15px;'>
    ❤️ <b>{cfg.APP_NAME}</b><br><br>
    Developed by <b>{cfg.AUTHOR}</b><br>
    {cfg.BRANCH}<br>
    {cfg.COLLEGE}<br><br>
    © 2026 All Rights Reserved.
    </div>
    """,
    unsafe_allow_html=True
)

#to run this app also used this command
#python -m streamlit run app.py