import joblib
import pandas as pd
import streamlit as st


@st.cache_data
def load_dataset(filepath: str = "heart.csv") -> pd.DataFrame:
    """Loads the heart disease dataset from CSV with error handling."""
    try:
        df = pd.read_csv(filepath)
        return df
    except FileNotFoundError:
        st.error(f"Dataset file not found at path: `{filepath}`")
        st.stop()
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        st.stop()


@st.cache_resource
def load_model(filepath: str = "model.pkl"):
    """Loads the trained ML model pipeline using joblib."""
    try:
        model = joblib.load(filepath)
        return model
    except FileNotFoundError:
        st.error(f"Model file not found at path: `{filepath}`")
        st.stop()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()


def dataset_info(df: pd.DataFrame) -> dict:
    """Extracts high-level summary metrics from the DataFrame."""
    target_col = "HeartDisease" if "HeartDisease" in df.columns else None

    return {
        "Rows": df.shape[0],
        "Columns": df.shape[1],
        "Missing Values": int(df.isnull().sum().sum()),
        "Duplicate Rows": int(df.duplicated().sum()),
        "Target Mean (%)": round(df[target_col].mean() * 100, 2)
        if target_col
        else None,
    }