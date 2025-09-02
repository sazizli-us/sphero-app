import os
import pandas as pd
import numpy as np
import pickle
import streamlit as st
from scipy.stats import skew, kurtosis
from collections import Counter
import tempfile

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Sphero Surface Analyzer",
    page_icon="🤖",
    layout="centered"
)

# --- 2. LOAD THE TRAINED MODELS ON STARTUP ---
@st.cache_resource
def load_models():
    """Loads the ML model, scaler, and encoder from disk."""
    MODEL_PATH = 'models/sphero_surface_classifier.pkl'
    SCALER_PATH = 'models/sphero_scaler.pkl'
    ENCODER_PATH = 'models/sphero_label_encoder.pkl'
    try:
        with open(MODEL_PATH, 'rb') as f: model = pickle.load(f)
        with open(SCALER_PATH, 'rb') as f: scaler = pickle.load(f)
        with open(ENCODER_PATH, 'rb') as f: le = pickle.load(f)
        return model, scaler, le
    except FileNotFoundError:
        st.error("Error: Model files not found. Make sure they are in the /models directory.")
        return None, None, None

model, scaler, le = load_models()

# --- 3. RE-USE FEATURE EXTRACTION LOGIC FROM TRAINING SCRIPT ---
# These functions are identical to the ones used in training.

def extract_features_from_window(accel_window, gyro_window):
    """Extracts statistical features from a window of sensor data."""
    features = {}
    feature_columns = {
        'accel': {'df': accel_window, 'cols': ['Accelerometer - Total (g)']},
        'gyro': {'df': gyro_window, 'cols': ['Gyroscope - Yaw (°/s)', 'Gyroscope - Roll (°/s)']}
    }
    for data_key, data_info in feature_columns.items():
        for col in data_info['cols']:
            clean_col_name = col.lower().replace(' - ', '_').replace(' (°/s)', '').replace(' (g)', '').replace('(', '').replace(')', '')
            series = data_info['df'][col].dropna()
            if len(series) < 2: continue
            features[f'{clean_col_name}_mean'] = series.mean()
            features[f'{clean_col_name}_std'] = series.std()
            features[f'{clean_col_name}_var'] = series.var()
            features[f'{clean_col_name}_min'] = series.min()
            features[f'{clean_col_name}_max'] = series.max()
            features[f'{clean_col_name}_range'] = series.max() - series.min()
            features[f'{clean_col_name}_skew'] = skew(series)
            features[f'{clean_col_name}_kurtosis'] = kurtosis(series)
            features[f'{clean_col_name}_mad'] = series.diff().abs().mean()
    return features if features else None

def process_run_with_windowing(file_prefix, window_size=75, step_size=30):
    """Processes a single run from file paths into a feature DataFrame."""
    try:
        accel_df = pd.read_csv(f"{file_prefix}_Acceleration.csv")
        gyro_df = pd.read_csv(f"{file_prefix}_Gyroscope.csv")
        merged_df = pd.merge(accel_df, gyro_df, on='Time (s)', how='outer') \
                      .sort_values('Time (s)') \
                      .interpolate(method='linear', limit_direction='both') \
                      .dropna()
        run_features = []
        for i in range(0, len(merged_df) - window_size, step_size):
            window = merged_df.iloc[i:i + window_size]
            features = extract_features_from_window(
                window[['Accelerometer - Total (g)']],
                window[['Gyroscope - Yaw (°/s)', 'Gyroscope - Roll (°/s)']]
            )
            if features: run_features.append(features)
        return pd.DataFrame(run_features)
    except Exception as e:
        st.error(f"Error processing files: {e}")
        return pd.DataFrame()

def generate_roll_summary(file_prefix):
    """Generates a human-readable summary of a single roll."""
    try:
        dist_df = pd.read_csv(f"{file_prefix}_Distance.csv")
        vel_df = pd.read_csv(f"{file_prefix}_Velocity.csv")
        return {
            "Duration": f"{dist_df['Time (s)'].iloc[-1]:.2f} sec",
            "Total Distance": f"{dist_df['Distance - Total (cm)'].iloc[-1]:.2f} cm",
            "Average Velocity": f"{vel_df['Velocity - Total (cm/s)'].mean():.2f} cm/s",
            "Max Velocity": f"{vel_df['Velocity - Total (cm/s)'].max():.2f} cm/s"
        }
    except Exception:
        return None

# --- 4. STREAMLIT UI ---

st.title("🤖 Sphero Surface Analyzer")
st.markdown("Upload your Sphero Mini run data to classify the surface it rolled over.")
st.markdown("""
Please upload the following four files from a single run:
- `..._Acceleration.csv`
- `..._Gyroscope.csv`
- `..._Distance.csv`
- `..._Velocity.csv`
""")

uploaded_files = st.file_uploader(
    "Select the 4 required CSV files from your computer",
    type="csv",
    accept_multiple_files=True
)

if uploaded_files and len(uploaded_files) == 4:
    if model and scaler and le:
        # Use a temporary directory to store files
        with tempfile.TemporaryDirectory() as temp_dir:
            file_prefix = ""
            for uploaded_file in uploaded_files:
                # Save each file to the temp dir
                file_path = os.path.join(temp_dir, uploaded_file.name)
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Find the common name prefix
                if "_Acceleration.csv" in uploaded_file.name:
                    file_prefix = file_path.replace("_Acceleration.csv", "")

            if file_prefix:
                # --- DATA PROCESSING AND CLASSIFICATION ---
                features_df = process_run_with_windowing(file_prefix)
                
                if not features_df.empty:
                    # Scale features and classify each window
                    scaled_features = scaler.transform(features_df)
                    classifications = model.predict(scaled_features)
                    
                    # Determine final classification by majority vote
                    most_common_class = Counter(classifications).most_common(1)[0][0]
                    identified_surface = le.inverse_transform([most_common_class])[0]
                    
                    # Generate summary
                    summary = generate_roll_summary(file_prefix)
                    
                    # --- DISPLAY RESULTS ---
                    st.success(f"**Analyzed Surface Type: {identified_surface}**")
                    st.subheader("Key Roll Statistics")
                    if summary:
                        col1, col2 = st.columns(2)
                        col1.metric("Total Distance", summary["Total Distance"])
                        col2.metric("Roll Duration", summary["Duration"])
                        col1.metric("Max Velocity", summary["Max Velocity"])
                        col2.metric("Average Velocity", summary["Average Velocity"])
                    else:
                        st.warning("Could not generate roll summary. Ensure Distance and Velocity files were uploaded.")
                else:
                    st.warning("Could not extract valid features from the uploaded files. Please check them.")
            else:
                st.error("Could not determine file prefix. Please ensure an '..._Acceleration.csv' file is included.")
elif uploaded_files:
    st.warning(f"Please upload exactly 4 files. You uploaded {len(uploaded_files)}.")

st.info("This app classifies the surface by analyzing patterns in the Sphero's accelerometer and gyroscope data.")

