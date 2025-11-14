import streamlit as st
import pandas as pd
import numpy as np
import joblib

try:
    package = joblib.load('low_acc_model_package.joblib')
    model = package['model']
    imputer = package['imputer']
    scaler = package['scaler']
    columns = package['columns']
except FileNotFoundError:
    st.error("Model package 'low_acc_model_package.joblib' not found. Make sure it's in the same directory.")
    st.stop()
except Exception as e:
    st.error(f"Error loading model package: {e}")
    st.stop()

st.set_page_config(page_title="Galaxy Classifier", layout="wide")
st.title("Galaxy Morphology Classifier 🌌")
st.warning("This is an model trained using Galaxy Zoo dataset using the most important features.")

features_for_sliders = columns[:10]

st.header(f"Adjust the {len(features_for_sliders)} Most Important Features")
st.write("All other features will be set to their median (average) value.")

slider_values = {}
for feature in features_for_sliders:
    slider_values[feature] = st.slider(
        label=feature,
        min_value=0.0, 
        max_value=1.0, 
        value=0.1,
        step=0.01
    )

if st.button("Classify Galaxy", type="primary"):
    median_values = imputer.statistics_
    galaxy_data = dict(zip(columns, median_values))
    
    for feature in features_for_sliders:
        galaxy_data[feature] = slider_values[feature]

    input_df = pd.DataFrame([galaxy_data], columns=columns)
    
    input_imputed = imputer.transform(input_df)
    input_scaled = scaler.transform(input_imputed)
    
    prediction = model.predict(input_scaled)
    prediction_proba = model.predict_proba(input_scaled)
    
    st.header("Prediction Result")
    prob = prediction_proba[0][prediction[0]]
    
    if prediction[0] == 0:
        st.success("Predicted: **Elliptical**")
    else:
        st.info("Predicted: **Spiral**")
        
    st.write(f"Confidence: **{prob*100:.2f}%**")
    st.write(f"(Raw probability for [Elliptical, Spiral]: {np.round(prediction_proba[0], 3)})")
