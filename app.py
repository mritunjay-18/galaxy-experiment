import streamlit as st
import pandas as pd
import numpy as np
import joblib

FEATURE_NAME_MAP = {
    't01_smooth_or_features_a03_star_or_artifact_debiased': 'Star or Artifact?',
    't02_edgeon_a04_yes_debiased': 'Is it Edge-on?',
    't03_bar_a06_bar_debiased': 'Does it have a Bar?',
    't04_spiral_a08_spiral_debiased': 'Does it have Spiral Arms?',
    't05_bulge_prominence_a10_no_bulge_debiased': 'No Bulge?',
    't05_bulge_prominence_a13_dominant_debiased': 'Dominant Bulge?',
    't06_odd_a14_yes_debiased': 'Is it an Odd Shape?',
    't08_odd_feature_a19_ring_debiased': 'Does it have a Ring?',
    't08_odd_feature_a20_lens_or_arc_debiased': 'Does it have a Lens or Arc?',
    't08_odd_feature_a21_disturbed_debiased': 'Is it Disturbed?'
}

features_for_sliders = list(FEATURE_NAME_MAP.keys())

@st.cache_resource
def load_model():
    try:
        package = joblib.load('low_acc_model_package.joblib')
        return package
    except FileNotFoundError:
        st.error("Model package 'low_acc_model_package.joblib' not found. Make sure it's in the same directory.")
        return None
    except Exception as e:
        st.error(f"Error loading model package: {e}")
        return None

package = load_model()

if package:
    model = package['model']
    imputer = package['imputer']
    scaler = package['scaler']
    all_model_columns = package['columns']
else:
    st.stop()

st.set_page_config(page_title="Galaxy Classifier (Experimental)", layout="wide")
st.title("Galaxy Morphology Classifier 🌌")
st.warning("This is an experimental model trained *after* removing the two most important features.")

st.header("Adjust the 10 Most Important Features")
st.write(f"All other {len(all_model_columns) - len(features_for_sliders)} features will be set to their median value.")

col1, col2 = st.columns(2)
slider_values = {}

with col1:
    for i in range(5):
        feature_name = features_for_sliders[i]
        simple_label = FEATURE_NAME_MAP[feature_name]
        slider_values[feature_name] = st.slider(
            label=simple_label,
            min_value=0.0, max_value=1.0, value=0.1, step=0.01
        )

with col2:
    for i in range(5, 10):
        feature_name = features_for_sliders[i]
        simple_label = FEATURE_NAME_MAP[feature_name]
        slider_values[feature_name] = st.slider(
            label=simple_label,
            min_value=0.0, max_value=1.0, value=0.1, step=0.01
        )

if st.button("Classify Galaxy", type="primary"):
    median_values = imputer.statistics_
    galaxy_data = dict(zip(all_model_columns, median_values))

    for feature_name in features_for_sliders:
        galaxy_data[feature_name] = slider_values[feature_name]

    input_df = pd.DataFrame([galaxy_data], columns=all_model_columns)
    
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
