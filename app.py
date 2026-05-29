import streamlit as st
import pandas as pd
import joblib

model = joblib.load(
    "models/random_forest_classifier.pkl"
)

features = joblib.load(
    "models/features.pkl"
)

st.set_page_config(
    page_title="Breast Cancer Prediction",
    layout="centered"
)

st.title(
    "Breast Cancer Prediction"
)

st.write(
    "Enter the tumor measurements below."
)

radius_mean = st.number_input(
    "Radius Mean",
    value=14.0
)

texture_mean = st.number_input(
    "Texture Mean",
    value=19.0
)

perimeter_mean = st.number_input(
    "Perimeter Mean",
    value=90.0
)

area_mean = st.number_input(
    "Area Mean",
    value=650.0
)

radius_worst = st.number_input(
    "Radius Worst",
    value=17.0
)

texture_worst = st.number_input(
    "Texture Worst",
    value=25.0
)

perimeter_worst = st.number_input(
    "Perimeter Worst",
    value=110.0
)

area_worst = st.number_input(
    "Area Worst",
    value=900.0
)

input_dict = {
    col: 0
    for col in features
}

input_dict["radius_mean"] = radius_mean
input_dict["texture_mean"] = texture_mean
input_dict["perimeter_mean"] = perimeter_mean
input_dict["area_mean"] = area_mean

input_dict["radius_worst"] = radius_worst
input_dict["texture_worst"] = texture_worst
input_dict["perimeter_worst"] = perimeter_worst
input_dict["area_worst"] = area_worst

input_data = pd.DataFrame(
    [input_dict]
)

if st.button(
    "Predict"
):

    prediction = model.predict(
        input_data
    )[0]

    probability = model.predict_proba(
        input_data
    )[0]

    if prediction == 1:

        st.error(
            f"Malignant Tumor ({probability[1]*100:.2f}%)"
        )

    else:

        st.success(
            f"Benign Tumor ({probability[0]*100:.2f}%)"
        )

    st.subheader(
        "Prediction Probabilities"
    )

    st.write(
        f"Benign: {probability[0]*100:.2f}%"
    )

    st.write(
        f"Malignant: {probability[1]*100:.2f}%"
    )