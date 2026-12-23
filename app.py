import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Keinginan Pindah Kerja",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def load_model():
    return joblib.load("best_model.joblib")

@st.cache_data
def load_metadata():
    with open("model_metadata.json", "r", encoding="utf-8") as f:
        return json.load(f)

st.title("Prediksi Keinginan Pindah Kerja")
st.write(
    "Aplikasi Machine Learning untuk memprediksi "
    "keinginan seseorang dalam berpindah pekerjaan."
)

try:
    model = load_model()
    metadata = load_metadata()
except Exception as e:
    st.error(f"Gagal memuat model atau metadata: {e}")
    st.stop()

st.info(f"Model yang digunakan: {metadata['model_name']}")

st.subheader("Masukkan Data")

input_data = {}

with st.form("prediction_form"):
    for feature in metadata["features"]:
        name = feature["name"]

        if feature["type"] == "numeric":
            minimum = float(feature["min"])
            maximum = float(feature["max"])
            default = float(feature["default"])

            if minimum >= maximum:
                input_data[name] = st.number_input(
                    name,
                    value=default
                )
            else:
                default = min(max(default, minimum), maximum)
                input_data[name] = st.number_input(
                    name,
                    min_value=minimum,
                    max_value=maximum,
                    value=default
                )

        else:
            options = feature.get("options", [])
            default = str(feature.get("default", ""))

            if len(options) > 0 and len(options) <= 20:
                input_data[name] = st.selectbox(
                    name,
                    options=options,
                    index=options.index(default)
                    if default in options else 0
                )
            else:
                input_data[name] = st.text_input(
                    name,
                    value=default
                )

    submitted = st.form_submit_button(
        "Prediksi Sekarang"
    )

if submitted:
    input_df = pd.DataFrame([input_data])

    try:
        prediction = int(model.predict(input_df)[0])

        st.subheader("Hasil Prediksi")

        if prediction == 1:
            st.warning(
                "Hasil: Berpotensi ingin pindah kerja."
            )
        else:
            st.success(
                "Hasil: Tidak terindikasi ingin pindah kerja."
            )

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            class_labels = list(
                getattr(model, "classes_", [0, 1])
            )

            probability_labels = {
                int(label): (
                    "Ingin pindah kerja"
                    if int(label) == 1
                    else "Tidak ingin pindah kerja"
                )
                for label in class_labels
            }

            st.write("Probabilitas prediksi:")
            st.write({
                probability_labels.get(
                    int(label), str(label)
                ): round(float(probability) * 100, 2)
                for label, probability in zip(
                    class_labels, probabilities
                )
            })

    except Exception as e:
        st.error(f"Gagal melakukan prediksi: {e}")
