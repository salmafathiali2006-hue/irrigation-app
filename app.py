import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Irrigation Need Prediction", page_icon="🌱", layout="centered")

LABELS = {0: "Low", 1: "Medium", 2: "High"}
ADVICE = {
    "Low": "The field does not need irrigation right now.",
    "Medium": "Moderate irrigation is recommended.",
    "High": "The field urgently needs irrigation.",
}


@st.cache_resource
def load_artifacts():
    return joblib.load("irrigation_model.pkl")


art = load_artifacts()
model = art["model"]
scaler = art["scaler"]
train_columns = art["train_columns"]
feature_order = art["feature_order"]
cat_features = art["cat_features"]
cat_choices = art["cat_choices"]
num_stats = art["num_stats"]

st.title("🌱 Irrigation Need Prediction")
st.write("Enter the field and weather information, then press **Predict**.")

values = {}
col1, col2 = st.columns(2)

# Keep the same feature order as the original dataset.
for i, feature in enumerate(feature_order):
    col = col1 if i % 2 == 0 else col2
    label = feature.replace("_", " ")
    with col:
        if feature in cat_features:
            values[feature] = st.selectbox(label, cat_choices[feature], key=feature)
        else:
            s = num_stats[feature]
            values[feature] = st.number_input(
                label,
                min_value=float(s["min"]),
                max_value=float(s["max"]),
                value=float(round(s["median"], 2)),
                key=feature,
            )

if st.button("Predict", type="primary"):
    row = pd.DataFrame([values], columns=feature_order)

    # drop_first=False is important: the app encodes a single row,
    # so drop_first=True would remove the only category present.
    # reindex() then keeps exactly the columns used in training.
    encoded = pd.get_dummies(row, columns=cat_features, drop_first=False)
    encoded = encoded.reindex(columns=train_columns, fill_value=0).astype(float)

    scaled = scaler.transform(encoded)
    pred = int(model.predict(scaled)[0])
    label = LABELS[pred]

    if label == "Low":
        st.success(f"Irrigation need: **{label}**. {ADVICE[label]}")
    elif label == "Medium":
        st.warning(f"Irrigation need: **{label}**. {ADVICE[label]}")
    else:
        st.error(f"Irrigation need: **{label}**. {ADVICE[label]}")
