import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Amazon Sales Amount Predictor", page_icon="📦", layout="wide")

MODEL_PATH = Path(__file__).parent / "amazon_sales_model.pkl"

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Place amazon_sales_model.pkl in the same folder as app.py."
        )
    return joblib.load(MODEL_PATH)

st.title("📦 Amazon Sales Amount Predictor")
st.write(
    "Upload a CSV containing the same input features used to train your "
    "Random Forest model. The app predicts Amount for each row."
)

try:
    model = load_model()
except Exception as exc:
    st.error(f"Could not load model: {exc}")
    st.stop()

uploaded_file = st.file_uploader("Upload input CSV", type=["csv"])

if uploaded_file is not None:
    try:
        input_df = pd.read_csv(uploaded_file)
        input_df.columns = input_df.columns.str.strip()

        # Amount is the target, so it must not be sent as an input feature.
        input_df = input_df.drop(columns=["Amount"], errors="ignore")

        # Validate and order columns when the saved model records feature names.
        expected = getattr(model, "feature_names_in_", None)
        if expected is not None:
            expected = list(expected)
            missing = [col for col in expected if col not in input_df.columns]
            if missing:
                st.error("Missing required columns: " + ", ".join(missing))
                st.stop()
            input_df = input_df[expected]

        st.subheader("Input data preview")
        st.dataframe(input_df.head(10), use_container_width=True)

        if st.button("Predict Amount", type="primary"):
            predictions = model.predict(input_df)
            results = input_df.copy()
            results["Predicted_Amount"] = predictions

            st.subheader("Prediction results")
            st.dataframe(results, use_container_width=True)
            st.metric("Average predicted amount", f"{pd.Series(predictions).mean():,.2f}")

            st.download_button(
                "Download predictions CSV",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="amazon_sales_predictions.csv",
                mime="text/csv"
            )

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.info(
            "The uploaded CSV must use the same feature columns and preprocessing "
            "format used during model training. If preprocessing was performed "
            "outside the model, include that preprocessing in the saved model pipeline."
        )
else:
    st.info("Upload a CSV file to begin.")
