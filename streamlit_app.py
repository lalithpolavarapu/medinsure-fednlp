
import streamlit as st
import numpy as np
import pandas as pd

st.set_page_config(page_title="Federated Healthcare/Insurance Demo", layout="centered")

st.title("Privacy-Preserving Assistant — Federated Learning Demo")
st.caption("FedAvg, FedProx, FedSGD on a synthetic tabular dataset (binary classification).")

# Load pre-trained global models (from this folder)
data = np.load("global_models.npz")
W_dict = {"FedAvg": data["W_FedAvg"], "FedProx": data["W_FedProx"], "FedSGD": data["W_FedSGD"]}
feat_mean = data["feature_mean"]
feat_std = data["feature_std"]

def sigmoid(z):
    return 1/(1+np.exp(-z))

with st.sidebar:
    st.header("Settings")
    algo = st.selectbox("Select Global Model", list(W_dict.keys()), index=0)
    st.write("Upload a CSV with 12 numeric feature columns (no header) or use manual input.")

tab1, tab2 = st.tabs(["Manual Input", "Batch CSV"])

def predict_prob(W, x):
    x_std = (x - feat_mean)/(feat_std + 1e-12)
    return float(sigmoid(x_std @ W))

with tab1:
    st.subheader("Enter 12 features")
    cols = st.columns(3)
    feats = []
    for i in range(12):
        with cols[i%3]:
            feats.append(st.number_input(f"f{i+1}", value=0.0, step=0.1, format="%.4f"))
    x = np.array(feats, dtype=float)
    if st.button("Predict"):
        p = predict_prob(W_dict[algo], x)
        yhat = int(p>=0.5)
        st.metric("Predicted Probability (class=1)", f"{p:.3f}")
        st.write("**Predicted Class:**", yhat)
        if yhat==1:
            st.success("Suggested policy: High-coverage plan with critical-illness rider.")
        else:
            st.info("Suggested policy: Standard plan; upsell wellness add-on.")

with tab2:
    st.subheader("Upload CSV for batch scoring")
    file = st.file_uploader("CSV file", type=["csv"])
    if file is not None:
        df = pd.read_csv(file, header=None)
        if df.shape[1] != 12:
            st.error("Expected 12 columns of numeric features (no header).")
        else:
            X = df.values.astype(float)
            Xs = (X - feat_mean)/(feat_std + 1e-12)
            p = 1/(1+np.exp(-Xs @ W_dict[algo]))
            yhat = (p>=0.5).astype(int)
            out = pd.DataFrame({"prob": p, "pred": yhat})
            st.dataframe(out.head(50))
            st.download_button("Download predictions", out.to_csv(index=False).encode(), "predictions.csv", "text/csv")
