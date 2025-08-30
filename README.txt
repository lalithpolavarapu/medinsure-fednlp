
# Federated Demo (FedAvg / FedProx / FedSGD)

This bundle contains:
- Dataset splits: train_X/y, val_X/y, test_X/y (CSV)
- Trained global weights: `global_models.npz` (FedAvg, FedProx, FedSGD)
- Per-round histories: `fedavg_history.csv`, `fedprox_history.csv`, `fedsgd_history.csv`
- Final test metrics: `test_summary.csv`
- Plots: `roc_curves.png`, `val_auc_over_rounds.png`, and confusion matrices
- Streamlit UI: `streamlit_app.py`
- Example batch input: `sample_inputs.csv`

## Run the Streamlit UI
pip install streamlit pandas numpy
streamlit run streamlit_app.py

## Notes
- Synthetic tabular dataset with 12 features; replace CSVs with your real data if desired.
- UI expects 12 numeric features per row (no header) in uploaded CSVs.
