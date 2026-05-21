# AI4I 2020 Predictive Maintenance

Machine failure binary classification dashboard (AI4I 2020 dataset).

## Streamlit Cloud

1. Push this repository to GitHub.
2. [share.streamlit.io](https://share.streamlit.io) → **New app**
3. **Main file path:** `streamlit_app.py`
4. Deploy.

## Local run

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Repository layout

| File | Role |
|------|------|
| `streamlit_app.py` | **Main app** (Streamlit Cloud entry) |
| `ai4i_analysis.py` | Analysis helpers |
| `train_machine_failure.py` | Data loading utilities |
| `train_machine_failure_v2.py` | Drift scoring |
| `train.csv` / `test.csv` | Data |
| `metrics_v2.json` | v2 experiment results |
| `predictions_v2.csv` | v2 predictions |
| `model_v2.joblib` | Deployed model bundle |
| `shap_cache.joblib` | SHAP cache (optional) |
| `drift_baseline.json` | Monitoring baseline |

## Retrain (optional)

```bash
python train_machine_failure.py
python train_machine_failure_v2.py
```
