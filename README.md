# Multilingual Climate Change Stance Detection (Hindi & Bengali)

Classifies Hindi and Bengali climate change comments into **Favour**, **Against**, and **None** using `paraphrase-multilingual-MiniLM-L12-v2` embeddings, training-only `SMOTE`, and a trained classifier (`stance_model.joblib`).

## Files
- `app.py` — Gradio web interface and `/predict` API endpoint
- `config.json` — Model and pipeline configuration
- `requirements.txt` — Required Python libraries
- `input.csv` — 1,000 evaluation comments (500 Hindi + 500 Bengali)
- `output_group_id.csv` — Model predictions aligned by `Id`
- `results_summary.csv` — Model evaluation metrics
- `stance_model.joblib` — Saved trained model

## How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Run the app: `python app.py`
