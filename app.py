import re
import unicodedata
import joblib
import gradio as gr
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
clf = joblib.load("stance_model.joblib")

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"http\S+|www\.\S+|@\w+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def predict_stance(comment):
    cleaned = clean_text(comment)
    if not cleaned:
        return {"None": 1.0, "Favour": 0.0, "Against": 0.0}
    emb = embedder.encode([cleaned], batch_size=1, show_progress_bar=False, normalize_embeddings=True)
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(emb)[0]
        res = {str(cls): round(float(p), 4) for cls, p in zip(clf.classes_, probs)}
        for k in ("Favour", "Against", "None"):
            res.setdefault(k, 0.0)
        return res
    pred = str(clf.predict(emb)[0])
    return {
        "Favour": 1.0 if pred == "Favour" else 0.0,
        "Against": 1.0 if pred == "Against" else 0.0,
        "None": 1.0 if pred == "None" else 0.0,
    }

demo = gr.Interface(
    fn=predict_stance,
    inputs=gr.Textbox(lines=3, label="Type a Hindi or Bengali comment"),
    outputs=gr.Label(num_top_classes=3, label="Predicted Stance"),
    title="Climate Change Stance Classifier",
    api_name="predict",
)

if __name__ == "__main__":
    demo.launch(share=True)
