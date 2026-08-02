import gradio as gr
import torch
from transformers import AutoTokenizer
from devoir import BertClassifier

import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("wiki_movie_plots_deduped.csv")

label_encoder = LabelEncoder()
label_encoder.fit(df["Origin/Ethnicity"])
# Charger le tokenizer
MODEL_NAME = "bert-base-cased"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Charger ton modèle
checkpoint = torch.load(
    "/home/jesscoco/Documents/Master FD /FD 1/NLP Pour la Finance/devoir/best_model.pt",
    map_location="cpu",
    weights_only=False   # nécessaire avec PyTorch 2.6+
)

model = BertClassifier(MODEL_NAME, len(checkpoint["classes"]))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)


def prediction(text):

    encoding = tokenizer(
        text,
        max_length=256,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():

        outputs = model(input_ids, attention_mask)

        pred = torch.argmax(outputs, dim=1)

    classe = label_encoder.inverse_transform(pred.cpu().numpy())[0]

    return f"Classe prédite : {classe}"


demo = gr.Interface(
    fn=prediction,
    inputs=gr.Textbox(lines=6, label="Entrez un texte"),
    outputs=gr.Textbox(label="Résultat"),
    title="Classification de texte avec BERT",
    description="Entrez un texte pour prédire sa classe."
)

demo.launch()