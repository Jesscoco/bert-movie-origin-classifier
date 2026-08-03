# Classification de textes avec BERT - Wiki Movie Plots

> model de NLP - Master Finance Digitale 2025–2027  
> **Réalisé par** : Jessica SOSSOU & Anselme AMOUSSOU GUENOU

---

## Objectif

Entraîner un modèle **BERT** (`bert-base-cased`) pour effectuer une **classification multiclasses** de résumés de films.

| Entrée | Sortie |
|--------|--------|
| Colonne `Plot` (résumé du film) | Colonne `Origin/Ethnicity` (industrie cinématographique) |

---

## Structure du projet

```
.
├── model.py                        # Entraînement du modèle BERT
├── demo.py                          # Interface de démonstration (Gradio)
├── wiki_movie_plots_deduped.csv     # Dataset source
├── NLP_Bert_Dataset_2026.xlsx       # Dataset de référence du cours
├── requirements.txt                 # Dépendances Python
├── .gitignore
└── checkpoint/
    └── best_model.pt                # Meilleur modèle sauvegardé (généré à l'entraînement)
```

---

## Installation

### 1. Cloner le dépôt

```bash
git clone <url-du-repo>
cd <nom-du-repo>
```

### 2. Créer un environnement virtuel

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

---

## Dataset

- **Source** : [Wiki Movie Plots ](https://drive.google.com/file/d/1nnZC_zAd-h-AQcetm3heZNAj6hpZVEzZ/view?usp=drive_link)
- **Fichier** : `wiki_movie_plots_deduped.csv`
- **Colonnes utilisées** :
  - `Plot` → texte d'entrée
  - `Origin/Ethnicity` → label cible (ex: American, Bollywood, British…)

---

## Entraînement

```bash
python model.py
```

### Hyperparamètres

| Paramètre | Valeur |
|-----------|--------|
| Modèle | `google-bert/bert-base-cased` |
| `MAX_LENGTH` | 256 tokens |
| `BATCH_SIZE` | 16 |
| `LR` | 2e-5 |
| `EPOCHS` | 5 |
| Optimiseur | AdamW |
| Loss | CrossEntropyLoss |
| Split | 80% train / 20% val (stratifié) |

Le meilleur modèle (selon la val accuracy) est sauvegardé dans `checkpoint/best_model.pt`.

### Suivi des métriques

Le projet utilise **Weights & Biases (W&B)** pour le suivi en temps réel :
```bash
wandb login   # première fois seulement
```
Les métriques `train_loss`, `train_accuracy`, `val_loss`, `val_accuracy` sont loggées à chaque epoch.

---

## Démonstration (Gradio)

Après l'entraînement, lance l'interface de prédiction :

```bash
python demo.py
```

Une interface web s'ouvre dans le navigateur. Entre un résumé de film en anglais et le modèle prédit son origine cinématographique.
<p align="center">
  <img width="1600" height="801" alt="Image" src="https://github.com/user-attachments/assets/d940bcda-631f-4a35-beeb-aace040ebcb2" />
</p>
> Le fichier `checkpoint/best_model.pt` doit exister avant de lancer `demo.py`.

---

## Preprocessing Pipeline

### Preprocessing Pipeline
<p align="center">
  <img width="1201" height="735" alt="Image" src="https://github.com/user-attachments/assets/e9c0c4a3-6c9d-40f7-857d-9bf91a12d174" />
</p>

Le pipeline de prétraitement comprend :
1. **Chargement** du CSV et sélection des colonnes `Plot` et `Origin/Ethnicity`
2. **Encodage** des labels avec `LabelEncoder` (scikit-learn)
3. **Tokenisation** avec `BertTokenizer` (bert-base-cased) — troncature à 256 tokens, padding dynamique
4. **Split** 80/20 stratifié (`train_test_split` avec `stratify=y`)
5. **DataLoader** PyTorch avec `batch_size=16`

---

## Architecture du modèle

### Architecture Diagram
<p align="center">
  <img width="1600" height="653" alt="Image" src="https://github.com/user-attachments/assets/6ab3e3a9-3238-489b-881a-7f099b57cb72" />
</p>

```
BertClassifier
├── BertModel (bert-base-cased)   ← encodeur pré-entraîné
├── Dropout (p=0.3)
└── Linear (hidden_size → n_classes)   ← tête de classification
```

Le token `[CLS]` (premier token de la sortie BERT) est utilisé comme représentation globale du texte.

---

## Résultats obtenus

### Métriques finales (5 epochs)

| Epoch | Train Acc | Val Acc |
|-------|-----------|---------|
| 1/5 | 0.7897 | 0.8332 |
| 2/5 | 0.8679 | 0.8365 |
| 3/5 | 0.9084 | **0.8414 meilleur** |
| 4/5 | 0.9402 | 0.8406 |
| 5/5 | 0.9559 | 0.8309 |

**Résumé W&B (run `divine-smoke-11`)** :
- `train_accuracy` : **0.9559**
- `train_loss` : **0.1471**
- `val_accuracy` : **0.8309**
- `val_loss` : **0.7166**

### Training Accuracy
<p align="center">
  <img width="1600" height="653" alt="Image" src="https://github.com/user-attachments/assets/053d0ea2-77ba-4a18-9857-09d2590e69c8" />
</p>

> On observe que la `val_accuracy` culmine à l'**epoch 3** (0.8414) puis se stabilise légèrement en baisse, signe d'un début de surapprentissage. Le meilleur modèle est sauvegardé à cet epoch.

---

## Dépendances principales

| Bibliothèque | Version |
|---|---|
| `torch` | 2.12.0 |
| `transformers` | 5.14.1 |
| `scikit-learn` | ≥ 1.0 |
| `pandas` | ≥ 2.0 |
| `gradio` | ≥ 4.0 |
| `wandb` | 0.28.0 |
| `tqdm` | ≥ 4.0 |
