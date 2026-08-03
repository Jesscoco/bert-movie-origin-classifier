# Classification de textes avec BERT - Wiki Movie Plots

> Devoir de NLP - Master Finance Digitale 2025–2027  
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
├── devoir.py                        # Entraînement du modèle BERT
├── demo.py                          # Interface de démonstration (Gradio)
├── wiki_movie_plots_deduped.csv     # Dataset source
├── NLP_Bert_Dataset_2026.xlsx       # Dataset de référence du cours
├── requirements.txt                 # Dépendances Python
├── .gitignore
├── results_training_log.jpeg        # Log terminal de l'entraînement
├── results_wandb_charts.jpeg        # Courbes W&B (loss & accuracy)
├── results_gpu_metrics.jpeg         # Métriques GPU W&B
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

- **Source** : [Wiki Movie Plots — Kaggle](https://www.kaggle.com/datasets/jrobischon/wikipedia-movie-plots)
- **Fichier** : `wiki_movie_plots_deduped.csv`
- **Colonnes utilisées** :
  - `Plot` → texte d'entrée
  - `Origin/Ethnicity` → label cible (ex: American, Bollywood, British…)

---

## Entraînement

```bash
python devoir.py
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

> Le fichier `checkpoint/best_model.pt` doit exister avant de lancer `demo.py`.

---

## Architecture du modèle

```
BertClassifier
├── BertModel (bert-base-cased)   ← encodeur pré-entraîné
├── Dropout (p=0.3)
└── Linear (hidden_size → n_classes)   ← tête de classification
```

Le token `[CLS]` (premier token de la sortie BERT) est utilisé comme représentation globale du texte.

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
