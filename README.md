# Wine Classification with an Encoder–Decoder (Autoencoder)

A deep-learning project that compresses the 13 chemical features of the **Wine dataset** into a **5-dimensional latent space** using an autoencoder, then checks whether a classifier trained on those 5 features can match one trained on all 13.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Farouk41/Wine_Classification_Project/blob/main/Wine_Classification_Encoder_Decoder.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Status](https://img.shields.io/badge/status-complete-success)

---

## Overview

- **Dataset:** Wine (scikit-learn): 178 samples, 13 features, 3 cultivar classes (59 / 71 / 48).
- **Split:** 80/20 → 142 train / 36 test, features standardized with `StandardScaler`.
- **Idea:** learn a compact representation without labels (autoencoder), then use it as input to a classifier.

## Architecture

```
Encoder     13 ─► 64 ─► 32 ─► 5        (ReLU, latent space of 5 features)
Decoder      5 ─► 32 ─► 64 ─► 13       (linear output, data is standardized)
Autoencoder: Adam · MSE · 100 epochs

Classifier A (encoded)    5 ─► 32 ─► 16 ─► 3 (softmax)      771 parameters
Classifier B (original)  13 ─► 64 ─► 32 ─► 16 ─► 3 (softmax) 3,555 parameters
```

## Workflow

1. Load data, build a DataFrame, inspect class distribution
2. EDA: statistics, distributions, box plots, correlation heatmap, class balance
3. Preprocessing: stratified split + scaling
4. Build and train the autoencoder (training vs validation loss plotted)
5. Extract the 5-D encoded features
6. Train classifiers on encoded vs original features
7. Evaluate (accuracy, precision, recall, F1, confusion matrices) and visualize the latent space with PCA

## Results

**Autoencoder:** final train loss 0.145 · validation loss 0.316 · test reconstruction MSE 0.249.

| Classifier | Input features | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|---|
| Original features | 13 | 0.9444 | 0.9514 | 0.9444 | 0.9432 |
| **Encoded features** | **5** | 0.9444 | 0.9466 | 0.9444 | **0.9443** |

### Findings

- The encoder shrinks the data by **~62% (13 → 5 features)** while the classifier on encoded features **matches the accuracy of the one using all 13** (94.4%) on the held-out test set.
- A 2-component PCA of the latent features explains **84.4%** of their variance, and the three wine classes form clearly separated clusters.
- **Caveat:** the test set has only 36 samples, so one prediction equals ~2.8 percentage points. Small differences between models are not statistically meaningful; cross-validation would give a firmer comparison.

## 📁 Repository Structure

```
Wine_Classification_Project/
├── Wine_Classification_Encoder_Decoder.ipynb   # Full solution
├── Deep Learning Project.ipynb                 # Original task / requirements
└── README.md
```

## Run It

```bash
git clone https://github.com/Farouk41/Wine_Classification_Project.git
cd Wine_Classification_Project
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook Wine_Classification_Encoder_Decoder.ipynb
```

## Tech Stack

Python · TensorFlow / Keras · NumPy · Pandas · Matplotlib · Seaborn · scikit-learn

## Author

**Abdulrahman Farouk**, Machine Learning Engineer Trainee (DEPI · Microsoft ML track)
[LinkedIn](https://www.linkedin.com/in/abdulrahman-farouk-9b679a367/) · [Portfolio](https://my-portfolio-nine-blond-28.vercel.app/) · [GitHub](https://github.com/Farouk41)
