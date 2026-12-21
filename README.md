# 🌲 Random Forest, SVM & Neural Network — Iris, Telecom Churn and MNIST

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

Three classic models on three datasets in one notebook: an ensemble on Iris, a kernel SVM on telecom customer churn, and a dense neural network on handwritten digits.

## 📊 Results

| Task | Model | Result |
|---|---|---|
| Iris species (30 test samples) | Random Forest | **93.3%** accuracy |
| Telecom churn (534 test customers) | SVM, RBF kernel | 86.1% accuracy · precision 0.64 · recall 0.12 |
| MNIST digits (10,000 test images) | Dense neural network, 5 epochs | **97.3%** test accuracy |

The churn SVM reaches high accuracy mostly by predicting "no churn": recall on churners is only 12%, which shows why
accuracy alone is misleading on imbalanced data. Class weights or resampling are the next step.

## ⚙️ How it works

1. **Random Forest on Iris:** train/test split, feature importance, confusion matrix, classification report.
2. **SVM on churn:** one-hot encoding, scaling, RBF-kernel SVM, precision/recall evaluation.
3. **Neural network on MNIST:** normalised 28×28 images, `Sequential` model with `Dense` layers, trained 5 epochs
   with a validation split (val accuracy 97.5%).

## 📁 Data

Put the files in a `data/` folder next to the notebook:
* `data/1) iris.csv` — Iris dataset (also in this repo)
* `data/churn-bigml-80.csv` — [Telecom churn (BigML)](https://www.kaggle.com/datasets/mnassrib/telecom-churn-datasets) (also in this repo)
* MNIST downloads automatically through `tensorflow.keras.datasets`.

## 🚀 Run it

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow jupyter
jupyter notebook "Level_3.ipynb"
```

---

Built by **Zeyad Tantawy** as part of the Codveda Machine Learning internship (Level 3) · [LinkedIn](https://www.linkedin.com/in/zeyad-tantawy-6a5859314/) · [GitHub](https://github.com/Zeyad-Tantawy1)
