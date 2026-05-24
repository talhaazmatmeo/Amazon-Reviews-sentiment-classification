# 🛍️ Amazon Reviews Sentiment Classification

Binary sentiment classification on the Amazon Reviews dataset (~3 GB) using **Logistic Regression (TF-IDF)** and **MLP Neural Network**.

---

## 📁 Dataset

| Property | Detail |
|---|---|
| Source | [Kaggle — Amazon Reviews](https://www.kaggle.com/datasets/kritanjalijain/amazon-reviews) |
| Size | ~3 GB |
| Records | 4,000,000 reviews |
| Classes | Negative (0) / Positive (1) |

---

## 🔧 Project Structure

```
amazon-sentiment/
├── main.py            
├── requirements.txt   
├── results/
│   ├── 01_class_distribution.png
│   ├── 02_confusion_matrices.png
│   ├── 03_roc_curves.png
│   ├── 04_mlp_loss_curve.png
│   └── 05_model_comparison.png
└── README.md
```

---

## ⚙️ Setup & Run

```bash
pip install -r requirements.txt
python main.py
```

---

## 🧠 Models

### Model 1 — Logistic Regression + TF-IDF
- TF-IDF vectorizer (50k features, bigrams)
- Logistic Regression with SAGA solver

### Model 2 — MLP Neural Network
- TF-IDF vectorizer (50k features)
- Hidden layers: 128 + 64 neurons
- Early stopping enabled

---

## 📊 Results

| Model | Accuracy |
|---|---|
| Logistic Regression | 89.66% |
| MLP Neural Network | 88.34% |

---

## 📈 Graphs

| Graph | Description |
|---|---|
| 01_class_distribution | Negative vs Positive count |
| 02_confusion_matrices | LR vs MLP side by side |
| 03_roc_curves | AUC comparison |
| 04_mlp_loss_curve | MLP loss per epoch |
| 05_model_comparison | Final accuracy bar chart |

---

## 👤 Author

**Talha Azmat — F22SEEN1E02058  
GitHub: [@talhaazmatmeo](https://github.com/talhaazmatmeo)

---

## 📄 License

Open Source — MIT License
