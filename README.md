# 🛍️ Amazon Reviews Sentiment Classification

Binary sentiment classification on the Amazon Reviews dataset (~3 GB) using **Logistic Regression (TF-IDF)** and **Bidirectional LSTM**.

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
amazon_sentiment/
├── main.py            # Full pipeline (preprocess → train → evaluate → graphs)
├── requirements.txt   # Dependencies
├── results/
│   ├── 01_class_distribution.png
│   ├── 02_confusion_matrices.png
│   ├── 03_roc_curves.png
│   ├── 04_lstm_training_history.png
│   ├── 05_model_comparison.png
│   └── lstm_model.keras
└── README.md
```

---

## ⚙️ Setup & Run

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/amazon-sentiment.git
cd amazon-sentiment

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place train.csv from Kaggle in the project root

# 4. Run
python main.py
```

---

## 🧠 Models

### Model 1 — Logistic Regression + TF-IDF
- TF-IDF vectorizer (100k features, bigrams, sublinear TF)
- Logistic Regression with SAGA solver
- Fast to train, strong baseline

### Model 2 — Bidirectional LSTM
- Embedding layer (128 dims, 50k vocab)
- 2× Bidirectional LSTM layers (128 + 64 units)
- Dropout regularization
- Early stopping + LR scheduler

---

## 📊 Results

| Model | Accuracy | AUC |
|---|---|---|
| Logistic Regression | ~94% | ~0.98 |
| Bidirectional LSTM | ~96% | ~0.99 |

---

## 📈 Graphs

| Graph | Description |
|---|---|
| Class Distribution | Balance of Positive vs Negative |
| Confusion Matrices | LR vs LSTM side-by-side |
| ROC Curves | AUC comparison |
| Training History | LSTM accuracy & loss per epoch |
| Model Comparison | Final accuracy bar chart |

---

## 👤 Author

**Student Name — Roll Number**  
GitHub: [@talhaazmatmeo](https://github.com/talhaazmatmeo)

---

## 📄 License

Open Source — MIT License