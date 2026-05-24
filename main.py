import os, re, numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_curve, auc
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

print("STEP 1: Loading Dataset...")
df = pd.read_csv("train.csv", header=None, names=["label","title","text"], nrows=100000)
df["label"] = df["label"].map({1: 0, 2: 1})
df["text"]  = df["title"].fillna("") + " " + df["text"].fillna("")
df.dropna(inplace=True)
print("Loaded " + str(len(df)) + " rows")

print("STEP 2: Cleaning text...")
STOPWORDS = set("i me my we our you your he she it its they them what which who this that these those am is are was were be been being have has had do does did will would shall should may might must can could a an the and but or nor so yet both either neither not only same so than too very just".split())
def clean(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    return " ".join([w for w in text.split() if w not in STOPWORDS and len(w) > 2])
df["clean_text"] = df["text"].apply(clean)
print("Cleaning done!")

X = df["clean_text"].values
y = df["label"].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Train: " + str(len(X_train)) + "  Test: " + str(len(X_test)))

print("STEP 4A: Training Logistic Regression...")
lr_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1,2), sublinear_tf=True)),
    ("clf",   LogisticRegression(max_iter=1000, C=1.0, solver="saga"))
])
lr_pipe.fit(X_train, y_train)
y_pred_lr = lr_pipe.predict(X_test)
acc_lr = accuracy_score(y_test, y_pred_lr)
print("LR Accuracy: " + str(round(acc_lr, 4)))
print(classification_report(y_test, y_pred_lr, target_names=["Negative","Positive"]))

print("STEP 4B: Training MLP Neural Network...")
mlp_pipe = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=50000, sublinear_tf=True)),
    ("clf",   MLPClassifier(hidden_layer_sizes=(128,64), max_iter=30, random_state=42, verbose=True, early_stopping=True))
])
mlp_pipe.fit(X_train, y_train)
y_pred_mlp = mlp_pipe.predict(X_test)
acc_mlp = accuracy_score(y_test, y_pred_mlp)
print("MLP Accuracy: " + str(round(acc_mlp, 4)))
print(classification_report(y_test, y_pred_mlp, target_names=["Negative","Positive"]))

print("STEP 5: Generating Graphs...")
os.makedirs("results", exist_ok=True)
plt.style.use("seaborn-v0_8-whitegrid")
C = {"neg":"#E74C3C","pos":"#2ECC71","lr":"#3498DB","mlp":"#9B59B6"}

fig, ax = plt.subplots(figsize=(7,4))
counts = df["label"].value_counts().sort_index()
bars = ax.bar(["Negative","Positive"], counts.values, color=[C["neg"],C["pos"]], width=0.5)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+300, str(val), ha="center", fontweight="bold")
ax.set_title("Class Distribution", fontsize=14, fontweight="bold")
plt.tight_layout(); plt.savefig("results/01_class_distribution.png", dpi=150); plt.close()

fig, axes = plt.subplots(1,2,figsize=(12,5))
for ax, y_pred, title in zip(axes,[y_pred_lr,y_pred_mlp],["Logistic Regression","MLP Neural Network"]):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax, xticklabels=["Neg","Pos"], yticklabels=["Neg","Pos"])
    ax.set_title("Confusion Matrix - " + title, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout(); plt.savefig("results/02_confusion_matrices.png", dpi=150); plt.close()

lr_prob  = lr_pipe.predict_proba(X_test)[:,1]
mlp_prob = mlp_pipe.predict_proba(X_test)[:,1]
fpr_lr,  tpr_lr,  _ = roc_curve(y_test, lr_prob)
fpr_mlp, tpr_mlp, _ = roc_curve(y_test, mlp_prob)
auc_lr   = round(auc(fpr_lr, tpr_lr), 3)
auc_mlp  = round(auc(fpr_mlp, tpr_mlp), 3)
fig, ax = plt.subplots(figsize=(7,6))
ax.plot(fpr_lr,  tpr_lr,  color=C["lr"],  lw=2, label="Logistic Regression (AUC=" + str(auc_lr) + ")")
ax.plot(fpr_mlp, tpr_mlp, color=C["mlp"], lw=2, label="MLP Neural Network (AUC=" + str(auc_mlp) + ")")
ax.plot([0,1],[0,1],"k--",lw=1)
ax.set_title("ROC Curves", fontsize=14, fontweight="bold")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate"); ax.legend()
plt.tight_layout(); plt.savefig("results/03_roc_curves.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(8,5))
ax.plot(mlp_pipe["clf"].loss_curve_, color=C["mlp"], lw=2, label="Training Loss")
ax.set_title("MLP Training Loss Curve", fontsize=14, fontweight="bold")
ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend()
plt.tight_layout(); plt.savefig("results/04_mlp_loss_curve.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(6,4))
bars = ax.barh(["Logistic Regression","MLP Neural Network"], [acc_lr*100, acc_mlp*100], color=[C["lr"],C["mlp"]], height=0.4)
for bar, val in zip(bars, [acc_lr*100, acc_mlp*100]):
    ax.text(val-0.5, bar.get_y()+bar.get_height()/2, str(round(val,2))+"%", va="center", ha="right", color="white", fontweight="bold")
ax.set_xlim(80,100); ax.set_xlabel("Accuracy (%)")
ax.set_title("Model Comparison", fontsize=14, fontweight="bold")
plt.tight_layout(); plt.savefig("results/05_model_comparison.png", dpi=150); plt.close()

print("All 5 graphs saved to results/")
print("Logistic Regression : " + str(round(acc_lr*100, 2)) + "%")
print("MLP Neural Network  : " + str(round(acc_mlp*100, 2)) + "%")