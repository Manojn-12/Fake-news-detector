import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc
)
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import torch
import pandas as pd

# -------------------------------
# Load model and tokenizer
# -------------------------------
MODEL_DIR = "./model"
DATA_DIR = "./data"

print("Loading model and tokenizer...")
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# -------------------------------
# Load data
# -------------------------------
true_df = pd.read_csv(os.path.join(DATA_DIR, "True.csv"))
fake_df = pd.read_csv(os.path.join(DATA_DIR, "Fake.csv"))

true_df["label"] = 1
fake_df["label"] = 0
df = pd.concat([true_df, fake_df], ignore_index=True)
df["content"] = df["title"].fillna('') + ". " + df["text"].fillna('')

# Use a small sample for quick evaluation
df = df.sample(500, random_state=42).reset_index(drop=True)

# -------------------------------
# Tokenize and predict
# -------------------------------
encodings = tokenizer(list(df["content"]), truncation=True, padding=True, max_length=256, return_tensors="pt")
encodings = {k: v.to(device) for k, v in encodings.items()}

with torch.no_grad():
    outputs = model(**encodings)
    preds = torch.nn.functional.softmax(outputs.logits, dim=1)
    pred_probs = preds[:, 1].cpu().numpy()
    pred_labels = np.argmax(preds.cpu().numpy(), axis=1)

true_labels = df["label"].values

# -------------------------------
# Compute metrics
# -------------------------------
accuracy = accuracy_score(true_labels, pred_labels)
precision = precision_score(true_labels, pred_labels)
recall = recall_score(true_labels, pred_labels)
f1 = f1_score(true_labels, pred_labels)

print("\n📊 Model Evaluation Metrics:")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

# -------------------------------
# Confusion Matrix
# -------------------------------
cm = confusion_matrix(true_labels, pred_labels)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Fake', 'True'], yticklabels=['Fake', 'True'])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# -------------------------------
# ROC Curve
# -------------------------------
fpr, tpr, _ = roc_curve(true_labels, pred_probs)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(5, 4))
plt.plot(fpr, tpr, color='blue', lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.title("Receiver Operating Characteristic (ROC) Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()
