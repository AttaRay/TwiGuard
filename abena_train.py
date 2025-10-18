import pandas as pd
import re
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments
)
from torch.nn import CrossEntropyLoss
from transformers.trainer import Trainer as HFTrainer
from sklearn.metrics import (
    precision_recall_fscore_support,
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
import numpy as np

# === Step 1: Load dataset ===
df = pd.read_csv("final_dataset.csv")

# === Step 2: Clean tokens ===
def clean_word(word):
    if isinstance(word, str):
        word = word.strip()
        word = re.sub(r"[^\w\s'-]", '', word)
        return word
    return ""

df["word"] = df["word"].apply(clean_word)
df = df.dropna(subset=["word", "label"])
df["label"] = df["label"].astype(int)

# === Step 3: Group by sentence ===
grouped = df.groupby("sentence_id").agg({
    "word": lambda x: list(x),
    "label": lambda x: [int(i) for i in x]
}).reset_index().rename(columns={"word": "tokens", "label": "labels"})

# === Step 4: Filter valid rows (Safe method) ===
def is_valid_row(row):
    return (
        isinstance(row["tokens"], list) and
        isinstance(row["labels"], list) and
        all(isinstance(w, str) for w in row["tokens"]) and
        all(isinstance(l, int) for l in row["labels"]) and
        len(row["tokens"]) == len(row["labels"])
    )

grouped = grouped[grouped.apply(is_valid_row, axis=1)]

# === Step 5: Convert to HF Dataset and split ===
dataset = Dataset.from_pandas(grouped)
dataset = dataset.train_test_split(test_size=0.2)

# === Step 6: Load model and tokenizer ===
model_name = "Ghana-NLP/abena-base-asante-twi-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=2)

# === Step 7: Tokenization & subword label alignment ===
def tokenize_and_align_labels(batch):
    tokenized = tokenizer(
        batch["tokens"],
        is_split_into_words=True,
        truncation=True,
        padding="max_length",
        max_length=64
    )

    all_labels = []
    for i, word_ids in enumerate(tokenized.word_ids(batch_index=i) for i in range(len(batch["tokens"]))):
        labels = []
        for word_idx in word_ids:
            if word_idx is None:
                labels.append(-100)
            else:
                labels.append(batch["labels"][i][word_idx])
        all_labels.append(labels)

    tokenized["labels"] = all_labels
    return tokenized

tokenized_ds = dataset.map(tokenize_and_align_labels, batched=True)
data_collator = DataCollatorForTokenClassification(tokenizer)

# === Step 8: Custom Trainer with Weighted Loss ===
class WeightedLossTrainer(HFTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        # Class weights: give higher importance to label 1 (vulgar)
        weight = torch.tensor([1.0, 5.0]).to(logits.device)
        loss_fct = CrossEntropyLoss(weight=weight, ignore_index=-100)

        # Reshape for loss calculation
        loss = loss_fct(logits.view(-1, model.num_labels), labels.view(-1))

        return (loss, outputs) if return_outputs else loss

# === Step 8b: Metrics Function ===
def compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=-1)

    # Filter out -100 labels
    true_labels, true_preds = [], []
    for pred, label in zip(predictions, labels):
        for p_i, l_i in zip(pred, label):
            if l_i != -100:
                true_labels.append(l_i)
                true_preds.append(p_i)

    # Compute metrics
    acc = accuracy_score(true_labels, true_preds)
    f1 = f1_score(true_labels, true_preds, average="binary")
    precision, recall, _, _ = precision_recall_fscore_support(true_labels, true_preds, average="binary")
    cls_report = classification_report(true_labels, true_preds, digits=4)
    conf_matrix = confusion_matrix(true_labels, true_preds)

    metrics = {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

    # === Write everything to file ===
    with open("metrics_log.txt", "a") as f:
        f.write("=== Evaluation Results ===\n")
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall: {recall:.4f}\n")
        f.write(f"F1 Score: {f1:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(cls_report + "\n")
        f.write("Confusion Matrix:\n")
        f.write(str(conf_matrix) + "\n")
        f.write("="*40 + "\n\n")

    return metrics

# === Step 9: Training Configuration ===
training_args = TrainingArguments(
    output_dir="./abena_model",
    eval_strategy="epoch",
    save_strategy="epoch",
    num_train_epochs=4,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    weight_decay=0.01,
    logging_dir="./logs_abena",
    logging_steps=10,
    load_best_model_at_end=True,
    metric_for_best_model="f1"
)

# === Step 10: Trainer Setup ===
trainer = WeightedLossTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_ds["train"],
    eval_dataset=tokenized_ds["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)

# === Step 11: Train ===
trainer.train()

# ✅ Save the final model
trainer.save_model("abena_token_vulgar_detector")
