import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import BertTokenizerFast, BertForSequenceClassification, Trainer, TrainingArguments
import torch
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import re
import json
from datetime import datetime
import numpy as np

# ✅ Load and clean your dataset
df = pd.read_csv("Sentence_Level_final_dataset_expanded.csv")  # Replace with actual filename
df = df.rename(columns={"sentence": "text"})  # Rename for Hugging Face compatibility
df = df[["text", "label"]]  # Drop Sentence_id
df = df.dropna()
df["label"] = df["label"].astype(int)

print("Total samples:", len(df))
print("Label distribution:\n", df["label"].value_counts())

# ✅ Split the dataset
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
train_ds = Dataset.from_pandas(train_df.reset_index(drop=True))
test_ds = Dataset.from_pandas(test_df.reset_index(drop=True))

print("Train samples:", len(train_ds))
print("Test samples:", len(test_ds))

# ✅ Load tokenizer and model
model_name = "Ghana-NLP/abena-base-asante-twi-uncased"
tokenizer = BertTokenizerFast.from_pretrained(model_name)
model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)

def tokenize_function(example):
    # Apply punctuation removal to each text in the batch
    cleaned_texts = [re.sub(r"[^\w\sɛɔ]", "", text) for text in example["text"]]
    return tokenizer(cleaned_texts, padding="max_length", truncation=True)

train_ds = train_ds.map(tokenize_function, batched=True)
test_ds = test_ds.map(tokenize_function, batched=True)

train_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
test_ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

# ✅ Define metrics
# Enhanced compute_metrics function
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = torch.argmax(torch.tensor(logits), dim=1)
    
    # Calculate detailed metrics
    accuracy = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)
    conf_matrix = confusion_matrix(labels, preds).tolist()
    class_report = classification_report(labels, preds, output_dict=True)
    
    # Return all metrics while maintaining original format
    metrics = {
        "accuracy": accuracy,
        "f1": f1,
        "confusion_matrix": conf_matrix,
        "classification_report": class_report
    }

     # Log detailed metrics to file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(f"training_metrics_{timestamp}.txt", "a") as f:
        f.write(f"\nEvaluation Metrics at {timestamp}:\n")
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write(f"F1 Score: {f1:.4f}\n")
        f.write("\nConfusion Matrix:\n")
        f.write(str(np.array(conf_matrix)))
        f.write("\n\nClassification Report:\n")
        f.write(classification_report(labels, preds))
        f.write("\n" + "="*50 + "\n")
    
    # Return original metrics format for trainer
    return {
        "accuracy": accuracy,
        "f1": f1
    }


# ✅ Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_dir="./logs",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_steps=10,
    load_best_model_at_end=True,
    metric_for_best_model="f1"
)

# ✅ Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

# ✅ Train
trainer.train()

# ✅ Save model
trainer.save_model("twi_vulgar_detector")

# Add after trainer.save_model() at the end
print("\nDetailed metrics have been logged to training_metrics_[timestamp].txt")