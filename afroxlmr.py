import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

# Step 1: Load dataset
df = pd.read_csv("Sentence_Level_final_dataset.csv")
df = df[["sentence", "label"]].dropna()
df["label"] = df["label"].astype(int)

# Step 2: Split and convert to HuggingFace Dataset
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
train_ds = Dataset.from_pandas(train_df)
test_ds = Dataset.from_pandas(test_df)

# Step 3: Load AfroXLMR model and tokenizer
model_name = "Davlan/afro-xlmr-large-76L"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

# Step 4: Tokenization
def tokenize_fn(example):
    return tokenizer(example["sentence"], truncation=True)

train_ds = train_ds.map(tokenize_fn)
test_ds = test_ds.map(tokenize_fn)

# Step 5: Metrics
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted")
    }

# ✅ Step 6: Training arguments (MODIFIED to track best model)
training_args = TrainingArguments(
    output_dir="./afroxlmr_sentence_model",
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=10,
    save_total_limit=2,
    num_train_epochs=4,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=2e-5,
    weight_decay=0.01,
    load_best_model_at_end=True,            # ✅ Load best model
    metric_for_best_model="f1",             # ✅ Based on F1 score
    greater_is_better=True
)

# Step 7: Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics
)

# Step 8: Train
trainer.train()

# ✅ Save the best model (now ensured to be the best one)
trainer.save_model("twi_vulgar_detector")