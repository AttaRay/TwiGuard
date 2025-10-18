import pandas as pd
import re
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments
)

# Step 1: Load dataset
df = pd.read_csv("twi_vulgar_dataset_clean.csv")

# Step 2: Clean words
def clean_word(word):
    if isinstance(word, str):
        word = word.strip()
        word = re.sub(r"[^\w\s'-]", '', word)
        return word
    return ""

df["word"] = df["word"].apply(clean_word)

# Step 3: Ensure valid data
df = df.dropna(subset=["word", "label"])
df["label"] = df["label"].astype(int)

# Step 4: Group by sentence
def safe_list(x): return list(x)
def safe_int_list(x): return [int(i) for i in list(x)]

grouped = df.groupby("sentence_id").agg({
    "word": safe_list,
    "label": safe_int_list
}).reset_index().rename(columns={"word": "tokens", "label": "labels"})

# Step 5: Filter valid rows
def is_valid_row(row):
    return (
        isinstance(row["tokens"], list) and
        isinstance(row["labels"], list) and
        all(isinstance(w, str) for w in row["tokens"]) and
        all(isinstance(l, int) for l in row["labels"]) and
        len(row["tokens"]) == len(row["labels"])
    )

grouped = grouped[grouped.apply(is_valid_row, axis=1)]

# Step 6: Convert to Hugging Face Dataset
dataset = Dataset.from_pandas(grouped)
dataset = dataset.train_test_split(test_size=0.2)

# Step 7: Load tokenizer and model (BERT multilingual)
model_name = "bert-base-multilingual-cased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForTokenClassification.from_pretrained(model_name, num_labels=2)

# Step 8: Subword-aware label alignment
def tokenize_and_align_labels(batch):
    tokenized_inputs = tokenizer(
        batch["tokens"],
        is_split_into_words=True,
        truncation=True,
        padding="max_length",
        max_length=64
    )

    all_labels = []
    for i, word_ids in enumerate(tokenized_inputs.word_ids(batch_index=i) for i in range(len(batch["tokens"]))):
        labels = []
        for word_idx in word_ids:
            if word_idx is None:
                labels.append(-100)
            else:
                labels.append(batch["labels"][i][word_idx])
        all_labels.append(labels)

    tokenized_inputs["labels"] = all_labels
    return tokenized_inputs

# Step 9: Tokenize dataset
tokenized_ds = dataset.map(tokenize_and_align_labels, batched=True)

# Step 10: Training setup
data_collator = DataCollatorForTokenClassification(tokenizer)
training_args = TrainingArguments(
    output_dir="./bert_model",
    eval_strategy="epoch",
    logging_dir="./logs_bert",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    weight_decay=0.01,
    logging_steps=10,
    save_strategy="epoch"
)

# Step 11: Train
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_ds["train"],
    eval_dataset=tokenized_ds["test"],
    tokenizer=tokenizer,
    data_collator=data_collator
)

trainer.train()