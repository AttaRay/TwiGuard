import os
import re
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# === Step 1: Normalize stylized Twi inputs ===
def normalize_text(text):
    replacements = {
        "@": "a",
        "0": "o",
        "3": "ɛ",
        "1": "i",
        "*": "ɛ",
        "!": "i",
        ")": "ɔ"
    }
    pattern = re.compile("|".join(re.escape(k) for k in replacements.keys()))
    return pattern.sub(lambda m: replacements[m.group(0)], text)

# === Step 2: Get latest checkpoint ===
def get_latest_checkpoint(folder):
    checkpoints = [
        d for d in os.listdir(folder)
        if d.startswith("checkpoint-") and os.path.isdir(os.path.join(folder, d))
    ]
    if not checkpoints:
        raise ValueError("No checkpoints found in the model folder.")
    latest = sorted(checkpoints, key=lambda x: int(x.split("-")[-1]))[-1]
    return os.path.join(folder, latest)

model_dir = get_latest_checkpoint("./abena_model")

# === Step 3: Load model and tokenizer ===
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSequenceClassification.from_pretrained(model_dir)

# === Step 4: Define test sentences ===
sentences = [
    "Wo yɛ kwasia paa",
    "Me pɛ banku paa",
    "Twɛ no yɛ dɛ paa",
    "Ɔde ne nsa hyɛɛ me tw3m",
    "Me nua yɛ doctor wɔ Ridge",
    "Ashawo no gyinaa kwan so",
    "Gyimii kɛse no tumi yɛ dɛn",
    "Kofi yɛ kwasia paa",
    "Wobɔ me din wɔ twɛasidi no mu",
    "Me papa yɛ electrician",
]

# === Step 5: Predict and print ===
print("🔍 Sentence-Level Classification Results:\n")

for sent in sentences:
    norm = normalize_text(sent)
    inputs = tokenizer(norm, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        predicted_class = torch.argmax(logits, dim=1).item()

    label = "🔴 Vulgar" if predicted_class == 1 else "🟢 Non-vulgar"
    print(f"Original: {sent}\nNormalized: {norm}\nPrediction: {label}\n")