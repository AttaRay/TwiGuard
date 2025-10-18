import os
import re
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# === Normalize and clean text ===
def normalize_and_clean(text):
    replacements = {
        "3": "ɛ", ")": "ɔ", "@": "a", "!": "i", "1": "i", "0": "o", "*": "ɛ"
    }
    pattern = re.compile("|".join(re.escape(k) for k in replacements))
    text = pattern.sub(lambda m: replacements[m.group(0)], text)
    text = re.sub(r"[^\w\sɛɔ]", "", text)  # Remove punctuation except ɛ/ɔ
    return text

# === Load saved model and tokenizer ===
model_path = "./davlan"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

# === Sample test sentences ===
sentences = [
    "Wo yɛ kwasia paa",                # Vulgar
    "Me pɛ banku paa",                 # Non-vulgar
    "Twɛ no yɛ dɛ paa",               # Vulgar
    "Ɔbaa no yɛ fɛ",                   # Non-vulgar
    "Kɔtɛ no yɛ kɛse",                # Vulgar
    "Wobɛkɔ sukuu anɔpa yi",          # Non-vulgar
    "Ashawo no yɛ fɛ paa",            # Vulgar
    "M’ani gye sɛ mebɛkɔ fie",        # Non-vulgar
    "Ɔkae sɛ gyimi no yɛ dɛ",         # Vulgar
    "Me nua yɛ nurse wɔ Korlebu",     # Non-vulgar
]

# === Run predictions ===
print("\n🔍 Vulgarity Detection Results\n")

for sent in sentences:
    cleaned = normalize_and_clean(sent)
    inputs = tokenizer(cleaned, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = model(**inputs).logits
        pred_class = torch.argmax(logits, dim=1).item()

    label = "🔴 Vulgar" if pred_class == 1 else "🟢 Non-vulgar"
    print(f"Original: {sent}\nCleaned: {cleaned}\nPrediction: {label}\n")