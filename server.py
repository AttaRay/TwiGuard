from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    pipeline
)
import torch
import re
import os
import nltk
from nltk.tokenize.punkt import PunktSentenceTokenizer

# === Download punkt model for sentence splitting ===
nltk.download("punkt")
punkt_tokenizer = PunktSentenceTokenizer()

# === Initialize FastAPI app ===
app = FastAPI()

# === Enable CORS for frontend ===
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === Normalization that preserves sentence-ending punctuation ===
def normalize_text_preserving_ends(text):
    replacements = {
        "@": "a", "0": "o", "3": "ɛ", "1": "i", "*": "ɛ", "!": "i", ")": "ɔ"
    }

    def normalize_word(word):
        if word and word[-1] in ".!?":
            end = word[-1]
            word_core = word[:-1]
            normalized = re.sub("|".join(map(re.escape, replacements.keys())),
                                lambda m: replacements[m.group(0)],
                                word_core)
            return normalized + end
        else:
            return re.sub("|".join(map(re.escape, replacements.keys())),
                          lambda m: replacements[m.group(0)],
                          word)

    # Step 1: Normalize each word
    normalized_text = " ".join([normalize_word(w) for w in text.split()])

    # Step 2: Add space after sentence-ending punctuation if not followed by a space
    normalized_text = re.sub(r'([.!?])(?!\s)', r'\1 ', normalized_text)

    return normalized_text

# === Remove punctuation except ɛɔ for sentence classifier ===
def clean_for_sentence(text):
    return re.sub(r"[^\w\sɛɔ]", "", text)

# === Load Sentence-Level Classification Model ===
sentence_model_path = "./twi_vulgar_detector"
sentence_tokenizer = AutoTokenizer.from_pretrained(sentence_model_path)
sentence_model = AutoModelForSequenceClassification.from_pretrained(sentence_model_path)

# === Load Token-Level Classification Model ===
token_model_path = "./abena_token_vulgar_detector"
tokenizer_token = AutoTokenizer.from_pretrained(token_model_path)
model_token = AutoModelForTokenClassification.from_pretrained(token_model_path)

token_pipeline = pipeline(
    "token-classification",
    model=model_token,
    tokenizer=tokenizer_token,
    aggregation_strategy="simple"
)

# === API Input Schema ===
class TextRequest(BaseModel):
    text: str

# === Sentence Classification Helper ===
def is_vulgar_sentence(sentence: str) -> bool:
    normalized = normalize_text_preserving_ends(sentence)
    cleaned = clean_for_sentence(normalized)
    inputs = sentence_tokenizer(cleaned, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = sentence_model(**inputs)
        prediction = torch.argmax(outputs.logits, dim=1).item()
    return prediction == 1

# === Mask vulgar words using token spans ===
def mask_vulgar_words(original, entities):
    masked = list(original)
    for ent in sorted(entities, key=lambda x: x["start"], reverse=True):
        masked[ent["start"]:ent["end"]] = "***"
    return "".join(masked)

# === Main API Endpoint ===
@app.post("/analyze")
def analyze(req: TextRequest):
    original_text = req.text
    paragraphs = original_text.split("\n")

    all_vulgar_words = []
    masked_output = []

    for paragraph in paragraphs:
        if not paragraph.strip():
            masked_output.append("")
            continue

        # === Sentence Splitting
        sentences = punkt_tokenizer.tokenize(paragraph.strip())
        masked_sentences = []

        for sentence in sentences:
            if is_vulgar_sentence(sentence):
                norm_sentence = normalize_text_preserving_ends(sentence)
                token_results = token_pipeline(norm_sentence)
                vulgar_entities = [
                    e for e in token_results
                    if (e.get("entity_group") == "LABEL_1" or e.get("entity") == "LABEL_1")
                    and e["score"] >= 0.9
                ]
                vulgar_words = [e["word"] for e in vulgar_entities]
                all_vulgar_words.extend(vulgar_words)
                masked_sent = mask_vulgar_words(sentence, vulgar_entities)
                masked_sentences.append(masked_sent)
            else:
                masked_sentences.append(sentence)

        masked_output.append(" ".join(masked_sentences))

    return {
        "original": original_text,
        "vulgar_words": all_vulgar_words,
        "masked_version": "\n".join(masked_output)
    }

# === Run server if this file is main ===
if __name__ == "__main__":
    import uvicorn
    print("🔵 Server starting at http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)