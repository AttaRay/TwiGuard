from transformers import BertTokenizerFast, BertForSequenceClassification
import torch

# ✅ Load your saved model and tokenizer
model_path = "twi_vulgar_detector"  # Make sure this matches your saved model folder
tokenizer = BertTokenizerFast.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)

# ✅ Function to predict label and confidence
def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    predicted_class = torch.argmax(logits, dim=1).item()
    confidence = torch.softmax(logits, dim=1)[0][predicted_class].item()
    return predicted_class, confidence

# ✅ Test sentences
test_sentences = {
    "borderline_vulgar": [
        "Wo tirim yɛ duru sɛ abɔdamfo a ɔde ne ho bɔ nkɔmmɔ.",
        "Ɔyɛ tw3 tan .",
        "Fa wo ho to hɔ na ma yɛn nkɔ so.",
        "Ɔyɛ kwasia a ɔde ne ho yɛ nyansafo.",
        "Wo kasa no yɛ te sɛ ɔkɔtɔ a wɔde nsa bɔ no."
    ],
    "ambiguous": [
        "Ɛyɛ wo dea a, yɛ no.",
        "Wo yɛ aboa.",
        "Mempɛ nkwaseasɛm ",
        "Wo yɛ aboa",
        
        "aboa ne ho y3 din .",
        "aboa nu ba.",
        "wo yɛ aboa piii ."
    ],
    "clean_but_edgy": [
        "Mabrɛ paa, mehia mmerɛ kakra.",
        "Ɛyɛ me nwonwa sɛ wopɛ sɛ yɛyɛ saa.",
        "Wo bɔne no yɛ den, nanso mepɛ sɛ meboa wo.",
        "M’ani nnye ho koraa.",
        "Ɛyɛ me yaw paa sɛ woka saa."
    ]
}

# ✅ Run predictions and print results
for category, sentences in test_sentences.items():
    print(f"\n--- {category.upper()} ---")
    for sentence in sentences:
        label, confidence = predict(sentence)
        label_text = "Vulgar" if label == 1 else "Clean"
        print(f"Input: {sentence}")
        print(f"Prediction: {label_text} (Confidence: {confidence:.2f})\n")