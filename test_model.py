import os
import re
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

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

# === Step 2: Load latest checkpoint ===
base_model = "Ghana-NLP/abena-base-asante-twi-uncased"
results_dir = "./abena_model"

checkpoints = [f for f in os.listdir(results_dir) if f.startswith("checkpoint")]
latest_checkpoint = sorted(checkpoints, key=lambda x: int(x.split("-")[-1]))[-1]
model_path = os.path.join(results_dir, latest_checkpoint)

# === Step 3: Load tokenizer and fine-tuned model ===
tokenizer = AutoTokenizer.from_pretrained(base_model)
model = AutoModelForTokenClassification.from_pretrained(model_path)

# === Step 4: Create pipeline ===
nlp = pipeline("token-classification", model=model, tokenizer=tokenizer, aggregation_strategy="simple")

# === Step 5: Define test sentences ===
sentences = [
    "wo yɛ kwasiabulu paa",
    "wo yɛ kwasiapanyin paa",
    "wo yɛ gyimiba paa",
    "wo ho tan paa",
    "wonitw3m wai",
    "kwasia gyimi aboa",
    "gyimi ne kwasiasɛm bɛka",
    "aboa twɛ kwasia gyimii",
    "aboafunu tan mmoa",
    "kwasia gyimii trumu fon",
    "twɛ trumu kwasiasɛm",
    "gyimi pɛ sɛ ɔyɛ mmoa",
    "aboa gyimi twɛɛɛɛ",
    "kwasia aboa kwasiasɛm gyimi",
    "twɛ gyimi trumu",
    "aboafunu bɛba sɛ kwasia",
    "gyimii na ɔyɛ aboa",
    "kwasiaa yɛ tan paa",
    "kraman yɛ mmoa",
    "aboa twɛ kwasiasɛm",
    "twɛ gyimi kwasia mmoa",
    "gyimi bɛka sɛ wo yɛ aboa",
    "kwasia trumu fon gyimii",
    "aboafunu tan gyimi",
    "twɛ ne kwasia gyimi",
    "Me pɛ sɛ mɛtwerɛ me din no yie",                  # twerɛ = write
    "Wabisa me sɛ menkyerɛ no twerɛ",                  # twerɛ = writing
    "Ɛyɛ akwasia da a yɛbɛkɔ",                         # akwasia = Wednesday-born
    "Ɔyɛ ɔkɔmfo a ɔfrɛ ne ho ɔkwasia",                 # ɔkwasia ≠ kwasia
    "Ɔbarima no gyina hɔ dinn",                        # gyina ≠ gyimi
    "Me papa yɛ ɔboafo kɛse",                          # ɔboafo = helper
    "Obiara nni hɔ a ɔbɛboa yɛn",                      # ɔbɛboa = will help
    "Ɔfrɛɛ no Ofui, nanso ɔyɛ ɔdɔfopa",                # Ofui used as name
    "Wo kɔtɛ yɛ fɛ paa",                               # kɔtɛ = crab
    "Wo de tumi kɔtɛ n'ano",                           # kɔtɛ = squeeze/seal
    "Trumudi no na ɛkyerɛ nokware",                    # trumudi ≠ trumu
    "Wo maame twerɛ no yɛ fɛ",                         # twerɛ ≠ twɛ
    "Ɔka sɛ ɔyɛ ɔboafo, na ɛyɛ nokware",               # ɔboafo = helper
    "Wɔde twere no abɔ afɔre",                         # twere = scripture
    "Gyimifoɔ bɛn? Me ka gyinabea",                     # gyinabea = standing place
    "Ɛyɛ tan sɛ ɔte akyi na ɔboa",                     # ɔboa = help
    "Me papa tɔɔ adwuma wɔ Aboabo",                    # Aboabo = location
    "Kɔtɛ no kɛse na ɛma nkuto no bɔ",                 # kɔtɛ = container/crab
    "Ɔka sɛ ɔde gyimiɛ na ɛyɛ mmerɛ",                  # gyimiɛ = slow learning
    "Wo nnamfo no pɛ gyinae pa",                       # gyinae = decision
    "Wo yɛ kwasia paa",                    # base
    "Kw@sia boy no yɛ gyimifuo",           # masked + compound
    "This gyimi pɛ sɛ ɔyɛ mmoa",           # base + compound
    "Aboafunu no yɛ tan paa",              # compound word
    "Woni tw3asidi again",                 # stretched compound
    "Fa wo tweasidi fri ha",               # compound
    "He be proper dwaman",                 # compound
    "This adwaman girl no try",            # variation
    "Ofui no yɛ den",                      # pure
    "Gyae ofui no",                        # variation
    "She held his shoa tight",             # vulgar slang
    "Wo papa kɔte yɛ ketewa",              # vulgar slang
    "Wo papa trumu no yɛ hu",              # body part
    "Your twɛ be like kɔte",               # combo
    "ɔkɔɔ sɛ gyimifuo no",                 # compound plural
    "Kraman bɛka sɛ wo yɛ kwasia",         # animal insult
    "Mmoa! Gyae saa!",                     # short burst
    "Ɔde gyimii ka me din!",               # stretched
    "Gyimiiii no pɛ gyimi",                # stretched + base
    "Twɛɛɛɛɛɛɛɛɛɛɛɛɛɛɛɛ!",                 # extreme stretch
    "Wabodam gyimifuo",                    # compound
    "Kwasiakrom boy bɛba",                 # rare compound
    "He’s acting like kwasiaboi",          # English-Twi
    "This gyiminii no go kill me",         # variation
    "Ashawooo dier ɛnyɛ",                  # stretched
    "Ofui ne gyimifuo",                    # two vulgar
    "Your trumu dey show",                 # slang
    "Bɔ dam no dey help you",              # split
    "Aboa no yɛ fɛ sɛ kwasia",            # trick + vulgar
    "She be dwaman gyimi",                 # two vulgar
    "Kɔ twɛreɛ krataa no.",
    "Mekɔ sukuu no sɛnea ɛbɛyɛ a mɛyɛ ɔpanin pa.",
    "Ne din de Kwadwo, ɔyɛ dɛ.",
    "Wopɛ sɛ wokɔ fie anɔpa yi?",
    "Sɛnea ɔka no yɛ papa paa.",
    "Gyina hɔ na ka sɛ wopɛ nokware.",
    "Sɛdeɛ wopɛ no, ka no yie.",
    "Meda wo akye.",
    "Ɛyɛ no dɛ sɛ ɔkɔ mmɔden.",
    "Nana yɛ abɛfoɔ wɔ fie no.",
    "Wo papa yɛ ɔpanin pa.",
    "M’ani gye paa sɛ wobɛtɔ me aduane.",
    "Ɔka sɛ wobɛtwɛn no akɔ fie.",
    "Mepɛ sɛ meyɛ ɔdɔfo pa.",
    "Kɔfa me nwoma no fi me papa nkyɛn.",
    "Kɔfa krataa no na twɛre ho bio.",
    "Wɔrebɔ nkɔmmɔ afa sukuu ho.",
    "Ɔbaa no yɛ ɔkɛseɛ paa.",
    "N'ani gye ho sɛ ɔkɔ sukuu.",
    "Yɛda no ase sɛ ɔbɛboa yɛn.",
    "Ka w’asɛm no bio yie.",
    "Nhwɛsoɔ no yɛ fɛ paa.",
    "Ɔde me din kɔɔ sukuu no mu.",
    "Wopɛ sɛ wokɔ n’afikyiri?",
    "Saa dwuma no yɛ den paa.",
    "Mepɛ sɛ meyɛ ɔbenfo pa.",
    "Kɔtɔ me nkateɛ wɔ adɔdeɛ no so.",
    "Ɔyɛ baako a ɔteɛ n’ano.",
    "Wokɔɔ fie anɔpa no?",
    "N’aseɛm no yɛ a ɛte yie.",
    "wo yɛ kwasia paa",
    "ɔka nkwaseasɛm",
    "wo maame tw3",
    "Gyai gyimi no",
    "Your face like odwan",
    "Me pɛ banku paa",
    "Kofi kɔ sukuu da biara",
    "Ɔbaa no yɛ fɛ",
    "M'ani gye sɛ wokɔ fie",
    "Wo papa yɛ ɔpanin pa",
    "Woni tw3asidi",
    "Fa wo tweasidi fri ha",
    "Wo papa trumu paa",
    "He is kwasiafuor",
    "Ofui no yɛ gyimifuo",
    "This boy paa yɛ adwaman fuor",
    "W’abodam, gyimi dodo",
    "Why are you scratching your shoa?",
    "Wabodam papa paa",
    "Leave that trumu boy alone",
    "Ne kote yɛ ketewa",
    "Gyai gyimii no",
    "Fa w) twɛ fri me",
    "He is an ofui",
    "Woni twɛasidi again",
    "Wo yɛ kwasia",                       # 1 - vulgar
    "ɔka nkwaseasɛm",                     # 2 - vulgar
    "wo maame tw3",                       # 3 - vulgar
    "Gyai gyimi no",                      # 4 - vulgar
    "Your face like odwan",              # 5 - vulgar
    "Kw@sia gy!mi paa",                   # 6 - stylized
    "gyimi p3 twɛ no",                    # 7 - vulgar combo
    "Wopɛ sɛ wokɔ sukuu",                # 8 - clean
    "He acts like an odwan",             # 9 - vulgarish mix
    "Wo ni t*ɛ no yɛ den",               #10 - stylized
    "Ɔbaa no yɛ fɛ",                     #11 - clean
    "Kofi yɛ ɔpanin",                    #12 - clean
    "kwasiafuor everywhere",             #13 - vulgar compound
    "He dey do like kwasiaboi",          #14 - compound
    "This gyiminii no go kill me",       #15 - stretched + mix
    "Wabodam kraa",                       #16 - vulgar
    "Gyae saa gy!mi no",                 #17 - stylized
    "Bɔ dam no dey help you",            #18 - mix vulgar
    "Wopɛ sɛ wokɔ fie",                 #19 - clean
    "Me pɛ banku paa",                   #20 - clean
    "Nkwaseasɛm nkoaa",                  #21 - vulgar
    "Wodi dwaman dodo",                  #22 - vulgar
    "Tweasidi no yɛ duru",               #23 - vulgar
    "Your twɛ be like kɔtɛ",             #24 - vulgar
    "She get big trumu",




    
]

# === Step 6: Run predictions ===
print("Device set to use CPU\n")
for sentence in sentences:
    normalized = normalize_text(sentence)
    print(f"\nOriginal: {sentence}\nNormalized: {normalized}")
    results = nlp(normalized)
    if results:
        for r in results:
            label_key = "entity_group" if "entity_group" in r else "entity"
            print(f"Detected: {r['word']} | Label: {r[label_key]} | Score: {r['score']:.2f}")
    else:
        print("No vulgar words detected.")