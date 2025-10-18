import pandas as pd

# Define vulgar roots
vulgar_roots = ["kwasia", "gyimi", "aboa", "twɛ", "tw3", "trumu", "kraman", "mmoa", "tan", "fon", "kwasiasɛm", "gyimii", "aboafunu"]

# Vulgar-heavy sentences
sentences = [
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





]

# Assign sentence_id and label tokens
rows = []
start_id = 6000

def is_vulgar(word, roots):
    word = word.lower()
    return int(any(root in word for root in roots))

for idx, sentence in enumerate(sentences):
    tokens = sentence.strip().split()
    sentence_id = start_id + idx
    for token in tokens:
        rows.append({
            "sentence_id": sentence_id,
            "sentence": sentence,
            "word": token,
            "label": is_vulgar(token, vulgar_roots)
        })

# Create DataFrame and save
df = pd.DataFrame(rows)
df.to_csv("vulgar_boost_dataset.csv", index=False)
print("Saved: vulgar_boost_dataset.csv")