import json
from nltk.stem.isri import ISRIStemmer

stemmer = ISRIStemmer()

with open("signs_template.json", "r", encoding="utf-8") as file:
    signs = json.load(file)

test_words = [
    "جوعانة",
    "جعانة",
    "جائع",
    "عطشانة",
    "أشرب",
    "آكل",
    "مي"
]

stem_to_phrases = {}

for sign_name, sign_data in signs.items():

    phrases = []

    meaning = sign_data.get("meaning", "")
    if meaning:
        phrases.append(meaning)

    phrases.extend(sign_data.get("phrases", []))

    for phrase in phrases:
        for word in phrase.split():

            word_stem = stemmer.stem(word)

            if word_stem not in stem_to_phrases:
                stem_to_phrases[word_stem] = []

            stem_to_phrases[word_stem].append(
                (sign_name, phrase, word)
            )

for word in test_words:

    user_stem = stemmer.stem(word)

    matches = stem_to_phrases.get(user_stem, [])

    print("\n==========================")
    print("User word:", word)
    print("Stem:", user_stem)
    print("Matching phrases:")

    for sign_name, phrase, matched_word in matches:
        print("Sign:", sign_name)
        print("Phrase:", phrase)
        print("Matched word:", matched_word)