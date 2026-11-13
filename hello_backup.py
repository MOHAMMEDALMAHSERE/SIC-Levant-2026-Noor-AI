# ==========================================
# Import Libraries
# ==========================================
import os
import json
from sentence_transformers import SentenceTransformer, util
import re
import cv2
from collections import Counter
from collections import defaultdict
from concepts import (extract_concepts, get_remaining_text)
from search import search_signs
from video_player import play_videos


# ==========================================
# Load AI Model
# ==========================================

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


# ==========================================
# Load Signs Data
# ==========================================

with open("signs_template.json", "r", encoding="utf-8") as file:
    signs = json.load(file)
    print("Total signs:", len(signs))
duplicates = [
    name for name, count in Counter(signs.keys()).items()
    if count > 1
]
print("\nDuplicate signs:")
print(duplicates if duplicates else "No duplicate signs found!")

missing_videos = []
for sign_name, sign_data in signs.items():
    video_path = sign_data["video"]
    if not os.path.exists(video_path):
        missing_videos.append((sign_name, video_path))
print("\nVideo files check:")
print("----------------------")

if missing_videos:
    for sign_name, video_path in missing_videos:
        print("Missing:", sign_name, video_path)
else:
    print("All video files exist!")


# ==========================================
# Prepare Phrases and Sign Mapping
# ==========================================

all_phrases = []
phrase_to_sign = []
for sign_name, sign_data in signs.items():
    meaning = sign_data["meaning"].strip()
    if meaning:
        all_phrases.append(meaning)
        phrase_to_sign.append(sign_name)
    for phrase in sign_data["phrases"]:
        if phrase.strip():
            all_phrases.append(phrase)
            phrase_to_sign.append(sign_name)
print("Total phrases:", len(all_phrases))

phrase_signs = defaultdict(set)

for phrase, sign in zip(all_phrases, phrase_to_sign):
    phrase_signs[phrase.strip()].add(sign)

duplicates = {
    phrase: signs_list
    for phrase, signs_list in phrase_signs.items()
    if len(signs_list) > 1
}

print("\nPhrases linked to multiple signs:")
print("----------------------")

if duplicates:
    for phrase, signs_list in duplicates.items():
        print(phrase, ":", signs_list)
else:
    print("No conflicting phrases found!")


# ==========================================
# Convert Phrases into Embeddings
# ==========================================

phrase_embeddings = model.encode(
    all_phrases,
    show_progress_bar=True
)
print("Embeddings shape:", phrase_embeddings.shape)



# ==========================================
# Search All Concepts
# ==========================================
def search_all_concepts(user_sentence):
    found_videos = []
    parts = re.split(r'\s+و(?=أ)', user_sentence)

    for part in parts:

        print("\nSearching part:", part)
        concepts = extract_concepts(part)
        print("Extracted concepts:", concepts)
          

        # Search direct concepts
        for concept in concepts:
            sign_name = concept["sign"]

            print("\nSearching for:", concept["keyword"])

            if sign_name in signs:
                video_path = signs[sign_name]["video"]

                if os.path.exists(video_path):
                    print("Sign:", sign_name)
                    print("Video:", video_path)
                    if video_path not in found_videos:
                        found_videos.append(video_path)
                else:
                    print("Video file not found:", video_path)

        # Search remaining text
        remaining = get_remaining_text(part, concepts)

        if remaining:
            print("\nUsing Semantic Search...")
            print("Searching remaining text:", remaining)

            search_signs(
                remaining,
    model,
    phrase_embeddings,
    phrase_to_sign,
    all_phrases,
    signs,
    threshold=0.90,
    max_results=3,
    found_videos=found_videos)
            
    
    print("\nAll found videos:")
    print("----------------------")

    for video_path in found_videos:
        print(video_path)

    if found_videos:
        play_videos(found_videos)
    else:
        print("No videos available to play.")



# ==========================================
# Test Sentences
# ==========================================

# test_sentences = [
#     "بدي آكل شوكولاتة",
#     "أشعر بالجوع",
#     "أريد السفر بالطائرة",
#     "نفسي أتناول حلوى",
#     "بدي آكل شوكولاتة وأنا جوعانة",
#     "بدي آكل بيتزا وأنا جوعانة",
#     "بدي آكل تفاحة وأنا جوعانة",
#     "أشعر بالجوع وأريد السفر بالطائرة",
#     "أنا جوعانة وبدي أشرب مي",
#     "أريد أن أنام وأشرب ماء",
#     "أنا عطشانة وأريد السفر بالطائرة",
#     "بدي آكل تفاحة وأشرب مي",
#     "أنا جوعانة بدي آكل تفاحة",
# "أشعر بالعطش أريد شرب الماء",
# "أريد النوم أشعر بالتعب"
# ]


# #for sentence in test_sentences:

#     #print("\n======================")

#     print("User sentence:", sentence)

#     search_all_concepts(sentence)
#search_all_concepts("نفسي أتناول حلوى")
#search_all_concepts("بدي آكل بيتزا وأنا جوعانة")
search_all_concepts("بدي آكل شوكولاتة")

