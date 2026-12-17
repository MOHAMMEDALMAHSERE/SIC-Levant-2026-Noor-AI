import os
import json
import re

from sentence_transformers import SentenceTransformer
from concepts import extract_concepts, get_remaining_text
from search import search_signs
from video_player import play_videos




# ==========================================
# Load Signs Data
# ==========================================

with open("signs_template.json", "r", encoding="utf-8") as file:
    signs = json.load(file)

print("Total signs:", len(signs))

print("\nChecking incomplete signs:")
print("----------------------------")

for sign_name, sign_data in signs.items():

    missing_fields = []

    for field in ["canonical_name", "video", "meaning", "phrases"]:
        if not sign_data.get(field):
            missing_fields.append(field)

    if missing_fields:
        print(sign_name, "->", missing_fields)

# ==========================================
# Load AI Model
# ==========================================
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# ==========================================
# Prepare Phrases for Semantic Search
# ==========================================

all_phrases = []
phrase_to_sign = {}

for sign_name, sign_data in signs.items():

    meaning = sign_data.get("meaning", "")

    if meaning:
        all_phrases.append(meaning)
        phrase_to_sign[meaning] = sign_name

    for phrase in sign_data.get("phrases", []):

        if phrase:
            all_phrases.append(phrase)
            phrase_to_sign[phrase] = sign_name

print("Total phrases:", len(all_phrases))



# ==========================================
# Create Phrase Embeddings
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

        concepts = extract_concepts(part, signs)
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
                found_videos=found_videos
            )

    print("\nAll found videos:")
    print("----------------------")

    for video_path in found_videos:
        print(video_path)

    if found_videos:
        play_videos(found_videos)
    else:
        print("No videos available to play.")


# ==========================================
# test
# ==========================================

if __name__ == "__main__":
    search_all_concepts("أنا جائعة أريد تحضير وصفة طعام")
    #search_all_concepts("بدي آكل بيتزا وأنا جوعانة")
    #search_all_concepts("بدي اشرب مي")
    #search_all_concepts("أشعر بالعطش")
    #search_all_concepts("حلقي ناشف")
    #search_all_concepts("بدي آكل شوكولاتة")
    #search_all_concepts("أشعر بالجوع")
    #search_all_concepts("أنا عطشانة كثير")
    #search_all_concepts("نفسي أشرب")
    #search_all_concepts("محتاج أشرب ماء")
    #search_all_concepts("نفسي أشرب")
    #search_all_concepts("أشعر بالجوع")
