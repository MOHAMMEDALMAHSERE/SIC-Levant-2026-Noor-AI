import os
from sentence_transformers import util

#Semantic Search Function
# ==========================================

def search_signs(
    user_sentence,
    model,
    phrase_embeddings,
    phrase_to_sign,
    all_phrases,
    signs,
    threshold=0.70,
    max_results=5,
    found_videos=None
):
    # Convert user sentence into embedding
    user_embedding = model.encode(user_sentence)

    # Calculate similarity scores
    similarities = util.cos_sim(
        user_embedding,
        phrase_embeddings
    )

    # Get the best score for each unique sign
    best_signs = {}

    for index, score in enumerate(similarities[0]):
        phrase = all_phrases[index]
        sign_name = phrase_to_sign[phrase]
        score_value = score.item()

        if (
            sign_name not in best_signs
            or score_value > best_signs[sign_name]["score"]
        ):
            best_signs[sign_name] = {
                "score": score_value,
                "phrase": all_phrases[index]
            }

    # Sort signs by similarity
    sorted_signs = sorted(
        best_signs.items(),
        key=lambda item: item[1]["score"],
        reverse=True
    )
    # Show Top 5 results for analysis
    print("\nTop 5 Similarity Results:")
    print("----------------------")

    for sign_name, result in sorted_signs[:5]:
        print(
            "Sign:", sign_name,
            "| Phrase:", result["phrase"],
            "| Similarity:", round(result["score"], 3)
        )

    # Display matching signs
    print("\nMatching signs:")
    print("----------------------")

    found_match = False
    displayed_count = 0

    for sign_name, result in sorted_signs:

        if result["score"] >= threshold and displayed_count < max_results:
            video_path = signs[sign_name]["video"]

            if os.path.exists(video_path):
                found_match = True
                displayed_count += 1

                if found_videos is not None and video_path not in found_videos:
                    found_videos.append(video_path)

                print("Sign:", sign_name)
                print("Phrase:", result["phrase"])
                print("Similarity:", round(result["score"], 3))
                print("Video:", video_path)
                print("----------------------")

            else:
                print("Video not found:", video_path)

    if not found_match:
        print("No matching sign videos found.")
