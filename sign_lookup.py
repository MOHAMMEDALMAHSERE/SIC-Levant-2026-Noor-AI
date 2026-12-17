import json
import re
import sqlite3
from pathlib import Path
from sentence_transformers import SentenceTransformer, util
from concepts import extract_concepts

# Get the project directory
BASE_DIR = Path(__file__).parent

# Load Sign Dictionary
with open(BASE_DIR / "signs_template.json", "r", encoding="utf-8") as file:
    signs = json.load(file)


PROJECT_DIR = Path(__file__).resolve().parent
DB_PATH = PROJECT_DIR / "signs.db"


def get_video_paths(sign_ids):
    """Resolve video files using relative paths stored in signs.db."""
    video_paths = []
    missing_videos = []

    if not DB_PATH.is_file():
        raise FileNotFoundError(
            f"SQLite database not found: {DB_PATH}. "
            "Run build_signs_db.py first."
        )

    with sqlite3.connect(DB_PATH) as connection:
        for sign_id in sign_ids:
            row = connection.execute(
                "SELECT video_path FROM signs WHERE sign_id = ?",
                (sign_id,)
            ).fetchone()

            if row is None or not row[0]:
                missing_videos.append(sign_id)
                continue

            # The database stores a project-relative path, e.g. videos/water.mp4.
            video_path = (PROJECT_DIR / row[0]).resolve()

            if video_path.is_file():
                video_paths.append({
                    "sign_id": sign_id,
                    "video_path": str(video_path)
                })
            else:
                missing_videos.append(sign_id)

    return video_paths, missing_videos


# Load AI Model
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# Prepare phrases for semantic search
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

# Create embeddings
phrase_embeddings = model.encode(all_phrases, show_progress_bar=True)

def normalize_arabic(text):
    text = text.replace("أ", "ا")
    text = text.replace("إ", "ا")
    text = text.replace("آ", "ا")
    text = text.replace("ى", "ي")
    # Remove Arabic diacritics and tatweel
    text = re.sub(r"[\u064B-\u065F\u0670ـ]", "", text)
    return text

def extract_direct_signs(text):
    concepts = extract_concepts(text, signs)
    sign_ids = []
    for concept in concepts:
        sign_name = concept["sign"]
        if sign_name not in sign_ids:
            sign_ids.append(sign_name)
    return sign_ids

def semantic_search(text, threshold=0.75, max_results=3):
    # Convert user text into embedding
    query_embedding = model.encode(text)
    # Calculate similarity with all stored phrase embeddings
    similarities = util.cos_sim(
        query_embedding,
        phrase_embeddings
    )[0]
    # Keep the best score for each sign
    best_signs = {}
    for index, score in enumerate(similarities):
        phrase = all_phrases[index]
        sign_id = phrase_to_sign[phrase]
        score_value = score.item()

        if (
            sign_id not in best_signs
            or score_value > best_signs[sign_id]["score"]
        ):

            best_signs[sign_id] = {
                "score": score_value,
                "matched_phrase": phrase
            }

    # Sort results by similarity score
    sorted_signs = sorted(
        best_signs.items(),
        key=lambda item: item[1]["score"],
        reverse=True
    )

    # Filter results using threshold
    results = []

    for sign_id, data in sorted_signs:

        if data["score"] >= threshold:

            results.append({
                "sign_id": sign_id,
                "matched_phrase": data["matched_phrase"],
                "similarity": round(data["score"], 3)
            })

        if len(results) >= max_results:
            break

    return results

def generate_candidate_phrases(sentence, max_words=3):
    words = sentence.split()
    stop_words = {
        "بدي", "اريد", "انا", "و", "او",
        "على", "في", "من", "الى", "ان",
        "ال", "بال", "ل", "ما", "هل"
    }
    stop_words = {
    normalize_arabic(word)
    for word in stop_words
}
    candidates = []

    for n in range(2, max_words + 1):

        for i in range(len(words) - n + 1):

            phrase_words = words[i:i+n]

            content_words = [
            word for word in phrase_words
            if normalize_arabic(word) not in stop_words]

            # Require at least two meaningful words
            if len(content_words) >= 2:

                phrase = " ".join(phrase_words)
                candidates.append(phrase)

    return candidates

def select_semantic_units(
    sentence,
    threshold=0.80,
    min_margin=0.05
):

    words = sentence.split()
    candidates = generate_candidate_phrases(sentence)

    accepted_candidates = []

    for phrase in candidates:

        results = semantic_search(
            phrase,
            threshold=0.0,
            max_results=2
        )

        if len(results) < 2:
            continue

        best = results[0]
        second = results[1]

        margin = best["similarity"] - second["similarity"]

        if (
            best["similarity"] >= threshold
            and margin >= min_margin
        ):

            phrase_words = phrase.split()

            for start in range(
                len(words) - len(phrase_words) + 1
            ):

                if words[start:start + len(phrase_words)] == phrase_words:

                    accepted_candidates.append({
                        "phrase": phrase,
                        "sign_id": best["sign_id"],
                        "similarity": best["similarity"],
                        "start": start,
                        "end": start + len(phrase_words)
                    })

                    break

    # Sort by highest similarity
    accepted_candidates.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    # Select non-overlapping phrases
    selected = []
    occupied_positions = set()

    for candidate in accepted_candidates:

        positions = set(
            range(candidate["start"], candidate["end"])
        )

        if positions.isdisjoint(occupied_positions):

            selected.append(candidate)
            occupied_positions.update(positions)

    return selected

def extract_missing_units(text, concepts, semantic_units=None):
    # 1. Normalize input
    normalized_text = normalize_arabic(text)
    # 2. Remove punctuation
    normalized_text = re.sub(
        r'[؟?!.,،؛:]',
        ' ',
        normalized_text
    )
    normalized_text = re.sub(
        r'(?<!\w)و(?=\w)',
        '',
        normalized_text
    )
    # 3. Remove direct concepts
    sorted_concepts = sorted(
        concepts,
        key=lambda item: len(item["keyword"]),
        reverse=True
    )
    for concept in sorted_concepts:

        keyword = normalize_arabic(
            concept["keyword"].strip()
        )
        if not keyword:
            continue

        if keyword.startswith("ال") and len(keyword) > 2:
            base_keyword = keyword[2:]
        else:
            base_keyword = keyword
        word_variants = {
            keyword,
            base_keyword,
            "ال" + base_keyword,
            "ب" + base_keyword,
            "بال" + base_keyword,
            "ل" + base_keyword,
            "لل" + base_keyword
        }
        sorted_variants = sorted(
            word_variants,
            key=len,
            reverse=True
        )
        keyword_pattern = (
            r'(?:'
            + '|'.join(
                re.escape(word)
                for word in sorted_variants
            )
            + r')'
        )
        pattern = (
            r'(?<!\w)'
            + keyword_pattern
            + r'(?!\w)'
        )
        normalized_text = re.sub(
            pattern,
            ' ',
            normalized_text,
            count=1
        )

    # 4. Remove semantic phrases
    if semantic_units:

        for unit in semantic_units:

            phrase = normalize_arabic(
                unit["phrase"].strip()
            )

            if not phrase:
                continue

            phrase_pattern = (
                r'(?<!\w)'
                + r'\s+'.join(
                    re.escape(word)
                    for word in phrase.split()
                )
                + r'(?!\w)'
            )

            normalized_text = re.sub(
                phrase_pattern,
                ' ',
                normalized_text,
                count=1
            )

    # 5. Split remaining text
    words = normalized_text.split()
    # 6. Stop words
    stop_words = {
        "بدي", "اريد", "انا", "و", "او",
        "على", "في", "من", "الى", "ان",
        "ال", "بال", "ل", "ما", "هل"
    }
    stop_words = {
        normalize_arabic(word)
        for word in stop_words
    }
    # 7. Extract missing units
    missing_units = []
    for word in words:
        word = word.strip()
        if word.startswith("و") and len(word) > 1:
            word = word[1:]
        if word and word not in stop_words:
            if word not in missing_units:
                missing_units.append(word)

    return missing_units

def lookup_signs(text):
    # Step 1: Extract direct concepts
    concepts = extract_concepts(text, signs)
    direct_signs = extract_direct_signs(text)
    # Step 2: Semantic matching
    semantic_units = select_semantic_units(text)
    # Step 3: Extract semantic Sign IDs
    semantic_signs = [
        unit["sign_id"]
        for unit in semantic_units
    ]

    # Step 4: Identify unsupported text units
    missing_units = extract_missing_units(
        text,
        concepts,
        semantic_units
    )

    # Step 5: Merge direct and semantic results
    sign_ids = direct_signs.copy()

    for sign_id in semantic_signs:

        if sign_id not in sign_ids:
            sign_ids.append(sign_id)

    # Step 6: Determine status
    if sign_ids and not missing_units:
        status = "success"

    elif sign_ids and missing_units:
        status = "partial"

    else:
        status = "not_found"

    # Step 7: Return structured response
    video_paths, missing_videos = get_video_paths(sign_ids)
    return {
    "status": status,
    "sign_ids": sign_ids,
    "video_paths": video_paths,
    "missing_units": missing_units,
    "missing_videos": missing_videos
}


if __name__ == "__main__":

    test_sentences = [
        "بدي أشرب مي وآكل تفاحة",
        "أنا عطشان",
        "أنا جوعانة وبدي أكل",
        "بدي أروح على المدرسة",
        "أريد السفر بالطائرة",
        "أحتاج حجز رحلة جوية",
        "بدي أشرب مي وأحتاج حجز رحلة جوية"
    ]

    for sentence in test_sentences:
        result = lookup_signs(sentence)
        print("Input:", sentence)
        print("Status:", result["status"])
        print("Sign IDs:", result["sign_ids"])
        print("Missing Units:", result["missing_units"])
        print("-" * 50)

    print("\n=== VIDEO PATH TEST ===")
    test_signs = ["drink2", "water", "apple"]
    video_paths, missing_videos = get_video_paths(test_signs)

    print("Video paths:")
    for video in video_paths:
        print(video)

    print("Missing videos:", missing_videos)
    print("\n=== FULL SYSTEM TEST ===")

    result = lookup_signs("بدي أشرب مي وآكل تفاحة")
    print("Status:", result["status"])
    print("Sign IDs:", result["sign_ids"])
    print("Video Paths:")

    for video in result["video_paths"]:
        print(video["sign_id"], ":", video["video_path"])

    print("Missing videos:", result["missing_videos"])
