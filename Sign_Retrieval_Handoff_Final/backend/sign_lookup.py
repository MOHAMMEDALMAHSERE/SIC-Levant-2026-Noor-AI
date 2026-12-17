import json
import re
import sqlite3
from pathlib import Path
from sentence_transformers import SentenceTransformer, util
if __package__:
    from .concepts import extract_concepts
else:  # Supports running the backend files as top-level modules.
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
        
    "بدي", "اريد", "و", "او",
    "على", "في", "من", "الى", "ان",
    "ال", "بال", "ل", "ما","عن", "هل",
    "عبر"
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
    "matched_text": phrase,
    "sign_id": best["sign_id"],
    "meaning": signs.get(best["sign_id"], {}).get("meaning", ""),
    "similarity": best["similarity"],
    "match_type": "semantic",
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


def build_phrase_analysis(
    text,
    exact_concepts,
    semantic_units,
    video_paths,
    missing_videos
):
    """Analyze recognized phrases, words, and video availability."""

    # Keep the same word positions used by select_semantic_units()
    tokens = list(re.finditer(r"\S+", text))

    available_video_ids = {
        item["sign_id"] for item in video_paths
    }

    phrases = []
    exact_ranges = []

    # 1. Exact matching results
    for concept in exact_concepts:
        start = concept["start_char"]
        end = concept["end_char"]
        sign_id = concept["sign"]

        phrase = {
            "phrase": concept["keyword"],
            "matched_text": concept["matched_text"],
            "meaning": concept["meaning"],
            "sign_id": sign_id,
            "match_type": "exact",
            "similarity": None,
            "video_available": sign_id in available_video_ids,
            "start_char": start,
            "end_char": end
        }

        phrases.append(phrase)
        exact_ranges.append((start, end))

    # 2. Semantic matching results
    for unit in semantic_units:
        start_word = unit["start"]
        end_word = unit["end"]

        if start_word < 0 or end_word > len(tokens):
            continue

        if start_word >= end_word:
            continue

        start_char = tokens[start_word].start()
        end_char = tokens[end_word - 1].end()

        # Do not count semantic results overlapping exact results
        overlaps_exact = any(
            start_char < exact_end and end_char > exact_start
            for exact_start, exact_end in exact_ranges
        )

        if overlaps_exact:
            continue

        sign_id = unit["sign_id"]

        phrases.append({
            "phrase": unit["phrase"],
            "matched_text": text[start_char:end_char].strip(
                " \t\n؟?!.,،؛:"
            ),
            "meaning": unit["meaning"],
            "sign_id": sign_id,
            "matched_dictionary_phrase": unit.get(
                "matched_phrase"
            ),
            "match_type": "semantic",
            "similarity": unit["similarity"],
            "video_available": sign_id in available_video_ids,
            "start_char": start_char,
            "end_char": end_char
        })

    # 3. Sort phrases according to their positions
    phrases.sort(key=lambda item: item["start_char"])

    # 4. Stop words: do not count them as unsupported concepts
    stop_words = {
        normalize_arabic(word)
        for word in {
            "بدي", "اريد", "انا", "و", "او",
            "على", "في", "من", "الى", "ان",
            "ال", "بال", "ل", "ما", "هل",
            "عبر", "نفسي"
        }
    }

    word_analysis = []

    # 5. Classify every input word
    for token in tokens:
        raw_word = token.group()

        word = re.sub(
            r"^[^\w]+|[^\w]+$",
            "",
            raw_word
        )

        if not word:
            continue

        normalized_word = normalize_arabic(word)

        stop_word_candidate = normalized_word

        if (
            normalized_word.startswith("و")
            and normalized_word[1:] in stop_words
        ):
            stop_word_candidate = normalized_word[1:]

        is_stop_word = stop_word_candidate in stop_words

        matched_phrases = [
            phrase for phrase in phrases
            if (
                token.start() < phrase["end_char"]
                and token.end() > phrase["start_char"]
            )
        ]

        if is_stop_word:
            status = "ignored"
        elif matched_phrases:
            has_video = any(
                phrase["video_available"]
                for phrase in matched_phrases
            )

            status = (
                "recognized_with_video"
                if has_video
                else "recognized_without_video"
            )
        else:
            status = "unrecognized"

        word_analysis.append({
            "word": word,
            "status": status,
            "matched_sign_ids": list(dict.fromkeys(
                phrase["sign_id"]
                for phrase in matched_phrases
            ))
        })

    # 6. Calculate word-level statistics
    recognized_with_video = [
        item["word"] for item in word_analysis
        if item["status"] == "recognized_with_video"
    ]

    recognized_without_video = [
        item["word"] for item in word_analysis
        if item["status"] == "recognized_without_video"
    ]

    unrecognized_words = [
        item["word"] for item in word_analysis
        if item["status"] == "unrecognized"
    ]

    ignored_words = [
        item["word"] for item in word_analysis
        if item["status"] == "ignored"
    ]

    recognized_words = (
        recognized_with_video + recognized_without_video
    )

    total_words = len(word_analysis)
    content_words = total_words - len(ignored_words)

    recognition_coverage = (
        round(len(recognized_words) / content_words * 100, 1)
        if content_words else 0
    )

    video_coverage = (
        round(len(recognized_with_video) / content_words * 100, 1)
        if content_words else 0
    )

    # 7. Count distinct signs with available or missing videos
    recognized_sign_ids = list(dict.fromkeys(
        phrase["sign_id"] for phrase in phrases
    ))

    available_sign_ids = [
        sign_id for sign_id in recognized_sign_ids
        if sign_id in available_video_ids
    ]

    missing_sign_ids = [
        sign_id for sign_id in recognized_sign_ids
        if sign_id not in available_video_ids
    ]

    return {
        "total_words": total_words,
        "content_words_count": content_words,

        "recognized_words_count": len(recognized_words),
        "recognized_words_with_video_count": len(
            recognized_with_video
        ),
        "recognized_words_without_video_count": len(
            recognized_without_video
        ),
        "unrecognized_words_count": len(unrecognized_words),
        "ignored_words_count": len(ignored_words),

        "recognized_phrases_count": len(phrases),
        "available_videos_count": len(available_sign_ids),
        "missing_videos_count": len(missing_sign_ids),

        "recognition_coverage_percent": recognition_coverage,
        "video_coverage_percent": video_coverage,

        "recognized_words": recognized_words,
        "recognized_words_with_video": recognized_with_video,
        "recognized_words_without_video": recognized_without_video,
        "unrecognized_words": unrecognized_words,
        "ignored_words": ignored_words,

        "recognized_phrases": phrases,
        "word_analysis": word_analysis,
        "missing_video_sign_ids": missing_sign_ids
    }


def lookup_signs(text):
    # Step 1: Exact Matching
    concepts = extract_concepts(text, signs)

    direct_signs = list(dict.fromkeys(
        concept["sign"] for concept in concepts
    ))

    # Step 2: Semantic Search
    semantic_units = select_semantic_units(text)

    semantic_signs = [
        unit["sign_id"]
        for unit in semantic_units
    ]

    # Step 3: Identify unrecognized text
    missing_units = extract_missing_units(
        text,
        concepts,
        semantic_units
    )

    # Step 4: Merge Exact and Semantic results
    sign_ids = direct_signs.copy()

    for sign_id in semantic_signs:
        if sign_id not in sign_ids:
            sign_ids.append(sign_id)

    # Step 5: Determine overall status
    if sign_ids and not missing_units:
        status = "success"
    elif sign_ids and missing_units:
        status = "partial"
    else:
        status = "not_found"

    # Step 6: Retrieve available videos
    video_paths, missing_videos = get_video_paths(sign_ids)

    # Step 7: Build sentence analysis
    analysis = build_phrase_analysis(
        text,
        concepts,
        semantic_units,
        video_paths,
        missing_videos
    )

    # Step 8: Return complete result
    return {
        "status": status,
        "sign_ids": sign_ids,
        "video_paths": video_paths,
        "missing_units": missing_units,
        "missing_videos": missing_videos,
        "analysis": analysis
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
