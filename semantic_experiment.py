
import re
from sign_lookup import (
    semantic_search,
    generate_candidate_phrases,
    normalize_arabic,
    select_semantic_units
)


# Arabic stop words: excluded from word-level search

RAW_STOP_WORDS = {
    "انا", "أنا", "بدي", "اريد", "أريد",
    "من", "في", "على", "الى", "إلى",
    "و", "يا", "هو", "هي", "هذا",
    "هذه", "كان", "مع", "الذي", "عبر"
}

STOP_WORDS = {
    normalize_arabic(word)
    for word in RAW_STOP_WORDS
}


def get_words(sentence):
    words = re.findall(r'[\w]+', sentence)

    return [
        word for word in words
        if normalize_arabic(word) not in STOP_WORDS
        and len(normalize_arabic(word)) > 1
    ]


def generate_candidate_phrases_v2(sentence, max_words=4):

    words = sentence.split()

    stop_words = {
        "بدي", "اريد", "انا", "و", "او",
        "على", "في", "من", "الى", "ان",
        "ال", "بال", "ل", "ما", "هل",
        "مع"
    }

    stop_words = {
        normalize_arabic(word)
        for word in stop_words
    }

    def is_content_word(word):

        token = normalize_arabic(word)

        # Remove punctuation at word boundaries
        token = re.sub(r'^\W+|\W+$', '', token)

        forms = {token}

        # Handle attached conjunction
        if token.startswith("و") and len(token) > 3:
            forms.add(token[1:])

        # Handle attached prepositions
        if token.startswith("بال") and len(token) > 4:
            forms.add(token[1:])

        if token.startswith("لل") and len(token) > 4:
            forms.add(token[2:])

        # Handle definite article for stop-word checking
        for form in list(forms):
            if form.startswith("ال") and len(form) > 4:
                forms.add(form[2:])

        return any(
            form not in stop_words and len(form) > 1
            for form in forms
        )

    candidates = []
    seen = set()

    for n in range(2, max_words + 1):

        for i in range(len(words) - n + 1):

            phrase_words = words[i:i+n]

            content_words = [
                word for word in phrase_words
                if is_content_word(word)
            ]

            if len(content_words) >= 2:

                phrase = " ".join(phrase_words)

                if phrase not in seen:
                    candidates.append(phrase)
                    seen.add(phrase)

    return candidates


def select_semantic_units_v2(
    sentence,
    threshold=0.75,
    min_margin=0.03,
    max_words=5
):
    words = sentence.split()

    candidates = generate_candidate_phrases_v2(
        sentence,
        max_words=max_words
    )

    accepted = []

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

                    accepted.append({
                        "phrase": phrase,
                        "sign_id": best["sign_id"],
                        "similarity": best["similarity"],
                        "start": start,
                        "end": start + len(phrase_words)
                    })

                    break

    accepted.sort(
        key=lambda x: x["similarity"],
        reverse=True
    )

    selected = []
    occupied = set()

    for candidate in accepted:

        positions = set(
            range(candidate["start"], candidate["end"])
        )

        if positions.isdisjoint(occupied):
            selected.append(candidate)
            occupied.update(positions)

    return selected

def search_candidates(candidates):
    best_results = {}

    for candidate in candidates:

        results = semantic_search(
            candidate,
            threshold=0.0,
            max_results=3
        )

        for result in results:
            sign_id = result["sign_id"]
            score = result["similarity"]

            if (
                sign_id not in best_results
                or score > best_results[sign_id]["similarity"]
            ):
                best_results[sign_id] = {
                    "sign_id": sign_id,
                    "similarity": score,
                    "matched_phrase": result["matched_phrase"],
                    "query_piece": candidate
                }

    return sorted(
        best_results.values(),
        key=lambda x: x["similarity"],
        reverse=True
    )[:5]


def compare_threshold_margin(sentence):

    configurations = [
        (0.70, 0.00),
        (0.75, 0.03),
        (0.80, 0.05),
        (0.85, 0.04)
    ]

    print("\n4. THRESHOLD + MARGIN EXPERIMENT")

    for threshold, margin in configurations:

        results = select_semantic_units_v2(
    sentence,
    threshold=threshold,
    min_margin=margin,
    max_words=5
)

        print(
            f"\nThreshold={threshold} | Margin={margin}"
        )

        if not results:
            print("No accepted semantic matches.")
            continue

        for result in results:
            print({
        "sign_id": result["sign_id"],
        "phrase": result["phrase"],
        "similarity": result["similarity"],
        "span": (result["start"], result["end"])
    })

def compare_search_methods(sentence):

    print("\n" + "=" * 65)
    print("INPUT:", sentence)
    print("=" * 65)

    # Method 1: Search using the complete sentence
    print("\n1. FULL SENTENCE SEARCH")
    sentence_results = search_candidates([sentence])

    for result in sentence_results:
        print(result)
    
    # Method 2: Search each word independently
    print("\n2. WORD-LEVEL SEARCH")

    words = get_words(sentence)
    print("Words:", words)

    word_results = search_candidates(words)

    for result in word_results:
        print(result)

    # Method 3: Search using generated phrases
    print("\n3. PHRASE-LEVEL SEARCH")

    phrases = generate_candidate_phrases(
        sentence,
        max_words=3
    )

    print("Candidate phrases:", phrases)
    phrase_results = search_candidates(phrases)
    print("\n4. IMPROVED PHRASE GENERATION")

    new_phrases = generate_candidate_phrases_v2(
        sentence,
        max_words=4
    )

    print("New candidates:", new_phrases)

    new_results = search_candidates(new_phrases)

    for result in new_results:
        print(result)
    for result in phrase_results:
        print(result)

    compare_threshold_margin(sentence)


def inspect_phrase_rankings(sentence):

    phrases = generate_candidate_phrases_v2(
        sentence,
        max_words=4
    )

    print("\n=== DETAILED PHRASE RANKINGS ===")

    for phrase in phrases:

        results = semantic_search(
            phrase,
            threshold=0.0,
            max_results=5
        )

        print(f"\nQuery phrase: {phrase}")

        for rank, result in enumerate(results, start=1):
            print(
                rank,
                result["sign_id"],
                result["similarity"],
                result["matched_phrase"]
            )


if __name__ == "__main__":
    inspect_phrase_rankings("أتحدث مع أمي عبر الهاتف")
    inspect_phrase_rankings("أريد تناول المثلجات")
    test_sentences = [
        "أشعر بالسعادة والفرح اليوم",
        "الطقس شديد الحرارة",
        "أحتاج إلى النوم الآن",
        "أريد تناول المثلجات",
        "أتحدث مع أمي عبر الهاتف",
        "هناك حريق في المنزل"


    ]

    for sentence in test_sentences:
        compare_search_methods(sentence)
