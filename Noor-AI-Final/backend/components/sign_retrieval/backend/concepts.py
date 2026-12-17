import re
from functools import lru_cache

# PATCH: ~900 keyword patterns per query exceed re's internal cache (512); compile each pattern once.
_compile = lru_cache(maxsize=None)(re.compile)


_DROP = re.compile(r"[\u064B-\u065F\u0670\u0640]")  # diacritics, superscript alef, tatweel
_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي"})


def normalize_arabic(text):
    """Same rules as sign_lookup.normalize_arabic (PATCH: was hamza-only)."""
    return _DROP.sub("", text).translate(_MAP)


def _normalize_with_index(text):
    """Normalized text + index of each kept char in the original (keeps start/end offsets correct)."""
    out, idx = [], []
    for i, ch in enumerate(text):
        if _DROP.match(ch):
            continue
        out.append(ch.translate(_MAP))
        idx.append(i)
    idx.append(len(text))
    return "".join(out), idx


def extract_concepts(user_sentence, signs):
    matches = []

    normalized_sentence, index_map = _normalize_with_index(user_sentence)

    for sign_name, sign_data in signs.items():

        keywords = (
            [sign_data.get("meaning", "")]
            + sign_data.get("phrases", [])
        )

        found_keywords = []

        for keyword in keywords:
            if not keyword:
                continue

            normalized_keyword = normalize_arabic(keyword)

            # Allow the conjunction "و" before a keyword
            # PATCH: also accept the clitic prefixes ب/ل/ك/ف and the article ال/لل (e.g. الماء, بالسيارة, للبيت)
            # single-letter prefixes only on keywords of 4+ letters, so that e.g. فقط / باب / فرح do not match قط / اب / رح
            if normalized_keyword.startswith("ال"):
                prefix = r'(?:و)?(?:[بلكف])?'
            elif len(normalized_keyword) >= 4:
                prefix = r'(?:و)?(?:[بلكف])?(?:ال|لل)?'
            else:
                prefix = r'(?:و)?(?:بال|ال|لل|كال|فال)?'
            pattern = (
                r'(?<![\u0621-\u064A])'
                + prefix +
                r'(' + re.escape(normalized_keyword) + r')'
                r'(?![\u0621-\u064A])'
            )

            match = _compile(pattern).search(normalized_sentence)

            if match:
                found_keywords.append(
                    (keyword, match.start(1))
                )

        if found_keywords:
            # Choose the longest matching keyword
            best_keyword, position = max(
                found_keywords,
                key=lambda item: len(normalize_arabic(item[0]))
            )

            matches.append(
                (position, best_keyword, sign_name)
            )

    # Remove overlapping shorter matches
    filtered_matches = []

    for match in matches:
        position, keyword, sign_name = match

        end_position = position + len(normalize_arabic(keyword))

        is_overlapping = False

        for other in matches:
            other_position, other_keyword, other_sign = other

            other_end = (
                other_position + len(normalize_arabic(other_keyword))
            )

            if (
                len(normalize_arabic(other_keyword))
                > len(normalize_arabic(keyword))
                and other_position <= position
                and other_end >= end_position
            ):
                is_overlapping = True
                break

        if not is_overlapping:
            filtered_matches.append(match)

    filtered_matches.sort(key=lambda item: item[0])

    results = []
    for position, keyword, sign_name in filtered_matches:
        start = index_map[position]
        end = index_map[position + len(normalize_arabic(keyword))]
        results.append({
            "keyword": keyword,
            "sign": sign_name,
            "meaning": signs.get(sign_name, {}).get("meaning", ""),
            "matched_text": user_sentence[start:end],
            "start_char": start,
            "end_char": end,
            "match_type": "exact"
        })
    return results



def get_remaining_text(user_sentence, concepts):
    remaining_text = normalize_arabic(user_sentence)

    for concept in concepts:
        keyword = normalize_arabic(concept["keyword"])

        remaining_text = remaining_text.replace(
            keyword, "", 1
        )
    remaining_text = remove_stop_words(remaining_text)
    print("Remaining text after stop words:", remaining_text)
    return remaining_text.strip()


# ==========================================
# Remove Stop Words
# ==========================================
def remove_stop_words(text):
    stop_words = [
    "بدي", "اريد", "أريد", "أنا",
    "و", "وانا", "وأنا", "أن", "ان",
    "وبدي", "واريد", "وأريد", "بال", "ال",
    "نفسي"
]
    
    words = text.split()

    filtered_words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(filtered_words)





