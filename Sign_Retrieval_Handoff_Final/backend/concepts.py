import re


def normalize_arabic(text):
    text = text.replace("أ", "ا")
    text = text.replace("إ", "ا")
    text = text.replace("آ", "ا")
    return text


def extract_concepts(user_sentence, signs):
    matches = []

    normalized_sentence = normalize_arabic(user_sentence)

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
            pattern = (
                r'(?<![\u0621-\u064A])'
                r'(?:و)?'
                r'(' + re.escape(normalized_keyword) + r')'
                r'(?![\u0621-\u064A])'
            )

            match = re.search(pattern, normalized_sentence)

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

    return [
        {
            "keyword": keyword,
        "sign": sign_name,
        "meaning": signs.get(sign_name, {}).get("meaning", ""),
        "matched_text": user_sentence[
            position:position + len(normalize_arabic(keyword))
        ],
        "start_char": position,
        "end_char": position + len(normalize_arabic(keyword)),
        "match_type": "exact"
    }
    for position, keyword, sign_name in filtered_matches
    ]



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





