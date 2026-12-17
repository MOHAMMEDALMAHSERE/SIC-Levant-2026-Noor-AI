
from sign_lookup import lookup_signs, signs, extract_missing_units
from concepts import extract_concepts, normalize_arabic


# Test 1: Full sentence
test_cases = [
    "بدي أشرب مي وآكل تفاحة",
    "أنا عطشان",
    "بدي أحضر قهوة",
    "أنا جوعانة وبدي أكل",
    "بدي أروح على المدرسة"
]

print("=" * 50)
print("Testing lookup_signs()")
print("=" * 50)

for text in test_cases:
    result = lookup_signs(text)
    print("Input:", text)
    print("Result:", result)
    print("-" * 50)


# Test 2: Missing units
print("\nTesting missing units")

test_text = "بدي أحضر قهوة"

concepts = extract_concepts(test_text, signs)
missing = extract_missing_units(test_text, concepts)

print("Input:", test_text)
print("Direct concepts:", [c["keyword"] for c in concepts])
print("Missing units:", missing)


# Test 3: Arabic normalization
print("\nTesting Arabic normalization")

words = ["آكل", "اكل", "أكل", "الاكل", "طعام"]

for word in words:
    print(word, "->", normalize_arabic(word))



