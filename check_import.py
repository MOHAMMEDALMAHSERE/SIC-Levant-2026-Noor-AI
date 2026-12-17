from sign_lookup import lookup_signs

print("Import successful!")

result = lookup_signs("أنا عطشان")

print("Result:", result)

sentence = "بدي أشرب مي وأحتاج حجز رحلة جوية"

result = lookup_signs(sentence)

print("Input:", sentence)
print("Status:", result["status"])
print("Sign IDs:", result["sign_ids"])
print("Missing Units:", result["missing_units"])