# Known limitations (v1.0)

- **Not translation.** Keyword + embedding retrieval of isolated sign clips, in sentence order. No sign-language grammar.
- **Arabic input only.** English is not supported (1 of 6 English checks matched, by accident of the multilingual model).
- **Evaluation is small and provisional:** 40 owner cases (labels marked provisional, also used to set thresholds) + 60 functional checks.
  v1.0 = 12 Dec verified patch: P 0.862, R 0.806, F1 0.833, exact match 0.650; functional 42/53. Not a held-out benchmark.
- **Owner decisions still open (Eman):**
  - E3 function words as exact keywords: من→who, لي→mine, اه→yes, هو→he+it-fs, بعد/قبل/كل/ذلك/لو. Example: «رجعت من المدرسة» → *who*.
    Proposal: keep only unambiguous forms (مين، ملكي…). Not changed automatically.
  - E7 phrases owned by two signs (الكل, هو, السحاب, يسقط); E8 بكره listed under *hate* (Levantine "tomorrow"); ة/ه variants (قطه).
  - E9 duplicate clips (phone = callonphone, he = she); E10 `feef` has no meaning; E11 signs.db vs signs_template.json differ for 2 signs.
  - E12 semantic layer is weak (owner set: P 0.43 / R 0.30) and never runs on single words.
- **Sign language / media provenance not documented** (E17): which sign language the 203 clips show, their source and licence. Must be
  confirmed before public redistribution of the videos.
- Model `paraphrase-multilingual-MiniLM-L12-v2` (~470 MB) is downloaded on first start unless pre-cached; ~0.7 GB RAM per process; CPU only.
