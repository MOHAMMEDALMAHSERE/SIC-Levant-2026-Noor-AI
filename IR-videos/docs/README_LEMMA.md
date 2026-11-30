# English Lemmatization update

This replaces the earlier Arabic-only patch, if installed. It preserves the original Arabic exact + semantic behavior and adds English POS-aware lemmatization before semantic matching. No database, video paths, frontend or API changes. `--exact-only` intentionally bypasses both NLP fallbacks.

From the project root, extract the ZIP over the project, then run:

```powershell
python -m pip install spacy
python -m spacy download en_core_web_sm
python -X utf8 -m retrieval.lemmatizer
python -m unittest testing.test_fast testing.test_lemma -v
python -X utf8 fast_cli.py --warmup
```

Try `books`, `drinking`, `children`, `went`, `كتاب books`, and `ice cream`. A unique available dictionary match may return `method: lemma`; exact matches still take precedence. No new aliases or glosses are invented. English NLP uses normalized contiguous English word spans for context. Missing dependency/model produces a warning and preserves semantic fallback. Real language-model outputs require the local model download and verification; unit tests mock the lemmatizer/model outputs and do not establish accuracy. No automatic stop-word removal.
