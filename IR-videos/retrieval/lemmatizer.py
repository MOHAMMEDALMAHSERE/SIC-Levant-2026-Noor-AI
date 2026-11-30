"""Optional English POS-aware lemmatization; Arabic follows existing retrieval."""
import re
import threading
import warnings
from retrieval.fast_index import normalize

ENGLISH_WORD = re.compile(r'[a-z]+', re.IGNORECASE | re.ASCII)

class EnglishLemmatizer:
    def __init__(self):
        self.pipeline = None
        self.failed = False
        self.lock = threading.RLock()

    def analyze(self, text):
        """Return normalized word index -> lemma, using contiguous English context."""
        spans = list(re.finditer(r'\S+', text))
        with self.lock:
            if self.failed:
                return {}
            if self.pipeline is None:
                try:
                    import spacy
                    self.pipeline = spacy.load('en_core_web_sm', disable=['parser', 'ner'])
                except (ImportError, OSError) as exc:
                    self.failed = True
                    warnings.warn(f'English lemmatizer unavailable ({exc}); using existing semantic fallback.')
                    return {}
            result = {}
            i = 0
            while i < len(spans):
                if not ENGLISH_WORD.fullmatch(spans[i].group()):
                    i += 1
                    continue
                j = i + 1
                while j < len(spans) and ENGLISH_WORD.fullmatch(spans[j].group()):
                    j += 1
                start = spans[i].start()
                offsets = {(spans[k].start()-start, spans[k].end()-start): k for k in range(i,j)}
                for token in self.pipeline(text[start:spans[j-1].end()]):
                    k = offsets.get((token.idx, token.idx+len(token.text)))
                    lemma = normalize(token.lemma_)
                    if k is not None and ENGLISH_WORD.fullmatch(lemma) and lemma != spans[k].group():
                        result[k] = lemma
                i = j
            return result

if __name__ == '__main__':
    lemmatizer = EnglishLemmatizer()
    for text in ['the children are drinking water', 'she went to school', 'books cars apples']:
        print(text, lemmatizer.analyze(text))
    if lemmatizer.failed:
        raise SystemExit('Install spaCy and en_core_web_sm before running again.')
