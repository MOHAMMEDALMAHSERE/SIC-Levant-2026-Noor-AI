import re
import unicodedata

def normalize_arabic(text):
    text=unicodedata.normalize('NFKC',text).casefold()
    text=re.sub(r'[\u064b-\u065f\u0670\u0640]', '', text)
    return re.sub(r'\s+', ' ', text.translate(str.maketrans('أإآٱى','ااااي'))).strip()

def extract_concepts(user_sentence, signs):
    text=normalize_arabic(user_sentence)
    candidates=[]
    for sign,data in signs.items():
        for phrase in set([sign,data.get('meaning','')]+data.get('phrases',[])):
            phrase=normalize_arabic(phrase)
            if not phrase: continue
            for m in re.finditer(r'(?<!\w)'+re.escape(phrase)+r'(?!\w)',text):
                candidates.append((m.start(),m.end(),sign,phrase))
    selected=[]
    for a,b,sign,phrase in sorted(candidates,key=lambda x:(-(x[1]-x[0]),x[0],x[2])):
        if not any(a<z['end'] and b>z['start'] for z in selected):
            # Ambiguous exact matches are not selected arbitrarily.
            if len({c[2] for c in candidates if c[:2]==(a,b)})>1: continue
            selected.append(dict(start=a,end=b,sign=sign,keyword=phrase))
    return sorted(selected,key=lambda x:x['start'])

def get_remaining_text(user_sentence, concepts):
    text=normalize_arabic(user_sentence)
    for c in reversed(concepts): text=text[:c['start']]+' '+text[c['end']:]
    return text.strip()
