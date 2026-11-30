"""In-memory exact index; lazy, persistent multilingual semantic fallback."""
import hashlib, json, sqlite3, threading, copy, time
from retrieval.lemmatizer import EnglishLemmatizer, ENGLISH_WORD
from functools import lru_cache
from pathlib import Path
from contextlib import closing
from tempfile import NamedTemporaryFile
from retrieval.fast_index import ROOT, DB, normalize

MODEL='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'

class Retriever:
    def __init__(self, root=ROOT, db=None, semantic=True, threshold=.85, margin=.04):
        self.root=Path(root).resolve(); self.db=Path(db) if db is not None else self.root/'storage'/'fast_data'/'signs.db'; self.semantic=semantic
        self.lemmatizer=EnglishLemmatizer() if semantic else None
        self.threshold=threshold; self.margin=margin; self.model=None; self.matrix=None; self.lock=threading.RLock()
        if not self.db.is_file(): raise FileNotFoundError('Run python -m retrieval.fast_index first')
        self.videos={}; self.aliases={}
        with closing(sqlite3.connect(self.db)) as c:
            for g,p in c.execute('SELECT gloss,path FROM videos ORDER BY gloss,priority'):
                self.videos.setdefault(g,[]).append(p)
            for a,g in c.execute('SELECT phrase,gloss FROM aliases ORDER BY phrase,gloss'):
                self.aliases.setdefault(a,[]).append(g)
            self.video_dir=c.execute("SELECT value FROM settings WHERE key='video_dir'").fetchone()[0]
        self.max_words=max(map(lambda x:len(x.split()),self.aliases),default=1)
        self.phrases=list(self.aliases); self._cached=lru_cache(maxsize=2048)(self._lookup)
    def warmup(self):
        if not self.semantic: return
        with self.lock:
            if self.model is not None: return
            import numpy as np
            from sentence_transformers import SentenceTransformer
            key=hashlib.sha256(json.dumps([MODEL,self.phrases],ensure_ascii=False).encode()).hexdigest()[:24]
            path=self.db.parent/f'embeddings_{key}.npy'
            model=SentenceTransformer(MODEL)
            matrix=None
            if path.exists():
                try:
                    m=np.load(path,allow_pickle=False)
                    if m.shape==(len(self.phrases),model.get_embedding_dimension()) and np.isfinite(m).all(): matrix=m
                except (ValueError,OSError): pass
            if matrix is None:
                matrix=model.encode(self.phrases,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
                with NamedTemporaryFile(dir=path.parent,suffix='.npy',delete=False) as f:
                    tmp=Path(f.name)
                try:
                    np.save(tmp,matrix,allow_pickle=False); tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
            self.matrix=matrix; self.model=model
    def semantic_match(self, token):
        self.warmup()
        with self.lock:
            vector=self.model.encode([token],normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)[0]
            scores=self.matrix @ vector
        best={}
        for phrase,score in zip(self.phrases,scores):
            for g in self.aliases[phrase]: best[g]=max(best.get(g,-1),float(score))
        ranked=sorted(best.items(),key=lambda x:(-x[1],x[0]))
        if not ranked: return None
        g,s=ranked[0]; second=ranked[1][1] if len(ranked)>1 else -1
        return (g,s) if s>=self.threshold and s-second>=self.margin else None
    def _lookup(self, text):
        words=text.split(); i=0; items=[]; missing=[]; lemmas=None
        def item(g,source,method,score=None):
            paths=self.videos[g]; items.append(dict(gloss=g,source_text=source,method=method,score=score,video=paths[0],alternatives=paths[1:]))
        while i<len(words):
            matched=False
            for n in range(min(self.max_words,len(words)-i),0,-1):
                phrase=' '.join(words[i:i+n]); gs=self.aliases.get(phrase,[])
                if gs:
                    if len(gs)==1: item(gs[0],phrase,'exact')
                    else: missing.append(phrase)
                    i+=n; matched=True; break
            if matched: continue
            word=words[i]
            if self.lemmatizer is not None and ENGLISH_WORD.fullmatch(word):
                if lemmas is None: lemmas=self.lemmatizer.analyze(text)
                lemma=lemmas.get(i)
                gs=self.aliases.get(lemma,[]) if lemma else []
                if len(gs)==1:
                    item(gs[0],word,'lemma'); i+=1; continue
            hit=self.semantic_match(word) if self.semantic else None
            if hit: item(hit[0],word,'semantic',hit[1])
            else: missing.append(word)
            i+=1
        return dict(status='complete' if items and not missing else 'partial' if items else 'unsupported',normalized_text=text,items=items,missing_units=missing,sign_language_id='asl')
    def lookup(self,text):
        t=time.perf_counter(); result=copy.deepcopy(self._cached(normalize(text)))
        result['retrieval_ms']=round((time.perf_counter()-t)*1000,3); return result
    def clear_cache(self): self._cached.cache_clear()
