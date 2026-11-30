"""Build portable SQLite index from local WLASL video IDs and lexicon."""
import argparse, json, re, sqlite3, unicodedata
from pathlib import Path
from contextlib import closing

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / 'storage' / 'fast_data' / 'signs.db'

def normalize(text):
    text = unicodedata.normalize('NFKC', text).casefold().replace('ـ', '')
    text = ''.join(c for c in text if not unicodedata.category(c).startswith('M'))
    text = text.translate(str.maketrans('أإآٱى', 'ااااي'))
    return ' '.join(re.findall(r'[^\W_]+', text, re.UNICODE))

def build(root=ROOT, db=None, videos='storage/videos'):
    root = Path(root).resolve(); db = Path(db or root/'storage'/'fast_data'/'signs.db')
    video_root = (root/videos).resolve()
    if not video_root.is_relative_to(root): raise ValueError('Video directory must be inside project')
    if not video_root.is_dir(): raise FileNotFoundError(video_root)
    metadata = json.loads((root/'data'/'WLASL_v0.3.json').read_text(encoding='utf-8-sig'))
    available = {}
    for p in sorted(video_root.rglob('*')):
        if p.is_file() and p.suffix.lower()=='.mp4' and p.stem.isdigit() and p.resolve().is_relative_to(video_root):
            if p.stem in available: raise ValueError(f'Duplicate video ID: {p.stem}')
            available[p.stem] = p.relative_to(root).as_posix()
    clips = {}; canonical = {}
    for entry in metadata:
        gloss = entry['gloss']; canonical.setdefault(normalize(gloss),set()).add(gloss)
        rows = sorted(entry['instances'], key=lambda i: (i.get('split')!='train', i.get('variation_id',0)!=0, str(i['video_id'])))
        paths = list(dict.fromkeys(available[str(i['video_id'])] for i in rows if str(i['video_id']) in available))
        if paths: clips[gloss] = paths
    if not clips: raise ValueError('No local MP4 filenames match WLASL video_id values; keep leading zeros')
    aliases = {}
    def add(phrase, gloss):
        if isinstance(phrase,str) and normalize(phrase) and gloss in clips:
            aliases.setdefault(normalize(phrase),set()).add(gloss)
    for gloss in clips: add(gloss,gloss)
    lex = root/'data'/'arabic_lexicon.json'
    if not lex.exists(): lex = root/'data'/'signs_template.json'
    skipped = []
    if lex.exists():
        data = json.loads(lex.read_text(encoding='utf-8-sig'))
        if not isinstance(data,dict): raise ValueError('Expected lexicon as JSON object keyed by English gloss')
        for key, value in data.items():
            if isinstance(value,dict):
                target = value.get('gloss') or value.get('canonical_name') or key
                phrases = [key, value.get('meaning'), value.get('arabic')]
                for field in ('phrases','aliases','meanings'):
                    v = value.get(field,[])
                    phrases.extend(v if isinstance(v,list) else [v])
            elif isinstance(value,list): target=key; phrases=value
            elif isinstance(value,str): target=key; phrases=[value]
            else: skipped.append(key); continue
            matches = canonical.get(normalize(target),set()) if isinstance(target,str) else set()
            if len(matches)!=1 or next(iter(matches)) not in clips: skipped.append(key); continue
            gloss=next(iter(matches))
            for phrase in phrases: add(phrase,gloss)
    else: print('WARNING: No Arabic lexicon found; English only')
    db.parent.mkdir(parents=True, exist_ok=True); temp=db.with_suffix('.tmp')
    temp.unlink(missing_ok=True)
    with closing(sqlite3.connect(temp)) as con, con:
        con.executescript('''CREATE TABLE signs(gloss TEXT PRIMARY KEY);
        CREATE TABLE videos(gloss TEXT NOT NULL, priority INTEGER NOT NULL, path TEXT NOT NULL, PRIMARY KEY(gloss,priority));
        CREATE TABLE aliases(phrase TEXT NOT NULL, gloss TEXT NOT NULL, PRIMARY KEY(phrase,gloss));
        CREATE TABLE settings(key TEXT PRIMARY KEY, value TEXT NOT NULL);''')
        con.executemany('INSERT INTO signs VALUES (?)', [(g,) for g in sorted(clips)])
        con.executemany('INSERT INTO videos VALUES (?,?,?)', [(g,i,p) for g,ps in clips.items() for i,p in enumerate(ps)])
        con.executemany('INSERT INTO aliases VALUES (?,?)', [(a,g) for a,gs in aliases.items() for g in sorted(gs)])
        con.execute('INSERT INTO settings VALUES (?,?)', ('video_dir', video_root.relative_to(root).as_posix()))
    temp.replace(db)
    result={'glosses':len(clips),'videos':sum(map(len,clips.values())),'phrases':len(aliases),'ambiguous_phrases':sum(len(v)>1 for v in aliases.values()),'unmapped_lexicon_entries':skipped}
    (db.parent/'index_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--videos',default='storage/videos'); a=p.parse_args(); print(json.dumps(build(videos=a.videos),ensure_ascii=False,indent=2))
