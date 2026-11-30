import argparse
import re
from dataset import load_signs
from concepts import normalize_arabic, extract_concepts

class SignRetriever:
    def __init__(self, video_dir=None, semantic=True):
        self.signs=load_signs(video_dir)
        if not self.signs: raise ValueError('No WLASL videos matched metadata. Check your videos folder.')
        self.semantic=semantic; self.engine=None
    def lookup(self,text):
        normalized=normalize_arabic(text)
        exact=extract_concepts(normalized,self.signs)
        items=[]; missing=[]
        def add(sign,source,method,score=None):
            data=self.signs[sign]
            items.append(dict(gloss=sign,source_text=source,method=method,score=score,video=data['video'],alternatives=data['videos'][1:]))
        def remaining(chunk):
            for word in re.findall(r'\w+',chunk):
                result=None
                if self.semantic:
                    if self.engine is None:
                        from search import SemanticSearch
                        self.engine=SemanticSearch(self.signs)
                    result=self.engine.search(word)
                if result: add(result[0],word,'semantic',result[1])
                else: missing.append(word)
        cursor=0
        for match in exact:
            remaining(normalized[cursor:match['start']]); add(match['sign'],match['keyword'],'exact'); cursor=match['end']
        remaining(normalized[cursor:])
        return dict(status=('partial' if missing else 'complete') if items else 'unsupported',normalized_text=normalized,items=items,missing_units=missing,sign_language_id='asl')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--videos'); p.add_argument('--exact-only',action='store_true'); p.add_argument('--no-play',action='store_true'); p.add_argument('--text'); a=p.parse_args()
    engine=SignRetriever(a.videos,not a.exact_only)
    import json
    while True:
        text=a.text if a.text is not None else input('Arabic / English text (exit to quit): ')
        if text.strip().lower()=='exit': break
        result=engine.lookup(text); print(json.dumps(result,ensure_ascii=False,indent=2))
        if not a.no_play and result['items']:
            from video_player import play_videos
            play_videos([x['video'] for x in result['items']])
        if a.text is not None: break
if __name__=='__main__': main()
