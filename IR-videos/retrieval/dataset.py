import json
from pathlib import Path
ROOT = Path(__file__).resolve().parent
ALIASES = {'dog-fs':'dog','ice-cream':'ice cream','thankyou':'thank you','TV':'tv','grandpa':'grandfather','empty-broke':'empty','fast-quick':'quick','hear-sound':'hear','if-fs':'if','into-enter':'enter','jeans-davis':'jeans','nap-fs':'nap'}

def load_signs(video_dir=None):
    folder = Path(video_dir) if video_dir else ROOT / 'videos'
    if not folder.is_dir():
        raise FileNotFoundError(f'Video folder not found: {folder}')
    files = {p.stem: p.resolve() for p in sorted(folder.rglob('*.mp4')) if p.is_file() and p.stat().st_size > 0}
    metadata = json.loads((ROOT/'WLASL_v0.3.json').read_text(encoding='utf-8'))
    old = json.loads((ROOT/'arabic_lexicon.json').read_text(encoding='utf-8'))
    signs = {}
    for row in metadata:
        gloss = row['gloss']
        clips = [i for i in row['instances'] if i['video_id'] in files]
        clips.sort(key=lambda i: (i.get('split') != 'train', i.get('variation_id',0)!=0, i['video_id']))
        paths = list(dict.fromkeys(str(files[i['video_id']]) for i in clips))
        if paths:
            signs[gloss] = {'canonical_name':gloss,'meaning':'','phrases':[], 'video':paths[0], 'videos':paths}
    for key, entry in old.items():
        name = entry.get('canonical_name',key)
        name = ALIASES.get(name,name)
        if name in signs:
            item = signs[name]
            if not item['meaning']: item['meaning'] = entry.get('meaning','')
            item['phrases'] = list(dict.fromkeys(item['phrases']+[entry.get('meaning','')]+entry.get('phrases',[])))
    return signs

if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('--videos'); args=p.parse_args()
    signs=load_signs(args.videos)
    for name,data in [('signs_template.json',signs),('video_inventory.json', {k:v['videos'] for k,v in signs.items()})]:
        (ROOT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Available glosses: {len(signs)}; Arabic mappings: {sum(bool(x["meaning"]) for x in signs.values())}')
