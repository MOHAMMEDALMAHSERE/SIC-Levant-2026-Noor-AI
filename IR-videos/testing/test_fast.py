import unittest,tempfile,json
from pathlib import Path
from retrieval.fast_index import build
from retrieval.fast_search import Retriever
class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name); (self.root/'storage'/'videos').mkdir(parents=True); (self.root/'data').mkdir()
        metadata=[]
        for g,ids in [('book',['001','002']),('water',['003']),('ice cream',['004']),('missing',['005'])]:
            metadata.append(dict(gloss=g,instances=[dict(video_id=i,split='train',variation_id=0) for i in ids]));
            if g!='missing':
                for i in ids:(self.root/'storage'/'videos'/f'{i}.mp4').write_bytes(b'placeholder')
        (self.root/'data'/'WLASL_v0.3.json').write_text(json.dumps(metadata)); (self.root/'data'/'arabic_lexicon.json').write_text(json.dumps({'book':{'meaning':'كتاب','phrases':['الكتاب']},'ice cream':{'meaning':'ايس كريم'},'water':{'meaning':'ماء'},'missing':{'meaning':'غائب'}},ensure_ascii=False),encoding='utf-8')
        self.stats=build(self.root);self.r=Retriever(self.root,self.root/'storage'/'fast_data'/'signs.db',semantic=False)
    def tearDown(self):self.tmp.cleanup()
    def test_order_phrase_and_repeat(self):
        x=self.r.lookup('كِتاب ice cream كتاب'); self.assertEqual([i['gloss'] for i in x['items']],['book','ice cream','book']);self.assertEqual(x['status'],'complete')
    def test_partial(self):self.assertEqual(self.r.lookup('book unknown')['missing_units'],['unknown'])
    def test_unsupported(self):self.assertEqual(self.r.lookup('غائب')['status'],'unsupported')
    def test_paths_and_alternatives(self):
        x=self.r.lookup('book')['items'][0];self.assertEqual(x['video'],'storage/videos/001.mp4');self.assertEqual(x['alternatives'],['storage/videos/002.mp4'])
    def test_cache_copy(self):
        self.r.lookup('book')['items'].clear();self.assertEqual(len(self.r.lookup('book')['items']),1)
    def test_rebuild(self):
        self.assertEqual(build(self.root)['videos'],4)
    def test_index_counts(self):self.assertEqual((self.stats['glosses'],self.stats['videos']),(3,4))
if __name__=='__main__':unittest.main()
