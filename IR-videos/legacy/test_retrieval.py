import unittest,tempfile,json
from pathlib import Path
from main import SignRetriever
from dataset import ROOT
class Test(unittest.TestCase):
    def test_local_mapping(self):
        rows=json.loads((ROOT/'WLASL_v0.3.json').read_text())
        with tempfile.TemporaryDirectory() as d:
            for gloss in ('book','apple'):
                row=next(r for r in rows if r['gloss']==gloss)
                for i in row['instances'][:2]: (Path(d)/(i['video_id']+'.mp4')).write_bytes(b'fixture')
            r=SignRetriever(d,False)
            result=r.lookup('كتاب تفاحة كتاب')
            self.assertEqual([i['gloss'] for i in result['items']],['book','apple','book'])
            self.assertEqual(result['status'],'complete')
            self.assertEqual(len(result['items'][0]['alternatives']),1)
            self.assertEqual(r.lookup('كلمةمجهولة')['status'],'unsupported')
            self.assertEqual(r.lookup('كتاب كلمةمجهولة')['status'],'partial')
if __name__=='__main__': unittest.main()
