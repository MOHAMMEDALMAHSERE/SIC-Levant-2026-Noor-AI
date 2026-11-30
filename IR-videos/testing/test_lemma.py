import unittest
from unittest.mock import Mock
from types import SimpleNamespace
from testing import test_fast
from retrieval.fast_search import Retriever
from retrieval.lemmatizer import EnglishLemmatizer

class EnglishLemmaTests(unittest.TestCase):
    def setUp(self):
        self.fixture=test_fast.Tests(); self.fixture.setUp(); self.addCleanup(self.fixture.tearDown)
        self.r=Retriever(self.fixture.root, semantic=True)
        self.r.lemmatizer=Mock()
        self.r.semantic_match=Mock(return_value=None)
    def test_lemma_before_semantic(self):
        self.r.lemmatizer.analyze.return_value={0:'book'}
        result=self.r.lookup('books water')
        self.assertEqual([i['gloss'] for i in result['items']],['book','water'])
        self.assertEqual([i['method'] for i in result['items']],['lemma','exact'])
        self.r.semantic_match.assert_not_called()
    def test_exact_skips_lemmatizer(self):
        self.assertEqual(self.r.lookup('book ice cream')['status'],'complete')
        self.r.lemmatizer.analyze.assert_not_called()
    def test_arabic_unchanged(self):
        self.assertEqual(self.r.lookup('كتاب مجهول')['missing_units'],['مجهول'])
        self.r.lemmatizer.analyze.assert_not_called()
        self.r.semantic_match.assert_called_once_with('مجهول')
    def test_mixed_and_repeat(self):
        self.r.lemmatizer.analyze.return_value={1:'book',3:'book'}
        result=self.r.lookup('كتاب books water books')
        self.assertEqual([i['gloss'] for i in result['items']],['book','book','water','book'])
    def test_missing_and_fallback(self):
        self.r.lemmatizer.analyze.return_value={0:'unavailable'}
        self.assertEqual(self.r.lookup('unavailables')['status'],'unsupported')
        self.r.semantic_match.assert_called_once_with('unavailables')
    def test_ambiguous_lemma_not_forced(self):
        self.r.lemmatizer.analyze.return_value={0:'book'}
        self.r.aliases['book']=['book','water']
        self.assertEqual(self.r.lookup('books')['status'],'unsupported')
    def test_exact_only_mode(self):
        r=Retriever(self.fixture.root,semantic=False)
        self.assertEqual(r.lookup('books')['status'],'unsupported')
        self.assertIsNone(r.lemmatizer)
    def test_context_alignment(self):
        l=EnglishLemmatizer()
        l.pipeline=Mock(side_effect=[ [SimpleNamespace(idx=0,text='books',lemma_='book'),SimpleNamespace(idx=6,text='water',lemma_='water')], [SimpleNamespace(idx=0,text='books',lemma_='book')] ])
        self.assertEqual(l.analyze('كتاب books water ماء books'),{1:'book',4:'book'})
        self.assertEqual([c.args[0] for c in l.pipeline.call_args_list],['books water','books'])
