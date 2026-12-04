import json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock
from rag import load_corpus,SparseIndex,DenseIndex,build_messages,validate_answer,answer,ROOT

class RagTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.chunks=load_corpus(); cls.index=SparseIndex(cls.chunks); cls.hits=cls.index.search('corruption among powerful officials')
 def fake(self,*responses):
  client=MagicMock();client.chat.completions.create.side_effect=[NS(choices=[NS(message=NS(content=r))]) for r in responses];return client
 def valid(self,status='grounded'):
  return json.dumps({'status':status,'answer':'The speech emphasizes accountability.','source_ids':[self.hits[0][0]['id']] if status!='insufficient' else []})
 def test_corpus(self): self.assertEqual(len(self.chunks),12)
 def test_unique_chunk_ids(self): self.assertEqual(len({c['id'] for c in self.chunks}),len(self.chunks))
 def test_local_chunking(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp); record={**self.chunks[0],'id':'LOCAL','text':' '.join('word'+str(i) for i in range(350))}; (p/'extra.json').write_text(json.dumps([record])); chunks=load_corpus(local_dir=p); parts=[c for c in chunks if c['source_id']=='LOCAL']; self.assertEqual(len(parts),3); self.assertEqual(parts[0]['text'].split()[-25:],parts[1]['text'].split()[:25])
 def test_duplicate_source(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp); record={**self.chunks[0],'id':'S01'}; (p/'extra.json').write_text(json.dumps([record]));
   with self.assertRaises(ValueError):load_corpus(local_dir=p)
 def test_retrieval(self): self.assertEqual(self.hits[0][0]['source_id'],'S02')
 def test_bilingual(self): self.assertEqual(self.index.search('korupsi')[0][0]['source_id'],'S02')
 def test_no_match(self): self.assertEqual(self.index.search('chocolate brownies recipe'),[])
 def test_abstention_without_api(self): self.assertEqual(answer('chocolate brownies recipe',self.index)['status'],'insufficient')
 def test_bad_query(self):
  with self.assertRaises(ValueError): answer('   ',self.index)
 def test_no_api(self):
  with self.assertRaises(ValueError):answer('corruption among powerful officials',self.index)
 def test_prompt_context(self):
  m=build_messages('Explain corruption',self.hits); self.assertIn('not Lee Kuan Yew himself',m[0]['content']);self.assertIn('S02-1',m[1]['content'])
 def test_valid_answer(self):self.assertEqual(validate_answer(self.valid(),self.hits)['status'],'grounded')
 def test_invalid_citation(self):
  with self.assertRaises(ValueError):validate_answer(json.dumps({'status':'grounded','answer':'test','source_ids':['FAKE']}),self.hits)
 def test_invalid_empty_citation(self):
  with self.assertRaises(ValueError):validate_answer('{"status":"grounded","answer":"x","source_ids":[]}',self.hits)
 def test_invalid_insufficient(self):
  with self.assertRaises(ValueError):validate_answer(json.dumps({'status':'insufficient','answer':'test','source_ids':['S02-1']}),self.hits)
 def test_fabricated_url(self):
  with self.assertRaises(ValueError):validate_answer('{"status":"grounded","answer":"https://fake.example","source_ids":["S02-1"]}',self.hits)
 def test_mock_generation(self):
  client=self.fake(self.valid()); r=answer('corruption among powerful officials',self.index,client);self.assertEqual(r['sources'][0]['source_id'],'S02');self.assertEqual(client.chat.completions.create.call_count,1)
 def test_retry(self):
  c=self.fake('bad json',self.valid());self.assertEqual(answer('corruption among powerful officials',self.index,c)['status'],'grounded');self.assertEqual(c.chat.completions.create.call_count,2)
 def test_retry_limit(self):
  c=self.fake('bad','bad');
  with self.assertRaises(ValueError):answer('corruption among powerful officials',self.index,c)
  self.assertEqual(c.chat.completions.create.call_count,2)
 def test_dense_mock(self):
  c=MagicMock(); c.embeddings.create.side_effect=[NS(data=[NS(index=0,embedding=[1,0]),NS(index=1,embedding=[0,1])]),NS(data=[NS(index=0,embedding=[0,1])])]; d=DenseIndex(self.chunks[:2],c); self.assertEqual(d.search('test')[0][0]['source_id'],'S02')
if __name__=='__main__':unittest.main()
