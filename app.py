import json, os
import streamlit as st
from openai import OpenAI, APIError
from rag import load_corpus, SparseIndex, DenseIndex, answer

st.set_page_config(page_title='LKY Perspective Lab', page_icon='📚', layout='wide')
st.title('LKY Perspective Lab')
st.caption('Independent 99 Group AI Challenge prototype • Historical perspective, not authentic speech')
st.info('This educational simulation is not Lee Kuan Yew. It retrieves source notes and distinguishes historical evidence from hypothetical interpretations.')
chunks=load_corpus()
@st.cache_resource
def sparse_index(signature):
 return SparseIndex(load_corpus())
# Dense indexes are held only in this session; no secrets or private data written to disk.
with st.sidebar:
 st.header('Research settings')
 mode=st.selectbox('Retrieval mode',['Local TF-IDF (default)','OpenAI semantic embeddings'])
 k=st.slider('Retrieved passages',1,5,3)
 model=os.getenv('OPENAI_MODEL','gpt-4.1-mini')
 st.caption(f'Generation: {model} | Corpus: {len(chunks)} chunks')
 st.caption('Semantic mode needs Embeddings → Request permission. It costs API credits.')
 key=os.getenv('OPENAI_API_KEY','')
 st.write('API key configured' if key else 'No API key — retrieval preview still works')
 if st.button('Clear conversation'):
  st.session_state.chat=[]
  st.rerun()
 with st.expander('Source catalogue'):
  for c in chunks:
   st.markdown(f"[{c['title']}]({c['url']}) — {c['date']} ({c['kind']})")
 st.download_button('Export conversation JSON',json.dumps(st.session_state.get('chat',[]),ensure_ascii=False,indent=2),file_name='lky_chat.json',mime='application/json')

signature=json.dumps(chunks,ensure_ascii=False,sort_keys=True)
index=sparse_index(signature)
client=OpenAI(api_key=key,max_retries=1,timeout=40) if key else None
if mode.startswith('OpenAI'):
 if not client:
  st.warning('Semantic mode requires an API key. Local retrieval is active instead.')
 else:
  try:
   if st.session_state.get('dense_signature')!=signature or 'dense' not in st.session_state:
    with st.spinner('Building semantic index...'):
     st.session_state.dense=DenseIndex(chunks,client)
     st.session_state.dense_signature=signature
   index=st.session_state.dense
  except APIError as e:
   st.warning(f'Semantic indexing failed ({type(e).__name__}, {getattr(e,"code",None)}). Local retrieval is active instead.')

st.session_state.setdefault('chat',[])
def render(result):
 st.caption(f"{result['status'].upper()} · {result['mode']}")
 st.write(result['answer'])
 if result.get('sources'):
  st.markdown('**Supporting sources**')
  for c in result['sources']:
   st.markdown(f"- [{c['id']}: {c['title']}]({c['url']}) — {c['date']} · {c['kind']}")
   with st.expander('Source note: '+c['id']): st.write(c['text'])
 if result.get('retrieved'):
  with st.expander('Retrieval diagnostics'):
   st.dataframe(result['retrieved'],hide_index=True)

for entry in st.session_state.chat:
 with st.chat_message(entry['role']):
  if entry['role']=='user': st.write(entry['content'])
  else: render(entry['result'])

if not st.session_state.chat:
 st.markdown('**Suggested questions**')
 st.markdown('- Why did Singapore emphasize bilingual education?\n- How should leaders deal with corruption?\n- How might his principles apply to AI in education today?\n- What can small countries learn from US–China competition?')
question=st.chat_input('Ask a question in English or Bahasa Indonesia',max_chars=1500)
if question:
 history=[{'role':e['role'],'content':e['content']} for e in st.session_state.chat]
 st.session_state.chat.append({'role':'user','content':question})
 with st.chat_message('user'): st.write(question)
 with st.chat_message('assistant'):
  try:
   with st.spinner('Retrieving evidence...'):
    if client:
     result=answer(question,index,client,model,history,k)
    else:
     hits=index.search(question,k=k)
     result={'status':'preview','answer':'Retrieval preview only. Set OPENAI_API_KEY and restart to generate a new answer.' if hits else 'No relevant passages found in this retrieval preview.','sources':[c for c,_ in hits],'retrieved':[{'id':c['id'],'score':round(s,4),'title':c['title']} for c,s in hits],'source_ids':[],'mode':'no API / no generation'}
   render(result)
   st.session_state.chat.append({'role':'assistant','content':result['answer'],'result':result})
  except APIError as e:
   code=getattr(e,'code',None)
   msg={'insufficient_quota':'Check API billing and quota.','rate_limit_exceeded':'Request limit reached; retry later.','invalid_api_key':'Replace the API key.'}.get(code,'Check API key permissions, model access and connection.')
   st.error(f'{type(e).__name__} ({code or "unknown code"}): {msg}')
  except (ValueError,TypeError) as e: st.error(str(e))
