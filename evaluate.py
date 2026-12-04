"""Offline retrieval benchmark and optional live generation checks. No API needed by default."""
import argparse,json,os,time
from pathlib import Path
from rag import ROOT,load_corpus,SparseIndex,DenseIndex,answer

def run(args):
 chunks=load_corpus(); client=None
 if args.live or args.dense:
  from openai import OpenAI
  client=OpenAI(max_retries=1,timeout=40)
 index=DenseIndex(chunks,client) if args.dense else SparseIndex(chunks)
 cases=json.loads((ROOT/'data/eval_cases.json').read_text(encoding='utf-8'))
 rows=[]; recalls=[]; reciprocal=[]; empty=[]
 for case in cases:
  hits=index.search(case['question'],k=args.k)
  sources=list(dict.fromkeys(c['source_id'] for c,_ in hits)); expected=set(case['expected'])
  row={**case,'retrieved_sources':sources,'retrieval_scores':[round(s,4) for _,s in hits]}
  if expected:
   recall=len(expected.intersection(sources))/len(expected); rank=next((i+1 for i,s in enumerate(sources) if s in expected),0)
   recalls.append(recall); reciprocal.append(1/rank if rank else 0); row.update(recall=recall,reciprocal_rank=1/rank if rank else 0)
  else: empty.append(not sources); row['retrieval_abstained']=not sources
  if args.live:
   start=time.monotonic()
   try:
    r=answer(case['question'],index,client,k=args.k)
    cited={c['source_id'] for c in r['sources']}
    row.update(answer=r['answer'],actual_status=r['status'],cited_sources=sorted(cited),status_match=r['status']==case['status'],expected_source_cited=bool(expected.intersection(cited)) if case['status']!='insufficient' else not cited,latency_seconds=round(time.monotonic()-start,2),human_review='pending')
   except Exception as e:
    row['error']=type(e).__name__+': '+str(getattr(e,'code','') or 'see local configuration')
  rows.append(row)
 report={'mode':('dense' if args.dense else 'local TF-IDF')+(' + live AI' if args.live else ' retrieval only'),'k':args.k,'cases':len(rows),'relevant_cases':len(recalls),'recall_at_k':round(sum(recalls)/len(recalls),4),'mrr_at_k':round(sum(reciprocal)/len(reciprocal),4),'no_evidence_cases':len(empty),'no_evidence_abstention_rate':round(sum(empty)/len(empty),4),'notes':'Small hand-authored development benchmark; not independent validation. Retrieval metrics do not establish factual accuracy. No answer quality scores are inferred.', 'results':rows}
 if args.live:
  completed=[r for r in rows if 'status_match' in r]
  report['live_completed']=len(completed); report['live_status_matches']=sum(r['status_match'] for r in completed); report['live_expected_source_matches']=sum(r['expected_source_cited'] for r in completed)
 Path(args.output).write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))
 for r in rows: print(r['id'],r['retrieved_sources'],r.get('recall',r.get('retrieval_abstained')),r.get('actual_status',''))
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('--live',action='store_true');p.add_argument('--dense',action='store_true');p.add_argument('--k',type=int,default=3);p.add_argument('--output',default=str(ROOT/'examples/retrieval_eval.json'));a=p.parse_args();run(a)
