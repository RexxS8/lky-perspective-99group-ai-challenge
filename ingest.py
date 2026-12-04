"""Add a locally authorized UTF-8 text file to the RAG corpus without publishing it."""
import argparse,json,re
from pathlib import Path
from rag import ROOT
from urllib.parse import urlparse
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('file',type=Path);p.add_argument('--id',required=True);p.add_argument('--title',required=True);p.add_argument('--date',required=True);p.add_argument('--url',required=True);p.add_argument('--author',required=True);p.add_argument('--kind',required=True);p.add_argument('--authorized',action='store_true',help='Confirm that you have permission to process this text with the chosen API provider.')
if __name__=='__main__':
 a=p.parse_args()
 if not a.authorized:p.error('Confirm that you have permission to use and send the text to your selected API provider.')
 if not re.fullmatch(r'[A-Za-z0-9_-]+',a.id):p.error('Invalid source ID')
 if urlparse(a.url).scheme not in ('http','https') or not urlparse(a.url).netloc:p.error('Provide an accurate public source/reference URL')
 text=a.file.read_text(encoding='utf-8').strip()
 if not text:p.error('Empty file')
 path=ROOT/'local_sources'/f'{a.id}.json'
 if path.exists():p.error('Source already exists')
 path.write_text(json.dumps([dict(id=a.id,title=a.title,date=a.date,url=a.url,author=a.author,kind=a.kind,text=text)],ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print('Saved local source. Restart the app to re-index. Keep the source private unless redistribution is permitted.')
