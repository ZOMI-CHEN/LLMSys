#!/usr/bin/env python3
"""Extract URLs for manual source checks; optionally probe public HTTP URLs. HTTP status is not evidence of source accuracy."""
import argparse,re,urllib.request,urllib.error
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('file',type=Path); p.add_argument('--online',action='store_true'); a=p.parse_args()
    urls=list(dict.fromkeys(u.rstrip('.,;，。') for u in re.findall(r'https?://[^\s<>\]\)"`]+',a.file.read_text(encoding='utf-8')))); print(f'{len(urls)} unique URL candidates')
    for u in urls:
        if not a.online: print(u); continue
        try:
            req=urllib.request.Request(u,headers={'User-Agent':'LLMSys reference checker'},method='HEAD')
            with urllib.request.urlopen(req,timeout=10) as r: print(r.status,u)
        except Exception as e: print('MANUAL CHECK',u,str(e))
    print('Manual reading and source verification required; URL extraction is heuristic.')
if __name__=='__main__': main()
