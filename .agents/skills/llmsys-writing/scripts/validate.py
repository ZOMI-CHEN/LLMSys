#!/usr/bin/env python3
"""Conservative local Markdown checks; not a technical review or Quarto renderer."""
import argparse, hashlib, re, sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

def check(path):
    errors=[]; text=path.read_text(encoding='utf-8'); fence=None; visible=[]
    for i,line in enumerate(text.splitlines(),1):
        m=re.match(r'^\s{0,3}(`{3,}|~{3,})(.*)$',line)
        if m:
            marker=m[1]
            if fence is None: fence=(marker,i)
            elif marker[0]==fence[0][0] and len(marker)>=len(fence[0]) and not m[2].strip(): fence=None
            continue
        if fence is None: visible.append((i,line))
    if fence: errors.append(f'line {fence[1]}: unclosed code fence')
    math=False
    for i,line in visible:
        if line.strip()=='$$': math=not math
        for m in re.finditer(r'!\[[^\]]*\]\(\s*(?:<([^>]+)>|([^\s)]+))',line):
            target=m[1] or m[2]; u=urlsplit(target)
            if u.scheme or u.netloc: errors.append(f'line {i}: remote/nonlocal image: {target}'); continue
            f=path.parent/unquote(u.path)
            if not f.is_file() or f.stat().st_size==0: errors.append(f'line {i}: missing/empty image: {target}')
    if math: errors.append('unbalanced standalone $$ delimiters')
    if not text.strip(): errors.append('empty article')
    return errors

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('article',type=Path,help='article directory or main.md'); p.add_argument('--reference-sha256',help='optional approved reference digest; does not itself establish approval'); a=p.parse_args(); f=a.article/'main.md' if a.article.is_dir() else a.article
    if not f.is_file(): print(f'ERROR: missing {f}'); return 1
    errors=check(f); r=f.parent/'reference.md'
    if not r.is_file(): errors.append('missing reference.md')
    else:
        digest=hashlib.sha256(r.read_bytes()).hexdigest(); print('reference SHA-256:',digest)
        if a.reference_sha256 and digest.lower()!=a.reference_sha256.lower(): errors.append('reference digest differs from approved version')
    for e in errors: print('ERROR:',e)
    print('FAIL' if errors else 'PASS (limited static checks only; technical review and rendering not verified)'); return int(bool(errors))
if __name__=='__main__': sys.exit(main())
