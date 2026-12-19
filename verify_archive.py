import hashlib,json,zipfile,sqlite3,ast,collections,os
from pathlib import Path as P
log=[]; errors=[]; counts=collections.Counter()
for p in sorted(P('.').rglob('*')):
 if not p.is_file() or set(p.parts)&{'.git','__pycache__','.pytest_cache','.ruff_cache'} or p.name=='writer.lock':continue
 if p.parts[0].startswith('TCFD') or str(p).startswith(('cadence-fork/benchmarks/tcfd/','cadence-fork/tests/test_tcfd')):
  try:
   ext=p.suffix
   if ext=='.py':ast.parse(p.read_bytes())
   elif ext=='.json':json.loads(p.read_bytes())
   elif ext=='.jsonl':
    for l in p.open():
     if l.strip():json.loads(l)
   elif ext in ['.npz','.zip','.pt']:
    with zipfile.ZipFile(p) as z:
     assert z.testzip()==None
     if ext=='.zip' and 'SHA256SUMS.txt' in z.namelist():
      for row in z.read('SHA256SUMS.txt').decode().splitlines():
       h,f=row.split(maxsplit=1);assert hashlib.sha256(z.read(f)).hexdigest()==h
   elif ext=='.sqlite3':assert sqlite3.connect('file:'+str(p)+'?immutable=1',uri=True).execute('pragma integrity_check').fetchone()[0]=='ok'
   elif ext=='.gguf':assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==json.loads((p.parent/'provenance.json').read_text())['model']['sha256']
   else:continue
   counts[ext]+=1
  except Exception as e:errors.append([str(p),str(e)])
print(counts,len(errors),errors[:5])
assert not errors
