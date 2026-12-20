from pathlib import Path
import hashlib,json
p=Path('TCFD-8/models/Qwen3-0.6B-Q4_K_M.gguf')
h=json.loads((p.parent/'provenance.json').read_text())['model']['sha256']
if not p.exists():
    tmp=p.with_suffix('.partial')
    with tmp.open('xb') as f:
        for part in sorted(Path('parts').glob('*.part')):
            f.write(part.read_bytes())
    if hashlib.file_digest(tmp.open('rb'),'sha256').hexdigest()!=h:
        raise ValueError('incomplete model')
    tmp.rename(p)
if hashlib.file_digest(p.open('rb'),'sha256').hexdigest()!=h:
    raise ValueError('model checksum')
print('GGUF OK')
