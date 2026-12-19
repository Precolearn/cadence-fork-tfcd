"""Refresh the live chart independently of the immutable tournament archive."""
import json
from pathlib import Path
import time
from tempfile import TemporaryDirectory
from benchmarks.tcfd.timeline16 import export

out = Path(__file__).resolve().parent
mission = out.parent / 'TCFD-12/mission'
meter = out.parent / 'TCFD-15/monitor.jsonl'
last = None
while True:
    info = json.loads((mission / 'status.json').read_bytes())
    n = info['minutes']
    if n != last or info['state'] != 'running':
        with TemporaryDirectory(dir=out) as temp:
            export(Path(temp), mission, meter)
            for name in ('resources.csv', 'mission.csv', 'status.json', 'timeline.html'):
                f = Path(temp)/name
                if name == 'timeline.html' and info['state'] == 'running':
                    html = f.read_text().replace('<head>', '<head><meta http-equiv="refresh" content="65">', 1)
                    f.write_text(html)
                if n in (600,1440):
                    (out / f'{n}-{name}').write_bytes(f.read_bytes())
                f.replace(out / name)
        last = n
    if info['state'] != 'running' or n >= 1440 or time.time() > info['start_utc_s'] + 25*3600:
        break
    time.sleep(20)
