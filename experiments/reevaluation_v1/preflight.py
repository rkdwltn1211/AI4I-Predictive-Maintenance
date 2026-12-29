import csv, hashlib, json, sys, platform
from pathlib import Path
from collections import Counter

root = Path(__file__).resolve().parents[2]
paths = [p for p in root.rglob('*') if p.is_file() and p.relative_to(root).parts[0] in
         {'01.EDA.ipynb','02_modeling.ipynb','03_business.ipynb','README.md','requirements.txt','app.py','lgbm_final.pkl','data','docs'}]
hashes = {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
assert hashes['data/ai4i2020.csv'].upper() == 'DC6630CD9B1F0F853922FAD78A1B6436570D3F1EC863F1DD5C4340AC56BC8A8E'
with (root/'data/ai4i2020.csv').open() as f:
    rows = list(csv.reader(f))[1:]
keys = [(r[2],*map(float,r[3:8])) for r in rows]
assert len(set(keys)) == len(set(r[0] for r in rows)) == len(rows) == 10000
result = dict(files=hashes, unique_raw=len(set(keys)), unique_udi=len(set(r[0] for r in rows)),
              target=Counter(r[8] for r in rows), platform=platform.platform())
p = Path(__file__).with_name('preflight.json')
if p.exists():
    assert json.loads(p.read_text())['files'] == hashes
else:
    p.write_text(json.dumps(result,indent=2))
print(len(paths),result['target'],result['unique_raw'],result['unique_udi'])
