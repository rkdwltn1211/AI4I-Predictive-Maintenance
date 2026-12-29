"""Materialize the fixed stratified split without third-party dependencies.
Verify against sklearn before any fit. No tied remainders in either allocation.
"""
import csv, random, json
from collections import Counter
from itertools import combinations
from pathlib import Path

SEED = 2026
def permutation():
    # Legacy numpy RandomState MT19937 initialization and bounded Fisher-Yates.
    state = [SEED]
    for i in range(1,624):
        x = state[-1]
        state.append((1812433253*(x^(x>>30))+i)&0xffffffff)
    rng = random.Random()
    rng.setstate((3,tuple(state+[624]),None))
    def shuffle(seq):
        seq = list(seq)
        for i in range(len(seq)-1,0,-1):
            j = i+1
            while j > i:
                j = rng.getrandbits(32)&((1<<i.bit_length())-1)
            seq[i],seq[j] = seq[j],seq[i]
        return seq
    return shuffle

def split(indices):
    shuffle = permutation()
    keep, hold = [], []
    for cls, size in enumerate([1932,68]):
        ix = shuffle(i for i in indices if y[i]==cls)
        keep.extend(ix[:-size])
        hold.extend(ix[-size:])
    return shuffle(keep),shuffle(hold)

if __name__ == '__main__':
    base = Path(__file__).resolve().parent
    with (base.parents[1]/'data/ai4i2020.csv').open() as f:
        rows = list(csv.reader(f))[1:]
    y = [int(r[8]) for r in rows]
    dev, test = split(range(len(rows)))
    train, val = split(dev)
    parts = dict(train=train,validation=val,test=test)
    shuffle = permutation()
    folds = {}
    ordered = sorted(train,key=lambda i:y[i]!=y[train[0]])
    for cls in (y[train[0]],1-y[train[0]]):
        labels = shuffle(sorted(k%5 for k,i in enumerate(ordered) if y[i]==cls))
        folds.update(zip((i for i in train if y[i]==cls),labels,strict=True))
    stats = {s:dict(Counter(y[i] for i in ids)) for s,ids in parts.items()}
    for a,b in combinations(parts,2):
        for label,key in [('UDI',lambda r:r[0]),('raw',lambda r:(r[2],*map(float,r[3:8])))]:
            n = len({key(rows[i]) for i in parts[a]} & {key(rows[i]) for i in parts[b]})
            stats[a+'_'+b+'_'+label] = n
            assert n == 0
    print(stats)
    dest = base/'splits'
    dest.mkdir(exist_ok=True)
    with (dest/'split_assignments.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['UDI','split','fold'])
        for name,ids in parts.items():
            w.writerows((rows[i][0],name,folds.get(i,'')) for i in ids)
    (dest/'checks.json').write_text(json.dumps(stats,indent=2))
