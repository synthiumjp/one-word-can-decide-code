"""Post hoc descriptive: published gains split by paradigm class (paradigm means, points).
Reads committed per-paradigm results only; runs no registered analysis.
Output: results/exposure/external/class_split.json"""
import csv, json, collections, statistics as st
R = 'results/exposure'
idx = {r['paradigm']: r['class'] for r in csv.DictReader(open(f'{R}/paradigm_index.csv'))}
grp = lambda c: {'critical-token': 'critical-token', 'order-only': 'order-only'}.get(c, 'other')
out = {}
rows = list(csv.DictReader(open(f'{R}/external/audit_per_paradigm.csv')))
for pair, name in [('M1', 'StructFormer s1 vs transformer'), ('Y2', 'tree-planted vs plain')]:
    d = collections.defaultdict(list)
    for r in rows:
        if r['pair'] == pair: d[grp(idx[r['paradigm']])].append(100 * float(r['d_acc_actual']))
    out[pair] = {'name': name, **{k: {'n_paradigms': len(v), 'mean_points': round(st.mean(v), 2)} for k, v in d.items()}}
seeds = ['42', '2347', '9', '616', '46674', '6747', '869', '466', '11111']
acc = lambda run: {k: v['accuracy'] for k, v in json.load(open(f'{R}/external/generality/{run}/paradigm_accuracy.json')).items()}
per = collections.defaultdict(list)
for s in seeds:
    P, B = acc(f'fm10_mask_s{s}'), acc(f'fm10_nomask_s{s}')
    d = collections.defaultdict(list)
    for k in P: d[grp(idx[k])].append(100 * (P[k] - B[k]))
    for c, v in d.items(): per[c].append(st.mean(v))
out['FM1'] = {'name': 'fleeting memory 10M, 9 paired seeds, planned scoring'}
for c, v in per.items():
    m, se = st.mean(v), st.stdev(v) / len(v) ** .5
    out['FM1'][c] = {'mean_points': round(m, 2), 't95_ci': [round(m - 2.306 * se, 2), round(m + 2.306 * se, 2)], 'per_seed': [round(x, 2) for x in v]}
json.dump(out, open(f'{R}/external/class_split.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
