"""Post hoc exploratory checks requested in external review of draft v0.3 (9 Dec 2026).
Reads committed results only; reruns no registered analysis.
 E1: H1 slope with paradigm-cluster bootstrap and leave-one-paradigm-out.
 E2: diagnostic threshold sensitivity (exchange R2 and remainder share) for validation cases and published gains.
Output: results/nudge/exploratory_v04.json (E1) and results/exposure/external/threshold_sensitivity.json (E2)."""
import json, random, statistics as st, collections
random.seed(20261209)
# ---- E1
r = json.load(open('results/nudge/grid_analysis/results.json'))['H1']['raw']
cells = r['cells']
byp = collections.defaultdict(list)
for c in cells: byp[c['paradigm']].append((100 * c['predicted'], 100 * c['actual']))
def slope(pts):
    xs, ys = zip(*pts); mx, my = st.mean(xs), st.mean(ys)
    return sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x in xs)
def r2id(pts):
    ys = [y for _, y in pts]; my = st.mean(ys)
    return 1 - sum((y - x) ** 2 for x, y in pts) / sum((y - my) ** 2 for y in ys)
P = sorted(byp); allpts = [p for k in P for p in byp[k]]
boots = []
for _ in range(10000):
    pts = [p for k in (random.choice(P) for _ in P) for p in byp[k]]
    try: boots.append(slope(pts))
    except ZeroDivisionError: pass
boots.sort()
loo = {k: (round(slope([p for j in P if j != k for p in byp[j]]), 3), round(r2id([p for j in P if j != k for p in byp[j]]), 3)) for k in P}
E1 = {'slope': round(slope(allpts), 3), 'r2_identity': round(r2id(allpts), 3), 'n_paradigms': len(P),
      'paradigm_cluster_boot_ci95': [round(boots[249], 3), round(boots[9749], 3)],
      'leave_one_paradigm_out': loo,
      'note': 'registered CI resampled seeds; this resamples paradigms (9 clusters).'}
json.dump(E1, open('results/nudge/exploratory_v04.json', 'w'), indent=1)
print('E1', E1['slope'], E1['paradigm_cluster_boot_ci95'], 'LOO slope range', min(v[0] for v in loo.values()), max(v[0] for v in loo.values()), 'LOO R2 min', min(v[1] for v in loo.values()))
# ---- E2
X = 'results/exposure/external/'
rows = []
pc = json.load(open(X + 'positive_control/audit.json'))['pairs']
for k, v in pc.items():
    rows.append(('validation', k, v['D1']['overall_all_points'], v['D2']['r2_critical_forward'], v['D5']['rest_gain_points'], v['class']))
cc = json.load(open(X + 'causal_control/causal_control.json'))['n4']
for k, v in cc.items():
    rows.append(('validation', k, v['gain'], v['R2crit'], v['rest'], v['class']))
au = json.load(open(X + 'audit.json'))['pairs']
for k in ['M1', 'Y2']:
    v = au[k]; rows.append(('published', k, v['D1']['overall_all_points'], v['D2']['r2_critical_forward'], v['D5']['rest_gain_points'], v['class']))
g = json.load(open(X + 'generality/analysis/generality.json'))['comparisons']['FM1']
rows.append(('published', 'FM1', g['gain'], g['R2crit'], g['rest'], g['class']))
out = []
for kind, k, gain, r2, rest, cls in rows:
    share = rest / gain if gain else float('nan')
    out.append({'kind': kind, 'comparison': k, 'gain': round(gain, 2), 'R2crit': round(r2, 3), 'rest_gain': round(rest, 2), 'rest_share': round(share, 2), 'registered_class': cls})
    print(f'{kind:10s} {k:28s} gain {gain:6.2f} R2 {r2:6.3f} rest {rest:6.2f} share {share:5.2f} {cls}')
json.dump(out, open(X + 'threshold_sensitivity.json', 'w'), indent=1)
