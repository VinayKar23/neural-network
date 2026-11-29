import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
import matplotlib.pyplot as plt
from binary_search_capacity import binary_search_min_capacity

def square_wave(p):
    def fn(x, p=p):
        # x in [0,1] maps to index 0..99 on a 100-point grid
        i = round(x * 99)
        phase = i % p
        return 1.0 if phase < p / 2 else 0.0
    return fn

PERIODS = [2, 4, 8, 16, 32, 50, 100]

results = []
for p in PERIODS:
    fn = square_wave(p)
    r = binary_search_min_capacity(fn, log_prefix=f"p={p}")
    r['p'] = p
    results.append(r)
    print(f"==> p={p}: h={r['h']} reached={r['reached']}", flush=True)

print("\nSummary:")
for r in results:
    print(r)

fig, ax = plt.subplots(figsize=(8, 5.5))
ps = [r['p'] for r in results]
hs = [r['h'] for r in results]
colors = ['#1f6feb' if r['reached'] else '#d1242f' for r in results]
ax.plot(ps, hs, color='#888888', linewidth=1, zorder=1)
ax.scatter(ps, hs, c=colors, s=70, zorder=2)
for r in results:
    flag = '' if r['reached'] else ' (not reached)'
    ax.annotate(f"h={r['h']}{flag}", (r['p'], r['h']), textcoords="offset points", xytext=(0, 8), fontsize=8, ha='center')
ax.set_xscale('log', base=2)
ax.set_xlabel('period p (number of index steps per full cycle)')
ax.set_ylabel('minimum hidden_size (dual train+test criterion)')
ax.set_title('Square-wave period vs. minimum capacity\n(p=2 = alternates every step, matching a period-2 logistic-map orbit)')

out_path = "oscillation_period_sweep.png"
plt.tight_layout()
plt.savefig(out_path, dpi=150)
print(f"\nSaved plot to {out_path}")
