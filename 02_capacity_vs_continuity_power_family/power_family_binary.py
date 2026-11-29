import math
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from binary_search_capacity import binary_search_min_capacity

N_LADDER = [0, 1/15, 1/8, 1/5, 1/3, 1/2, 1, 2, 3, 5, 8, 15]

results = []
for n_exp in N_LADDER:
    fn = (lambda x, n=n_exp: x ** n)
    r = binary_search_min_capacity(fn, log_prefix=f"n={n_exp:.3f}")
    r['n'] = n_exp
    results.append(r)
    status = f"h={r['h']}" if r['reached'] else f"NOT reached (h={r['h']})"
    mono = r['monotonicity_ok']
    print(f"==> n={n_exp:.3f}: {status}  monotonicity_ok={mono}", flush=True)

print("\nSummary:")
for r in results:
    print(r)

fig, ax = plt.subplots(figsize=(8, 5.5))
pos_results = sorted([r for r in results if r['n'] > 0], key=lambda r: r['n'])
xs = [math.log(r['n']) for r in pos_results]
ys = [r['h'] for r in pos_results]
colors = ['#1f6feb' if r['reached'] else '#d1242f' for r in pos_results]
edgecolors = ['none' if r['monotonicity_ok'] else '#b08800' for r in pos_results]
linewidths = [0 if r['monotonicity_ok'] else 2 for r in pos_results]

ax.plot(xs, ys, color='#888888', linewidth=1, zorder=1)
ax.scatter(xs, ys, c=colors, s=60, zorder=2, edgecolors=edgecolors, linewidths=linewidths)
for r, x in zip(pos_results, xs):
    flag = '' if r['reached'] else ' (not reached)'
    flag += '' if r['monotonicity_ok'] else ' [non-monotonic]'
    ax.annotate(f"n={r['n']:.2f}{flag}", (x, r['h']), textcoords="offset points", xytext=(0, 8), fontsize=7, ha='center')

const_result = next(r for r in results if r['n'] == 0)
ax.axhline(const_result['h'], color='#444444', linestyle=':', linewidth=1)
ax.annotate(f"n=0 (constant): h={const_result['h']}", (xs[0], const_result['h']),
            textcoords="offset points", xytext=(-40, -12), fontsize=8, color='#444444')
ax.axvline(0, color='#cccccc', linewidth=1, zorder=0)
ax.set_xlabel('log(n)   [negative = root family (concave), positive = power family (convex)]')
ax.set_ylabel('minimum hidden_size to reach avg train loss < 0.002')
ax.set_title('Minimum capacity vs. function shape (power family, binary search + LR decay)')

out_path = "power_family_binary.png"
plt.tight_layout()
plt.savefig(out_path, dpi=150)
print(f"\nSaved plot to {out_path}")
