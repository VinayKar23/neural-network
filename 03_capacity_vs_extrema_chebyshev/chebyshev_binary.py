import math
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from binary_search_capacity import binary_search_min_capacity

def chebyshev_value(k, x):
    n = k + 1
    x_unit = min(1.0, max(-1.0, 2 * x - 1))
    y = math.cos(n * math.acos(x_unit))
    return (y + 1) / 2

K_LADDER = [1, 2, 3, 4, 5, 6]

results = []
for k in K_LADDER:
    fn = (lambda x, k=k: chebyshev_value(k, x))
    r = binary_search_min_capacity(fn, log_prefix=f"k={k}")
    r['k'] = k
    results.append(r)
    status = f"h={r['h']}" if r['reached'] else f"NOT reached (h={r['h']})"
    print(f"==> k={k}: {status}  monotonicity_ok={r['monotonicity_ok']}", flush=True)

print("\nSummary:")
for r in results:
    print(r)

fig, ax = plt.subplots(figsize=(7, 5))
ks = [r['k'] for r in results]
hs = [r['h'] for r in results]
colors = ['#1f6feb' if r['reached'] else '#d1242f' for r in results]
edgecolors = ['none' if r['monotonicity_ok'] else '#b08800' for r in results]
linewidths = [0 if r['monotonicity_ok'] else 2 for r in results]

ax.plot(ks, hs, color='#888888', linewidth=1, zorder=1)
ax.scatter(ks, hs, c=colors, s=70, zorder=2, edgecolors=edgecolors, linewidths=linewidths)
for r in results:
    flag = '' if r['reached'] else ' (not reached)'
    flag += '' if r['monotonicity_ok'] else ' [non-mono]'
    ax.annotate(f"h={r['h']}{flag}", (r['k'], r['h']), textcoords="offset points", xytext=(0, 8), fontsize=8, ha='center')
ax.set_xlabel('number of interior extrema (k)')
ax.set_ylabel('minimum hidden_size to reach avg train loss < 0.002')
ax.set_title('Minimum capacity vs. extrema count (Chebyshev, binary search + LR decay)')
ax.set_xticks(ks)

out_path = "chebyshev_binary.png"
plt.tight_layout()
plt.savefig(out_path, dpi=150)
print(f"\nSaved plot to {out_path}")
