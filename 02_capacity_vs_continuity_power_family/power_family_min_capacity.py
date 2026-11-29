import math
import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from power_family_sweep import train_loss_for

N_LADDER = [0, 1/15, 1/8, 1/5, 1/3, 1/2, 1, 2, 3, 5, 8, 15]
SEEDS = [1, 2, 3]
THRESHOLD = 0.002
H_MAX = 25

results = []
for n_exp in N_LADDER:
    found_h = None
    last_avg = None
    for h in range(1, H_MAX + 1):
        losses = [train_loss_for(n_exp, h, seed=s) for s in SEEDS]
        avg_loss = sum(losses) / len(losses)
        last_avg = avg_loss
        print(f"n={n_exp:.3f} h={h:>2} avg_loss={avg_loss:.5f}", flush=True)
        if avg_loss < THRESHOLD:
            found_h = h
            break
    results.append({'n': n_exp, 'h': found_h if found_h is not None else H_MAX,
                     'reached': found_h is not None, 'avg_loss': last_avg})
    print(f"==> n={n_exp:.3f}: {'reached at h=' + str(found_h) if found_h else f'NOT reached by h={H_MAX} (last avg_loss={last_avg:.5f})'}", flush=True)

print("\nSummary:")
for r in results:
    print(r)

fig, ax = plt.subplots(figsize=(8, 5.5))
pos_results = [r for r in results if r['n'] > 0]
pos_results.sort(key=lambda r: r['n'])
xs = [math.log(r['n']) for r in pos_results]
ys = [r['h'] for r in pos_results]
colors = ['#1f6feb' if r['reached'] else '#d1242f' for r in pos_results]

ax.plot(xs, ys, color='#888888', linewidth=1, zorder=1)
ax.scatter(xs, ys, c=colors, s=50, zorder=2)
for r, x in zip(pos_results, xs):
    marker = '' if r['reached'] else ' (not reached)'
    ax.annotate(f"n={r['n']:.2f}{marker}", (x, r['h']), textcoords="offset points", xytext=(0, 8), fontsize=7, ha='center')

const_result = next(r for r in results if r['n'] == 0)
ax.axhline(const_result['h'], color='#444444', linestyle=':', linewidth=1)
ax.annotate(f"n=0 (constant): h={const_result['h']}", (xs[0], const_result['h']),
            textcoords="offset points", xytext=(-40, -12), fontsize=8, color='#444444')

ax.axvline(0, color='#cccccc', linewidth=1, zorder=0)
ax.set_xlabel('log(n)   [negative = root family (concave), positive = power family (convex)]')
ax.set_ylabel(f'minimum hidden_size to reach avg train loss < {THRESHOLD}')
ax.set_title('Minimum hidden-layer capacity vs. function shape (power family x^n)')

out_path = "power_family_min_capacity.png"
plt.tight_layout()
plt.savefig(out_path, dpi=150)
print(f"\nSaved plot to {out_path}")
