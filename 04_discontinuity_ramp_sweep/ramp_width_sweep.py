import math
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from binary_search_capacity import binary_search_min_capacity

def make_ramp(width):
    a = 0.5 - width / 2
    b = 0.5 + width / 2
    def fn(x):
        if x < a:
            return 0.0
        elif x <= b:
            return (x - a) / (b - a)
        else:
            return 1.0
    return fn

def true_step(x):
    return 0.0 if x < 0.5 else 1.0

WIDTHS = [0.4, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005]

results = []
for width in WIDTHS:
    fn = make_ramp(width)
    r = binary_search_min_capacity(fn, log_prefix=f"width={width}")
    r['width'] = width
    results.append(r)
    print(f"==> width={width}: h={r['h']} reached={r['reached']}", flush=True)

r_step = binary_search_min_capacity(true_step, log_prefix="TRUE STEP")
r_step['width'] = 0.0
results.append(r_step)
print(f"==> TRUE STEP: h={r_step['h']} reached={r_step['reached']}", flush=True)

print("\nSummary:")
for r in results:
    print(r)

fig, ax = plt.subplots(figsize=(8, 5.5))
ws = [r['width'] for r in results]
hs = [r['h'] for r in results]
colors = ['#1f6feb' if r['reached'] else '#d1242f' for r in results]
ax.plot(ws, hs, color='#888888', linewidth=1, zorder=1)
ax.scatter(ws, hs, c=colors, s=70, zorder=2)
for r in results:
    label = f"w={r['width']:.3f}" if r['width'] > 0 else "TRUE STEP"
    flag = '' if r['reached'] else ' (not reached)'
    ax.annotate(f"{label}{flag}", (r['width'], r['h']), textcoords="offset points", xytext=(0, 8), fontsize=7, ha='center')
ax.set_xlabel('ramp width (0 = true discontinuity)')
ax.set_ylabel('minimum hidden_size to reach avg train loss < 0.002')
ax.set_title('Minimum capacity vs. ramp steepness, approaching a true step')

out_path = "ramp_width_sweep.png"
plt.tight_layout()
plt.savefig(out_path, dpi=150)
print(f"\nSaved plot to {out_path}")
