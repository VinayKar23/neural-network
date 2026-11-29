import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '_shared'))
from binary_search_capacity import binary_search_min_capacity

P_LADDER = [1.1, 1.2, 1.3, 1.5, 1.7, 1.9]

results = []
for p in P_LADDER:
    fn = (lambda x, p=p: x ** p)
    r = binary_search_min_capacity(fn, log_prefix=f"p={p}")
    r['p'] = p
    results.append(r)
    print(f"==> p={p}: h={r['h']} reached={r['reached']}", flush=True)

print("\nSummary (p in (1,2), bounded slope / singular curvature at x=0):")
for r in results:
    print(r)

# known reference points from the already-validated dual-criterion Phase 1 rerun
reference = [
    (1, 1), (2, 1), (3, 1), (5, 1), (8, 1), (15, 1),  # all h=1, fully smooth convex family
]

fig, ax = plt.subplots(figsize=(8, 5.5))
ps_new = [r['p'] for r in results]
hs_new = [r['h'] for r in results]
colors = ['#1f6feb' if r['reached'] else '#d1242f' for r in results]
ax.scatter(ps_new, hs_new, c=colors, s=70, zorder=3, label="x^p, p in (1,2): bounded slope, singular curvature")
for r in results:
    flag = '' if r['reached'] else ' (not reached)'
    ax.annotate(f"h={r['h']}{flag}", (r['p'], r['h']), textcoords="offset points", xytext=(0, 8), fontsize=8, ha='center')

ref_p = [r[0] for r in reference]
ref_h = [r[1] for r in reference]
ax.scatter(ref_p, ref_h, c='#238636', s=70, marker='s', zorder=2, label="x^n, n>=1: fully smooth (reference)")
for p, h in zip(ref_p, ref_h):
    ax.annotate(f"h={h}", (p, h), textcoords="offset points", xytext=(0, -14), fontsize=8, ha='center', color='#238636')

ax.set_xlabel('exponent p')
ax.set_ylabel('minimum hidden_size (dual train+test criterion)')
ax.set_title('Isolating curvature: bounded slope + singular 2nd derivative (p in (1,2))\nvs. fully smooth reference (p>=1 family)')
ax.legend(fontsize=8)
ax.set_xlim(0.9, 16)

out_path = "second_derivative_check.png"
plt.tight_layout()
plt.savefig(out_path, dpi=150)
print(f"\nSaved plot to {out_path}")
