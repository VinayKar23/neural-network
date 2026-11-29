import numpy as np
import matplotlib.pyplot as plt

def attractor_points(r, x0=0.2, n_discard=500, n_keep=200):
    x = x0
    for _ in range(n_discard):
        x = r * x * (1 - x)
    pts = []
    for _ in range(n_keep):
        x = r * x * (1 - x)
        pts.append(x)
    return pts

R_VALUES = np.linspace(2.5, 4.0, 1500)

rs, xs = [], []
for r in R_VALUES:
    pts = attractor_points(r)
    rs.extend([r] * len(pts))
    xs.extend(pts)

# precise bifurcation points found earlier (classical bisection, feigenbaum.py)
bifurcations = {
    'r1 (1->2)': 2.99671614,
    'r2 (2->4)': 3.44822717,
    'r3 (4->8)': 3.54356051,
    'r4 (8->16)': 3.56418736,
    'r5 (16->32)': 3.56866970,
}
chaos_onset = 3.569946
period3_window = 3.83

fig, ax = plt.subplots(figsize=(12, 7))
ax.plot(rs, xs, ',', color='#1f6feb', alpha=0.4, markersize=0.5)

for label, r_bif in bifurcations.items():
    ax.axvline(r_bif, color='#d1242f', linestyle='--', linewidth=0.8, alpha=0.7)
    ax.text(r_bif, 1.02, label, rotation=90, fontsize=7, color='#d1242f', ha='right', va='bottom')

ax.axvline(chaos_onset, color='#444444', linestyle='-', linewidth=1.2)
ax.text(chaos_onset, 1.02, 'chaos onset (r∞≈3.570)', rotation=90, fontsize=8, color='#444444', ha='right', va='bottom')

ax.axvline(period3_window, color='#238636', linestyle='-', linewidth=1.2)
ax.text(period3_window, 1.02, 'period-3 window', rotation=90, fontsize=8, color='#238636', ha='left', va='bottom')

ax.set_xlabel('r')
ax.set_ylabel('long-run attractor values x_n')
ax.set_title('Bifurcation diagram of the logistic map, with computed bifurcation points overlaid')
ax.set_xlim(2.5, 4.0)
ax.set_ylim(0, 1.05)

out_path = "bifurcation_diagram.png"
plt.tight_layout()
plt.savefig(out_path, dpi=160)
print(f"Saved plot to {out_path}")
