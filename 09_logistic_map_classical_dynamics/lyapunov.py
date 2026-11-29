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

def lyapunov_exponent(r, x0=0.2, n_discard=1000, n_accum=5000):
    x = x0
    for _ in range(n_discard):
        x = r * x * (1 - x)
    total = 0.0
    for _ in range(n_accum):
        deriv = abs(r * (1 - 2 * x))
        deriv = max(deriv, 1e-12)
        total += np.log(deriv)
        x = r * x * (1 - x)
    return total / n_accum

R_VALUES = np.linspace(2.5, 4.0, 1200)

rs, xs = [], []
for r in R_VALUES:
    pts = attractor_points(r)
    rs.extend([r] * len(pts))
    xs.extend(pts)

lyap = [lyapunov_exponent(r) for r in R_VALUES]

bifurcations = {
    'r1': 2.99671614, 'r2': 3.44822717, 'r3': 3.54356051,
    'r4': 3.56418736, 'r5': 3.56866970,
}
chaos_onset = 3.569946
period3_window = 3.83

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), sharex=True, gridspec_kw={'height_ratios': [1.3, 1]})

ax1.plot(rs, xs, ',', color='#1f6feb', alpha=0.4, markersize=0.5)
ax1.set_ylabel('long-run attractor values x_n')
ax1.set_title('Bifurcation diagram (top) and Lyapunov exponent (bottom)')
ax1.set_ylim(0, 1.05)

ax2.plot(R_VALUES, lyap, color='#1f6feb', linewidth=1)
ax2.axhline(0, color='#444444', linewidth=1)
ax2.fill_between(R_VALUES, lyap, 0, where=np.array(lyap) > 0, color='#d1242f', alpha=0.15, label='chaotic (λ>0)')
ax2.fill_between(R_VALUES, lyap, 0, where=np.array(lyap) <= 0, color='#1f6feb', alpha=0.15, label='stable/periodic (λ≤0)')
ax2.set_ylabel('Lyapunov exponent λ(r)')
ax2.set_xlabel('r')
ax2.legend(loc='upper left', fontsize=8)
ax2.set_ylim(-2, 1)

for ax in (ax1, ax2):
    for label, r_bif in bifurcations.items():
        ax.axvline(r_bif, color='#d1242f', linestyle='--', linewidth=0.7, alpha=0.6)
    ax.axvline(chaos_onset, color='#444444', linestyle='-', linewidth=1.1)
    ax.axvline(period3_window, color='#238636', linestyle='-', linewidth=1.1)

ax1.text(chaos_onset, 1.07, 'chaos onset', rotation=90, fontsize=8, color='#444444', ha='right', va='bottom')
ax1.text(period3_window, 1.07, 'period-3 window', rotation=90, fontsize=8, color='#238636', ha='left', va='bottom')

ax1.set_xlim(2.5, 4.0)
plt.tight_layout()
out_path = "lyapunov.png"
plt.savefig(out_path, dpi=160)
print(f"Saved plot to {out_path}")

print("\nSanity checks:")
idx_period3 = np.argmin(np.abs(R_VALUES - period3_window))
print(f"Lyapunov at period-3 window (r={period3_window}): {lyap[idx_period3]:.4f} (expect negative)")
idx_chaos = np.argmin(np.abs(R_VALUES - 3.9))
print(f"Lyapunov at r=3.9 (deep chaos): {lyap[idx_chaos]:.4f} (expect positive)")
idx_fixed = np.argmin(np.abs(R_VALUES - 2.8))
print(f"Lyapunov at r=2.8 (fixed point): {lyap[idx_fixed]:.4f} (expect negative)")
