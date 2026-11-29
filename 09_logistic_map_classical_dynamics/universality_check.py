import math
import numpy as np
import matplotlib.pyplot as plt

def sine_map(r, x):
    return r * math.sin(math.pi * x)

def detect_period(f, r, x0=0.3, n_discard=3000, n_tail=2000, tol=1e-9, max_power=7):
    x = x0
    for _ in range(n_discard):
        x = f(r, x)
    tail = []
    for _ in range(n_tail):
        x = f(r, x)
        tail.append(x)
    tail = np.array(tail)
    for k in range(max_power + 1):
        p = 2 ** k
        if 2 * p > n_tail:
            break
        a = tail[-p:]
        b = tail[-2 * p:-p]
        if np.max(np.abs(a - b)) < tol:
            return p
    return None

# ---- Step 1: coarse scan to find approximate bifurcation brackets ----
print("Scanning sine map r in [0.6, 1.0] for period changes...")
R_SCAN = np.linspace(0.6, 1.0, 2000)
periods = [detect_period(sine_map, r, n_discard=1000, n_tail=512, tol=1e-7) for r in R_SCAN]

brackets = []
prev_p = periods[0]
for i in range(1, len(R_SCAN)):
    p = periods[i]
    if p is not None and prev_p is not None and p == 2 * prev_p:
        brackets.append((R_SCAN[i-1], R_SCAN[i], prev_p, p))
        print(f"  found transition {prev_p} -> {p} near r={R_SCAN[i]:.4f}")
    if p is not None:
        prev_p = p

# ---- Step 2: refine each bracket via bisection ----
def find_bifurcation(f, r_lo, r_hi, p_lo, p_hi, iters=60, **kwargs):
    for _ in range(iters):
        r_mid = (r_lo + r_hi) / 2
        p_mid = detect_period(f, r_mid, **kwargs)
        if p_mid is None or p_mid >= p_hi:
            r_hi = r_mid
        else:
            r_lo = r_mid
    return (r_lo + r_hi) / 2

r_vals = []
for r_lo, r_hi, p_lo, p_hi in brackets[:5]:
    r_bif = find_bifurcation(sine_map, r_lo, r_hi, p_lo, p_hi, n_discard=4000, n_tail=2000, tol=1e-10)
    r_vals.append(r_bif)
    print(f"period {p_lo} -> {p_hi}:  r = {r_bif:.8f}")

print("\nFeigenbaum ratios for the SINE map (should also approach 4.6692...):")
for i in range(1, len(r_vals) - 1):
    delta = (r_vals[i] - r_vals[i-1]) / (r_vals[i+1] - r_vals[i])
    print(f"  (r{i} - r{i-1}) / (r{i+1} - r{i}) = {delta:.5f}")

# ---- Bonus: sine map's own bifurcation diagram, for visual confirmation ----
def attractor_points(f, r, x0=0.3, n_discard=500, n_keep=200):
    x = x0
    for _ in range(n_discard):
        x = f(r, x)
    pts = []
    for _ in range(n_keep):
        x = f(r, x)
        pts.append(x)
    return pts

R_PLOT = np.linspace(0.6, 1.0, 1200)
rs, xs = [], []
for r in R_PLOT:
    pts = attractor_points(sine_map, r)
    rs.extend([r] * len(pts))
    xs.extend(pts)

fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(rs, xs, ',', color='#1f6feb', alpha=0.4, markersize=0.5)
for i, r_bif in enumerate(r_vals):
    ax.axvline(r_bif, color='#d1242f', linestyle='--', linewidth=0.8, alpha=0.7)
ax.set_xlabel('r')
ax.set_ylabel('long-run attractor values x_n')
ax.set_title('Bifurcation diagram of the SINE map f(x) = r·sin(πx)')
plt.tight_layout()
out_path = "universality_check.png"
plt.savefig(out_path, dpi=150)
print(f"\nSaved plot to {out_path}")
