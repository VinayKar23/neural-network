import numpy as np

def detect_period(r, x0=0.2, n_discard=3000, n_tail=2000, tol=1e-9, max_power=7):
    x = x0
    for _ in range(n_discard):
        x = r * x * (1 - x)
    tail = []
    for _ in range(n_tail):
        x = r * x * (1 - x)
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
    return None  # aperiodic / period too high to resolve

def find_bifurcation(r_lo, r_hi, p_lo, p_hi, iters=60, **kwargs):
    # r_lo has period p_lo, r_hi has period p_hi (p_hi = 2*p_lo). Bisect for the transition.
    for _ in range(iters):
        r_mid = (r_lo + r_hi) / 2
        p_mid = detect_period(r_mid, **kwargs)
        if p_mid is None or p_mid >= p_hi:
            r_hi = r_mid
        else:
            r_lo = r_mid
    return (r_lo + r_hi) / 2

# Known approximate brackets for the first several period-doubling points
brackets = [
    (2.9, 3.1, 1, 2),
    (3.1, 3.5, 2, 4),
    (3.5, 3.55, 4, 8),
    (3.55, 3.565, 8, 16),
    (3.565, 3.569, 16, 32),
]

r_vals = []
for r_lo, r_hi, p_lo, p_hi in brackets:
    r_bif = find_bifurcation(r_lo, r_hi, p_lo, p_hi, n_discard=4000, n_tail=2000, tol=1e-10)
    r_vals.append(r_bif)
    print(f"period {p_lo} -> {p_hi}:  r = {r_bif:.8f}")

print("\nFeigenbaum ratios (should approach 4.6692...):")
for i in range(1, len(r_vals) - 1):
    delta = (r_vals[i] - r_vals[i-1]) / (r_vals[i+1] - r_vals[i])
    print(f"  (r{i} - r{i-1}) / (r{i+1} - r{i}) = {delta:.5f}")
