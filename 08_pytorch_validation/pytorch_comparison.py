import math
import numpy as np
import torch
import torch.nn as nn

def chebyshev_value(k, x):
    n = k + 1
    xu = min(1.0, max(-1.0, 2 * x - 1))
    return (math.cos(n * math.acos(xu)) + 1) / 2

def true_step(x):
    return 0.0 if x < 0.5 else 1.0

CASES = [
    ("n=1 (easy; ours: h=1)", lambda x: x ** 1),
    ("n=0.067 (hard; ours: not reached@30)", lambda x: x ** (1/15)),
    ("chebyshev k=5 (hard; ours: h=25)", lambda x: chebyshev_value(5, x)),
    ("true step (hardest; ours: not reached@30)", true_step),
]

HIDDEN_SIZES = [1, 2, 3, 5, 8, 15, 25, 30]
SEEDS = [1, 2, 3]
EPOCHS = 3000
LR = 0.01
THRESHOLD = 0.002

for case_name, fn in CASES:
    print(f"\n=== {case_name} ===")
    X = np.linspace(0, 1, 100)
    Y = np.array([fn(x) for x in X], dtype=np.float32)
    first_crossing = None
    for h in HIDDEN_SIZES:
        train_losses, test_losses = [], []
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng = np.random.RandomState(seed)
            idx = rng.permutation(100)
            train_idx, test_idx = idx[:80], idx[80:]
            Xt = torch.tensor(X[train_idx], dtype=torch.float32).reshape(-1, 1)
            Yt = torch.tensor(Y[train_idx], dtype=torch.float32).reshape(-1, 1)
            Xte = torch.tensor(X[test_idx], dtype=torch.float32).reshape(-1, 1)
            Yte = torch.tensor(Y[test_idx], dtype=torch.float32).reshape(-1, 1)

            model = nn.Sequential(nn.Linear(1, h), nn.Sigmoid(), nn.Linear(h, 1))
            opt = torch.optim.Adam(model.parameters(), lr=LR)
            loss_fn = nn.MSELoss()
            for epoch in range(EPOCHS):
                opt.zero_grad()
                pred = model(Xt)
                loss = loss_fn(pred, Yt)
                loss.backward()
                opt.step()
            with torch.no_grad():
                train_losses.append(loss_fn(model(Xt), Yt).item())
                test_losses.append(loss_fn(model(Xte), Yte).item())
        avg_train = sum(train_losses) / len(train_losses)
        avg_test = sum(test_losses) / len(test_losses)
        passed = avg_train < THRESHOLD and avg_test < THRESHOLD
        print(f"  h={h:>3}  avg_train={avg_train:.5f}  avg_test={avg_test:.5f}  {'PASS' if passed else ''}", flush=True)
        if passed and first_crossing is None:
            first_crossing = h
    print(f"  ==> PyTorch+Adam minimum hidden_size (train+test<{THRESHOLD}): {first_crossing if first_crossing else 'not reached by 30'}")
