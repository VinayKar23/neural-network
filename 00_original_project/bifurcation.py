import matplotlib.pyplot as plt

def logistic_map(r, x0, n):
    """
    Generates the logistic map data.
    
    Parameters:
        r (float): Growth rate parameter.
        x0 (float): Initial value of x (0 < x0 < 1).
        n (int): Number of iterations.
        
    Returns:
        list: Iteration indices (n).
        list: Logistic map values (x_n).
    """
    x_values = [x0]
    for i in range(1, n):
        x_next = r * x_values[-1] * (1 - x_values[-1])
        x_values.append(x_next)
    return list(range(n)), x_values

# Parameters
r = 3.78 # Growth rate
x0 = 0.2  # Initial value of x
n = 100  # Number of iterations

# Generate logistic map data
iterations, x_values = logistic_map(r, x0, n)

# Plotting
plt.figure(figsize=(10, 6))
plt.plot(iterations, x_values, marker="o", linestyle="-", color="b", label=f"$r={r}$")
plt.title("Logistic Map: $x_n$ vs $n$", fontsize=14)
plt.xlabel("$n$ (Iterations)", fontsize=12)
plt.ylabel("$x_n$", fontsize=12)
plt.grid(alpha=0.3)
plt.legend(fontsize=12)
plt.tight_layout()
plt.show()
