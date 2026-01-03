import numpy as np

# Parameters
S0 = 100
K = 100
T = 1.0
r = 0.05
sigma = 0.20

def monte_carlo_price(paths=100000, steps=100):
    dt = T/steps
    payoffs = []
    for _ in range(paths):
        S = S0
        for _ in range(steps):
            Z = np.random.normal()
            S = S * np.exp((r - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z)
        payoffs.append(max(S - K, 0))
    return np.exp(-r*T)*np.mean(payoffs)

# Example runs
for paths in [500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]:
    price = monte_carlo_price(paths=paths)
    print(f"Monte Carlo ({paths} paths): {price:.4f}")
