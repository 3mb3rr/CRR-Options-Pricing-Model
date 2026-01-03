import numpy as np
from math import comb
from scipy.stats import norm

# Parameters
S0 = 100   # initial stock price
K = 100    # strike price
T = 1.0    # maturity (years)
r = 0.05   # risk-free rate
sigma = 0.20  # volatility

# Black-Scholes price
d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
d2 = d1 - sigma*np.sqrt(T)
C_BS = S0*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

# Function: CRR price with N steps
def crr_price(N):
    dt = T/N
    u = np.exp(sigma*np.sqrt(dt))
    d = 1/u
    R = np.exp(r*dt)
    p = (R - d) / (u - d)
    
    total = 0.0
    for k in range(N+1):
        ST = S0 * (u**k) * (d**(N-k))
        payoff = max(ST - K, 0)
        total += comb(N, k) * (p**k) * ((1-p)**(N-k)) * payoff
    
    return total / (R**N)

# Generate data
N_values = [1, 2, 3, 5, 10, 25, 50, 100]
crr_prices = [crr_price(N) for N in N_values]

print("Black-Scholes Price:", round(C_BS, 4))
for N, price in zip(N_values, crr_prices):
    print(f"N={N}, CRR Price={price:.4f}")
