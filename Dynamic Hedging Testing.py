# ==========================================
# Dynamic Hedging + Sensitivity: Full Script
# ==========================================
# Computes:
# 1) Hedging replication error vs N (mean, std, RMSE)
# 2) Error histogram data for N=25
# 3) Hedging RMSE vs N for multiple volatilities
# 4) Pricing error (CRR - continuous) at sample points
# 5) Prints LaTeX tables and pgfplots coordinates

import numpy as np
import pandas as pd
from scipy.stats import norm

# ---------- Parameters ----------
S0, K, T = 100.0, 100.0, 1.0
baseline_r = 0.05
baseline_sigma = 0.20

# ---------- Black–Scholes helpers ----------
def bs_price_call(S0, K, T, r, sigma):
    if T <= 0 or sigma <= 0:
        return max(S0 - K, 0.0)
    d1 = (np.log(S0/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S0*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

def bs_delta_call(S, K, T, r, sigma):
    if T <= 0 or sigma <= 0:
        return 1.0 if S > K else 0.0
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    return norm.cdf(d1)

# ---------- CRR price ----------
def crr_price_call(S0, K, T, r, sigma, N):
    dt = T/N
    u = np.exp(sigma*np.sqrt(dt))
    d = 1.0/u
    R = np.exp(r*dt)
    p = (R - d) / (u - d)
    # terminal payoffs
    k = np.arange(N+1)
    ST = S0 * (u**k) * (d**(N-k))
    payoff = np.maximum(ST - K, 0.0)
    # backward induction
    for _ in range(N):
        payoff = (p*payoff[1:] + (1.0-p)*payoff[:-1]) / R
    return float(payoff[0])

# ---------- Simulate risk-neutral GBM paths ----------
def simulate_gbm_paths(S0, T, r, sigma, steps, n_paths, seed=42):
    rng = np.random.default_rng(seed)
    dt = T/steps
    Z = rng.standard_normal((n_paths, steps))
    increments = (r - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z
    X = np.cumsum(increments, axis=1)
    S_paths = np.empty((n_paths, steps+1))
    S_paths[:, 0] = S0
    S_paths[:, 1:] = S0 * np.exp(X)
    return S_paths

# ---------- Dynamic hedging with BS delta ----------
def dynamic_hedge_error_bs_delta(S0, K, T, r, sigma, N, n_paths=10_000, seed=12345):
    dt = T/N
    R = np.exp(r*dt)
    S_paths = simulate_gbm_paths(S0, T, r, sigma, N, n_paths, seed=seed)
    C0 = bs_price_call(S0, K, T, r, sigma)
    errors = np.empty(n_paths)
    for i in range(n_paths):
        S = S_paths[i, 0]
        Delta = bs_delta_call(S, K, T, r, sigma)
        cash = C0 - Delta*S  # self-financing: V = Delta*S + cash

        for step in range(N):
            S_next = S_paths[i, step+1]
            # cash accrues at risk-free rate
            cash *= R
            S = S_next
            # rebalance except at maturity
            T_left = T - (step+1)*dt
            if T_left > 0:
                new_Delta = bs_delta_call(S, K, T_left, r, sigma)
                # buy/sell stock; cash decreases by (Delta change) * S
                cash -= (new_Delta - Delta) * S
                Delta = new_Delta

        V_T = Delta*S + cash
        payoff = max(S - K, 0.0)
        errors[i] = V_T - payoff
    return C0, errors

# =========================================================
# 1) Hedging replication error vs N (mean, std, RMSE table)
# =========================================================
N_list = [5, 10, 25, 50]
rows = []
for N in N_list:
    C0, errs = dynamic_hedge_error_bs_delta(S0, K, T, baseline_r, baseline_sigma,
                                            N, n_paths=10_000, seed=1000+N)
    rows.append({
        "N": N,
        "BS price C0": C0,
        "Mean error": float(np.mean(errs)),
        "Std error": float(np.std(errs, ddof=1)),
        "RMSE": float(np.sqrt(np.mean(errs**2))),
        "Median error": float(np.median(errs))
    })
df_rmse = pd.DataFrame(rows)
print("\n=== Hedging replication error vs N ===")
print(df_rmse.to_string(index=False))

# LaTeX table
print("\n% LaTeX table: replication error vs N")
print("\\begin{tabular}{@{}cccc@{}}")
print("\\toprule")
print("$N$ & Mean error & Std. error & RMSE \\\\")
print("\\midrule")
for _, r in df_rmse.iterrows():
    print(f"{int(r['N'])} & {r['Mean error']:.3f} & {r['Std error']:.3f} & {r['RMSE']:.3f} \\\\")
print("\\bottomrule\n\\end{tabular}")

# pgfplots coordinates for RMSE vs N
coords_rmse = " ".join(f"({int(r['N'])},{r['RMSE']:.3f})" for _, r in df_rmse.iterrows())
print("\n% pgfplots coordinates for RMSE vs N:")
print(f"\\addplot coordinates {{{coords_rmse}}};")

# ===================================================
# 2) Histogram data for N=25 (replication error bins)
# ===================================================
N_hist = 25
_, errs_hist = dynamic_hedge_error_bs_delta(S0, K, T, baseline_r, baseline_sigma,
                                            N_hist, n_paths=10_000, seed=777)
# choose symmetric bins around 0 for nice figure
bins = np.linspace(-2.5, 2.5, 11)  # 10 bins
counts, edges = np.histogram(errs_hist, bins=bins)
centers = 0.5*(edges[:-1] + edges[1:])

hist_coords = " ".join(f"({c:.2f},{n})" for c, n in zip(centers, counts))
print("\n=== Histogram (N=25) bin centers and counts ===")
for c, n in zip(centers, counts):
    print(f"center={c: .2f}, count={n}")
print("\n% pgfplots coordinates for histogram bars (x=center, y=count):")
print(f"\\addplot[draw=black, fill=orange!60] coordinates {{{hist_coords}}};")

# ==========================================================
# 3) Hedging RMSE vs N for multiple volatilities (r=0.05)
# ==========================================================
sigmas = [0.15, 0.20, 0.30]
Ns_sigma = [5, 25, 50]
rmse_by_sigma = {}
print("\n=== Hedging RMSE vs N by volatility (r=0.05) ===")
for sigma in sigmas:
    rmse_list = []
    for N in Ns_sigma:
        _, errs = dynamic_hedge_error_bs_delta(S0, K, T, baseline_r, sigma,
                                               N, n_paths=5_000, seed=700+int(100*sigma)+N)
        rmse = float(np.sqrt(np.mean(errs**2)))
        rmse_list.append((N, rmse))
    rmse_by_sigma[sigma] = rmse_list
    print(f"sigma={sigma}: " + ", ".join(f"N={N}->RMSE={rmse:.3f}" for N, rmse in rmse_list))

# pgfplots series (copy each line under an \addplot)
print("\n% pgfplots series for RMSE vs N by sigma:")
for sigma in sigmas:
    coords = " ".join(f"({N},{rmse:.3f})" for N, rmse in rmse_by_sigma[sigma])
    print(f"% sigma={sigma}")
    print(f"\\addplot coordinates {{{coords}}}; \\addlegendentry{{$\\sigma={sigma}$}}")

# ======================================================
# 4) Pricing error (CRR - continuous) for sample points
# ======================================================
samples = [
    (0.15, 0.01, 5),
    (0.15, 0.01, 25),
    (0.15, 0.05, 5),
    (0.20, 0.05, 25),
    (0.30, 0.05, 25),
]
rows = []
print("\n=== Pricing error samples (CRR - continuous) ===")
for sigma, r, N in samples:
    crr = crr_price_call(S0, K, T, r, sigma, N)
    bs  = bs_price_call(S0, K, T, r, sigma)
    rows.append({"sigma": sigma, "r": r, "N": N, "CRR": crr, "Continuous": bs, "Price error": crr - bs})
df_price_err = pd.DataFrame(rows)
print(df_price_err.to_string(index=False))

# LaTeX table for the sample pricing errors
print("\n% LaTeX table: pricing error samples")
print("\\begin{tabular}{@{}cccc@{}}")
print("\\toprule")
print("$\\sigma$ & $r$ & $N$ & Price error (CRR$-$continuous) \\\\")
print("\\midrule")
for _, r in df_price_err.iterrows():
    print(f"{r['sigma']:.2f} & {r['r']:.2f} & {int(r['N'])} & {r['Price error']:.3f} \\\\")
print("\\bottomrule\n\\end{tabular}")
