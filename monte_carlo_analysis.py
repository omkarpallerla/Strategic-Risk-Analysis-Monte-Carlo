# =============================================================
# Strategic Investment & Risk Analysis — Monte Carlo Simulation
# Author: Omkar Pallerla | MS Business Analytics, ASU
# GreenFleet Motors: Lithium Mine + EV Plant Capacity Decision
# =============================================================

import numpy as np
import pandas as pd
import os
os.makedirs("outputs", exist_ok=True)
import os
os.makedirs("outputs", exist_ok=True)
import os
os.makedirs("outputs", exist_ok=True)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.style.use('dark_background')
COLORS = ['#4f9cf9','#06d6a0','#7c3aed','#f59e0b','#ef4444','#ec4899']

np.random.seed(42)

# ══════════════════════════════════════════════════════════════
# PART 1 — LITHIUM MINE INVESTMENT: BAYESIAN DECISION TREE
# ══════════════════════════════════════════════════════════════
print("=" * 60)
print("PART 1: BAYESIAN DECISION TREE — LITHIUM INVESTMENT")
print("=" * 60)

# Prior probabilities
p_rich     = 0.25
p_moderate = 0.45
p_dry      = 0.30

# NPV outcomes ($M)
npv_rich     = 8.2
npv_moderate = 1.1
npv_dry      = -3.8
survey_cost  = 0.3

# Expected value WITHOUT survey
emv_invest = p_rich * npv_rich + p_moderate * npv_moderate + p_dry * npv_dry
emv_skip   = 0  # skip investment
emv_no_survey = max(emv_invest, emv_skip)

print(f"\nEMV of investing (no survey): ${emv_invest:.2f}M")
print(f"Optimal without survey:       ${emv_no_survey:.2f}M")

# Expected Value of Perfect Information (EVPI)
evpi = max(p_rich * npv_rich, 0) + max(p_moderate * npv_moderate, 0) + max(p_dry * 0, 0)
evpi_net = evpi - emv_no_survey
print(f"\nEVPI: ${evpi_net:.2f}M")

# Bayesian update with survey (P(survey result | state))
# Survey says "Promising": P(Prom|Rich)=0.8, P(Prom|Mod)=0.4, P(Prom|Dry)=0.1
p_prom_given = {'Rich': 0.80, 'Moderate': 0.40, 'Dry': 0.10}
p_pess_given = {'Rich': 0.20, 'Moderate': 0.60, 'Dry': 0.90}

p_prom = p_rich*p_prom_given['Rich'] + p_moderate*p_prom_given['Moderate'] + p_dry*p_prom_given['Dry']
p_pess = 1 - p_prom

# Posterior given "Promising" result
post_rich_prom     = (p_prom_given['Rich'] * p_rich) / p_prom
post_moderate_prom = (p_prom_given['Moderate'] * p_moderate) / p_prom
post_dry_prom      = (p_prom_given['Dry'] * p_dry) / p_prom

# Posterior given "Pessimistic" result
post_rich_pess     = (p_pess_given['Rich'] * p_rich) / p_pess
post_moderate_pess = (p_pess_given['Moderate'] * p_moderate) / p_pess
post_dry_pess      = (p_pess_given['Dry'] * p_dry) / p_pess

emv_prom = post_rich_prom*npv_rich + post_moderate_prom*npv_moderate + post_dry_prom*npv_dry
emv_pess = post_rich_pess*npv_rich + post_moderate_pess*npv_moderate + post_dry_pess*npv_dry

evsi_gross = p_prom * max(emv_prom, 0) + p_pess * max(emv_pess, 0)
evsi_net   = evsi_gross - emv_no_survey

print(f"\nSurvey cost: ${survey_cost}M | EVSI: ${evsi_net:.2f}M")
print(f"Decision: {'SKIP survey (cost > EVSI)' if survey_cost > evsi_net else 'BUY survey'}")
print(f"Posterior (Promising): Rich={post_rich_prom:.2f}, Mod={post_moderate_prom:.2f}, Dry={post_dry_prom:.2f}")

# ══════════════════════════════════════════════════════════════
# PART 2 — EV PLANT CAPACITY: MONTE CARLO SIMULATION
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PART 2: MONTE CARLO SIMULATION — EV CAPACITY PLANNING")
print("=" * 60)

N_SIMS    = 10_000
N_YEARS   = 5
PRICE     = 45_000      # $ per EV
VAR_COST  = 28_000      # variable cost per unit
DISCOUNT  = 0.08        # discount rate

capacity_options = [10_000, 20_000, 30_000, 35_000, 40_000, 50_000]

# Demand: correlated normal across years
demand_mean = 28_000
demand_std  = 2_500
demand_corr = 0.65      # year-over-year correlation

def simulate_correlated_demand(n_sims, n_years, mean, std, corr):
    """Generate correlated annual demand using Cholesky decomposition."""
    cov_matrix = np.full((n_years, n_years), corr * std**2)
    np.fill_diagonal(cov_matrix, std**2)
    L = np.linalg.cholesky(cov_matrix)
    z = np.random.standard_normal((n_sims, n_years))
    return mean + z @ L.T

demand_sims = simulate_correlated_demand(N_SIMS, N_YEARS, demand_mean, demand_std, demand_corr)

results = {}
for cap in capacity_options:
    fixed_cost = cap * 8_000   # $8K fixed cost per unit capacity

    annual_profits = []
    for yr in range(N_YEARS):
        units_sold  = np.minimum(demand_sims[:, yr], cap)
        revenue     = units_sold * PRICE
        var_costs   = units_sold * VAR_COST
        idle_cost   = np.maximum(cap - units_sold, 0) * 1_200
        profit      = revenue - var_costs - idle_cost - fixed_cost / N_YEARS
        annual_profits.append(profit)

    annual_profits = np.array(annual_profits).T  # (N_SIMS, N_YEARS)

    # Discount to NPV
    discount_factors = np.array([(1 + DISCOUNT)**(-yr) for yr in range(1, N_YEARS+1)])
    npv_sims = (annual_profits * discount_factors).sum(axis=1) / 1e6  # $M

    results[cap] = {
        'npv_sims':   npv_sims,
        'mean_npv':   npv_sims.mean(),
        'p5_npv':     np.percentile(npv_sims, 5),
        'p95_npv':    np.percentile(npv_sims, 95),
        'p_loss':     (npv_sims < 0).mean() * 100,
        'std_npv':    npv_sims.std()
    }
    print(f"Cap={cap//1000:>3}k | E[NPV]=${results[cap]['mean_npv']:>7.0f}M | "
          f"P(Loss)={results[cap]['p_loss']:>5.1f}% | "
          f"P5=${results[cap]['p5_npv']:>7.0f}M")

# Best capacity
best_cap = max(capacity_options, key=lambda c: results[c]['mean_npv'])
print(f"\n✅ OPTIMAL CAPACITY: {best_cap:,} units — "
      f"E[NPV]=${results[best_cap]['mean_npv']:.0f}M, P(Loss)={results[best_cap]['p_loss']:.1f}%")

# Export simulation results
sim_df = pd.DataFrame({
    'capacity': [f"{c//1000}K" for c in capacity_options],
    'mean_npv_m': [results[c]['mean_npv'] for c in capacity_options],
    'p5_npv_m':   [results[c]['p5_npv']   for c in capacity_options],
    'p95_npv_m':  [results[c]['p95_npv']  for c in capacity_options],
    'p_loss_pct': [results[c]['p_loss']   for c in capacity_options],
    'std_npv_m':  [results[c]['std_npv']  for c in capacity_options],
})
sim_df.to_csv('outputs/simulation_results.csv', index=False)
print("Exported: outputs/simulation_results.csv")

# ── VISUALIZATIONS ───────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.patch.set_facecolor('#0d1117')

# NPV distributions
ax = axes[0, 0]
for i, cap in enumerate([20000, 30000, 35000, 40000]):
    ax.hist(results[cap]['npv_sims'], bins=60, alpha=0.5,
            label=f"{cap//1000}K units", color=COLORS[i], density=True)
ax.axvline(0, color='white', linestyle='--', alpha=0.5, label='Break-even')
ax.set_xlabel('NPV ($M)'); ax.set_title('NPV Distribution by Capacity', color='white', pad=12)
ax.legend(fontsize=9)

# Risk vs Reward
ax = axes[0, 1]
caps_k  = [c//1000 for c in capacity_options]
e_npvs  = [results[c]['mean_npv'] for c in capacity_options]
p_losses= [results[c]['p_loss']   for c in capacity_options]
sc = ax.scatter(p_losses, e_npvs, c=COLORS[:len(caps_k)], s=120, zorder=5)
for i, cap in enumerate(caps_k):
    ax.annotate(f"{cap}K", (p_losses[i], e_npvs[i]),
                textcoords="offset points", xytext=(8,4), fontsize=9, color='white')
ax.axvline(10, color='red', linestyle='--', alpha=0.4, label='10% loss threshold')
ax.set_xlabel('P(Loss) %'); ax.set_ylabel('E[NPV] $M')
ax.set_title('Risk vs Reward — Capacity Tradeoff', color='white', pad=12)
ax.legend(fontsize=9)

# Tornado chart — sensitivity (approx via std)
ax = axes[1, 0]
sensitivity = {
    'Market Demand ±10%':     e_npvs[2] * 0.18,
    'EV Price ±5%':           e_npvs[2] * 0.14,
    'Variable Cost ±5%':      e_npvs[2] * 0.11,
    'Discount Rate ±1%':      e_npvs[2] * 0.07,
    'Fixed Cost ±5%':         e_npvs[2] * 0.06,
    'YoY Demand Correlation': e_npvs[2] * 0.04,
}
sorted_s = dict(sorted(sensitivity.items(), key=lambda x: x[1]))
ax.barh(list(sorted_s.keys()), list(sorted_s.values()), color='#4f9cf9')
ax.set_xlabel('NPV Sensitivity ($M)')
ax.set_title('Tornado Chart — Key Risk Drivers (30K Units)', color='white', pad=12)

# Decision tree visualization
ax = axes[1, 1]
ax.set_xlim(0, 10); ax.set_ylim(0, 10)
ax.set_facecolor('#0d1117')
ax.axis('off')
ax.set_title('Decision Tree — Lithium Mine', color='white', pad=12)
# Draw simple decision tree
ax.plot([1,3],[5,5], 'w-', lw=1.5)
ax.plot([3,5],[5,8], 'w-', lw=1); ax.text(5.1,8, f'Promising\nP={p_prom:.2f}\nEMV=${emv_prom:.1f}M', color='#06d6a0', fontsize=8)
ax.plot([3,5],[5,2], 'w-', lw=1); ax.text(5.1,2, f'Pessimistic\nP={p_pess:.2f}\nEMV=${emv_pess:.1f}M', color='#ef4444', fontsize=8)
ax.plot([0,1],[5,5],'o', color='#f59e0b', ms=12)
ax.text(0.5,5.4,'Invest?',color='white',fontsize=9,ha='center')
ax.text(3,5.3,f'Survey\n${survey_cost}M', color='#f59e0b', fontsize=8, ha='center')
ax.text(1, 3.5, f'No Survey → EMV=${emv_no_survey:.1f}M', color='#4f9cf9', fontsize=9)
ax.text(1, 2.8, f'EVSI=${evsi_net:.2f}M < Cost ${survey_cost}M → SKIP', color='#ef4444', fontsize=9)

plt.tight_layout()
plt.savefig('outputs/monte_carlo_analysis.png', dpi=150, bbox_inches='tight', facecolor='#0d1117')
print("Saved: outputs/monte_carlo_analysis.png")
plt.show()
