"""Supplementary File S3 
- reproduces the numerical results reported in the Results section (SOVO v1.0) in 
Popescu-Bodorin, N., Mocanu, V., Dumbravescu, D.G., Dervishi, R., Togher, M. & Balas, V.E. (2026). Formalising and Quantifying Cross-Disciplinary Value in Stock Market Operations: An OWL 2 Ontology with Aggregation-Sensitive Confidence Analysis (in Proc. of Intl. Conf. Unbordering Disciplinarity, 2026). https://github.com/bodorin/Cross-disciplinary-value-creation-in-stock-market-operations

Requires numpy, scipy, pandas. Run: python S3_SOVO_analysis.py
"""
import numpy as np, pandas as pd
from scipy.stats import norm

parent = {
 'ProbabilityTheory':'AppliedMath','StochasticCalculus':'AppliedMath','LinearAlgebra':'AppliedMath','OptimizationTheory':'AppliedMath','TimeSeriesAnalysis':'AppliedMath',
 'AlgorithmDesign':'ComputerScience','DataStructures':'ComputerScience','MachineLearning':'ComputerScience','HighFreqTradingSystems':'ComputerScience','DatabaseManagement':'ComputerScience','Cybersecurity':'ComputerScience',
 'AssetPricingTheory':'Finance','PortfolioTheory':'Finance','MarketMicrostructure':'Finance','DerivativesPricing':'Finance','RiskMgmtFrameworks':'Finance',
 'FinancialStmtAnalysis':'Accounting','RatioAnalysis':'Accounting','AuditingStandards':'Accounting','TaxAccounting':'Accounting','CashFlowAnalysis':'Accounting','CorporateValuation':'Accounting'}
RE,RR,CE,SP,CA,SC = 'ReturnEnhancement','RiskReduction','CostEfficiency','SpeedOfExecution','ComplianceAccuracy','Scalability'
SS,TE,PR,RM,PA,RG = 'StockSelection','TradeExecution','PortfolioRebalancing','RiskMonitoring','PerformanceAttribution','RegulatoryReporting'
contrib = [
 ('ProbabilityTheory',RM,[RR]),('StochasticCalculus',RM,[RR]),('LinearAlgebra',PR,[RR]),('LinearAlgebra',PA,[CA]),
 ('OptimizationTheory',PR,[RE,RR]),('OptimizationTheory',TE,[CE]),('TimeSeriesAnalysis',SS,[RE,RR]),('TimeSeriesAnalysis',RM,[RR]),
 ('AlgorithmDesign',TE,[SP,CE]),('DataStructures',TE,[SP]),('MachineLearning',SS,[RE]),('MachineLearning',RM,[RR]),
 ('HighFreqTradingSystems',TE,[SP,CE]),('DatabaseManagement',RG,[CA,SC]),('Cybersecurity',TE,[RR]),('Cybersecurity',RG,[CA]),
 ('AssetPricingTheory',SS,[RE]),('PortfolioTheory',PR,[RE,RR]),('PortfolioTheory',PA,[RR]),('MarketMicrostructure',TE,[CE]),
 ('DerivativesPricing',RM,[RR]),('RiskMgmtFrameworks',RM,[RR,CA]),('RiskMgmtFrameworks',RG,[CA]),
 ('FinancialStmtAnalysis',SS,[RE,RR]),('FinancialStmtAnalysis',RM,[RR]),('FinancialStmtAnalysis',RG,[CA]),('RatioAnalysis',SS,[RR]),
 ('AuditingStandards',RG,[CA]),('TaxAccounting',PR,[CE]),('TaxAccounting',RG,[CA]),
 ('CashFlowAnalysis',SS,[RE]),('CashFlowAnalysis',RM,[RR]),('CashFlowAnalysis',PA,[RE]),('CorporateValuation',SS,[RE])]
reported = {'AuditingStandards':0.83,'MarketMicrostructure':0.82,'TimeSeriesAnalysis':0.81,'HighFreqTradingSystems':0.79,'PortfolioTheory':0.76,
 'CashFlowAnalysis':0.74,'FinancialStmtAnalysis':0.71,'DataStructures':0.62,'TaxAccounting':0.59,'MachineLearning':0.58}
LO, HI = 0.62, 0.74; MID = (LO+HI)/2
ops = [SS,TE,PR,RM,PA,RG]; dims = [RE,RR,CE,SP,CA,SC]; fam = ['AppliedMath','ComputerScience','Finance','Accounting']
score = lambda d: reported.get(d, MID)
contributors = lambda op: sorted({d for d,o,_ in contrib if o == op})
dim_contributors = lambda v: sorted({d for d,o,vs in contrib if v in vs})

AGG = {
 'T_P':  lambda c: np.prod(c, -1),
 'T_M':  lambda c: np.min(c, -1),
 'M_G':  lambda c: np.exp(np.mean(np.log(c), -1)),
 'M_A':  lambda c: np.mean(c, -1),
 'M_G^d':lambda c: 1-np.exp(np.mean(np.log(1-c), -1)),
 'max':  lambda c: np.max(c, -1),
 'S_P':  lambda c: 1-np.prod(1-c, -1)}

def main():
    rng = np.random.default_rng(20260521); N = 20000
    print("Worked example (0.59,0.37,0.53,0.33):", {k: round(float(f(np.array([.59,.37,.53,.33]))),3) for k,f in AGG.items()})
    draws = {d: (np.full(N, reported[d]) if d in reported else rng.uniform(LO, HI, N)) for d in parent}
    rows = []
    for op in ops:
        dl = contributors(op); c = np.array([score(d) for d in dl]); M = np.column_stack([draws[d] for d in dl])
        r = {'Operation': op, 'n': len(dl), **{k: float(f(c)) for k,f in AGG.items()}, 'residual_SP': float(np.prod(1-c))}
        for k in ['M_G','M_G^d']: r[k+'_95'] = np.percentile(AGG[k](M), [2.5, 97.5]).round(3).tolist()
        rows.append(r)
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    rows = []
    for v in dims:
        dl = dim_contributors(v); c = np.array([score(d) for d in dl])
        rows.append({'Dimension': v, 'n_disc': len(dl), 'n_fam': len({parent[d] for d in dl}), **{k: round(float(f(c)),3) for k,f in AGG.items()}})
    print(pd.DataFrame(rows).to_string(index=False))
    for op in ops:  # weak links and Birnbaum importance under S_P
        dl = contributors(op); c = np.array([score(d) for d in dl]); i = int(np.argmin(c))
        rest = np.delete(c, i); bi = [np.prod(1-np.delete(c, j)) for j in range(len(c))]
        print(op, 'weakest', dl[i], 'dGM %+.3f' % (AGG['M_G'](rest)-AGG['M_G'](c)), 'dDGM %+.3f' % (AGG['M_G^d'](rest)-AGG['M_G^d'](c)),
              'dSP %+.2e' % (AGG['S_P'](rest)-AGG['S_P'](c)), '| max Birnbaum', dl[int(np.argmax(bi))], '%.2e' % max(bi))
    for F in fam:  # family ablation, eq. (6)
        print('remove', F, {op: round(1/np.prod([1-score(d) for d in contributors(op) if parent[d] == F]), 1) for op in ops})
    r2 = np.random.default_rng(7); Nc = 400000
    for op in ops:  # Gaussian copula (Sensitivity to Dependence)
        c = np.array([score(d) for d in contributors(op)]); out = []
        z0 = r2.standard_normal((Nc, 1)); e = r2.standard_normal((Nc, len(c)))
        for rho in [0, .1, .25, .5, .75, .9, 1.0]:
            S = (np.sqrt(rho)*z0 + np.sqrt(1-rho)*e) < norm.ppf(c)
            out.append((rho, round(S.any(1).mean(), 4), round(S.all(1).mean(), 4)))
        print(op, out)

if __name__ == '__main__':
    main()
