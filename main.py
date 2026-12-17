import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier, XGBRegressor
import xgboost as xgb
import shap
from statsmodels.tsa.arima.model import ARIMA
from scipy.stats import linregress

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# Simulate country preparedness indicators
countries = [f"Country_{i}" for i in range(1, 51)]
df = pd.DataFrame({
    'country': countries,
    'reserve_fund_pct_gdp': np.random.uniform(0.1, 2.5, 50),  # %
    'health_spending_per_capita': np.random.uniform(20, 400, 50),
    'insurance_coverage': np.random.uniform(0.1, 0.75, 50),
    'supply_chain_liquidity_index': np.random.beta(3, 2, 50),
    'past_response_time_days': np.random.uniform(10, 90, 50)
})



# Normalize all indicators to 0–1 scale
for col in df.columns[1:]:
    df[f'{col}_norm'] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())


# Apply WHO/World Bank-informed weights
weights = {
    'reserve_fund_pct_gdp_norm': 0.25,
    'health_spending_per_capita_norm': 0.20,
    'insurance_coverage_norm': 0.20,
    'supply_chain_liquidity_index_norm': 0.20,
    'past_response_time_days_norm': -0.15  # negative impact
}



# Invert response time (faster = better)
df['past_response_time_days_norm'] = 1 - df['past_response_time_days_norm']


# Compute weighted score
df['fiscal_preparedness_score'] = (
    df['reserve_fund_pct_gdp_norm'] * weights['reserve_fund_pct_gdp_norm'] +
    df['health_spending_per_capita_norm'] * weights['health_spending_per_capita_norm'] +
    df['insurance_coverage_norm'] * weights['insurance_coverage_norm'] +
    df['supply_chain_liquidity_index_norm'] * weights['supply_chain_liquidity_index_norm'] +
    df['past_response_time_days_norm'] * weights['past_response_time_days_norm']
)


# Categorize risk
df['risk_level'] = pd.cut(
    df['fiscal_preparedness_score'],
    bins=[-np.inf, 0.4, 0.7, np.inf],
    labels=['Low', 'Medium', 'High']
)

print("Top 5 Most Prepared Countries:")
print(df.sort_values('fiscal_preparedness_score', ascending=False)[['country', 'fiscal_preparedness_score', 'risk_level']].head(5))


# Visualization
plt.hist(df['fiscal_preparedness_score'], bins=10, color='gray', edgecolor='black')
plt.title("Distribution of Pandemic Fiscal Preparedness Scores")
plt.xlabel("Score (0–1)"); plt.ylabel("Number of Countries"); plt.grid(True); plt.show()


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Simulate country preparedness indicators
countries = [f"Country_{i}" for i in range(1, 51)]
df = pd.DataFrame({
    'country': countries,
    'reserve_fund_pct_gdp': np.random.uniform(0.1, 2.5, 50),  # %
    'health_spending_per_capita': np.random.uniform(20, 400, 50),
    'insurance_coverage': np.random.uniform(0.1, 0.75, 50),
    'supply_chain_liquidity_index': np.random.beta(3, 2, 50),
    'past_response_time_days': np.random.uniform(10, 90, 50)
})

# Normalize all indicators to 0–1 scale
for col in df.columns[1:]:
    df[f'{col}_norm'] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())

# Apply WHO/World Bank-informed weights
weights = {
    'reserve_fund_pct_gdp_norm': 0.25,
    'health_spending_per_capita_norm': 0.20,
    'insurance_coverage_norm': 0.20,
    'supply_chain_liquidity_index_norm': 0.20,
    'past_response_time_days_norm': -0.15  # negative impact
}

# Invert response time (faster = better)
df['past_response_time_days_norm'] = 1 - df['past_response_time_days_norm']

# Compute weighted score
df['fiscal_preparedness_score'] = (
    df['reserve_fund_pct_gdp_norm'] * weights['reserve_fund_pct_gdp_norm'] +
    df['health_spending_per_capita_norm'] * weights['health_spending_per_capita_norm'] +
    df['insurance_coverage_norm'] * weights['insurance_coverage_norm'] +
    df['supply_chain_liquidity_index_norm'] * weights['supply_chain_liquidity_index_norm'] +
    df['past_response_time_days_norm'] * weights['past_response_time_days_norm']
)

# Categorize risk
df['risk_level'] = pd.cut(
    df['fiscal_preparedness_score'],
    bins=[-np.inf, 0.4, 0.7, np.inf],
    labels=['Low', 'Medium', 'High']
)

print("Top 5 Most Prepared Countries:")
print(df.sort_values('fiscal_preparedness_score', ascending=False)[['country', 'fiscal_preparedness_score', 'risk_level']].head(5))

# Visualization
plt.hist(df['fiscal_preparedness_score'], bins=10, color='skyblue', edgecolor='black')
plt.title("Distribution of Pandemic Fiscal Preparedness Scores")
plt.xlabel("Score (0–1)"); plt.ylabel("Number of Countries"); plt.grid(True); plt.show()
