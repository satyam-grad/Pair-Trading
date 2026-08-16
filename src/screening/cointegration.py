from src.data.loader import load_prices
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
import statsmodels.api as sm

def adfuller_test(series:pd.Series)-> None: 
    result = adfuller(series,autolag='AIC')
    print(f"ADF statistic : {result[0]:.4f}")
    print(f"p-value : {result[1]:.4f}")
    print(f"critical-value : {result[4]['5%']:.4f}")
    if result[1]<0.05:
        print(f"Series is likely a Stationary series")
    else:
        print(f"Series is likely a Non-Stationary series")


def cointegration_test(stockA: pd.Series,stockB:pd.Series)->pd.Series:
    X = sm.add_constant(stockB)
    model = sm.OLS(stockA,X).fit()

    hedge_ratio = model.params[f"{stockB.name}"]
    intercept = model.params['const']

    spread = stockA - hedge_ratio*stockB
    adf_res = adfuller(spread,autolag='AIC')

    p_val = adf_res[1]
    critical_val = adf_res[4]

    return spread,hedge_ratio,p_val,critical_val

def z_score(spread:pd.Series,window=60):
    spread_mean = spread.rolling(window).mean()
    spread_std = spread.rolling(window).std()

    zscore = (spread-spread_mean)/spread_std

    return zscore

def half_life(spread:pd.Series):
    spread_lag = spread.shift(1).dropna()
    spread_ret = (spread - spread.shift(1)).dropna()
    spread_lag = spread_lag.loc[spread_ret.index]

    X = sm.add_constant(spread_lag)
    model = sm.OLS(spread_ret,X).fit()

    theta = -model.params.iloc[1]

    HL = np.log(2)/theta

    return HL

if __name__ =="__main__":
    tickers:list[str] = ["KO","PEP"]
    start: str = "2020-01-01"
    end: str = "2025-01-01"

    prices = load_prices(tickers,start,end)

    stockA = prices[tickers[0]]
    stockB = prices[tickers[1]]

    spread,hedge_ratio,p_val,critical_val = cointegration_test(
        stockA,
        stockB
    )

    if p_val>0.05:
        print(f"Stock A- {stockA.name} and Stock B- {stockB.name} are not cointegrated")
        print("Test Fail")
    
    else:
        HalfLife = half_life(spread)
        print(f"half life of mean reversion: {HalfLife:.1f} days")
        print("Tradeable" if HalfLife>0 and HalfLife<20 else "Reversion too slow OR Spread isn't actually mean reverting")

        window = 60

        zscore = z_score(spread,window)

        print(f"Z-score = {zscore.tail(10)}")
    