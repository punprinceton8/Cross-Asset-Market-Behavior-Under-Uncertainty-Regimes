

import pandas as pd
import numpy as np
import yfinance as yf
from pandas_datareader import DataReader
import matplotlib.pyplot as plt

plt.style.use('seaborn-v0_8')


def fetch_data(start='2010-01-01', end='2024-12-31'):
    print("Fetching market data...")

    tickers = {
        'SPY': 'S&P 500',
        'GLD': 'Gold',
        'USO': 'Oil',
        'TLT': 'US Treasuries',
        'UUP': 'US Dollar'
    }

    df = pd.DataFrame()

       for ticker in tickers:
        data = yf.download(ticker, start=start, end=end, progress=False)['Adj Close']
        df[ticker] = data


    vix = yf.download('^VIX', start=start, end=end, progress=False)['Adj Close']
    df['VIX'] = vix

        us2y = DataReader('DGS2', 'fred', start, end)
    us10y = DataReader('DGS10', 'fred', start, end)

    df['US2Y'] = us2y['DGS2']
    df['US10Y'] = us10y['DGS10']

    # Forward fill missing values
    df = df.ffill().dropna()

    return df

# =========================================================
# =========================================================

def classify_regimes(df):
    """
    Risk-On:
        VIX < 20 and yield curve positive

    Risk-Off:
        VIX > 25 or inverted yield curve

    Neutral:
        Everything else
    """

    df = df.copy()

    # Yield curve slope
    df['Slope'] = df['US10Y'] - df['US2Y']

    regimes = []

    for _, row in df.iterrows():

        if row['VIX'] < 20 and row['Slope'] > 0:
            regimes.append('Risk-On')

        elif row['VIX'] > 25 or row['Slope'] < 0:
            regimes.append('Risk-Off')

        else:
            regimes.append('Neutral')

    df['Regime'] = regimes

    return df

# =========================================================
# =========================================================

def calculate_returns(df):

    asset_cols = ['SPY', 'GLD', 'USO', 'TLT', 'UUP']

    returns = df[asset_cols].pct_change().dropna()

    returns['Regime'] = df.loc[returns.index, 'Regime']

    return returns

# =========================================================
# =========================================================

def volatility_analysis(returns):

    print("\n==============================")
    print("ANNUALIZED VOLATILITY BY REGIME")
    print("==============================")

    asset_cols = ['SPY', 'GLD', 'USO', 'TLT', 'UUP']

    for regime in ['Risk-On', 'Neutral', 'Risk-Off']:

        subset = returns[returns['Regime'] == regime]

        print(f"\n{regime}")

        for asset in asset_cols:

            vol = subset[asset].std() * np.sqrt(252)

            print(f"{asset:5} | {vol:.2%}")

# =========================================================
# =========================================================

def correlation_analysis(returns):

    asset_cols = ['SPY', 'GLD', 'USO', 'TLT', 'UUP']

    print("\n==============================")
    print("CORRELATION ANALYSIS")
    print("==============================")

    for regime in ['Risk-On', 'Risk-Off']:

        subset = returns[returns['Regime'] == regime]

        corr = subset[asset_cols].corr()

        print(f"\n{regime} Correlations:")
        print(corr.round(2))

# =========================================================
# =========================================================

def rolling_correlation_plot(returns):

    rolling_corr = (
        returns['SPY']
        .rolling(60)
        .corr(returns['USO'])
    )

    plt.figure(figsize=(12, 5))

    plt.plot(rolling_corr)

    plt.axhline(0, linestyle='--')

    plt.title('Rolling 60-Day Correlation: S&P 500 vs Oil')

    plt.ylabel('Correlation')
    plt.xlabel('Date')

    plt.tight_layout()
    plt.show()

# =========================================================
# =========================================================

def regime_visualization(df):

    plt.figure(figsize=(14, 6))

    plt.plot(df.index, df['SPY'] / df['SPY'].iloc[0],
             label='S&P 500')

    # Shade risk-off periods
    risk_off = df['Regime'] == 'Risk-Off'

    plt.fill_between(
        df.index,
        0,
        10,
        where=risk_off,
        color='red',
        alpha=0.2,
        transform=plt.gca().get_xaxis_transform(),
        label='Risk-Off Regime'
    )

    plt.title('S&P 500 Performance During Uncertainty Regimes')

    plt.ylabel('Normalized Price')
    plt.xlabel('Date')

    plt.legend()

    plt.tight_layout()
    plt.show()

# =========================================================
# =========================================================

def flight_to_safety(returns):

    asset_cols = ['SPY', 'GLD', 'USO', 'TLT', 'UUP']

    grouped = (
        returns
        .groupby('Regime')[asset_cols]
        .mean()
        * 252
    )

    print("\n==============================")
    print("AVERAGE ANNUALIZED RETURNS BY REGIME")
    print("==============================")

    print(grouped.round(3))

# =========================================================
# =========================================================

if __name__ == "__main__":

    print("=" * 60)
    print("CROSS-ASSET MARKET BEHAVIOR UNDER UNCERTAINTY")
    print("=" * 60)

    # Fetch data
    df = fetch_data()

    # Create regimes
    df = classify_regimes(df)

    # Calculate returns
    returns = calculate_returns(df)

    # Analysis
    volatility_analysis(returns)

    correlation_analysis(returns)

    flight_to_safety(returns)

    # Visualizations
    rolling_correlation_plot(returns)

    regime_visualization(df)

    print("\nAnalysis complete.")


