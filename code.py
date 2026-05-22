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

    # FIX 1: corrected indentation on for loop
    # FIX 2: 'Adj Close' deprecated — use Close with auto_adjust=True
    for ticker in tickers:
        data = yf.download(ticker, start=start, end=end,
                           progress=False, auto_adjust=True)['Close']
        df[ticker] = data

    vix = yf.download('^VIX', start=start, end=end,
                      progress=False, auto_adjust=True)['Close']
    df['VIX'] = vix

    # FIX 3: corrected indentation on FRED calls
    us2y  = DataReader('DGS2',  'fred', start, end)
    us10y = DataReader('DGS10', 'fred', start, end)

    df['US2Y']  = us2y['DGS2']
    df['US10Y'] = us10y['DGS10']

    # --- NEW: G10 FX vs USD -------------------------------------------
    fx_tickers = {
        'EUR': 'EURUSD=X',
        'GBP': 'GBPUSD=X',
        'JPY': 'JPY=X',     # quoted as USD/JPY — invert for USD strength
        'AUD': 'AUDUSD=X',
    }
    for col, sym in fx_tickers.items():
        s = yf.download(sym, start=start, end=end,
                        progress=False, auto_adjust=True)['Close']
        # Normalise so all series move UP when USD strengthens
        df[col] = (1 / s) if col == 'JPY' else s
    # -----------------------------------------------------------------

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

    asset_cols = ['SPY', 'GLD', 'USO', 'TLT', 'UUP', 'EUR', 'GBP', 'JPY', 'AUD']

    returns = df[asset_cols].pct_change().dropna()

    returns['Regime'] = df.loc[returns.index, 'Regime']

    return returns

# =========================================================
# =========================================================

def volatility_analysis(returns):

    print("\n==============================")
    print("ANNUALIZED VOLATILITY BY REGIME")
    print("==============================")

    asset_cols = ['SPY', 'GLD', 'USO', 'TLT', 'UUP', 'EUR', 'GBP', 'JPY', 'AUD']

    for regime in ['Risk-On', 'Neutral', 'Risk-Off']:

        subset = returns[returns['Regime'] == regime]

        print(f"\n{regime}")

        for asset in asset_cols:

            vol = subset[asset].std() * np.sqrt(252)

            print(f"{asset:5} | {vol:.2%}")

# =========================================================
# =========================================================

def correlation_analysis(returns):

    asset_cols = ['SPY', 'GLD', 'USO', 'TLT', 'UUP', 'EUR', 'GBP', 'JPY', 'AUD']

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
    plt.savefig('rolling_correlation.png', dpi=150, bbox_inches='tight')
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
    plt.savefig('regime_visualization.png', dpi=150, bbox_inches='tight')
    plt.show()

# =========================================================
# =========================================================

def flight_to_safety(returns):

    asset_cols = ['SPY', 'GLD', 'USO', 'TLT', 'UUP', 'EUR', 'GBP', 'JPY', 'AUD']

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
# NEW: FX analysis section
# =========================================================

def fx_regime_analysis(returns):
    """
    Shows how G10 currencies behave vs USD across market regimes.
    Risk-Off periods typically see USD and JPY strengthen (safe-haven flows).
    Risk-On periods typically see AUD and EUR outperform.
    """

    fx_cols = ['EUR', 'GBP', 'JPY', 'AUD']

    print("\n==============================")
    print("FX PERFORMANCE BY REGIME (Ann. Avg Return vs USD)")
    print("Note: JPY expressed as USD/JPY inverse — positive = JPY strength")
    print("==============================")

    grouped = (
        returns
        .groupby('Regime')[fx_cols]
        .mean()
        * 252
    )

    print(grouped.round(3))

    # ── Chart: FX avg return by regime ───────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('G10 FX Behaviour Across Market Regimes', fontweight='bold')

    regime_colors = {'Risk-On': '#2ca02c', 'Neutral': '#ff7f0e', 'Risk-Off': '#d62728'}

    # Panel 1: grouped bar chart
    ax = axes[0]
    x   = np.arange(len(fx_cols))
    w   = 0.25
    for i, regime in enumerate(['Risk-On', 'Neutral', 'Risk-Off']):
        vals = grouped.loc[regime, fx_cols].values if regime in grouped.index else np.zeros(len(fx_cols))
        ax.bar(x + i * w, vals, width=w, label=regime,
               color=regime_colors[regime], alpha=0.82)
    ax.axhline(0, color='black', linewidth=0.9)
    ax.set_xticks(x + w)
    ax.set_xticklabels(fx_cols)
    ax.set_ylabel('Ann. Avg Return')
    ax.set_title('Avg FX Return by Regime')
    ax.legend()
    ax.grid(True, alpha=0.25, axis='y')

    # Panel 2: rolling 60-day SPY vs EUR correlation
    ax2 = axes[1]
    roll = returns['SPY'].rolling(60).corr(returns['EUR'])
    ax2.plot(roll, color='#1f77b4', linewidth=1.4)
    ax2.axhline(0, linestyle='--', color='black', linewidth=0.8)
    ax2.set_title('Rolling 60-Day Correlation: S&P 500 vs EUR/USD')
    ax2.set_ylabel('Correlation')
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig('fx_regime_analysis.png', dpi=150, bbox_inches='tight')
    plt.show()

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

    # NEW: FX analysis
    fx_regime_analysis(returns)

    # Visualizations
    rolling_correlation_plot(returns)

    regime_visualization(df)

    print("\nAnalysis complete.")
