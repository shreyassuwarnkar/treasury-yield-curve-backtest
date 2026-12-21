"""
US Treasury Yield Curve: Factor Analysis and a 2s10s Relative Value Trade
=========================================================================

Question: how does the US government bond yield curve move, and can a
simple rule trade the gap between 2-year and 10-year yields?

What the script does
1. Downloads daily US Treasury yields (3-month to 30-year) from the Federal
   Reserve Bank of St Louis (FRED), from 2000 onwards. Free, no login.
2. Cleans the data (drops holidays and missing days).
3. Runs principal component analysis (PCA) on daily yield changes, to measure
   how much of the curve's movement is a parallel shift (level), a tilt
   (slope) and a bend (curvature).
4. Backtests a 2s10s steepener/flattener: when the 10y minus 2y spread is
   unusually low versus its recent history, bet it widens; when unusually
   high, bet it narrows. Positions are DV01-neutral, so the trade is on the
   spread, not on the overall level of rates.
5. Reports Sharpe ratio, maximum drawdown and hit rate, and saves charts.

Run:   python yield_curve_project.py
Needs: pip install pandas numpy matplotlib
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 1. Parameters
# ----------------------------------------------------------------------
SERIES = {            # FRED codes for constant-maturity Treasury yields (in %)
    "3M": "DGS3MO", "1Y": "DGS1", "2Y": "DGS2", "5Y": "DGS5",
    "7Y": "DGS7", "10Y": "DGS10", "20Y": "DGS20", "30Y": "DGS30",
}
START = "2000-01-01"
LOOKBACK = 60          # trading days used for the z-score signal
ENTRY_Z = 1.5          # open a trade when the spread is this many SDs from its average
EXIT_Z = 0.0           # close when it returns to its average
COST_BP = 0.5          # assumed round-trip cost per trade, in basis points of spread
SPLIT = "2015-01-01"   # splits the results into two periods


def fred(code):
    """Download one FRED series as a pandas Series indexed by date."""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
    df = pd.read_csv(url, na_values=".")
    df.columns = ["date", code]
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")[code]


def load_curve():
    curve = pd.concat({name: fred(code) for name, code in SERIES.items()}, axis=1, sort=True)
    curve = curve.loc[START:].dropna()          # keep days where every maturity is quoted
    return curve


# ----------------------------------------------------------------------
# 2. PCA on daily changes
# ----------------------------------------------------------------------
def pca(curve):
    changes = curve.diff().dropna() * 100       # daily changes in basis points
    X = changes - changes.mean()
    cov = np.cov(X.values, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)      # eigh returns ascending order
    order = eigvals.argsort()[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    share = eigvals / eigvals.sum()
    loadings = pd.DataFrame(eigvecs[:, :3], index=curve.columns,
                            columns=["Level", "Slope", "Curvature"])
    # sign convention: level loads positively on the 10y
    for c in loadings:
        if loadings.loc["10Y", c] < 0:
            loadings[c] *= -1
    return share, loadings


# ----------------------------------------------------------------------
# 3. 2s10s relative value backtest
# ----------------------------------------------------------------------
def backtest(curve):
    spread = (curve["10Y"] - curve["2Y"]) * 100           # 2s10s spread in bp
    mean = spread.rolling(LOOKBACK).mean()
    sd = spread.rolling(LOOKBACK).std()
    z = (spread - mean) / sd

    # position: +1 = steepener (profit if spread widens), -1 = flattener
    pos = pd.Series(0.0, index=spread.index)
    current = 0.0
    for t in range(len(spread)):
        zt = z.iloc[t]
        if np.isnan(zt):
            pos.iloc[t] = 0.0
            continue
        if current == 0:
            if zt <= -ENTRY_Z:
                current = 1.0      # spread unusually low: bet it widens
            elif zt >= ENTRY_Z:
                current = -1.0     # spread unusually high: bet it narrows
        elif current == 1 and zt >= -EXIT_Z:
            current = 0.0
        elif current == -1 and zt <= EXIT_Z:
            current = 0.0
        pos.iloc[t] = current

    held = pos.shift(1).fillna(0)                          # trade on tomorrow's move: no look-ahead
    daily_pnl = held * spread.diff().fillna(0)             # P&L in bp of spread per unit DV01
    trades = (pos.diff().abs() > 0).sum()
    daily_pnl -= (pos.diff().abs().fillna(0) > 0) * COST_BP / 2

    cum = daily_pnl.cumsum()
    drawdown = (cum - cum.cummax()).min()
    active = daily_pnl[held != 0]
    hit = (active > 0).mean() if len(active) else float("nan")
    return dict(spread=spread, z=z, pos=pos, cum=cum, pnl=daily_pnl, sharpe=sharpe_of(daily_pnl),
                max_dd=drawdown, hit=hit, trades=int(trades // 2), total=cum.iloc[-1],
                days_in=int((held != 0).sum()))


def sharpe_of(pnl):
    """Annualised Sharpe ratio of a daily P&L series (252 trading days a year)."""
    return pnl.mean() / pnl.std() * np.sqrt(252) if pnl.std() > 0 else float("nan")


# ----------------------------------------------------------------------
# 4. Run and report
# ----------------------------------------------------------------------
def main(curve=None):
    if curve is None:
        curve = load_curve()
    print(f"Data: {curve.index[0].date()} to {curve.index[-1].date()}, {len(curve)} trading days, "
          f"{curve.shape[1]} maturities")

    share, loadings = pca(curve)
    print("\nPCA of daily yield changes: share of variance explained")
    for name, s in zip(["Level", "Slope", "Curvature"], share[:3]):
        print(f"  {name:<10}{s:7.1%}")
    print(f"  First three together: {share[:3].sum():.1%}")
    print("\nLoadings (how each maturity moves with each factor):")
    print(loadings.round(2).to_string())

    bt = backtest(curve)
    print("\n2s10s relative value backtest (DV01-neutral, excludes carry and roll-down)")
    print(f"  Lookback {LOOKBACK} days, enter at |z| >= {ENTRY_Z}, exit at z = {EXIT_Z}, "
          f"cost {COST_BP} bp per round trip")
    print(f"  Round-trip trades: {bt['trades']}   Days in a position: {bt['days_in']}")
    print(f"  Total P&L: {bt['total']:.0f} bp of spread")
    print(f"  Sharpe ratio (annualised): {bt['sharpe']:.2f}")
    print(f"  Maximum drawdown: {bt['max_dd']:.0f} bp")
    print(f"  Hit rate on days in a position: {bt['hit']:.1%}")
    pnl = bt["pnl"]
    ins, oos = pnl[pnl.index < SPLIT], pnl[pnl.index >= SPLIT]
    print(f"  Sharpe ({ins.index[0].year}-{ins.index[-1].year}): {sharpe_of(ins):.2f}")
    print(f"  Sharpe ({oos.index[0].year}-{oos.index[-1].year}): {sharpe_of(oos):.2f}")
    yearly = pnl.groupby(pnl.index.year).sum()
    print(f"  Best year: {yearly.idxmax()} ({yearly.max():.0f} bp)   Worst year: {yearly.idxmin()} ({yearly.min():.0f} bp)")
    print("\nP&L by calendar year (bp):")
    print(yearly.round(0).astype(int).to_string())

    fig, ax = plt.subplots(figsize=(7, 4))
    loadings.plot(ax=ax, marker="o")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title("Yield curve factors: level, slope, curvature")
    ax.set_xlabel("Maturity"); ax.set_ylabel("Loading")
    fig.tight_layout(); fig.savefig("chart_pca_loadings.png", dpi=150); plt.close(fig)

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    bt["spread"].plot(ax=a1); a1.set_title("2s10s spread (bp)"); a1.axhline(0, color="grey", lw=0.8)
    bt["cum"].plot(ax=a2, color="tab:green"); a2.set_title("Cumulative strategy P&L (bp of spread)")
    fig.tight_layout(); fig.savefig("chart_2s10s_backtest.png", dpi=150); plt.close(fig)
    print("\nSaved chart_pca_loadings.png and chart_2s10s_backtest.png")
    return share, loadings, bt


if __name__ == "__main__":
    main()
