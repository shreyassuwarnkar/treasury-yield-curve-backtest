# US Treasury Yield Curve: PCA and a 2s10s Backtest

What moves the US yield curve, and does the gap between 2-year and
10-year yields return to its average? This project uses 6,744 days of
Federal Reserve data at eight maturities, from January 2000 to
December 2026.

## Results
- Level, slope and curvature explain 78.4%, 12.1% and 5.9% of daily moves.
- A 60-day mean-reversion rule lost money: Sharpe ratios of -0.68
  (2000-14) and -0.19 (2015-26), so I rejected it.
- The spread trends with Fed policy. The worst year was 2001 (-167bp),
  when the Fed cut rates by 475bp.

![Backtest](chart_2s10s_backtest.png)

![Factors](chart_pca_loadings.png)

## Limitations
Excludes carry and roll-down. Assumes 0.5bp costs per round trip.

## Run it
```
pip install pandas numpy matplotlib
python yield_curve_project.py
```
