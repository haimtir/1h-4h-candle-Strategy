# 🥇 Gold Inside Bar Strategy Analyzer

A comprehensive Streamlit dashboard for backtesting the **Big Candle → Inside Bar → Direction → Entry** strategy on gold (GC=F futures), with multi-dimensional analysis.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the dashboard
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

## Strategy Logic

1. **Candle 1 (Big Candle)**: Body is much larger than its wicks (configurable ratio) and exceeds ATR threshold
2. **Candle 2 (Inside Bar)**: Fully contained within candle 1 (high ≤ C1 high, low ≥ C1 low)
3. **Candle 3 (Direction)**: Observe breakout direction
4. **Candle 4 (Entry)**: Enter at open in direction of candle 3; stop loss at opposite end of inside bar

## Dimensions Analyzed

| Dimension | Description |
|-----------|-------------|
| **Supply/Demand Zones** | Whether setup formed near recent zones of heavy buying/selling |
| **Trading Session** | Asian (00-08 UTC), London (08-13 UTC), New York (13-21 UTC) |
| **News Events** | FOMC, NFP, CPI dates + high-volatility day proxy |
| **Trend Alignment** | Does big candle direction match trade direction? |
| **Day of Week** | Mon–Fri performance breakdown |
| **Month** | Seasonal patterns across the year |
| **Hour** | Intraday timing patterns |
| **Timeframe** | 1H vs 4H candle comparison |

## Dashboard Tabs

- **Equity & Overview**: Cumulative P&L, rolling win rate, monthly breakdown, return distributions
- **Supply/Demand Zones**: Zone-type performance, with-zone vs against-zone edge analysis
- **Sessions & Time**: Session radar, day/hour heatmap, weekday and monthly breakdowns
- **News Impact**: Major event day performance, news × zone cross-analysis
- **Detailed Breakdown**: Multi-dimensional table, statistical significance testing, full trade log
- **Example Setups**: Interactive candlestick charts with annotated pattern visualization

## Data Source

Real gold futures (GC=F) hourly data from Yahoo Finance via `yfinance`. Up to ~2 years of historical data.

## Adjustable Parameters (Sidebar)

- Body ratio threshold (how dominant body must be vs wicks)
- ATR multiplier (minimum candle size)
- Zone lookback period
- Zone proximity threshold
- Timeframe selection (1H, 4H, or both)
