import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Gold Inside Bar Strategy Analyzer",
    page_icon="🥇",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main .block-container {padding-top: 1rem; padding-bottom: 1rem; max-width: 1400px;}
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        color: white;
    }
    .metric-card h3 {color: #e94560; margin: 0; font-size: 14px; text-transform: uppercase; letter-spacing: 1px;}
    .metric-card h1 {color: #ffd700; margin: 5px 0; font-size: 32px;}
    .win-card {border-left: 4px solid #00c853;}
    .loss-card {border-left: 4px solid #ff1744;}
    .neutral-card {border-left: 4px solid #ffd700;}
    div[data-testid="stMetricValue"] {font-size: 24px;}
    .stTabs [data-baseweb="tab-list"] {gap: 8px;}
    .stTabs [data-baseweb="tab"] {
        background-color: #1a1a2e;
        border-radius: 8px;
        color: white;
        padding: 8px 16px;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# MAJOR ECONOMIC EVENT DATES (FOMC, NFP, CPI) — last 2+ years
# ─────────────────────────────────────────────────────────────
@st.cache_data
def get_major_event_dates():
    """Return dates of major US economic events that move gold."""
    fomc_dates = [
        # 2024
        "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12",
        "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
        # 2025
        "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
        "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-17",
        # 2026
        "2026-01-28",
    ]
    # NFP — first Friday of each month (approximate)
    nfp_dates = []
    for year in [2024, 2025, 2026]:
        for month in range(1, 13):
            try:
                d = datetime(year, month, 1)
                # find first Friday
                days_ahead = 4 - d.weekday()
                if days_ahead < 0:
                    days_ahead += 7
                first_friday = d + timedelta(days=days_ahead)
                nfp_dates.append(first_friday.strftime("%Y-%m-%d"))
            except:
                pass
    # CPI — typically around 10th-14th of each month
    cpi_dates = [
        # 2024
        "2024-01-11", "2024-02-13", "2024-03-12", "2024-04-10",
        "2024-05-15", "2024-06-12", "2024-07-11", "2024-08-14",
        "2024-09-11", "2024-10-10", "2024-11-13", "2024-12-11",
        # 2025
        "2025-01-15", "2025-02-12", "2025-03-12", "2025-04-10",
        "2025-05-13", "2025-06-11", "2025-07-15", "2025-08-12",
        "2025-09-10", "2025-10-14", "2025-11-12", "2025-12-10",
    ]
    all_dates = set()
    for d in fomc_dates + nfp_dates + cpi_dates:
        try:
            all_dates.add(pd.Timestamp(d).date())
        except:
            pass
    return all_dates


# ─────────────────────────────────────────────────────────────
# DATA FETCHING
# ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner="Downloading gold data from Yahoo Finance...")
def fetch_gold_data(period_years=2):
    """Fetch hourly gold futures data."""
    ticker = "GC=F"
    end = datetime.now()
    # yfinance allows max ~730 days of hourly data
    start = end - timedelta(days=min(period_years * 365, 729))

    df = yf.download(ticker, start=start, end=end, interval="1h", progress=False)
    if df.empty:
        # fallback to XAUUSD ETF
        df = yf.download("GLD", start=start, end=end, interval="1h", progress=False)
    
    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    
    df.index = pd.to_datetime(df.index)
    # Remove timezone info for cleaner handling
    if df.index.tz is not None:
        df.index = df.index.tz_convert('UTC').tz_localize(None)
    
    return df


def resample_to_4h(df_1h):
    """Resample 1H data to 4H candles."""
    df_4h = df_1h.resample('4h').agg({
        'Open': 'first',
        'High': 'max',
        'Low': 'min',
        'Close': 'last',
        'Volume': 'sum'
    }).dropna()
    return df_4h


# ─────────────────────────────────────────────────────────────
# PATTERN DETECTION
# ─────────────────────────────────────────────────────────────
def classify_candle(row):
    """Return candle properties."""
    body = abs(row['Close'] - row['Open'])
    total_range = row['High'] - row['Low']
    upper_wick = row['High'] - max(row['Close'], row['Open'])
    lower_wick = min(row['Close'], row['Open']) - row['Low']
    is_bullish = row['Close'] > row['Open']
    return body, total_range, upper_wick, lower_wick, is_bullish


def detect_setups(df, body_ratio_threshold=0.65, body_atr_multiplier=1.3):
    """
    Detect the Inside Bar setup:
    Candle 1: Big candle (body >> wicks)
    Candle 2: Inside candle (H2 < H1 and L2 > L1)
    Candle 3: Direction candle (observe breakout direction)
    Candle 4: Entry candle (trade in direction of candle 3)
    """
    if len(df) < 20:
        return pd.DataFrame()

    df = df.copy()
    df['Body'] = abs(df['Close'] - df['Open'])
    df['Range'] = df['High'] - df['Low']
    df['UpperWick'] = df['High'] - df[['Close', 'Open']].max(axis=1)
    df['LowerWick'] = df[['Close', 'Open']].min(axis=1) - df['Low']
    df['BodyRatio'] = df['Body'] / df['Range'].replace(0, np.nan)
    df['IsBullish'] = df['Close'] > df['Open']

    # ATR for normalization (14-period)
    df['TR'] = np.maximum(
        df['High'] - df['Low'],
        np.maximum(
            abs(df['High'] - df['Close'].shift(1)),
            abs(df['Low'] - df['Close'].shift(1))
        )
    )
    df['ATR'] = df['TR'].rolling(14).mean()

    setups = []
    indices = df.index.tolist()

    for i in range(14, len(df) - 4):
        c1 = df.iloc[i]     # Big candle
        c2 = df.iloc[i + 1] # Inside candle
        c3 = df.iloc[i + 2] # Direction candle
        c4 = df.iloc[i + 3] # Entry candle

        # Skip if ATR is nan or zero
        if pd.isna(c1['ATR']) or c1['ATR'] == 0:
            continue

        # Condition 1: Big candle — body ratio > threshold AND body > ATR * multiplier
        if c1['BodyRatio'] < body_ratio_threshold:
            continue
        if c1['Body'] < c1['ATR'] * body_atr_multiplier:
            continue

        # Condition 2: Inside candle
        if not (c2['High'] <= c1['High'] and c2['Low'] >= c1['Low']):
            continue

        # Determine direction from candle 3
        c3_bullish = c3['Close'] > c3['Open']
        c3_direction = 'LONG' if c3_bullish else 'SHORT'

        # Entry on candle 4 open
        entry_price = c4['Open']
        
        # Stop loss: opposite end of inside candle
        if c3_direction == 'LONG':
            stop_loss = c2['Low']
            risk = entry_price - stop_loss
        else:
            stop_loss = c2['High']
            risk = stop_loss - entry_price

        if risk <= 0:
            continue

        # Calculate outcomes at different R:R ratios
        # Look ahead up to 20 candles for target hit
        tp_1r = entry_price + risk if c3_direction == 'LONG' else entry_price - risk
        tp_15r = entry_price + 1.5 * risk if c3_direction == 'LONG' else entry_price - 1.5 * risk
        tp_2r = entry_price + 2 * risk if c3_direction == 'LONG' else entry_price - 2 * risk

        # Check outcome using subsequent candles
        hit_1r = False
        hit_15r = False
        hit_2r = False
        hit_sl = False
        first_hit = None
        max_favorable = 0
        max_adverse = 0
        candle4_result = None

        # Candle 4 outcome (immediate)
        if c3_direction == 'LONG':
            candle4_result = (c4['Close'] - entry_price) / risk
        else:
            candle4_result = (entry_price - c4['Close']) / risk

        for j in range(i + 3, min(i + 23, len(df))):
            candle = df.iloc[j]
            if c3_direction == 'LONG':
                favorable = (candle['High'] - entry_price) / risk
                adverse = (entry_price - candle['Low']) / risk
            else:
                favorable = (entry_price - candle['Low']) / risk
                adverse = (candle['High'] - entry_price) / risk

            max_favorable = max(max_favorable, favorable)
            max_adverse = max(max_adverse, adverse)

            if c3_direction == 'LONG':
                if candle['Low'] <= stop_loss and not hit_sl:
                    hit_sl = True
                    if first_hit is None:
                        first_hit = 'SL'
                if candle['High'] >= tp_1r and not hit_1r:
                    hit_1r = True
                    if first_hit is None:
                        first_hit = '1R'
                if candle['High'] >= tp_15r:
                    hit_15r = True
                if candle['High'] >= tp_2r:
                    hit_2r = True
            else:
                if candle['High'] >= stop_loss and not hit_sl:
                    hit_sl = True
                    if first_hit is None:
                        first_hit = 'SL'
                if candle['Low'] <= tp_1r and not hit_1r:
                    hit_1r = True
                    if first_hit is None:
                        first_hit = '1R'
                if candle['Low'] <= tp_15r:
                    hit_15r = True
                if candle['Low'] <= tp_2r:
                    hit_2r = True

        # Determine win at 1:1 R:R
        if first_hit == '1R':
            win_1r = True
        elif first_hit == 'SL':
            win_1r = False
        else:
            # Neither hit — use candle 4 close as outcome
            win_1r = candle4_result > 0 if candle4_result is not None else False

        setup = {
            'datetime': indices[i],
            'c1_open': c1['Open'], 'c1_high': c1['High'],
            'c1_low': c1['Low'], 'c1_close': c1['Close'],
            'c1_body': c1['Body'], 'c1_range': c1['Range'],
            'c1_body_ratio': c1['BodyRatio'],
            'c1_bullish': c1['IsBullish'],
            'c1_atr': c1['ATR'],
            'c2_high': c2['High'], 'c2_low': c2['Low'],
            'c2_open': c2['Open'], 'c2_close': c2['Close'],
            'c3_open': c3['Open'], 'c3_close': c3['Close'],
            'c3_high': c3['High'], 'c3_low': c3['Low'],
            'c3_direction': c3_direction,
            'c3_bullish': c3_bullish,
            'entry_price': entry_price,
            'stop_loss': stop_loss,
            'risk': risk,
            'risk_pct': (risk / entry_price) * 100,
            'direction': c3_direction,
            'candle4_result_r': candle4_result,
            'hit_1r': hit_1r,
            'hit_15r': hit_15r,
            'hit_2r': hit_2r,
            'hit_sl': hit_sl,
            'first_hit': first_hit,
            'win_1r': win_1r,
            'max_favorable_r': max_favorable,
            'max_adverse_r': max_adverse,
            'c1_direction_match': c1['IsBullish'] == c3_bullish,
        }
        setups.append(setup)

    return pd.DataFrame(setups)


# ─────────────────────────────────────────────────────────────
# SUPPLY / DEMAND ZONE DETECTION
# ─────────────────────────────────────────────────────────────
def detect_supply_demand_zones(df, lookback=120):
    """
    Detect supply and demand zones based on strong moves in the past N candles.
    Supply zone: area where strong selling occurred (big bearish candle origins)
    Demand zone: area where strong buying occurred (big bullish candle origins)
    """
    df = df.copy()
    df['Body'] = abs(df['Close'] - df['Open'])
    df['Range'] = df['High'] - df['Low']
    df['IsBullish'] = df['Close'] > df['Open']

    # ATR
    df['TR'] = np.maximum(
        df['High'] - df['Low'],
        np.maximum(
            abs(df['High'] - df['Close'].shift(1)),
            abs(df['Low'] - df['Close'].shift(1))
        )
    )
    df['ATR'] = df['TR'].rolling(14).mean()

    zones = []
    for i in range(20, len(df)):
        row = df.iloc[i]
        if pd.isna(row['ATR']) or row['ATR'] == 0:
            continue
        if row['Body'] < row['ATR'] * 1.5:
            continue
        # This is a strong candle — mark zone
        if row['IsBullish']:
            # Demand zone at the base of the bullish candle
            zone_top = row['Open']
            zone_bottom = row['Low']
            zone_type = 'demand'
        else:
            # Supply zone at the top of the bearish candle
            zone_top = row['High']
            zone_bottom = row['Open']
            zone_type = 'supply'
        zones.append({
            'datetime': df.index[i],
            'zone_top': zone_top,
            'zone_bottom': zone_bottom,
            'zone_type': zone_type,
            'strength': row['Body'] / row['ATR']
        })

    return pd.DataFrame(zones)


def classify_setup_zone(setup_row, zones_df, lookback_hours=720):
    """Classify if a setup occurred near a supply zone, demand zone, or neutral."""
    if zones_df.empty:
        return 'neutral'

    setup_time = setup_row['datetime']
    setup_price = setup_row['entry_price']

    # Look at zones formed in the past ~month (lookback_hours)
    cutoff = setup_time - pd.Timedelta(hours=lookback_hours)
    recent_zones = zones_df[
        (zones_df['datetime'] >= cutoff) &
        (zones_df['datetime'] < setup_time)
    ]

    if recent_zones.empty:
        return 'neutral'

    # Check proximity to any zone (within 0.3% of price)
    proximity_pct = 0.003
    near_supply = False
    near_demand = False

    for _, zone in recent_zones.iterrows():
        if abs(setup_price - zone['zone_top']) / setup_price < proximity_pct or \
           abs(setup_price - zone['zone_bottom']) / setup_price < proximity_pct or \
           (zone['zone_bottom'] <= setup_price <= zone['zone_top']):
            if zone['zone_type'] == 'supply':
                near_supply = True
            else:
                near_demand = True

    if near_supply and near_demand:
        return 'contested'
    elif near_supply:
        return 'supply'
    elif near_demand:
        return 'demand'
    else:
        return 'neutral'


# ─────────────────────────────────────────────────────────────
# TRADING SESSION CLASSIFICATION
# ─────────────────────────────────────────────────────────────
def classify_session(dt):
    """Classify trading session based on UTC hour."""
    hour = dt.hour
    if 0 <= hour < 8:
        return 'Asian'
    elif 8 <= hour < 13:
        return 'London'
    elif 13 <= hour < 21:
        return 'New York'
    else:
        return 'Off-Hours'


# ─────────────────────────────────────────────────────────────
# NEWS / EVENT CLASSIFICATION
# ─────────────────────────────────────────────────────────────
def classify_news_day(dt, event_dates, df_daily_vol):
    """Classify if setup occurred on a high-impact news day."""
    d = dt.date() if hasattr(dt, 'date') else dt
    
    # Check known events
    if d in event_dates:
        return 'Major Event Day'
    
    # Check if it's a high-volatility day (proxy for untracked news)
    if df_daily_vol is not None and d in df_daily_vol.index:
        vol = df_daily_vol.loc[d]
        if vol > df_daily_vol.quantile(0.85):
            return 'High Volatility Day'
    
    return 'Normal Day'


# ─────────────────────────────────────────────────────────────
# ENRICHMENT: Add all dimensions to setups
# ─────────────────────────────────────────────────────────────
def enrich_setups(setups_df, df_1h, zones_df, event_dates):
    """Add zone, session, news, and time dimensions."""
    if setups_df.empty:
        return setups_df

    setups = setups_df.copy()

    # Daily volatility for news proxy
    daily_range = df_1h.resample('D').agg({'High': 'max', 'Low': 'min'})
    daily_range['DailyRange'] = daily_range['High'] - daily_range['Low']
    daily_vol = daily_range['DailyRange'].dropna()
    daily_vol.index = daily_vol.index.date

    # Classify zones
    setups['zone'] = setups.apply(lambda r: classify_setup_zone(r, zones_df), axis=1)

    # Classify sessions
    setups['session'] = setups['datetime'].apply(classify_session)

    # Classify news
    setups['news'] = setups['datetime'].apply(
        lambda dt: classify_news_day(dt, event_dates, daily_vol)
    )

    # Time dimensions
    setups['date'] = setups['datetime'].dt.date
    setups['month'] = setups['datetime'].dt.month
    setups['month_name'] = setups['datetime'].dt.strftime('%b')
    setups['year_month'] = setups['datetime'].dt.to_period('M').astype(str)
    setups['day_of_week'] = setups['datetime'].dt.dayofweek
    setups['day_name'] = setups['datetime'].dt.strftime('%a')
    setups['hour'] = setups['datetime'].dt.hour
    setups['week'] = setups['datetime'].dt.isocalendar().week.astype(int)

    # Alignment: does C1 direction match C3 direction?
    setups['alignment'] = setups['c1_direction_match'].map({True: 'Aligned', False: 'Counter'})

    # P&L in R-multiples (using 1:1 R:R)
    setups['pnl_r'] = setups.apply(
        lambda r: 1.0 if r['win_1r'] else -1.0, axis=1
    )
    setups['cumulative_r'] = setups['pnl_r'].cumsum()

    return setups


# ─────────────────────────────────────────────────────────────
# ANALYTICS HELPERS
# ─────────────────────────────────────────────────────────────
def calc_stats(df_sub, label=""):
    """Calculate core performance stats for a subset of setups."""
    n = len(df_sub)
    if n == 0:
        return {
            'Label': label, 'Trades': 0, 'Win Rate': 0,
            'Avg R': 0, 'Profit Factor': 0,
            'Avg Max Favorable (R)': 0, 'Avg Max Adverse (R)': 0,
            'Hit 1R %': 0, 'Hit 1.5R %': 0, 'Hit 2R %': 0,
        }
    wins = df_sub['win_1r'].sum()
    losses = n - wins
    wr = wins / n * 100
    avg_r = df_sub['pnl_r'].mean()
    total_wins = df_sub[df_sub['pnl_r'] > 0]['pnl_r'].sum()
    total_losses = abs(df_sub[df_sub['pnl_r'] < 0]['pnl_r'].sum())
    pf = total_wins / total_losses if total_losses > 0 else float('inf')
    return {
        'Label': label,
        'Trades': n,
        'Win Rate': round(wr, 1),
        'Avg R': round(avg_r, 3),
        'Profit Factor': round(pf, 2),
        'Avg Max Favorable (R)': round(df_sub['max_favorable_r'].mean(), 2),
        'Avg Max Adverse (R)': round(df_sub['max_adverse_r'].mean(), 2),
        'Hit 1R %': round(df_sub['hit_1r'].mean() * 100, 1),
        'Hit 1.5R %': round(df_sub['hit_15r'].mean() * 100, 1),
        'Hit 2R %': round(df_sub['hit_2r'].mean() * 100, 1),
    }


def segment_analysis(setups, column, label_name):
    """Compute stats segmented by a column."""
    rows = []
    for val in sorted(setups[column].unique()):
        sub = setups[setups[column] == val]
        rows.append(calc_stats(sub, label=str(val)))
    return pd.DataFrame(rows).rename(columns={'Label': label_name})


# ─────────────────────────────────────────────────────────────
# VISUALIZATION FUNCTIONS
# ─────────────────────────────────────────────────────────────
COLORS = {
    'win': '#00c853', 'loss': '#ff1744', 'gold': '#ffd700',
    'bg': '#0e1117', 'card': '#1a1a2e', 'text': '#e0e0e0',
    'blue': '#2196f3', 'purple': '#9c27b0', 'orange': '#ff9800',
    'cyan': '#00bcd4', 'supply': '#ff5252', 'demand': '#69f0ae',
    'neutral': '#ffab40'
}


def plot_equity_curve(setups, title="Equity Curve (R-Multiples)"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=setups['datetime'], y=setups['cumulative_r'],
        mode='lines', name='Cumulative R',
        line=dict(color=COLORS['gold'], width=2),
        fill='tozeroy',
        fillcolor='rgba(255, 215, 0, 0.1)'
    ))
    # Add zero line
    fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_layout(
        title=title, xaxis_title='Date', yaxis_title='Cumulative R',
        template='plotly_dark', height=400,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def plot_win_rate_over_time(setups, window=20):
    if len(setups) < window:
        window = max(3, len(setups) // 2)
    setups = setups.copy()
    setups['rolling_wr'] = setups['win_1r'].rolling(window).mean() * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=setups['datetime'], y=setups['rolling_wr'],
        mode='lines', name=f'{window}-Trade Rolling Win Rate',
        line=dict(color=COLORS['cyan'], width=2)
    ))
    fig.add_hline(y=50, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_layout(
        title=f"Rolling Win Rate ({window}-trade window)",
        xaxis_title='Date', yaxis_title='Win Rate %',
        template='plotly_dark', height=350,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def plot_segmented_bar(df_stats, x_col, title, color_col=None):
    fig = go.Figure()
    colors = [COLORS['win'] if wr > 55 else COLORS['loss'] if wr < 45 else COLORS['gold']
              for wr in df_stats['Win Rate']]
    fig.add_trace(go.Bar(
        x=df_stats[x_col], y=df_stats['Win Rate'],
        marker_color=colors,
        text=[f"{wr}%<br>n={n}" for wr, n in zip(df_stats['Win Rate'], df_stats['Trades'])],
        textposition='outside',
        textfont=dict(size=11),
    ))
    fig.add_hline(y=50, line_dash="dash", line_color="gray", opacity=0.5)
    fig.update_layout(
        title=title, xaxis_title=x_col, yaxis_title='Win Rate %',
        template='plotly_dark', height=400,
        margin=dict(l=40, r=40, t=60, b=60),
        yaxis=dict(range=[0, 100]),
    )
    return fig


def plot_heatmap_day_hour(setups):
    """Heatmap of win rate by day of week vs hour of day."""
    pivot = setups.pivot_table(
        values='win_1r', index='day_name', columns='hour',
        aggfunc='mean'
    ).reindex(['Mon', 'Tue', 'Wed', 'Thu', 'Fri'])
    
    if pivot.empty:
        return go.Figure().update_layout(title="No data for heatmap")
    
    # Count matrix for annotations
    count_pivot = setups.pivot_table(
        values='win_1r', index='day_name', columns='hour',
        aggfunc='count'
    ).reindex(['Mon', 'Tue', 'Wed', 'Thu', 'Fri']).fillna(0)

    text_matrix = []
    for i in range(len(pivot)):
        row = []
        for j in range(len(pivot.columns)):
            val = pivot.iloc[i, j]
            cnt = count_pivot.iloc[i, j] if not pd.isna(count_pivot.iloc[i, j]) else 0
            if pd.isna(val):
                row.append('')
            else:
                row.append(f"{val*100:.0f}%\n(n={int(cnt)})")
        text_matrix.append(row)

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values * 100,
        x=[str(h) for h in pivot.columns],
        y=pivot.index,
        colorscale=[[0, COLORS['loss']], [0.5, '#333'], [1, COLORS['win']]],
        zmid=50,
        text=text_matrix,
        texttemplate="%{text}",
        textfont=dict(size=10),
        colorbar=dict(title='Win %'),
    ))
    fig.update_layout(
        title='Win Rate: Day of Week × Hour (UTC)',
        xaxis_title='Hour (UTC)', yaxis_title='Day of Week',
        template='plotly_dark', height=380,
        margin=dict(l=60, r=40, t=60, b=60),
    )
    return fig


def plot_monthly_performance(setups):
    monthly = setups.groupby('year_month').agg(
        trades=('win_1r', 'count'),
        wins=('win_1r', 'sum'),
        total_r=('pnl_r', 'sum')
    ).reset_index()
    monthly['win_rate'] = monthly['wins'] / monthly['trades'] * 100

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(
        x=monthly['year_month'], y=monthly['total_r'],
        name='Total R',
        marker_color=[COLORS['win'] if r > 0 else COLORS['loss'] for r in monthly['total_r']],
    ), secondary_y=False)
    fig.add_trace(go.Scatter(
        x=monthly['year_month'], y=monthly['win_rate'],
        mode='lines+markers', name='Win Rate %',
        line=dict(color=COLORS['gold'], width=2),
        marker=dict(size=6)
    ), secondary_y=True)
    fig.update_layout(
        title='Monthly Performance',
        template='plotly_dark', height=400,
        margin=dict(l=40, r=40, t=60, b=80),
        xaxis_tickangle=-45,
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    fig.update_yaxes(title_text="Total R", secondary_y=False)
    fig.update_yaxes(title_text="Win Rate %", secondary_y=True)
    return fig


def plot_return_distribution(setups):
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=setups['max_favorable_r'],
        name='Max Favorable Excursion (R)',
        marker_color=COLORS['win'],
        opacity=0.6,
        nbinsx=30,
    ))
    fig.add_trace(go.Histogram(
        x=-setups['max_adverse_r'],
        name='Max Adverse Excursion (R)',
        marker_color=COLORS['loss'],
        opacity=0.6,
        nbinsx=30,
    ))
    fig.update_layout(
        title='Favorable vs Adverse Excursion Distribution (in R-multiples)',
        xaxis_title='R-Multiple', yaxis_title='Count',
        template='plotly_dark', height=380,
        barmode='overlay',
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def plot_zone_direction_matrix(setups):
    """Heatmap: Zone vs Direction win rate."""
    pivot = setups.pivot_table(
        values='win_1r', index='zone', columns='direction',
        aggfunc='mean'
    )
    count = setups.pivot_table(
        values='win_1r', index='zone', columns='direction',
        aggfunc='count'
    ).fillna(0)

    text_matrix = []
    for i in range(len(pivot)):
        row = []
        for j in range(len(pivot.columns)):
            val = pivot.iloc[i, j]
            cnt = count.iloc[i, j]
            if pd.isna(val):
                row.append('')
            else:
                row.append(f"{val*100:.0f}%\n(n={int(cnt)})")
        text_matrix.append(row)

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values * 100,
        x=pivot.columns,
        y=pivot.index,
        colorscale=[[0, COLORS['loss']], [0.5, '#333'], [1, COLORS['win']]],
        zmid=50,
        text=text_matrix,
        texttemplate="%{text}",
        textfont=dict(size=13),
        colorbar=dict(title='Win %'),
    ))
    fig.update_layout(
        title='Win Rate: Zone × Trade Direction',
        template='plotly_dark', height=320,
        margin=dict(l=80, r=40, t=60, b=60),
    )
    return fig


def plot_candlestick_example(df, setup_row, n_before=5, n_after=8):
    """Plot a candlestick chart showing an example setup."""
    idx = df.index.get_indexer([setup_row['datetime']], method='nearest')[0]
    start = max(0, idx - n_before)
    end = min(len(df), idx + n_after)
    sub = df.iloc[start:end]

    fig = go.Figure(data=[go.Candlestick(
        x=sub.index,
        open=sub['Open'], high=sub['High'],
        low=sub['Low'], close=sub['Close'],
        increasing_line_color=COLORS['win'],
        decreasing_line_color=COLORS['loss'],
    )])

    # Highlight the 4 candles
    for offset, label, color in [
        (0, 'C1: Big', COLORS['purple']),
        (1, 'C2: Inside', COLORS['blue']),
        (2, 'C3: Direction', COLORS['orange']),
        (3, 'C4: Entry', COLORS['gold']),
    ]:
        candle_idx = idx + offset
        if candle_idx < len(df):
            c = df.iloc[candle_idx]
            fig.add_annotation(
                x=df.index[candle_idx], y=c['High'],
                text=label, showarrow=True,
                arrowhead=2, arrowcolor=color,
                font=dict(color=color, size=10),
                yshift=15,
            )

    # Entry and SL lines
    fig.add_hline(y=setup_row['entry_price'], line_dash="dot",
                  line_color=COLORS['gold'], opacity=0.7,
                  annotation_text="Entry")
    fig.add_hline(y=setup_row['stop_loss'], line_dash="dot",
                  line_color=COLORS['loss'], opacity=0.7,
                  annotation_text="Stop Loss")

    result = "WIN ✅" if setup_row['win_1r'] else "LOSS ❌"
    fig.update_layout(
        title=f"Setup Example — {setup_row['direction']} | {result} | {setup_row['datetime'].strftime('%Y-%m-%d %H:%M')}",
        template='plotly_dark', height=450,
        xaxis_rangeslider_visible=False,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def plot_session_performance_radar(setups):
    """Radar chart of session performance."""
    sessions = ['Asian', 'London', 'New York', 'Off-Hours']
    metrics = []
    for s in sessions:
        sub = setups[setups['session'] == s]
        if len(sub) > 0:
            metrics.append({
                'session': s,
                'win_rate': sub['win_1r'].mean() * 100,
                'avg_favorable': sub['max_favorable_r'].mean(),
                'count': len(sub),
                'profit_factor': sub[sub['pnl_r'] > 0]['pnl_r'].sum() / max(abs(sub[sub['pnl_r'] < 0]['pnl_r'].sum()), 0.01),
            })
        else:
            metrics.append({'session': s, 'win_rate': 0, 'avg_favorable': 0, 'count': 0, 'profit_factor': 0})

    df_m = pd.DataFrame(metrics)
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=df_m['win_rate'].tolist() + [df_m['win_rate'].iloc[0]],
        theta=df_m['session'].tolist() + [df_m['session'].iloc[0]],
        fill='toself',
        fillcolor='rgba(255, 215, 0, 0.15)',
        line=dict(color=COLORS['gold'], width=2),
        name='Win Rate %',
        text=[f"{wr:.1f}% (n={n})" for wr, n in zip(df_m['win_rate'], df_m['count'])] + [''],
        textposition='top center',
    ))
    fig.update_layout(
        title='Win Rate by Trading Session',
        template='plotly_dark', height=400,
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100]),
            bgcolor='rgba(0,0,0,0)',
        ),
        margin=dict(l=60, r=60, t=60, b=60),
    )
    return fig


def plot_alignment_analysis(setups):
    """Compare aligned vs counter-trend setups."""
    stats = segment_analysis(setups, 'alignment', 'Alignment')
    fig = make_subplots(rows=1, cols=2, subplot_titles=('Win Rate', 'Profit Factor'))

    colors = [COLORS['win'], COLORS['orange']]
    for i, (_, row) in enumerate(stats.iterrows()):
        fig.add_trace(go.Bar(
            x=[row['Alignment']], y=[row['Win Rate']],
            marker_color=colors[i],
            text=[f"{row['Win Rate']}%<br>n={row['Trades']}"],
            textposition='outside',
            showlegend=False,
        ), row=1, col=1)
        fig.add_trace(go.Bar(
            x=[row['Alignment']], y=[row['Profit Factor']],
            marker_color=colors[i],
            text=[f"{row['Profit Factor']}"],
            textposition='outside',
            showlegend=False,
        ), row=1, col=2)

    fig.add_hline(y=50, line_dash="dash", line_color="gray", opacity=0.3, row=1, col=1)
    fig.add_hline(y=1.0, line_dash="dash", line_color="gray", opacity=0.3, row=1, col=2)
    fig.update_layout(template='plotly_dark', height=350, margin=dict(l=40, r=40, t=60, b=40))
    return fig


# ─────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────
def main():
    st.title("🥇 Gold Inside Bar Strategy Analyzer")
    st.caption("Big Candle → Inside Bar → Direction → Entry | Comprehensive backtesting with multi-dimensional analysis")

    # ── Sidebar ──
    with st.sidebar:
        st.header("⚙️ Strategy Parameters")

        st.subheader("Timeframe")
        timeframes = st.multiselect(
            "Select timeframes to analyze",
            ['1H', '4H'],
            default=['1H', '4H']
        )

        st.subheader("Big Candle Definition")
        body_ratio = st.slider(
            "Min body ratio (body / total range)",
            min_value=0.50, max_value=0.85, value=0.65, step=0.05,
            help="How dominant the body must be vs wicks. Higher = stricter."
        )
        atr_mult = st.slider(
            "Min body size (× ATR-14)",
            min_value=0.8, max_value=2.5, value=1.3, step=0.1,
            help="Body must be at least this multiple of ATR. Higher = only very large candles."
        )

        st.subheader("Zone Detection")
        zone_lookback = st.slider(
            "Zone lookback (hours)",
            min_value=120, max_value=1440, value=720, step=120,
            help="How far back to look for supply/demand zones."
        )
        zone_proximity = st.slider(
            "Zone proximity (%)",
            min_value=0.1, max_value=1.0, value=0.3, step=0.1,
            help="How close to a zone boundary to count as 'at zone'."
        )

        st.subheader("Data")
        data_years = st.selectbox("Lookback period", [1, 2], index=1)

        st.markdown("---")
        run_btn = st.button("🚀 Run Analysis", type="primary", use_container_width=True)

    if not run_btn and 'setups_cache' not in st.session_state:
        st.info("👈 Configure parameters and click **Run Analysis** to begin.")
        st.markdown("""
        ### Strategy Logic
        1. **Candle 1 (Big Candle)**: A candle with a large body relative to its wicks — the body is significantly larger than the upper/lower wicks. This signals strong conviction.
        2. **Candle 2 (Inside Bar)**: The next candle is completely contained within the big candle (its high ≤ C1 high, its low ≥ C1 low). This signals consolidation.
        3. **Candle 3 (Direction)**: The breakout candle — we observe which direction it closes to determine bias.
        4. **Candle 4 (Entry)**: We enter at the open of the 4th candle in the direction of candle 3.
        
        ### Dimensions Analyzed
        - **Supply/Demand Zones**: Did the setup form near a zone where significant buying or selling occurred recently?
        - **Trading Session**: Asian, London, New York, or Off-Hours?
        - **News Events**: Was there a major economic release (FOMC, NFP, CPI) that day?
        - **Time Patterns**: Month, day of week, hour of day
        - **Trend Alignment**: Does candle 1's direction match candle 3's direction?
        """)
        return

    # ── Load Data ──
    with st.spinner("Fetching gold data..."):
        try:
            df_1h = fetch_gold_data(data_years)
        except Exception as e:
            st.error(f"Failed to download data: {e}")
            st.info("Make sure you have internet access and yfinance installed: `pip install yfinance`")
            return

    if df_1h.empty:
        st.error("No data received. Please check your internet connection.")
        return

    st.success(f"✅ Loaded {len(df_1h):,} hourly candles from {df_1h.index[0].strftime('%Y-%m-%d')} to {df_1h.index[-1].strftime('%Y-%m-%d')}")

    event_dates = get_major_event_dates()
    df_4h = resample_to_4h(df_1h)

    # ── Detect Supply/Demand Zones ──
    zones_1h = detect_supply_demand_zones(df_1h, lookback=zone_lookback)
    zones_4h = detect_supply_demand_zones(df_4h, lookback=zone_lookback // 4)

    # ── Detect Setups ──
    all_results = {}
    for tf in timeframes:
        df = df_1h if tf == '1H' else df_4h
        zones = zones_1h if tf == '1H' else zones_4h

        with st.spinner(f"Detecting setups on {tf}..."):
            setups = detect_setups(df, body_ratio_threshold=body_ratio, body_atr_multiplier=atr_mult)

        if setups.empty:
            st.warning(f"No setups found on {tf} with current parameters. Try lowering thresholds.")
            continue

        setups = enrich_setups(setups, df_1h, zones, event_dates)
        all_results[tf] = {'setups': setups, 'df': df, 'zones': zones}

    if not all_results:
        st.error("No setups found on any timeframe. Try adjusting parameters.")
        return

    st.session_state['setups_cache'] = all_results

    # ── Display Results ──
    tf_tabs = st.tabs([f"📊 {tf} Analysis" for tf in all_results.keys()] + ["📋 Comparison"])

    for tab_idx, (tf, result) in enumerate(all_results.items()):
        setups = result['setups']
        df = result['df']

        with tf_tabs[tab_idx]:
            st.header(f"{tf} Timeframe — {len(setups)} Setups Found")

            # ── Top Metrics ──
            overall = calc_stats(setups, "Overall")
            long_setups = setups[setups['direction'] == 'LONG']
            short_setups = setups[setups['direction'] == 'SHORT']
            long_stats = calc_stats(long_setups, "Long")
            short_stats = calc_stats(short_setups, "Short")

            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Total Setups", overall['Trades'])
            m2.metric("Win Rate", f"{overall['Win Rate']}%",
                      delta=f"{'above' if overall['Win Rate'] > 50 else 'below'} 50%")
            m3.metric("Profit Factor", overall['Profit Factor'])
            m4.metric("Avg R per Trade", f"{overall['Avg R']:.3f}R")
            m5.metric("Hit 1.5R Rate", f"{overall['Hit 1.5R %']}%")
            m6.metric("Hit 2R Rate", f"{overall['Hit 2R %']}%")

            st.markdown("---")

            col_l, col_r = st.columns(2)
            with col_l:
                st.metric("🟢 Long Win Rate", f"{long_stats['Win Rate']}%", f"n={long_stats['Trades']}")
            with col_r:
                st.metric("🔴 Short Win Rate", f"{short_stats['Win Rate']}%", f"n={short_stats['Trades']}")

            # ── Tabs for sections ──
            sec_tabs = st.tabs([
                "📈 Equity & Overview",
                "🏗️ Supply/Demand Zones",
                "🕐 Sessions & Time",
                "📰 News Impact",
                "🔍 Detailed Breakdown",
                "🕯️ Example Setups",
                "📝 Full Setup Log",
            ])

            # ── Tab 1: Equity & Overview ──
            with sec_tabs[0]:
                st.plotly_chart(plot_equity_curve(setups, f"Equity Curve — {tf}"), use_container_width=True)

                c1, c2 = st.columns(2)
                with c1:
                    st.plotly_chart(plot_win_rate_over_time(setups), use_container_width=True)
                with c2:
                    st.plotly_chart(plot_return_distribution(setups), use_container_width=True)

                st.plotly_chart(plot_monthly_performance(setups), use_container_width=True)

                # Direction breakdown
                dir_stats = segment_analysis(setups, 'direction', 'Direction')
                st.plotly_chart(plot_segmented_bar(dir_stats, 'Direction', 'Win Rate by Trade Direction'), use_container_width=True)

            # ── Tab 2: Supply/Demand Zones ──
            with sec_tabs[1]:
                st.subheader("Performance by Zone Type")
                st.caption("How does the strategy perform when the setup forms near supply zones, demand zones, or in neutral territory?")

                zone_stats = segment_analysis(setups, 'zone', 'Zone')
                st.plotly_chart(plot_segmented_bar(zone_stats, 'Zone', 'Win Rate by Zone Type'), use_container_width=True)
                st.dataframe(zone_stats, use_container_width=True, hide_index=True)

                st.plotly_chart(plot_zone_direction_matrix(setups), use_container_width=True)

                # Context: LONG at demand vs SHORT at supply
                st.subheader("Edge Analysis: With-Zone vs Against-Zone")
                with_zone = setups[
                    ((setups['zone'] == 'demand') & (setups['direction'] == 'LONG')) |
                    ((setups['zone'] == 'supply') & (setups['direction'] == 'SHORT'))
                ]
                against_zone = setups[
                    ((setups['zone'] == 'demand') & (setups['direction'] == 'SHORT')) |
                    ((setups['zone'] == 'supply') & (setups['direction'] == 'LONG'))
                ]
                neutral_zone = setups[setups['zone'] == 'neutral']

                col1, col2, col3 = st.columns(3)
                with_stats = calc_stats(with_zone, "With Zone")
                against_stats = calc_stats(against_zone, "Against Zone")
                neutral_stats = calc_stats(neutral_zone, "Neutral")

                with col1:
                    st.markdown(f"**✅ With Zone** (Long at Demand / Short at Supply)")
                    st.metric("Win Rate", f"{with_stats['Win Rate']}%", f"n={with_stats['Trades']}")
                    st.metric("Profit Factor", with_stats['Profit Factor'])
                with col2:
                    st.markdown(f"**❌ Against Zone** (Long at Supply / Short at Demand)")
                    st.metric("Win Rate", f"{against_stats['Win Rate']}%", f"n={against_stats['Trades']}")
                    st.metric("Profit Factor", against_stats['Profit Factor'])
                with col3:
                    st.markdown(f"**⚪ Neutral** (No nearby zone)")
                    st.metric("Win Rate", f"{neutral_stats['Win Rate']}%", f"n={neutral_stats['Trades']}")
                    st.metric("Profit Factor", neutral_stats['Profit Factor'])

            # ── Tab 3: Sessions & Time ──
            with sec_tabs[2]:
                st.subheader("Performance by Trading Session")
                session_stats = segment_analysis(setups, 'session', 'Session')

                c1, c2 = st.columns(2)
                with c1:
                    st.plotly_chart(plot_segmented_bar(session_stats, 'Session', 'Win Rate by Session'), use_container_width=True)
                with c2:
                    st.plotly_chart(plot_session_performance_radar(setups), use_container_width=True)

                st.dataframe(session_stats, use_container_width=True, hide_index=True)

                st.markdown("---")
                st.subheader("Day of Week Performance")
                dow_stats = segment_analysis(setups, 'day_name', 'Day')
                dow_stats['Day'] = pd.Categorical(dow_stats['Day'], categories=['Mon', 'Tue', 'Wed', 'Thu', 'Fri'], ordered=True)
                dow_stats = dow_stats.sort_values('Day')
                st.plotly_chart(plot_segmented_bar(dow_stats, 'Day', 'Win Rate by Day of Week'), use_container_width=True)
                st.dataframe(dow_stats, use_container_width=True, hide_index=True)

                st.markdown("---")
                st.subheader("Month Performance")
                month_stats = segment_analysis(setups, 'month_name', 'Month')
                month_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
                month_stats['Month'] = pd.Categorical(month_stats['Month'], categories=month_order, ordered=True)
                month_stats = month_stats.sort_values('Month')
                st.plotly_chart(plot_segmented_bar(month_stats, 'Month', 'Win Rate by Month'), use_container_width=True)

                st.markdown("---")
                st.subheader("Day × Hour Heatmap")
                st.plotly_chart(plot_heatmap_day_hour(setups), use_container_width=True)

            # ── Tab 4: News Impact ──
            with sec_tabs[3]:
                st.subheader("Impact of Major Economic Events")
                st.caption("FOMC decisions, Non-Farm Payroll (NFP), CPI releases, and high-volatility days")

                news_stats = segment_analysis(setups, 'news', 'Event Type')
                st.plotly_chart(plot_segmented_bar(news_stats, 'Event Type', 'Win Rate by News Environment'), use_container_width=True)
                st.dataframe(news_stats, use_container_width=True, hide_index=True)

                # Cross-dimension: News × Zone
                st.subheader("News × Zone Interaction")
                for zone_type in setups['zone'].unique():
                    sub = setups[setups['zone'] == zone_type]
                    if len(sub) > 5:
                        news_zone = segment_analysis(sub, 'news', 'Event Type')
                        news_zone['Zone'] = zone_type
                        st.markdown(f"**Zone: {zone_type.title()}**")
                        st.dataframe(news_zone, use_container_width=True, hide_index=True)

            # ── Tab 5: Detailed Breakdown ──
            with sec_tabs[4]:
                st.subheader("Trend Alignment Analysis")
                st.caption("Does it matter if the big candle (C1) direction matches the trade direction (C3)?")
                st.plotly_chart(plot_alignment_analysis(setups), use_container_width=True)

                st.markdown("---")
                st.subheader("Multi-Dimensional Breakdown Table")

                # Build comprehensive breakdown
                rows = []
                for zone in setups['zone'].unique():
                    for session in setups['session'].unique():
                        for direction in ['LONG', 'SHORT']:
                            sub = setups[
                                (setups['zone'] == zone) &
                                (setups['session'] == session) &
                                (setups['direction'] == direction)
                            ]
                            if len(sub) >= 3:
                                s = calc_stats(sub)
                                rows.append({
                                    'Zone': zone, 'Session': session,
                                    'Direction': direction,
                                    'Trades': s['Trades'],
                                    'Win Rate %': s['Win Rate'],
                                    'Profit Factor': s['Profit Factor'],
                                    'Avg Max Fav (R)': s['Avg Max Favorable (R)'],
                                    'Hit 1.5R %': s['Hit 1.5R %'],
                                })

                if rows:
                    breakdown_df = pd.DataFrame(rows).sort_values('Win Rate %', ascending=False)
                    st.dataframe(
                        breakdown_df,
                        use_container_width=True, hide_index=True, height=500,
                        column_config={
                            'Win Rate %': st.column_config.ProgressColumn(
                                'Win Rate %', min_value=0, max_value=100, format="%.1f%%"
                            ),
                        }
                    )
                else:
                    st.info("Not enough data for multi-dimensional breakdown (need ≥3 trades per cell).")

                st.markdown("---")
                st.subheader("Statistical Significance")
                n = len(setups)
                wins = setups['win_1r'].sum()
                # Binomial test: is win rate significantly different from 50%?
                from scipy.stats import binomtest
                binom = binomtest(int(wins), n, 0.5)
                st.markdown(f"""
                - **Observed Win Rate**: {wins/n*100:.1f}% ({int(wins)}/{n})
                - **Binomial Test p-value (vs 50%)**: {binom.pvalue:.4f}
                - **95% Confidence Interval**: {binom.proportion_ci(confidence_level=0.95).low*100:.1f}% — {binom.proportion_ci(confidence_level=0.95).high*100:.1f}%
                - **Statistically Significant at 5%**: {'✅ Yes' if binom.pvalue < 0.05 else '❌ No'}
                """)

                st.markdown("---")
                st.subheader("All Setup Details")
                display_cols = [
                    'datetime', 'direction', 'zone', 'session', 'news',
                    'entry_price', 'stop_loss', 'risk', 'risk_pct',
                    'win_1r', 'hit_15r', 'hit_2r',
                    'max_favorable_r', 'max_adverse_r',
                    'alignment', 'day_name', 'hour'
                ]
                st.dataframe(
                    setups[display_cols].sort_values('datetime', ascending=False),
                    use_container_width=True, hide_index=True, height=500,
                )

            # ── Tab 6: Example Setups ──
            with sec_tabs[5]:
                st.subheader("Visual Examples of Detected Setups")

                # Show some examples
                n_examples = min(8, len(setups))
                example_type = st.radio(
                    "Show examples:",
                    ['Recent', 'Best Winners', 'Worst Losers', 'Random'],
                    horizontal=True,
                    key=f"example_type_{tf}"
                )

                if example_type == 'Recent':
                    examples = setups.tail(n_examples)
                elif example_type == 'Best Winners':
                    examples = setups[setups['win_1r']].nlargest(n_examples, 'max_favorable_r')
                elif example_type == 'Worst Losers':
                    examples = setups[~setups['win_1r']].nlargest(n_examples, 'max_adverse_r')
                else:
                    examples = setups.sample(min(n_examples, len(setups)))

                for _, setup in examples.iterrows():
                    st.plotly_chart(
                        plot_candlestick_example(df, setup),
                        use_container_width=True,
                        key=f"chart_{tf}_{setup['datetime']}"
                    )
                    with st.expander(f"Details for {setup['datetime'].strftime('%Y-%m-%d %H:%M')}"):
                        c1, c2, c3 = st.columns(3)
                        c1.markdown(f"**Direction**: {setup['direction']}")
                        c1.markdown(f"**Zone**: {setup['zone']}")
                        c2.markdown(f"**Session**: {setup['session']}")
                        c2.markdown(f"**News**: {setup['news']}")
                        c3.markdown(f"**Risk**: {setup['risk']:.2f} ({setup['risk_pct']:.3f}%)")
                        c3.markdown(f"**Result**: {'WIN ✅' if setup['win_1r'] else 'LOSS ❌'}")

            # ── Tab 7: Full Setup Log ──
            with sec_tabs[6]:
                st.subheader("📝 Complete Setup Log — Candle-by-Candle Detail")
                st.caption(
                    "Every qualifying setup listed with exact prices, times, and context. "
                    "Use the filters below to narrow down."
                )

                # Filters
                flt1, flt2, flt3, flt4 = st.columns(4)
                with flt1:
                    log_dir = st.selectbox("Direction", ['All', 'LONG', 'SHORT'], key=f"log_dir_{tf}")
                with flt2:
                    log_zone = st.selectbox("Zone", ['All'] + sorted(setups['zone'].unique().tolist()), key=f"log_zone_{tf}")
                with flt3:
                    log_session = st.selectbox("Session", ['All'] + sorted(setups['session'].unique().tolist()), key=f"log_sess_{tf}")
                with flt4:
                    log_result = st.selectbox("Result", ['All', 'Wins Only', 'Losses Only'], key=f"log_res_{tf}")

                filtered = setups.copy()
                if log_dir != 'All':
                    filtered = filtered[filtered['direction'] == log_dir]
                if log_zone != 'All':
                    filtered = filtered[filtered['zone'] == log_zone]
                if log_session != 'All':
                    filtered = filtered[filtered['session'] == log_session]
                if log_result == 'Wins Only':
                    filtered = filtered[filtered['win_1r'] == True]
                elif log_result == 'Losses Only':
                    filtered = filtered[filtered['win_1r'] == False]

                st.markdown(f"**Showing {len(filtered)} of {len(setups)} setups**")

                # Sort control
                sort_col = st.radio(
                    "Sort by:", ['Most Recent First', 'Oldest First', 'Best R First', 'Worst R First'],
                    horizontal=True, key=f"log_sort_{tf}"
                )
                if sort_col == 'Most Recent First':
                    filtered = filtered.sort_values('datetime', ascending=False)
                elif sort_col == 'Oldest First':
                    filtered = filtered.sort_values('datetime', ascending=True)
                elif sort_col == 'Best R First':
                    filtered = filtered.sort_values('max_favorable_r', ascending=False)
                else:
                    filtered = filtered.sort_values('max_adverse_r', ascending=False)

                # Render each setup as a detailed card
                for idx, (_, s) in enumerate(filtered.iterrows()):
                    result_emoji = "✅ WIN" if s['win_1r'] else "❌ LOSS"
                    result_color = "green" if s['win_1r'] else "red"
                    c1_dir = "🟢 Bullish" if s['c1_bullish'] else "🔴 Bearish"
                    c3_dir_emoji = "🟢 Bullish (LONG)" if s['c3_bullish'] else "🔴 Bearish (SHORT)"
                    alignment_txt = "✅ Yes — C1 and C3 same direction" if s['c1_direction_match'] else "⚠️ No — C3 reversed C1 direction"

                    with st.expander(
                        f"**Setup #{idx+1}** — {s['datetime'].strftime('%A, %B %d, %Y at %H:%M UTC')}  |  "
                        f"{s['direction']}  |  {result_emoji}  |  Zone: {s['zone'].title()}  |  "
                        f"Session: {s['session']}",
                        expanded=False
                    ):
                        st.markdown(f"""
---
**📅 Date & Time:** {s['datetime'].strftime('%A, %B %d, %Y at %H:%M UTC')}
**🕐 Trading Session:** {s['session']}
**🗞️ News Environment:** {s['news']}
**📍 Zone Context:** {s['zone'].title()}
**📊 Result:** :{result_color}[**{result_emoji}**]

---

#### 🕯️ Candle 1 — The Big Candle ({c1_dir})
| Property | Value |
|----------|-------|
| **Open** | ${s['c1_open']:.2f} |
| **Close** | ${s['c1_close']:.2f} |
| **High** | ${s['c1_high']:.2f} |
| **Low** | ${s['c1_low']:.2f} |
| **Body Size** | ${s['c1_body']:.2f} ({s['c1_body_ratio']*100:.1f}% of total range) |
| **Total Range** | ${s['c1_range']:.2f} |
| **Upper Wick** | ${s['c1_high'] - max(s['c1_open'], s['c1_close']):.2f} |
| **Lower Wick** | ${min(s['c1_open'], s['c1_close']) - s['c1_low']:.2f} |
| **Body vs ATR** | {s['c1_body']/s['c1_atr']:.2f}× ATR (threshold: set in sidebar) |

---

#### 📦 Candle 2 — The Inside Bar
| Property | Value |
|----------|-------|
| **Open** | ${s['c2_open']:.2f} |
| **Close** | ${s['c2_close']:.2f} |
| **High** | ${s['c2_high']:.2f} (inside C1 High of ${s['c1_high']:.2f} ✓) |
| **Low** | ${s['c2_low']:.2f} (inside C1 Low of ${s['c1_low']:.2f} ✓) |
| **Range** | ${s['c2_high'] - s['c2_low']:.2f} |

---

#### 🧭 Candle 3 — The Direction Candle ({c3_dir_emoji})
| Property | Value |
|----------|-------|
| **Open** | ${s['c3_open']:.2f} |
| **Close** | ${s['c3_close']:.2f} |
| **High** | ${s['c3_high']:.2f} |
| **Low** | ${s['c3_low']:.2f} |
| **Breakout Direction** | **{s['c3_direction']}** |
| **Aligned with C1?** | {alignment_txt} |

---

#### 🎯 Candle 4 — The Entry
| Property | Value |
|----------|-------|
| **Entry Price (C4 Open)** | ${s['entry_price']:.2f} |
| **Stop Loss** | ${s['stop_loss']:.2f} ({'below' if s['direction']=='LONG' else 'above'} inside bar) |
| **Risk (Distance to SL)** | ${s['risk']:.2f} ({s['risk_pct']:.3f}% of price) |
| **C4 Close Result** | {s['candle4_result_r']:.2f}R |

---

#### 📊 Trade Outcome
| Metric | Value |
|--------|-------|
| **1:1 R:R Target Hit** | {'✅ Yes' if s['hit_1r'] else '❌ No'} |
| **1.5:1 R:R Target Hit** | {'✅ Yes' if s['hit_15r'] else '❌ No'} |
| **2:1 R:R Target Hit** | {'✅ Yes' if s['hit_2r'] else '❌ No'} |
| **Max Favorable Excursion** | {s['max_favorable_r']:.2f}R (${s['max_favorable_r'] * s['risk']:.2f}) |
| **Max Adverse Excursion** | {s['max_adverse_r']:.2f}R (${s['max_adverse_r'] * s['risk']:.2f}) |
| **First Hit** | {s['first_hit'] if s['first_hit'] else 'Neither (within 20 candles)'} |
""")

                # Export button
                st.markdown("---")
                st.subheader("📥 Export Setup Log")
                export_rows = []
                for _, s in filtered.iterrows():
                    export_rows.append({
                        'Date': s['datetime'].strftime('%Y-%m-%d'),
                        'Time (UTC)': s['datetime'].strftime('%H:%M'),
                        'Day': s['day_name'],
                        'Direction': s['direction'],
                        'Zone': s['zone'],
                        'Session': s['session'],
                        'News': s['news'],
                        'C1 Open': round(s['c1_open'], 2),
                        'C1 Close': round(s['c1_close'], 2),
                        'C1 High': round(s['c1_high'], 2),
                        'C1 Low': round(s['c1_low'], 2),
                        'C1 Body': round(s['c1_body'], 2),
                        'C1 Body Ratio %': round(s['c1_body_ratio'] * 100, 1),
                        'C1 Bullish': s['c1_bullish'],
                        'C2 Open': round(s['c2_open'], 2),
                        'C2 Close': round(s['c2_close'], 2),
                        'C2 High': round(s['c2_high'], 2),
                        'C2 Low': round(s['c2_low'], 2),
                        'C3 Open': round(s['c3_open'], 2),
                        'C3 Close': round(s['c3_close'], 2),
                        'C3 Direction': s['c3_direction'],
                        'C3 Aligned w/ C1': s['c1_direction_match'],
                        'Entry Price': round(s['entry_price'], 2),
                        'Stop Loss': round(s['stop_loss'], 2),
                        'Risk ($)': round(s['risk'], 2),
                        'Risk (%)': round(s['risk_pct'], 3),
                        'Win (1:1)': s['win_1r'],
                        'Hit 1.5R': s['hit_15r'],
                        'Hit 2R': s['hit_2r'],
                        'Max Favorable (R)': round(s['max_favorable_r'], 2),
                        'Max Adverse (R)': round(s['max_adverse_r'], 2),
                    })
                export_df = pd.DataFrame(export_rows)
                csv = export_df.to_csv(index=False)
                st.download_button(
                    label=f"⬇️ Download Full Log as CSV ({len(export_rows)} setups)",
                    data=csv,
                    file_name=f"gold_inside_bar_setups_{tf}.csv",
                    mime="text/csv",
                    key=f"download_{tf}"
                )

    # ── Comparison Tab ──
    if len(all_results) > 1:
        with tf_tabs[-1]:
            st.header("📋 Timeframe Comparison")

            comp_rows = []
            for tf, result in all_results.items():
                s = calc_stats(result['setups'], tf)
                comp_rows.append(s)

            comp_df = pd.DataFrame(comp_rows).rename(columns={'Label': 'Timeframe'})
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            # Side-by-side equity curves
            fig = go.Figure()
            colors_tf = {'1H': COLORS['gold'], '4H': COLORS['cyan']}
            for tf, result in all_results.items():
                setups = result['setups']
                fig.add_trace(go.Scatter(
                    x=setups['datetime'], y=setups['cumulative_r'],
                    mode='lines', name=f'{tf}',
                    line=dict(color=colors_tf.get(tf, 'white'), width=2),
                ))
            fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
            fig.update_layout(
                title='Equity Curve Comparison',
                template='plotly_dark', height=450,
                xaxis_title='Date', yaxis_title='Cumulative R',
            )
            st.plotly_chart(fig, use_container_width=True)

            # Compare dimensions across timeframes
            st.subheader("Zone Performance Comparison")
            for tf, result in all_results.items():
                st.markdown(f"**{tf}**")
                zs = segment_analysis(result['setups'], 'zone', 'Zone')
                st.dataframe(zs, use_container_width=True, hide_index=True)

            st.subheader("Session Performance Comparison")
            for tf, result in all_results.items():
                st.markdown(f"**{tf}**")
                ss = segment_analysis(result['setups'], 'session', 'Session')
                st.dataframe(ss, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
