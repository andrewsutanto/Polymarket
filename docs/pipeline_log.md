# Alpha Research Pipeline Log

Automated daily research + simulation pipeline. Entries added by scheduled agents.

---

## 2026-04-10 — Pipeline Initialized

**Setup:**
- Daily research agent: 9:00 AM — datamine → research → simulate → report
- Sim monitor: every 4 hours — check GH Actions results, log new findings

**Current state:**
- 40 commits on GitHub
- 7 research documents (4,652 lines)
- Calibration strategy replacing broken Markov model
- Wallet copytrade system built
- Early exits (TP/SL/time) implemented
- Parallel strategy comparison running on GH Actions

**Pending research to implement:**
- Residual RSI (price minus calibration fair value)
- Multi-timescale volume Z-score (5x on 6h baseline)
- PMVWAP mean reversion (24h rolling)
- Fixed-cent profit targets (per exit research)
- Model-based exits (edge-gone detection)

## 2026-04-11 — Automated Pipeline Run

**New PMXT files:** 9

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           995.0
  Unrealized Pnl                 -0.03
  Total Value                    999.97
  Return Pct                     -0.0
  Total Trades                   1
  Resolved                       0
  Open Positions                 1
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               50.0
  Max Slippage Bps               50.0
  Sim Duration                   2026-04-10 08:59:58 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           985.19
  Unrealized Pnl                 -0.37
  Total Value                    999.82
  Return Pct                     -0.0
  Total Trades                   7
  Resolved                       4
  Open Positions                 3
  Wins                           2
  Losses                         2
  Win Rate                       50.0
  Total Pnl                      0.19
  Avg Pnl                        0.05
```
### Wallet screening
```
09:37:21 [INFO] === Polymarket Wallet Screener ===
09:37:21 [INFO]   Min trades: 20
09:37:21 [INFO]   Min win rate: 55%
09:37:21 [INFO]   Min PnL: $1000
09:37:21 [INFO]   Fetch limit: 1000 trades
09:37:21 [INFO]   Top wallets: 20
09:37:21 [INFO]   Markets to scan: 30
09:37:21 [INFO] Fetching active markets...
09:37:21 [INFO] Found 60 token IDs across 30 markets
09:37:27 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:37:33 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:37:39 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:37:45 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:37:51 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:37:57 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:37:57 [INFO] Total raw trades fetched: 0
09:37:57 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-12 — Automated Pipeline Run

**New PMXT files:** 9

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           995.0
  Unrealized Pnl                 -0.03
  Total Value                    999.97
  Return Pct                     -0.0
  Total Trades                   1
  Resolved                       0
  Open Positions                 1
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               50.0
  Max Slippage Bps               50.0
  Sim Duration                   2026-04-11 08:08:54 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           975.0
  Unrealized Pnl                 -2.19
  Total Value                    997.81
  Return Pct                     -0.2
  Total Trades                   5
  Resolved                       0
  Open Positions                 5
  Avg Latency Ms                 311.7
  Max Latency Ms                 496.1
  Avg Slippage Bps               95.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-11 08:08:54 UTC
```
### Wallet screening
```
09:42:32 [INFO] === Polymarket Wallet Screener ===
09:42:32 [INFO]   Min trades: 20
09:42:32 [INFO]   Min win rate: 55%
09:42:32 [INFO]   Min PnL: $1000
09:42:32 [INFO]   Fetch limit: 1000 trades
09:42:32 [INFO]   Top wallets: 20
09:42:32 [INFO]   Markets to scan: 30
09:42:32 [INFO] Fetching active markets...
09:42:32 [INFO] Found 60 token IDs across 30 markets
09:42:39 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:42:45 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:42:51 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:42:58 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:43:04 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:43:11 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:43:11 [INFO] Total raw trades fetched: 0
09:43:11 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-13 — Automated Pipeline Run

**New PMXT files:** 10

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           995.0
  Unrealized Pnl                 -0.03
  Total Value                    999.97
  Return Pct                     -0.0
  Total Trades                   1
  Resolved                       0
  Open Positions                 1
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               50.0
  Max Slippage Bps               50.0
  Sim Duration                   2026-04-12 08:37:57 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           975.0
  Unrealized Pnl                 0.07
  Total Value                    1000.07
  Return Pct                     0.0
  Total Trades                   5
  Resolved                       0
  Open Positions                 5
  Avg Latency Ms                 246.7
  Max Latency Ms                 489.6
  Avg Slippage Bps               74.0
  Max Slippage Bps               120.0
  Sim Duration                   2026-04-12 08:37:57 UTC
```
### Wallet screening
```
10:29:52 [INFO] === Polymarket Wallet Screener ===
10:29:52 [INFO]   Min trades: 20
10:29:52 [INFO]   Min win rate: 55%
10:29:52 [INFO]   Min PnL: $1000
10:29:52 [INFO]   Fetch limit: 1000 trades
10:29:52 [INFO]   Top wallets: 20
10:29:52 [INFO]   Markets to scan: 30
10:29:52 [INFO] Fetching active markets...
10:29:52 [INFO] Found 60 token IDs across 30 markets
10:29:58 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:30:05 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:30:12 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:30:18 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:30:25 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:30:31 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:30:32 [INFO] Total raw trades fetched: 0
10:30:32 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-14 — Automated Pipeline Run

**New PMXT files:** 10

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           1000.0
  Unrealized Pnl                 0.0
  Total Value                    1000.0
  Return Pct                     0.0
  Total Trades                   0
  Resolved                       0
  Open Positions                 0
  Sim Duration                   2026-04-13 08:36:20 UTC
  Wall Time S                    1160.3
  Events Processed               142505083
  Markets Seen                   26972
======================================================================
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           976.15
  Unrealized Pnl                 -1.59
  Total Value                    994.56
  Return Pct                     -0.5
  Total Trades                   5
  Resolved                       1
  Open Positions                 4
  Wins                           0
  Losses                         1
  Win Rate                       0.0
  Total Pnl                      -3.85
  Avg Pnl                        -3.85
```
### Wallet screening
```
10:13:37 [INFO] === Polymarket Wallet Screener ===
10:13:37 [INFO]   Min trades: 20
10:13:37 [INFO]   Min win rate: 55%
10:13:37 [INFO]   Min PnL: $1000
10:13:37 [INFO]   Fetch limit: 1000 trades
10:13:37 [INFO]   Top wallets: 20
10:13:37 [INFO]   Markets to scan: 30
10:13:37 [INFO] Fetching active markets...
10:13:37 [INFO] Found 60 token IDs across 30 markets
10:13:43 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:13:50 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:13:56 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:14:03 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:14:09 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:14:16 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:14:16 [INFO] Total raw trades fetched: 0
10:14:16 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-15 — Automated Pipeline Run

**New PMXT files:** 10

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           995.0
  Unrealized Pnl                 -0.03
  Total Value                    999.97
  Return Pct                     -0.0
  Total Trades                   1
  Resolved                       0
  Open Positions                 1
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               50.0
  Max Slippage Bps               50.0
  Sim Duration                   2026-04-14 08:57:52 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           977.7
  Unrealized Pnl                 -1.28
  Total Value                    1001.42
  Return Pct                     0.1
  Total Trades                   6
  Resolved                       1
  Open Positions                 5
  Wins                           1
  Losses                         0
  Win Rate                       100.0
  Total Pnl                      2.7
  Avg Pnl                        2.7
```
### Wallet screening
```
10:14:52 [INFO] === Polymarket Wallet Screener ===
10:14:52 [INFO]   Min trades: 20
10:14:52 [INFO]   Min win rate: 55%
10:14:52 [INFO]   Min PnL: $1000
10:14:52 [INFO]   Fetch limit: 1000 trades
10:14:52 [INFO]   Top wallets: 20
10:14:52 [INFO]   Markets to scan: 30
10:14:52 [INFO] Fetching active markets...
10:14:52 [INFO] Found 60 token IDs across 30 markets
10:14:58 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:15:05 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:15:11 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:15:18 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:15:24 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:15:31 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:15:31 [INFO] Total raw trades fetched: 0
10:15:31 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-16 — Automated Pipeline Run

**New PMXT files:** 6

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.06
  Total Value                    999.94
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               50.0
  Max Slippage Bps               50.0
  Sim Duration                   2026-04-15 08:13:35 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           985.0
  Unrealized Pnl                 -1.19
  Total Value                    998.81
  Return Pct                     -0.1
  Total Trades                   3
  Resolved                       0
  Open Positions                 3
  Avg Latency Ms                 391.1
  Max Latency Ms                 496.0
  Avg Slippage Bps               66.7
  Max Slippage Bps               100.0
  Sim Duration                   2026-04-15 08:13:35 UTC
```
### Wallet screening
```
10:13:42 [INFO] === Polymarket Wallet Screener ===
10:13:42 [INFO]   Min trades: 20
10:13:42 [INFO]   Min win rate: 55%
10:13:42 [INFO]   Min PnL: $1000
10:13:42 [INFO]   Fetch limit: 1000 trades
10:13:42 [INFO]   Top wallets: 20
10:13:42 [INFO]   Markets to scan: 30
10:13:43 [INFO] Fetching active markets...
10:13:43 [INFO] Found 60 token IDs across 30 markets
10:13:48 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:13:54 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:14:00 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:14:06 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:14:12 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:14:18 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:14:19 [INFO] Total raw trades fetched: 0
10:14:19 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-17 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:12:25 [INFO] === Polymarket Wallet Screener ===
10:12:25 [INFO]   Min trades: 20
10:12:25 [INFO]   Min win rate: 55%
10:12:25 [INFO]   Min PnL: $1000
10:12:25 [INFO]   Fetch limit: 1000 trades
10:12:25 [INFO]   Top wallets: 20
10:12:25 [INFO]   Markets to scan: 30
10:12:25 [INFO] Fetching active markets...
10:12:25 [INFO] Found 60 token IDs across 30 markets
10:12:31 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:12:37 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:12:44 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:12:50 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:12:56 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:13:03 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:13:03 [INFO] Total raw trades fetched: 0
10:13:03 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-18 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:44:02 [INFO] === Polymarket Wallet Screener ===
09:44:02 [INFO]   Min trades: 20
09:44:02 [INFO]   Min win rate: 55%
09:44:02 [INFO]   Min PnL: $1000
09:44:02 [INFO]   Fetch limit: 1000 trades
09:44:02 [INFO]   Top wallets: 20
09:44:02 [INFO]   Markets to scan: 30
09:44:02 [INFO] Fetching active markets...
09:44:02 [INFO] Found 60 token IDs across 30 markets
09:44:08 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:44:15 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:44:21 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:44:28 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:44:34 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:44:41 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:44:41 [INFO] Total raw trades fetched: 0
09:44:41 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-19 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:43:42 [INFO] === Polymarket Wallet Screener ===
09:43:42 [INFO]   Min trades: 20
09:43:42 [INFO]   Min win rate: 55%
09:43:42 [INFO]   Min PnL: $1000
09:43:42 [INFO]   Fetch limit: 1000 trades
09:43:42 [INFO]   Top wallets: 20
09:43:42 [INFO]   Markets to scan: 30
09:43:42 [INFO] Fetching active markets...
09:43:42 [INFO] Found 60 token IDs across 30 markets
09:43:47 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:43:53 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:43:59 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:44:05 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:44:11 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:44:17 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:44:18 [INFO] Total raw trades fetched: 0
09:44:18 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-20 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:44:58 [INFO] === Polymarket Wallet Screener ===
10:44:58 [INFO]   Min trades: 20
10:44:58 [INFO]   Min win rate: 55%
10:44:58 [INFO]   Min PnL: $1000
10:44:58 [INFO]   Fetch limit: 1000 trades
10:44:58 [INFO]   Top wallets: 20
10:44:58 [INFO]   Markets to scan: 30
10:44:58 [INFO] Fetching active markets...
10:44:58 [INFO] Found 60 token IDs across 30 markets
10:45:04 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:45:10 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:45:16 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:45:22 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:45:28 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:45:34 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:45:34 [INFO] Total raw trades fetched: 0
10:45:34 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-21 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:17:16 [INFO] === Polymarket Wallet Screener ===
10:17:16 [INFO]   Min trades: 20
10:17:16 [INFO]   Min win rate: 55%
10:17:16 [INFO]   Min PnL: $1000
10:17:16 [INFO]   Fetch limit: 1000 trades
10:17:16 [INFO]   Top wallets: 20
10:17:16 [INFO]   Markets to scan: 30
10:17:16 [INFO] Fetching active markets...
10:17:17 [INFO] Found 60 token IDs across 30 markets
10:17:22 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:17:28 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:17:34 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:17:40 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:17:46 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:17:52 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:17:52 [INFO] Total raw trades fetched: 0
10:17:52 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-22 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:17:37 [INFO] === Polymarket Wallet Screener ===
10:17:37 [INFO]   Min trades: 20
10:17:37 [INFO]   Min win rate: 55%
10:17:37 [INFO]   Min PnL: $1000
10:17:37 [INFO]   Fetch limit: 1000 trades
10:17:37 [INFO]   Top wallets: 20
10:17:37 [INFO]   Markets to scan: 30
10:17:37 [INFO] Fetching active markets...
10:17:37 [INFO] Found 60 token IDs across 30 markets
10:17:43 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:17:50 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:17:56 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:18:03 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:18:09 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:18:16 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:18:16 [INFO] Total raw trades fetched: 0
10:18:16 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-23 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:19:41 [INFO] === Polymarket Wallet Screener ===
10:19:41 [INFO]   Min trades: 20
10:19:41 [INFO]   Min win rate: 55%
10:19:41 [INFO]   Min PnL: $1000
10:19:41 [INFO]   Fetch limit: 1000 trades
10:19:41 [INFO]   Top wallets: 20
10:19:41 [INFO]   Markets to scan: 30
10:19:41 [INFO] Fetching active markets...
10:19:41 [INFO] Found 60 token IDs across 30 markets
10:19:47 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:19:53 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:20:00 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:20:06 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:20:13 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:20:19 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:20:20 [INFO] Total raw trades fetched: 0
10:20:20 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-24 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:18:41 [INFO] === Polymarket Wallet Screener ===
10:18:41 [INFO]   Min trades: 20
10:18:41 [INFO]   Min win rate: 55%
10:18:41 [INFO]   Min PnL: $1000
10:18:41 [INFO]   Fetch limit: 1000 trades
10:18:41 [INFO]   Top wallets: 20
10:18:41 [INFO]   Markets to scan: 30
10:18:41 [INFO] Fetching active markets...
10:18:41 [INFO] Found 60 token IDs across 30 markets
10:18:46 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:18:52 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:18:58 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:19:04 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:19:14 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:19:20 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:19:20 [INFO] Total raw trades fetched: 0
10:19:20 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-25 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:49:12 [INFO] === Polymarket Wallet Screener ===
09:49:12 [INFO]   Min trades: 20
09:49:12 [INFO]   Min win rate: 55%
09:49:12 [INFO]   Min PnL: $1000
09:49:12 [INFO]   Fetch limit: 1000 trades
09:49:12 [INFO]   Top wallets: 20
09:49:12 [INFO]   Markets to scan: 30
09:49:12 [INFO] Fetching active markets...
09:49:12 [INFO] Found 60 token IDs across 30 markets
09:49:18 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:49:24 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:49:30 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:49:36 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:49:42 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:49:48 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:49:48 [INFO] Total raw trades fetched: 0
09:49:48 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-26 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:52:00 [INFO] === Polymarket Wallet Screener ===
09:52:00 [INFO]   Min trades: 20
09:52:00 [INFO]   Min win rate: 55%
09:52:00 [INFO]   Min PnL: $1000
09:52:00 [INFO]   Fetch limit: 1000 trades
09:52:00 [INFO]   Top wallets: 20
09:52:00 [INFO]   Markets to scan: 30
09:52:00 [INFO] Fetching active markets...
09:52:00 [INFO] Found 60 token IDs across 30 markets
09:52:06 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:52:12 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:52:18 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:52:24 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:52:30 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:52:36 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:52:37 [INFO] Total raw trades fetched: 0
09:52:37 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-27 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:00:24 [INFO] === Polymarket Wallet Screener ===
11:00:24 [INFO]   Min trades: 20
11:00:24 [INFO]   Min win rate: 55%
11:00:24 [INFO]   Min PnL: $1000
11:00:24 [INFO]   Fetch limit: 1000 trades
11:00:24 [INFO]   Top wallets: 20
11:00:24 [INFO]   Markets to scan: 30
11:00:24 [INFO] Fetching active markets...
11:00:24 [INFO] Found 60 token IDs across 30 markets
11:00:29 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:00:35 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:00:41 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:00:47 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:00:53 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:01:00 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:01:00 [INFO] Total raw trades fetched: 0
11:01:00 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-28 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:02:04 [INFO] === Polymarket Wallet Screener ===
11:02:04 [INFO]   Min trades: 20
11:02:04 [INFO]   Min win rate: 55%
11:02:04 [INFO]   Min PnL: $1000
11:02:04 [INFO]   Fetch limit: 1000 trades
11:02:04 [INFO]   Top wallets: 20
11:02:04 [INFO]   Markets to scan: 30
11:02:04 [INFO] Fetching active markets...
11:02:04 [INFO] Found 60 token IDs across 30 markets
11:02:10 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:02:16 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:02:22 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:02:28 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:02:34 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:02:40 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:02:40 [INFO] Total raw trades fetched: 0
11:02:40 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-29 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:52:49 [INFO] === Polymarket Wallet Screener ===
10:52:49 [INFO]   Min trades: 20
10:52:49 [INFO]   Min win rate: 55%
10:52:49 [INFO]   Min PnL: $1000
10:52:49 [INFO]   Fetch limit: 1000 trades
10:52:49 [INFO]   Top wallets: 20
10:52:49 [INFO]   Markets to scan: 30
10:52:49 [INFO] Fetching active markets...
10:52:49 [INFO] Found 60 token IDs across 30 markets
10:52:55 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:53:01 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:53:07 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:53:13 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:53:19 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:53:25 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:53:26 [INFO] Total raw trades fetched: 0
10:53:26 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-04-30 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:52:02 [INFO] === Polymarket Wallet Screener ===
10:52:02 [INFO]   Min trades: 20
10:52:02 [INFO]   Min win rate: 55%
10:52:02 [INFO]   Min PnL: $1000
10:52:02 [INFO]   Fetch limit: 1000 trades
10:52:02 [INFO]   Top wallets: 20
10:52:02 [INFO]   Markets to scan: 30
10:52:02 [INFO] Fetching active markets...
10:52:03 [INFO] Found 60 token IDs across 30 markets
10:52:09 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:52:15 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:52:21 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:52:28 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:52:34 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:52:41 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:52:41 [INFO] Total raw trades fetched: 0
10:52:41 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-01 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:21:03 [INFO] === Polymarket Wallet Screener ===
10:21:03 [INFO]   Min trades: 20
10:21:03 [INFO]   Min win rate: 55%
10:21:03 [INFO]   Min PnL: $1000
10:21:03 [INFO]   Fetch limit: 1000 trades
10:21:03 [INFO]   Top wallets: 20
10:21:03 [INFO]   Markets to scan: 30
10:21:03 [INFO] Fetching active markets...
10:21:03 [INFO] Found 60 token IDs across 30 markets
10:21:08 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:21:14 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:21:21 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:21:27 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:21:32 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:21:38 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:21:39 [INFO] Total raw trades fetched: 0
10:21:39 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-02 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:57:01 [INFO] === Polymarket Wallet Screener ===
09:57:01 [INFO]   Min trades: 20
09:57:01 [INFO]   Min win rate: 55%
09:57:01 [INFO]   Min PnL: $1000
09:57:01 [INFO]   Fetch limit: 1000 trades
09:57:01 [INFO]   Top wallets: 20
09:57:01 [INFO]   Markets to scan: 30
09:57:01 [INFO] Fetching active markets...
09:57:01 [INFO] Found 60 token IDs across 30 markets
09:57:07 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:57:13 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:57:19 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:57:25 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:57:31 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:57:37 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:57:38 [INFO] Total raw trades fetched: 0
09:57:38 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-03 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:01:34 [INFO] === Polymarket Wallet Screener ===
10:01:34 [INFO]   Min trades: 20
10:01:34 [INFO]   Min win rate: 55%
10:01:34 [INFO]   Min PnL: $1000
10:01:34 [INFO]   Fetch limit: 1000 trades
10:01:34 [INFO]   Top wallets: 20
10:01:34 [INFO]   Markets to scan: 30
10:01:34 [INFO] Fetching active markets...
10:01:34 [INFO] Found 60 token IDs across 30 markets
10:01:39 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:01:45 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:01:51 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:01:57 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:02:04 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:02:10 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:02:10 [INFO] Total raw trades fetched: 0
10:02:10 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-04 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:03:24 [INFO] === Polymarket Wallet Screener ===
11:03:24 [INFO]   Min trades: 20
11:03:24 [INFO]   Min win rate: 55%
11:03:24 [INFO]   Min PnL: $1000
11:03:24 [INFO]   Fetch limit: 1000 trades
11:03:24 [INFO]   Top wallets: 20
11:03:24 [INFO]   Markets to scan: 30
11:03:24 [INFO] Fetching active markets...
11:03:24 [INFO] Found 60 token IDs across 30 markets
11:03:29 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:03:35 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:03:41 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:03:47 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:03:53 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:03:59 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:04:00 [INFO] Total raw trades fetched: 0
11:04:00 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-05 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:43:19 [INFO] === Polymarket Wallet Screener ===
10:43:19 [INFO]   Min trades: 20
10:43:19 [INFO]   Min win rate: 55%
10:43:19 [INFO]   Min PnL: $1000
10:43:19 [INFO]   Fetch limit: 1000 trades
10:43:19 [INFO]   Top wallets: 20
10:43:19 [INFO]   Markets to scan: 30
10:43:19 [INFO] Fetching active markets...
10:43:19 [INFO] Found 60 token IDs across 30 markets
10:43:25 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:43:32 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:43:38 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:43:44 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:43:51 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:43:57 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:43:58 [INFO] Total raw trades fetched: 0
10:43:58 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-06 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:03:45 [INFO] === Polymarket Wallet Screener ===
11:03:45 [INFO]   Min trades: 20
11:03:45 [INFO]   Min win rate: 55%
11:03:45 [INFO]   Min PnL: $1000
11:03:45 [INFO]   Fetch limit: 1000 trades
11:03:45 [INFO]   Top wallets: 20
11:03:45 [INFO]   Markets to scan: 30
11:03:45 [INFO] Fetching active markets...
11:03:45 [INFO] Found 60 token IDs across 30 markets
11:03:51 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:03:57 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:04:03 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:04:09 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:04:15 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:04:21 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:04:21 [INFO] Total raw trades fetched: 0
11:04:21 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-07 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:08:02 [INFO] === Polymarket Wallet Screener ===
11:08:02 [INFO]   Min trades: 20
11:08:02 [INFO]   Min win rate: 55%
11:08:02 [INFO]   Min PnL: $1000
11:08:02 [INFO]   Fetch limit: 1000 trades
11:08:02 [INFO]   Top wallets: 20
11:08:02 [INFO]   Markets to scan: 30
11:08:02 [INFO] Fetching active markets...
11:08:02 [INFO] Found 60 token IDs across 30 markets
11:08:08 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:08:15 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:08:21 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:08:28 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:08:34 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:08:41 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:08:41 [INFO] Total raw trades fetched: 0
11:08:41 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-08 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:22:29 [INFO] === Polymarket Wallet Screener ===
10:22:29 [INFO]   Min trades: 20
10:22:29 [INFO]   Min win rate: 55%
10:22:29 [INFO]   Min PnL: $1000
10:22:29 [INFO]   Fetch limit: 1000 trades
10:22:29 [INFO]   Top wallets: 20
10:22:29 [INFO]   Markets to scan: 30
10:22:29 [INFO] Fetching active markets...
10:22:29 [INFO] Found 60 token IDs across 30 markets
10:22:35 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:22:42 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:22:48 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:22:55 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:23:01 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:23:07 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:23:08 [INFO] Total raw trades fetched: 0
10:23:08 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-09 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:03:44 [INFO] === Polymarket Wallet Screener ===
10:03:44 [INFO]   Min trades: 20
10:03:44 [INFO]   Min win rate: 55%
10:03:44 [INFO]   Min PnL: $1000
10:03:44 [INFO]   Fetch limit: 1000 trades
10:03:44 [INFO]   Top wallets: 20
10:03:44 [INFO]   Markets to scan: 30
10:03:44 [INFO] Fetching active markets...
10:03:44 [INFO] Found 60 token IDs across 30 markets
10:03:50 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:03:56 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:04:02 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:04:08 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:04:14 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:04:20 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:04:20 [INFO] Total raw trades fetched: 0
10:04:20 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-10 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:11:04 [INFO] === Polymarket Wallet Screener ===
10:11:04 [INFO]   Min trades: 20
10:11:04 [INFO]   Min win rate: 55%
10:11:04 [INFO]   Min PnL: $1000
10:11:04 [INFO]   Fetch limit: 1000 trades
10:11:04 [INFO]   Top wallets: 20
10:11:04 [INFO]   Markets to scan: 30
10:11:04 [INFO] Fetching active markets...
10:11:04 [INFO] Found 60 token IDs across 30 markets
10:11:10 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:11:16 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:11:22 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:11:28 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:11:34 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:11:40 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:11:40 [INFO] Total raw trades fetched: 0
10:11:40 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-11 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:08:27 [INFO] === Polymarket Wallet Screener ===
12:08:27 [INFO]   Min trades: 20
12:08:27 [INFO]   Min win rate: 55%
12:08:27 [INFO]   Min PnL: $1000
12:08:27 [INFO]   Fetch limit: 1000 trades
12:08:27 [INFO]   Top wallets: 20
12:08:27 [INFO]   Markets to scan: 30
12:08:27 [INFO] Fetching active markets...
12:08:27 [INFO] Found 60 token IDs across 30 markets
12:08:32 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:08:39 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:08:45 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:08:51 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:08:57 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:09:03 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:09:04 [INFO] Total raw trades fetched: 0
12:09:04 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-12 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:19:05 [INFO] === Polymarket Wallet Screener ===
11:19:05 [INFO]   Min trades: 20
11:19:05 [INFO]   Min win rate: 55%
11:19:05 [INFO]   Min PnL: $1000
11:19:05 [INFO]   Fetch limit: 1000 trades
11:19:05 [INFO]   Top wallets: 20
11:19:05 [INFO]   Markets to scan: 30
11:19:05 [INFO] Fetching active markets...
11:19:05 [INFO] Found 60 token IDs across 30 markets
11:19:10 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:19:16 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:19:22 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:19:28 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:19:34 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:19:40 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:19:40 [INFO] Total raw trades fetched: 0
11:19:40 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-13 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:28:58 [INFO] === Polymarket Wallet Screener ===
11:28:58 [INFO]   Min trades: 20
11:28:58 [INFO]   Min win rate: 55%
11:28:58 [INFO]   Min PnL: $1000
11:28:58 [INFO]   Fetch limit: 1000 trades
11:28:58 [INFO]   Top wallets: 20
11:28:58 [INFO]   Markets to scan: 30
11:28:58 [INFO] Fetching active markets...
11:28:58 [INFO] Found 60 token IDs across 30 markets
11:29:03 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:29:09 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:29:15 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:29:21 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:29:27 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:29:33 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:29:33 [INFO] Total raw trades fetched: 0
11:29:33 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-14 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:12:28 [INFO] === Polymarket Wallet Screener ===
11:12:28 [INFO]   Min trades: 20
11:12:28 [INFO]   Min win rate: 55%
11:12:28 [INFO]   Min PnL: $1000
11:12:28 [INFO]   Fetch limit: 1000 trades
11:12:28 [INFO]   Top wallets: 20
11:12:28 [INFO]   Markets to scan: 30
11:12:28 [INFO] Fetching active markets...
11:12:28 [INFO] Found 60 token IDs across 30 markets
11:12:34 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:12:41 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:12:48 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:12:54 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:13:01 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:13:07 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:13:08 [INFO] Total raw trades fetched: 0
11:13:08 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-15 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:19:22 [INFO] === Polymarket Wallet Screener ===
11:19:22 [INFO]   Min trades: 20
11:19:22 [INFO]   Min win rate: 55%
11:19:22 [INFO]   Min PnL: $1000
11:19:22 [INFO]   Fetch limit: 1000 trades
11:19:22 [INFO]   Top wallets: 20
11:19:22 [INFO]   Markets to scan: 30
11:19:22 [INFO] Fetching active markets...
11:19:22 [INFO] Found 60 token IDs across 30 markets
11:19:28 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:19:35 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:19:41 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:19:48 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:19:54 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:20:01 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:20:01 [INFO] Total raw trades fetched: 0
11:20:01 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-16 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:12:05 [INFO] === Polymarket Wallet Screener ===
10:12:05 [INFO]   Min trades: 20
10:12:05 [INFO]   Min win rate: 55%
10:12:05 [INFO]   Min PnL: $1000
10:12:05 [INFO]   Fetch limit: 1000 trades
10:12:05 [INFO]   Top wallets: 20
10:12:05 [INFO]   Markets to scan: 30
10:12:05 [INFO] Fetching active markets...
10:12:05 [INFO] Found 60 token IDs across 30 markets
10:12:10 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:12:16 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:12:22 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:12:28 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:12:34 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:12:40 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:12:41 [INFO] Total raw trades fetched: 0
10:12:41 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-17 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:20:59 [INFO] === Polymarket Wallet Screener ===
10:20:59 [INFO]   Min trades: 20
10:20:59 [INFO]   Min win rate: 55%
10:20:59 [INFO]   Min PnL: $1000
10:20:59 [INFO]   Fetch limit: 1000 trades
10:20:59 [INFO]   Top wallets: 20
10:20:59 [INFO]   Markets to scan: 30
10:20:59 [INFO] Fetching active markets...
10:20:59 [INFO] Found 60 token IDs across 30 markets
10:21:04 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:21:10 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:21:16 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:21:22 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:21:28 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:21:34 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:21:35 [INFO] Total raw trades fetched: 0
10:21:35 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-18 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:26:32 [INFO] === Polymarket Wallet Screener ===
12:26:32 [INFO]   Min trades: 20
12:26:32 [INFO]   Min win rate: 55%
12:26:32 [INFO]   Min PnL: $1000
12:26:32 [INFO]   Fetch limit: 1000 trades
12:26:32 [INFO]   Top wallets: 20
12:26:32 [INFO]   Markets to scan: 30
12:26:32 [INFO] Fetching active markets...
12:26:33 [INFO] Found 60 token IDs across 30 markets
12:26:39 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:26:45 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:26:51 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:26:58 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:27:04 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:27:10 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:27:11 [INFO] Total raw trades fetched: 0
12:27:11 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-19 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:59:49 [INFO] === Polymarket Wallet Screener ===
11:59:49 [INFO]   Min trades: 20
11:59:49 [INFO]   Min win rate: 55%
11:59:49 [INFO]   Min PnL: $1000
11:59:49 [INFO]   Fetch limit: 1000 trades
11:59:49 [INFO]   Top wallets: 20
11:59:49 [INFO]   Markets to scan: 30
11:59:49 [INFO] Fetching active markets...
11:59:49 [INFO] Found 60 token IDs across 30 markets
11:59:55 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:00:01 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:00:07 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:00:13 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:00:19 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:00:25 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:00:26 [INFO] Total raw trades fetched: 0
12:00:26 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-20 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:47:45 [INFO] === Polymarket Wallet Screener ===
11:47:45 [INFO]   Min trades: 20
11:47:45 [INFO]   Min win rate: 55%
11:47:45 [INFO]   Min PnL: $1000
11:47:45 [INFO]   Fetch limit: 1000 trades
11:47:45 [INFO]   Top wallets: 20
11:47:45 [INFO]   Markets to scan: 30
11:47:45 [INFO] Fetching active markets...
11:47:46 [INFO] Found 60 token IDs across 30 markets
11:47:52 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:47:58 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:48:04 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:48:11 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:48:17 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:48:24 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:48:24 [INFO] Total raw trades fetched: 0
11:48:24 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-21 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:12:18 [INFO] === Polymarket Wallet Screener ===
12:12:18 [INFO]   Min trades: 20
12:12:18 [INFO]   Min win rate: 55%
12:12:18 [INFO]   Min PnL: $1000
12:12:18 [INFO]   Fetch limit: 1000 trades
12:12:18 [INFO]   Top wallets: 20
12:12:18 [INFO]   Markets to scan: 30
12:12:18 [INFO] Fetching active markets...
12:12:18 [INFO] Found 60 token IDs across 30 markets
12:12:24 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:12:31 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:12:37 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:12:44 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:12:50 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:12:57 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:12:57 [INFO] Total raw trades fetched: 0
12:12:57 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-22 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:43:32 [INFO] === Polymarket Wallet Screener ===
11:43:32 [INFO]   Min trades: 20
11:43:32 [INFO]   Min win rate: 55%
11:43:32 [INFO]   Min PnL: $1000
11:43:32 [INFO]   Fetch limit: 1000 trades
11:43:32 [INFO]   Top wallets: 20
11:43:32 [INFO]   Markets to scan: 30
11:43:32 [INFO] Fetching active markets...
11:43:33 [INFO] Found 60 token IDs across 30 markets
11:43:39 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:43:45 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:43:52 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:43:58 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:44:04 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:44:11 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:44:11 [INFO] Total raw trades fetched: 0
11:44:11 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-23 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:24:33 [INFO] === Polymarket Wallet Screener ===
10:24:33 [INFO]   Min trades: 20
10:24:33 [INFO]   Min win rate: 55%
10:24:33 [INFO]   Min PnL: $1000
10:24:33 [INFO]   Fetch limit: 1000 trades
10:24:33 [INFO]   Top wallets: 20
10:24:33 [INFO]   Markets to scan: 30
10:24:33 [INFO] Fetching active markets...
10:24:33 [INFO] Found 60 token IDs across 30 markets
10:24:39 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:24:44 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:24:50 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:24:56 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:25:02 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:25:08 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:25:09 [INFO] Total raw trades fetched: 0
10:25:09 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-24 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:28:48 [INFO] === Polymarket Wallet Screener ===
10:28:48 [INFO]   Min trades: 20
10:28:48 [INFO]   Min win rate: 55%
10:28:48 [INFO]   Min PnL: $1000
10:28:48 [INFO]   Fetch limit: 1000 trades
10:28:48 [INFO]   Top wallets: 20
10:28:48 [INFO]   Markets to scan: 30
10:28:48 [INFO] Fetching active markets...
10:28:48 [INFO] Found 60 token IDs across 30 markets
10:28:54 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:29:00 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:29:07 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:29:13 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:29:19 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:29:26 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:29:26 [INFO] Total raw trades fetched: 0
10:29:26 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-25 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:25:51 [INFO] === Polymarket Wallet Screener ===
12:25:51 [INFO]   Min trades: 20
12:25:51 [INFO]   Min win rate: 55%
12:25:51 [INFO]   Min PnL: $1000
12:25:51 [INFO]   Fetch limit: 1000 trades
12:25:51 [INFO]   Top wallets: 20
12:25:51 [INFO]   Markets to scan: 30
12:25:51 [INFO] Fetching active markets...
12:25:51 [INFO] Found 60 token IDs across 30 markets
12:25:57 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:26:03 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:26:09 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:26:15 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:26:21 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:26:27 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:26:27 [INFO] Total raw trades fetched: 0
12:26:27 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-27 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:17:38 [INFO] === Polymarket Wallet Screener ===
12:17:38 [INFO]   Min trades: 20
12:17:38 [INFO]   Min win rate: 55%
12:17:38 [INFO]   Min PnL: $1000
12:17:38 [INFO]   Fetch limit: 1000 trades
12:17:38 [INFO]   Top wallets: 20
12:17:38 [INFO]   Markets to scan: 30
12:17:38 [INFO] Fetching active markets...
12:17:38 [INFO] Found 60 token IDs across 30 markets
12:17:44 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:17:50 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:17:56 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:18:02 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:18:08 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:18:14 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:18:14 [INFO] Total raw trades fetched: 0
12:18:14 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-28 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:23:49 [INFO] === Polymarket Wallet Screener ===
12:23:49 [INFO]   Min trades: 20
12:23:49 [INFO]   Min win rate: 55%
12:23:49 [INFO]   Min PnL: $1000
12:23:49 [INFO]   Fetch limit: 1000 trades
12:23:49 [INFO]   Top wallets: 20
12:23:49 [INFO]   Markets to scan: 30
12:23:49 [INFO] Fetching active markets...
12:23:49 [INFO] Found 60 token IDs across 30 markets
12:23:55 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:24:01 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:24:07 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:24:13 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:24:19 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:24:25 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:24:26 [INFO] Total raw trades fetched: 0
12:24:26 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-29 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:13:10 [INFO] === Polymarket Wallet Screener ===
12:13:10 [INFO]   Min trades: 20
12:13:10 [INFO]   Min win rate: 55%
12:13:10 [INFO]   Min PnL: $1000
12:13:10 [INFO]   Fetch limit: 1000 trades
12:13:10 [INFO]   Top wallets: 20
12:13:10 [INFO]   Markets to scan: 30
12:13:10 [INFO] Fetching active markets...
12:13:10 [INFO] Found 60 token IDs across 30 markets
12:13:16 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:13:22 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:13:28 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:13:33 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:13:39 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:13:45 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:13:46 [INFO] Total raw trades fetched: 0
12:13:46 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-30 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:46:31 [INFO] === Polymarket Wallet Screener ===
10:46:31 [INFO]   Min trades: 20
10:46:31 [INFO]   Min win rate: 55%
10:46:31 [INFO]   Min PnL: $1000
10:46:31 [INFO]   Fetch limit: 1000 trades
10:46:31 [INFO]   Top wallets: 20
10:46:31 [INFO]   Markets to scan: 30
10:46:31 [INFO] Fetching active markets...
10:46:31 [INFO] Found 60 token IDs across 30 markets
10:46:37 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:46:44 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:46:50 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:46:56 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:47:03 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:47:09 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:47:10 [INFO] Total raw trades fetched: 0
10:47:10 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-05-31 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:55:34 [INFO] === Polymarket Wallet Screener ===
10:55:34 [INFO]   Min trades: 20
10:55:34 [INFO]   Min win rate: 55%
10:55:34 [INFO]   Min PnL: $1000
10:55:34 [INFO]   Fetch limit: 1000 trades
10:55:34 [INFO]   Top wallets: 20
10:55:34 [INFO]   Markets to scan: 30
10:55:34 [INFO] Fetching active markets...
10:55:34 [INFO] Found 60 token IDs across 30 markets
10:55:40 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:55:47 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:55:53 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:56:00 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:56:07 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:56:13 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:56:14 [INFO] Total raw trades fetched: 0
10:56:14 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-01 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:57:27 [INFO] === Polymarket Wallet Screener ===
14:57:27 [INFO]   Min trades: 20
14:57:27 [INFO]   Min win rate: 55%
14:57:27 [INFO]   Min PnL: $1000
14:57:27 [INFO]   Fetch limit: 1000 trades
14:57:27 [INFO]   Top wallets: 20
14:57:27 [INFO]   Markets to scan: 30
14:57:27 [INFO] Fetching active markets...
14:57:27 [INFO] Found 60 token IDs across 30 markets
14:57:33 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:57:39 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:57:45 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:57:51 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:57:57 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:58:03 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:58:03 [INFO] Total raw trades fetched: 0
14:58:03 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-02 — Automated Pipeline Run

**New PMXT files:** 0

### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:38:46 [INFO] === Polymarket Wallet Screener ===
12:38:46 [INFO]   Min trades: 20
12:38:46 [INFO]   Min win rate: 55%
12:38:46 [INFO]   Min PnL: $1000
12:38:46 [INFO]   Fetch limit: 1000 trades
12:38:46 [INFO]   Top wallets: 20
12:38:46 [INFO]   Markets to scan: 30
12:38:46 [INFO] Fetching active markets...
12:38:47 [INFO] Found 60 token IDs across 30 markets
12:38:52 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:38:58 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:39:04 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:39:10 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:39:16 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:39:22 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:39:23 [INFO] Total raw trades fetched: 0
12:39:23 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-03 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:12:58 [INFO] === Polymarket Wallet Screener ===
13:12:58 [INFO]   Min trades: 20
13:12:58 [INFO]   Min win rate: 55%
13:12:58 [INFO]   Min PnL: $1000
13:12:58 [INFO]   Fetch limit: 1000 trades
13:12:58 [INFO]   Top wallets: 20
13:12:58 [INFO]   Markets to scan: 30
13:12:58 [INFO] Fetching active markets...
13:12:58 [INFO] Found 60 token IDs across 30 markets
13:13:04 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:13:10 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:13:16 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:13:22 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:13:28 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:13:34 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:13:34 [INFO] Total raw trades fetched: 0
13:13:34 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-04 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:49:31 [INFO] === Polymarket Wallet Screener ===
11:49:31 [INFO]   Min trades: 20
11:49:31 [INFO]   Min win rate: 55%
11:49:31 [INFO]   Min PnL: $1000
11:49:31 [INFO]   Fetch limit: 1000 trades
11:49:31 [INFO]   Top wallets: 20
11:49:31 [INFO]   Markets to scan: 30
11:49:31 [INFO] Fetching active markets...
11:49:31 [INFO] Found 60 token IDs across 30 markets
11:49:36 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:49:42 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:49:48 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:49:54 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:50:00 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:50:06 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:50:07 [INFO] Total raw trades fetched: 0
11:50:07 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-05 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:01:08 [INFO] === Polymarket Wallet Screener ===
12:01:08 [INFO]   Min trades: 20
12:01:08 [INFO]   Min win rate: 55%
12:01:08 [INFO]   Min PnL: $1000
12:01:08 [INFO]   Fetch limit: 1000 trades
12:01:08 [INFO]   Top wallets: 20
12:01:08 [INFO]   Markets to scan: 30
12:01:08 [INFO] Fetching active markets...
12:01:08 [INFO] Found 60 token IDs across 30 markets
12:01:14 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:01:20 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:01:26 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:01:32 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:01:38 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:01:45 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:01:45 [INFO] Total raw trades fetched: 0
12:01:45 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-06 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:51:54 [INFO] === Polymarket Wallet Screener ===
10:51:54 [INFO]   Min trades: 20
10:51:54 [INFO]   Min win rate: 55%
10:51:54 [INFO]   Min PnL: $1000
10:51:54 [INFO]   Fetch limit: 1000 trades
10:51:54 [INFO]   Top wallets: 20
10:51:54 [INFO]   Markets to scan: 30
10:51:54 [INFO] Fetching active markets...
10:51:54 [INFO] Found 60 token IDs across 30 markets
10:51:59 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:52:06 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:52:12 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:52:18 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:52:24 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:52:30 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:52:30 [INFO] Total raw trades fetched: 0
10:52:30 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-07 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:06:42 [INFO] === Polymarket Wallet Screener ===
11:06:42 [INFO]   Min trades: 20
11:06:42 [INFO]   Min win rate: 55%
11:06:42 [INFO]   Min PnL: $1000
11:06:42 [INFO]   Fetch limit: 1000 trades
11:06:42 [INFO]   Top wallets: 20
11:06:42 [INFO]   Markets to scan: 30
11:06:42 [INFO] Fetching active markets...
11:06:42 [INFO] Found 60 token IDs across 30 markets
11:06:48 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:06:54 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:07:00 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:07:06 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:07:12 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:07:19 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:07:19 [INFO] Total raw trades fetched: 0
11:07:19 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-08 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:03:37 [INFO] === Polymarket Wallet Screener ===
13:03:37 [INFO]   Min trades: 20
13:03:37 [INFO]   Min win rate: 55%
13:03:37 [INFO]   Min PnL: $1000
13:03:37 [INFO]   Fetch limit: 1000 trades
13:03:37 [INFO]   Top wallets: 20
13:03:37 [INFO]   Markets to scan: 30
13:03:37 [INFO] Fetching active markets...
13:03:37 [INFO] Found 60 token IDs across 30 markets
13:03:43 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:03:49 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:03:55 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:04:01 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:04:07 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:04:13 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:04:13 [INFO] Total raw trades fetched: 0
13:04:13 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-09 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:57:31 [INFO] === Polymarket Wallet Screener ===
11:57:31 [INFO]   Min trades: 20
11:57:31 [INFO]   Min win rate: 55%
11:57:31 [INFO]   Min PnL: $1000
11:57:31 [INFO]   Fetch limit: 1000 trades
11:57:31 [INFO]   Top wallets: 20
11:57:31 [INFO]   Markets to scan: 30
11:57:31 [INFO] Fetching active markets...
11:57:31 [INFO] Found 60 token IDs across 30 markets
11:57:37 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:57:43 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:57:49 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:57:55 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:58:00 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:58:07 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:58:07 [INFO] Total raw trades fetched: 0
11:58:07 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-10 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:17:52 [INFO] === Polymarket Wallet Screener ===
12:17:52 [INFO]   Min trades: 20
12:17:52 [INFO]   Min win rate: 55%
12:17:52 [INFO]   Min PnL: $1000
12:17:52 [INFO]   Fetch limit: 1000 trades
12:17:52 [INFO]   Top wallets: 20
12:17:52 [INFO]   Markets to scan: 30
12:17:52 [INFO] Fetching active markets...
12:17:52 [INFO] Found 60 token IDs across 30 markets
12:17:58 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:18:05 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:18:11 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:18:18 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:18:24 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:18:31 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:18:31 [INFO] Total raw trades fetched: 0
12:18:31 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-11 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:42:05 [INFO] === Polymarket Wallet Screener ===
12:42:05 [INFO]   Min trades: 20
12:42:05 [INFO]   Min win rate: 55%
12:42:05 [INFO]   Min PnL: $1000
12:42:05 [INFO]   Fetch limit: 1000 trades
12:42:05 [INFO]   Top wallets: 20
12:42:05 [INFO]   Markets to scan: 30
12:42:05 [INFO] Fetching active markets...
12:42:05 [INFO] Found 60 token IDs across 30 markets
12:42:11 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:42:17 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:42:23 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:42:29 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:42:35 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:42:41 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:42:42 [INFO] Total raw trades fetched: 0
12:42:42 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-12 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:15:57 [INFO] === Polymarket Wallet Screener ===
12:15:57 [INFO]   Min trades: 20
12:15:57 [INFO]   Min win rate: 55%
12:15:57 [INFO]   Min PnL: $1000
12:15:57 [INFO]   Fetch limit: 1000 trades
12:15:57 [INFO]   Top wallets: 20
12:15:57 [INFO]   Markets to scan: 30
12:15:58 [INFO] Fetching active markets...
12:15:58 [INFO] Found 60 token IDs across 30 markets
12:16:03 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:16:09 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:16:15 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:16:21 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:16:27 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:16:33 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:16:33 [INFO] Total raw trades fetched: 0
12:16:33 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-13 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:12:06 [INFO] === Polymarket Wallet Screener ===
11:12:06 [INFO]   Min trades: 20
11:12:06 [INFO]   Min win rate: 55%
11:12:06 [INFO]   Min PnL: $1000
11:12:06 [INFO]   Fetch limit: 1000 trades
11:12:06 [INFO]   Top wallets: 20
11:12:06 [INFO]   Markets to scan: 30
11:12:06 [INFO] Fetching active markets...
11:12:06 [INFO] Found 60 token IDs across 30 markets
11:12:12 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:12:18 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:12:24 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:12:30 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:12:36 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:12:42 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:12:43 [INFO] Total raw trades fetched: 0
11:12:43 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-14 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:27:50 [INFO] === Polymarket Wallet Screener ===
11:27:50 [INFO]   Min trades: 20
11:27:50 [INFO]   Min win rate: 55%
11:27:50 [INFO]   Min PnL: $1000
11:27:50 [INFO]   Fetch limit: 1000 trades
11:27:50 [INFO]   Top wallets: 20
11:27:50 [INFO]   Markets to scan: 30
11:27:50 [INFO] Fetching active markets...
11:27:50 [INFO] Found 60 token IDs across 30 markets
11:27:55 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:28:01 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:28:07 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:28:13 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:28:19 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:28:25 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:28:26 [INFO] Total raw trades fetched: 0
11:28:26 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-15 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:11:57 [INFO] === Polymarket Wallet Screener ===
15:11:57 [INFO]   Min trades: 20
15:11:57 [INFO]   Min win rate: 55%
15:11:57 [INFO]   Min PnL: $1000
15:11:57 [INFO]   Fetch limit: 1000 trades
15:11:57 [INFO]   Top wallets: 20
15:11:57 [INFO]   Markets to scan: 30
15:11:57 [INFO] Fetching active markets...
15:11:57 [INFO] Found 60 token IDs across 30 markets
15:12:03 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:12:10 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:12:16 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:12:23 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:12:29 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:12:36 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:12:37 [INFO] Total raw trades fetched: 0
15:12:37 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-16 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:26:37 [INFO] === Polymarket Wallet Screener ===
13:26:37 [INFO]   Min trades: 20
13:26:37 [INFO]   Min win rate: 55%
13:26:37 [INFO]   Min PnL: $1000
13:26:37 [INFO]   Fetch limit: 1000 trades
13:26:37 [INFO]   Top wallets: 20
13:26:37 [INFO]   Markets to scan: 30
13:26:37 [INFO] Fetching active markets...
13:26:37 [INFO] Found 60 token IDs across 30 markets
13:26:43 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:26:49 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:26:55 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:27:01 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:27:07 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:27:13 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:27:13 [INFO] Total raw trades fetched: 0
13:27:13 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-17 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:49:04 [INFO] === Polymarket Wallet Screener ===
12:49:04 [INFO]   Min trades: 20
12:49:04 [INFO]   Min win rate: 55%
12:49:04 [INFO]   Min PnL: $1000
12:49:04 [INFO]   Fetch limit: 1000 trades
12:49:04 [INFO]   Top wallets: 20
12:49:04 [INFO]   Markets to scan: 30
12:49:04 [INFO] Fetching active markets...
12:49:04 [INFO] Found 60 token IDs across 30 markets
12:49:09 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:49:15 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:49:21 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:49:27 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:49:33 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:49:39 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:49:40 [INFO] Total raw trades fetched: 0
12:49:40 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-18 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:21:44 [INFO] === Polymarket Wallet Screener ===
12:21:44 [INFO]   Min trades: 20
12:21:44 [INFO]   Min win rate: 55%
12:21:44 [INFO]   Min PnL: $1000
12:21:44 [INFO]   Fetch limit: 1000 trades
12:21:44 [INFO]   Top wallets: 20
12:21:44 [INFO]   Markets to scan: 30
12:21:44 [INFO] Fetching active markets...
12:21:44 [INFO] Found 60 token IDs across 30 markets
12:21:50 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:21:56 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:22:02 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:22:08 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:22:14 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:22:20 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:22:20 [INFO] Total raw trades fetched: 0
12:22:20 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-19 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:43:29 [INFO] === Polymarket Wallet Screener ===
12:43:29 [INFO]   Min trades: 20
12:43:29 [INFO]   Min win rate: 55%
12:43:29 [INFO]   Min PnL: $1000
12:43:29 [INFO]   Fetch limit: 1000 trades
12:43:29 [INFO]   Top wallets: 20
12:43:29 [INFO]   Markets to scan: 30
12:43:29 [INFO] Fetching active markets...
12:43:29 [INFO] Found 60 token IDs across 30 markets
12:43:35 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:43:41 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:43:47 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:43:53 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:43:59 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:44:05 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:44:05 [INFO] Total raw trades fetched: 0
12:44:05 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-20 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:14:06 [INFO] === Polymarket Wallet Screener ===
11:14:06 [INFO]   Min trades: 20
11:14:06 [INFO]   Min win rate: 55%
11:14:06 [INFO]   Min PnL: $1000
11:14:06 [INFO]   Fetch limit: 1000 trades
11:14:06 [INFO]   Top wallets: 20
11:14:06 [INFO]   Markets to scan: 30
11:14:06 [INFO] Fetching active markets...
11:14:07 [INFO] Found 60 token IDs across 30 markets
11:14:12 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:14:18 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:14:24 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:14:30 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:14:36 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:14:42 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:14:43 [INFO] Total raw trades fetched: 0
11:14:43 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-21 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:42:49 [INFO] === Polymarket Wallet Screener ===
11:42:49 [INFO]   Min trades: 20
11:42:49 [INFO]   Min win rate: 55%
11:42:49 [INFO]   Min PnL: $1000
11:42:49 [INFO]   Fetch limit: 1000 trades
11:42:49 [INFO]   Top wallets: 20
11:42:49 [INFO]   Markets to scan: 30
11:42:49 [INFO] Fetching active markets...
11:42:50 [INFO] Found 60 token IDs across 30 markets
11:42:56 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:43:02 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:43:08 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:43:15 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:43:21 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:43:27 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:43:28 [INFO] Total raw trades fetched: 0
11:43:28 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-22 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:34:28 [INFO] === Polymarket Wallet Screener ===
14:34:28 [INFO]   Min trades: 20
14:34:28 [INFO]   Min win rate: 55%
14:34:28 [INFO]   Min PnL: $1000
14:34:28 [INFO]   Fetch limit: 1000 trades
14:34:28 [INFO]   Top wallets: 20
14:34:28 [INFO]   Markets to scan: 30
14:34:28 [INFO] Fetching active markets...
14:34:28 [INFO] Found 60 token IDs across 30 markets
14:34:34 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:34:41 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:34:47 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:34:54 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:35:00 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:35:07 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:35:07 [INFO] Total raw trades fetched: 0
14:35:07 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-23 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:57:29 [INFO] === Polymarket Wallet Screener ===
11:57:29 [INFO]   Min trades: 20
11:57:29 [INFO]   Min win rate: 55%
11:57:29 [INFO]   Min PnL: $1000
11:57:29 [INFO]   Fetch limit: 1000 trades
11:57:29 [INFO]   Top wallets: 20
11:57:29 [INFO]   Markets to scan: 30
11:57:29 [INFO] Fetching active markets...
11:57:29 [INFO] Found 60 token IDs across 30 markets
11:57:35 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:57:42 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:57:48 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:57:55 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:58:01 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:58:08 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:58:09 [INFO] Total raw trades fetched: 0
11:58:09 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-24 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:42:38 [INFO] === Polymarket Wallet Screener ===
11:42:38 [INFO]   Min trades: 20
11:42:38 [INFO]   Min win rate: 55%
11:42:38 [INFO]   Min PnL: $1000
11:42:38 [INFO]   Fetch limit: 1000 trades
11:42:38 [INFO]   Top wallets: 20
11:42:38 [INFO]   Markets to scan: 30
11:42:38 [INFO] Fetching active markets...
11:42:38 [INFO] Found 60 token IDs across 30 markets
11:42:44 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:42:51 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:42:57 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:43:04 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:43:10 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:43:17 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:43:17 [INFO] Total raw trades fetched: 0
11:43:17 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-25 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:38:04 [INFO] === Polymarket Wallet Screener ===
11:38:04 [INFO]   Min trades: 20
11:38:04 [INFO]   Min win rate: 55%
11:38:04 [INFO]   Min PnL: $1000
11:38:04 [INFO]   Fetch limit: 1000 trades
11:38:04 [INFO]   Top wallets: 20
11:38:04 [INFO]   Markets to scan: 30
11:38:04 [INFO] Fetching active markets...
11:38:05 [INFO] Found 60 token IDs across 30 markets
11:38:11 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:38:17 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:38:23 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:38:30 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:38:36 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:38:43 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:38:43 [INFO] Total raw trades fetched: 0
11:38:43 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-26 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:42:58 [INFO] === Polymarket Wallet Screener ===
11:42:58 [INFO]   Min trades: 20
11:42:58 [INFO]   Min win rate: 55%
11:42:58 [INFO]   Min PnL: $1000
11:42:58 [INFO]   Fetch limit: 1000 trades
11:42:58 [INFO]   Top wallets: 20
11:42:58 [INFO]   Markets to scan: 30
11:42:58 [INFO] Fetching active markets...
11:42:58 [INFO] Found 60 token IDs across 30 markets
11:43:03 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:43:09 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:43:15 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:43:21 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:43:27 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:43:33 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:43:33 [INFO] Total raw trades fetched: 0
11:43:33 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-27 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:55:46 [INFO] === Polymarket Wallet Screener ===
10:55:46 [INFO]   Min trades: 20
10:55:46 [INFO]   Min win rate: 55%
10:55:46 [INFO]   Min PnL: $1000
10:55:46 [INFO]   Fetch limit: 1000 trades
10:55:46 [INFO]   Top wallets: 20
10:55:46 [INFO]   Markets to scan: 30
10:55:46 [INFO] Fetching active markets...
10:55:46 [INFO] Found 60 token IDs across 30 markets
10:55:52 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:55:59 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:56:05 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:56:12 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:56:18 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:56:25 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:56:25 [INFO] Total raw trades fetched: 0
10:56:25 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-28 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:04:18 [INFO] === Polymarket Wallet Screener ===
11:04:18 [INFO]   Min trades: 20
11:04:18 [INFO]   Min win rate: 55%
11:04:18 [INFO]   Min PnL: $1000
11:04:18 [INFO]   Fetch limit: 1000 trades
11:04:18 [INFO]   Top wallets: 20
11:04:18 [INFO]   Markets to scan: 30
11:04:18 [INFO] Fetching active markets...
11:04:18 [INFO] Found 60 token IDs across 30 markets
11:04:24 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:04:31 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:04:37 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:04:44 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:04:50 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:04:57 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:04:57 [INFO] Total raw trades fetched: 0
11:04:57 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-29 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:03:34 [INFO] === Polymarket Wallet Screener ===
13:03:34 [INFO]   Min trades: 20
13:03:34 [INFO]   Min win rate: 55%
13:03:34 [INFO]   Min PnL: $1000
13:03:34 [INFO]   Fetch limit: 1000 trades
13:03:34 [INFO]   Top wallets: 20
13:03:34 [INFO]   Markets to scan: 30
13:03:34 [INFO] Fetching active markets...
13:03:34 [INFO] Found 60 token IDs across 30 markets
13:03:39 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:03:45 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:03:51 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:03:57 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:04:03 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:04:09 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:04:10 [INFO] Total raw trades fetched: 0
13:04:10 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-06-30 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:42:45 [INFO] === Polymarket Wallet Screener ===
11:42:45 [INFO]   Min trades: 20
11:42:45 [INFO]   Min win rate: 55%
11:42:45 [INFO]   Min PnL: $1000
11:42:45 [INFO]   Fetch limit: 1000 trades
11:42:45 [INFO]   Top wallets: 20
11:42:45 [INFO]   Markets to scan: 30
11:42:45 [INFO] Fetching active markets...
11:42:45 [INFO] Found 60 token IDs across 30 markets
11:42:51 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:42:57 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:43:03 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:43:09 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:43:15 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:43:21 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:43:22 [INFO] Total raw trades fetched: 0
11:43:22 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-01 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:58:04 [INFO] === Polymarket Wallet Screener ===
11:58:04 [INFO]   Min trades: 20
11:58:04 [INFO]   Min win rate: 55%
11:58:04 [INFO]   Min PnL: $1000
11:58:04 [INFO]   Fetch limit: 1000 trades
11:58:04 [INFO]   Top wallets: 20
11:58:04 [INFO]   Markets to scan: 30
11:58:04 [INFO] Fetching active markets...
11:58:04 [INFO] Found 60 token IDs across 30 markets
11:58:10 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:58:16 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:58:22 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:58:28 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:58:34 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:58:40 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:58:41 [INFO] Total raw trades fetched: 0
11:58:41 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-02 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:31:18 [INFO] === Polymarket Wallet Screener ===
11:31:18 [INFO]   Min trades: 20
11:31:18 [INFO]   Min win rate: 55%
11:31:18 [INFO]   Min PnL: $1000
11:31:18 [INFO]   Fetch limit: 1000 trades
11:31:18 [INFO]   Top wallets: 20
11:31:18 [INFO]   Markets to scan: 30
11:31:18 [INFO] Fetching active markets...
11:31:18 [INFO] Found 60 token IDs across 30 markets
11:31:23 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:31:29 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:31:35 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:31:41 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:31:48 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:31:54 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:31:54 [INFO] Total raw trades fetched: 0
11:31:54 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-03 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:29:25 [INFO] === Polymarket Wallet Screener ===
11:29:25 [INFO]   Min trades: 20
11:29:25 [INFO]   Min win rate: 55%
11:29:25 [INFO]   Min PnL: $1000
11:29:25 [INFO]   Fetch limit: 1000 trades
11:29:25 [INFO]   Top wallets: 20
11:29:25 [INFO]   Markets to scan: 30
11:29:25 [INFO] Fetching active markets...
11:29:25 [INFO] Found 60 token IDs across 30 markets
11:29:31 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:29:37 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:29:43 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:29:49 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:29:54 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:30:00 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:30:01 [INFO] Total raw trades fetched: 0
11:30:01 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-04 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:52:08 [INFO] === Polymarket Wallet Screener ===
10:52:08 [INFO]   Min trades: 20
10:52:08 [INFO]   Min win rate: 55%
10:52:08 [INFO]   Min PnL: $1000
10:52:08 [INFO]   Fetch limit: 1000 trades
10:52:08 [INFO]   Top wallets: 20
10:52:08 [INFO]   Markets to scan: 30
10:52:08 [INFO] Fetching active markets...
10:52:08 [INFO] Found 60 token IDs across 30 markets
10:52:14 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:52:21 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:52:28 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:52:34 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:52:41 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:52:47 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:52:48 [INFO] Total raw trades fetched: 0
10:52:48 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-05 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:02:25 [INFO] === Polymarket Wallet Screener ===
11:02:25 [INFO]   Min trades: 20
11:02:25 [INFO]   Min win rate: 55%
11:02:25 [INFO]   Min PnL: $1000
11:02:25 [INFO]   Fetch limit: 1000 trades
11:02:25 [INFO]   Top wallets: 20
11:02:25 [INFO]   Markets to scan: 30
11:02:25 [INFO] Fetching active markets...
11:02:25 [INFO] Found 60 token IDs across 30 markets
11:02:31 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:02:38 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:02:44 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:02:51 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:02:57 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:03:04 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:03:04 [INFO] Total raw trades fetched: 0
11:03:04 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-06 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:42:49 [INFO] === Polymarket Wallet Screener ===
12:42:49 [INFO]   Min trades: 20
12:42:49 [INFO]   Min win rate: 55%
12:42:49 [INFO]   Min PnL: $1000
12:42:49 [INFO]   Fetch limit: 1000 trades
12:42:49 [INFO]   Top wallets: 20
12:42:49 [INFO]   Markets to scan: 30
12:42:49 [INFO] Fetching active markets...
12:42:49 [INFO] Found 60 token IDs across 30 markets
12:42:56 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:43:02 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:43:09 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:43:15 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:43:22 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:43:28 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:43:29 [INFO] Total raw trades fetched: 0
12:43:29 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-07 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:44:44 [INFO] === Polymarket Wallet Screener ===
11:44:44 [INFO]   Min trades: 20
11:44:44 [INFO]   Min win rate: 55%
11:44:44 [INFO]   Min PnL: $1000
11:44:44 [INFO]   Fetch limit: 1000 trades
11:44:44 [INFO]   Top wallets: 20
11:44:44 [INFO]   Markets to scan: 30
11:44:44 [INFO] Fetching active markets...
11:44:44 [INFO] Found 60 token IDs across 30 markets
11:44:50 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:44:56 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:45:03 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:45:09 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:45:16 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:45:22 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:45:23 [INFO] Total raw trades fetched: 0
11:45:23 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-08 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:01:18 [INFO] === Polymarket Wallet Screener ===
11:01:18 [INFO]   Min trades: 20
11:01:18 [INFO]   Min win rate: 55%
11:01:18 [INFO]   Min PnL: $1000
11:01:18 [INFO]   Fetch limit: 1000 trades
11:01:18 [INFO]   Top wallets: 20
11:01:18 [INFO]   Markets to scan: 30
11:01:18 [INFO] Fetching active markets...
11:01:18 [INFO] Found 60 token IDs across 30 markets
11:01:24 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:01:30 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:01:37 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:01:43 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:01:50 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:01:56 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:01:57 [INFO] Total raw trades fetched: 0
11:01:57 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-09 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:53:54 [INFO] === Polymarket Wallet Screener ===
11:53:54 [INFO]   Min trades: 20
11:53:54 [INFO]   Min win rate: 55%
11:53:54 [INFO]   Min PnL: $1000
11:53:54 [INFO]   Fetch limit: 1000 trades
11:53:54 [INFO]   Top wallets: 20
11:53:54 [INFO]   Markets to scan: 30
11:53:54 [INFO] Fetching active markets...
11:53:54 [INFO] Found 60 token IDs across 30 markets
11:54:00 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:54:06 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:54:13 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:54:19 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:54:25 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:54:32 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:54:32 [INFO] Total raw trades fetched: 0
11:54:32 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-10 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:47:35 [INFO] === Polymarket Wallet Screener ===
11:47:35 [INFO]   Min trades: 20
11:47:35 [INFO]   Min win rate: 55%
11:47:35 [INFO]   Min PnL: $1000
11:47:35 [INFO]   Fetch limit: 1000 trades
11:47:35 [INFO]   Top wallets: 20
11:47:35 [INFO]   Markets to scan: 30
11:47:35 [INFO] Fetching active markets...
11:47:35 [INFO] Found 60 token IDs across 30 markets
11:47:41 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:47:48 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:47:54 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:48:01 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:48:07 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:48:14 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:48:15 [INFO] Total raw trades fetched: 0
11:48:15 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-11 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:11:55 [INFO] === Polymarket Wallet Screener ===
10:11:55 [INFO]   Min trades: 20
10:11:55 [INFO]   Min win rate: 55%
10:11:55 [INFO]   Min PnL: $1000
10:11:55 [INFO]   Fetch limit: 1000 trades
10:11:55 [INFO]   Top wallets: 20
10:11:55 [INFO]   Markets to scan: 30
10:11:55 [INFO] Fetching active markets...
10:11:55 [INFO] Found 60 token IDs across 30 markets
10:12:01 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:12:07 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:12:13 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:12:19 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:12:25 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:12:31 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:12:32 [INFO] Total raw trades fetched: 0
10:12:32 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-12 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:23:41 [INFO] === Polymarket Wallet Screener ===
10:23:41 [INFO]   Min trades: 20
10:23:41 [INFO]   Min win rate: 55%
10:23:41 [INFO]   Min PnL: $1000
10:23:41 [INFO]   Fetch limit: 1000 trades
10:23:41 [INFO]   Top wallets: 20
10:23:41 [INFO]   Markets to scan: 30
10:23:41 [INFO] Fetching active markets...
10:23:41 [INFO] Found 60 token IDs across 30 markets
10:23:47 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:23:54 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:24:00 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:24:07 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:24:13 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:24:20 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:24:20 [INFO] Total raw trades fetched: 0
10:24:20 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-13 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:57:50 [INFO] === Polymarket Wallet Screener ===
11:57:50 [INFO]   Min trades: 20
11:57:50 [INFO]   Min win rate: 55%
11:57:50 [INFO]   Min PnL: $1000
11:57:50 [INFO]   Fetch limit: 1000 trades
11:57:50 [INFO]   Top wallets: 20
11:57:50 [INFO]   Markets to scan: 30
11:57:50 [INFO] Fetching active markets...
11:57:50 [INFO] Found 60 token IDs across 30 markets
11:57:56 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:58:01 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:58:07 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:58:13 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:58:19 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:58:25 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:58:26 [INFO] Total raw trades fetched: 0
11:58:26 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-14 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:41:53 [INFO] === Polymarket Wallet Screener ===
10:41:53 [INFO]   Min trades: 20
10:41:53 [INFO]   Min win rate: 55%
10:41:53 [INFO]   Min PnL: $1000
10:41:53 [INFO]   Fetch limit: 1000 trades
10:41:53 [INFO]   Top wallets: 20
10:41:53 [INFO]   Markets to scan: 30
10:41:53 [INFO] Fetching active markets...
10:41:53 [INFO] Found 60 token IDs across 30 markets
10:41:58 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:42:04 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:42:10 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:42:16 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:42:22 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:42:28 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:42:29 [INFO] Total raw trades fetched: 0
10:42:29 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-15 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:45:27 [INFO] === Polymarket Wallet Screener ===
10:45:27 [INFO]   Min trades: 20
10:45:27 [INFO]   Min win rate: 55%
10:45:27 [INFO]   Min PnL: $1000
10:45:27 [INFO]   Fetch limit: 1000 trades
10:45:27 [INFO]   Top wallets: 20
10:45:27 [INFO]   Markets to scan: 30
10:45:27 [INFO] Fetching active markets...
10:45:27 [INFO] Found 60 token IDs across 30 markets
10:45:33 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:45:39 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:45:46 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:45:52 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:45:59 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:46:05 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:46:05 [INFO] Total raw trades fetched: 0
10:46:05 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-16 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:55:20 [INFO] === Polymarket Wallet Screener ===
10:55:20 [INFO]   Min trades: 20
10:55:20 [INFO]   Min win rate: 55%
10:55:20 [INFO]   Min PnL: $1000
10:55:20 [INFO]   Fetch limit: 1000 trades
10:55:20 [INFO]   Top wallets: 20
10:55:20 [INFO]   Markets to scan: 30
10:55:20 [INFO] Fetching active markets...
10:55:20 [INFO] Found 60 token IDs across 30 markets
10:55:26 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:55:32 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:55:38 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:55:44 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:55:50 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:55:56 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:55:56 [INFO] Total raw trades fetched: 0
10:55:56 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-17 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:43:19 [INFO] === Polymarket Wallet Screener ===
10:43:19 [INFO]   Min trades: 20
10:43:19 [INFO]   Min win rate: 55%
10:43:19 [INFO]   Min PnL: $1000
10:43:19 [INFO]   Fetch limit: 1000 trades
10:43:19 [INFO]   Top wallets: 20
10:43:19 [INFO]   Markets to scan: 30
10:43:19 [INFO] Fetching active markets...
10:43:19 [INFO] Found 60 token IDs across 30 markets
10:43:24 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:43:30 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:43:36 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:43:43 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:43:49 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:43:55 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:43:55 [INFO] Total raw trades fetched: 0
10:43:55 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-18 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:16:12 [INFO] === Polymarket Wallet Screener ===
10:16:12 [INFO]   Min trades: 20
10:16:12 [INFO]   Min win rate: 55%
10:16:12 [INFO]   Min PnL: $1000
10:16:12 [INFO]   Fetch limit: 1000 trades
10:16:12 [INFO]   Top wallets: 20
10:16:12 [INFO]   Markets to scan: 30
10:16:12 [INFO] Fetching active markets...
10:16:12 [INFO] Found 60 token IDs across 30 markets
10:16:18 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:16:23 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:16:29 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:16:35 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:16:41 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:16:47 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:16:48 [INFO] Total raw trades fetched: 0
10:16:48 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-19 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:23:44 [INFO] === Polymarket Wallet Screener ===
10:23:44 [INFO]   Min trades: 20
10:23:44 [INFO]   Min win rate: 55%
10:23:44 [INFO]   Min PnL: $1000
10:23:44 [INFO]   Fetch limit: 1000 trades
10:23:44 [INFO]   Top wallets: 20
10:23:44 [INFO]   Markets to scan: 30
10:23:44 [INFO] Fetching active markets...
10:23:44 [INFO] Found 60 token IDs across 30 markets
10:23:50 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:23:56 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:24:02 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:24:08 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:24:14 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:24:20 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:24:20 [INFO] Total raw trades fetched: 0
10:24:20 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-20 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:41:28 [INFO] === Polymarket Wallet Screener ===
11:41:28 [INFO]   Min trades: 20
11:41:28 [INFO]   Min win rate: 55%
11:41:28 [INFO]   Min PnL: $1000
11:41:28 [INFO]   Fetch limit: 1000 trades
11:41:28 [INFO]   Top wallets: 20
11:41:28 [INFO]   Markets to scan: 30
11:41:28 [INFO] Fetching active markets...
11:41:28 [INFO] Found 60 token IDs across 30 markets
11:41:34 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:41:40 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:41:47 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:41:53 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:42:00 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:42:07 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:42:07 [INFO] Total raw trades fetched: 0
11:42:07 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-21 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:04:19 [INFO] === Polymarket Wallet Screener ===
11:04:19 [INFO]   Min trades: 20
11:04:19 [INFO]   Min win rate: 55%
11:04:19 [INFO]   Min PnL: $1000
11:04:19 [INFO]   Fetch limit: 1000 trades
11:04:19 [INFO]   Top wallets: 20
11:04:19 [INFO]   Markets to scan: 30
11:04:19 [INFO] Fetching active markets...
11:04:19 [INFO] Found 60 token IDs across 30 markets
11:04:26 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:04:32 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:04:39 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:04:46 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:04:52 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:04:59 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:04:59 [INFO] Total raw trades fetched: 0
11:04:59 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-22 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:05:29 [INFO] === Polymarket Wallet Screener ===
11:05:29 [INFO]   Min trades: 20
11:05:29 [INFO]   Min win rate: 55%
11:05:29 [INFO]   Min PnL: $1000
11:05:29 [INFO]   Fetch limit: 1000 trades
11:05:29 [INFO]   Top wallets: 20
11:05:29 [INFO]   Markets to scan: 30
11:05:29 [INFO] Fetching active markets...
11:05:29 [INFO] Found 60 token IDs across 30 markets
11:05:36 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:05:42 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:05:49 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:05:56 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:06:02 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:06:09 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:06:09 [INFO] Total raw trades fetched: 0
11:06:09 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-23 — Automated Pipeline Run

**New PMXT files:** 0

### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:06:25 [INFO] === Polymarket Wallet Screener ===
11:06:25 [INFO]   Min trades: 20
11:06:25 [INFO]   Min win rate: 55%
11:06:25 [INFO]   Min PnL: $1000
11:06:25 [INFO]   Fetch limit: 1000 trades
11:06:25 [INFO]   Top wallets: 20
11:06:25 [INFO]   Markets to scan: 30
11:06:25 [INFO] Fetching active markets...
11:06:26 [INFO] Found 60 token IDs across 30 markets
11:06:31 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:06:37 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:06:43 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:06:49 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:06:55 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:07:01 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:07:01 [INFO] Total raw trades fetched: 0
11:07:01 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-24 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:00:10 [INFO] === Polymarket Wallet Screener ===
11:00:10 [INFO]   Min trades: 20
11:00:10 [INFO]   Min win rate: 55%
11:00:10 [INFO]   Min PnL: $1000
11:00:10 [INFO]   Fetch limit: 1000 trades
11:00:10 [INFO]   Top wallets: 20
11:00:10 [INFO]   Markets to scan: 30
11:00:10 [INFO] Fetching active markets...
11:00:10 [INFO] Found 60 token IDs across 30 markets
11:00:15 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:00:21 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:00:27 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:00:33 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:00:39 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:00:46 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:00:46 [INFO] Total raw trades fetched: 0
11:00:46 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-25 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:24:17 [INFO] === Polymarket Wallet Screener ===
10:24:17 [INFO]   Min trades: 20
10:24:17 [INFO]   Min win rate: 55%
10:24:17 [INFO]   Min PnL: $1000
10:24:17 [INFO]   Fetch limit: 1000 trades
10:24:17 [INFO]   Top wallets: 20
10:24:17 [INFO]   Markets to scan: 30
10:24:17 [INFO] Fetching active markets...
10:24:17 [INFO] Found 60 token IDs across 30 markets
10:24:23 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:24:29 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:24:36 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:24:42 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:24:49 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:24:55 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:24:56 [INFO] Total raw trades fetched: 0
10:24:56 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-26 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:41:30 [INFO] === Polymarket Wallet Screener ===
10:41:30 [INFO]   Min trades: 20
10:41:30 [INFO]   Min win rate: 55%
10:41:30 [INFO]   Min PnL: $1000
10:41:30 [INFO]   Fetch limit: 1000 trades
10:41:30 [INFO]   Top wallets: 20
10:41:30 [INFO]   Markets to scan: 30
10:41:30 [INFO] Fetching active markets...
10:41:30 [INFO] Found 60 token IDs across 30 markets
10:41:36 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:41:42 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:41:47 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:41:53 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:41:59 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:42:05 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:42:06 [INFO] Total raw trades fetched: 0
10:42:06 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-27 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:17:51 [INFO] === Polymarket Wallet Screener ===
12:17:51 [INFO]   Min trades: 20
12:17:51 [INFO]   Min win rate: 55%
12:17:51 [INFO]   Min PnL: $1000
12:17:51 [INFO]   Fetch limit: 1000 trades
12:17:51 [INFO]   Top wallets: 20
12:17:51 [INFO]   Markets to scan: 30
12:17:51 [INFO] Fetching active markets...
12:17:51 [INFO] Found 60 token IDs across 30 markets
12:17:57 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:18:04 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:18:10 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:18:17 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:18:23 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:18:30 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:18:30 [INFO] Total raw trades fetched: 0
12:18:30 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-28 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:14:03 [INFO] === Polymarket Wallet Screener ===
11:14:03 [INFO]   Min trades: 20
11:14:03 [INFO]   Min win rate: 55%
11:14:03 [INFO]   Min PnL: $1000
11:14:03 [INFO]   Fetch limit: 1000 trades
11:14:03 [INFO]   Top wallets: 20
11:14:03 [INFO]   Markets to scan: 30
11:14:03 [INFO] Fetching active markets...
11:14:03 [INFO] Found 60 token IDs across 30 markets
11:14:08 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:14:14 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:14:20 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:14:26 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:14:32 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:14:38 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:14:39 [INFO] Total raw trades fetched: 0
11:14:39 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-29 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:21:58 [INFO] === Polymarket Wallet Screener ===
11:21:58 [INFO]   Min trades: 20
11:21:58 [INFO]   Min win rate: 55%
11:21:58 [INFO]   Min PnL: $1000
11:21:58 [INFO]   Fetch limit: 1000 trades
11:21:58 [INFO]   Top wallets: 20
11:21:58 [INFO]   Markets to scan: 30
11:21:59 [INFO] Fetching active markets...
11:21:59 [INFO] Found 60 token IDs across 30 markets
11:22:06 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:22:13 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:22:20 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:22:27 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:22:34 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:22:41 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:22:42 [INFO] Total raw trades fetched: 0
11:22:42 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-30 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:04:01 [INFO] === Polymarket Wallet Screener ===
11:04:01 [INFO]   Min trades: 20
11:04:01 [INFO]   Min win rate: 55%
11:04:01 [INFO]   Min PnL: $1000
11:04:01 [INFO]   Fetch limit: 1000 trades
11:04:01 [INFO]   Top wallets: 20
11:04:01 [INFO]   Markets to scan: 30
11:04:01 [INFO] Fetching active markets...
11:04:01 [INFO] Found 60 token IDs across 30 markets
11:04:07 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:04:13 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:04:19 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:04:25 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:04:31 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:04:37 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:04:38 [INFO] Total raw trades fetched: 0
11:04:38 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-07-31 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:26:55 [INFO] === Polymarket Wallet Screener ===
11:26:55 [INFO]   Min trades: 20
11:26:55 [INFO]   Min win rate: 55%
11:26:55 [INFO]   Min PnL: $1000
11:26:55 [INFO]   Fetch limit: 1000 trades
11:26:55 [INFO]   Top wallets: 20
11:26:55 [INFO]   Markets to scan: 30
11:26:55 [INFO] Fetching active markets...
11:26:55 [INFO] Found 60 token IDs across 30 markets
11:27:00 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:27:06 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:27:12 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:27:18 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:27:24 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:27:30 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:27:31 [INFO] Total raw trades fetched: 0
11:27:31 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-01 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:38:15 [INFO] === Polymarket Wallet Screener ===
10:38:15 [INFO]   Min trades: 20
10:38:15 [INFO]   Min win rate: 55%
10:38:15 [INFO]   Min PnL: $1000
10:38:15 [INFO]   Fetch limit: 1000 trades
10:38:15 [INFO]   Top wallets: 20
10:38:15 [INFO]   Markets to scan: 30
10:38:15 [INFO] Fetching active markets...
10:38:15 [INFO] Found 60 token IDs across 30 markets
10:38:21 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:38:27 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:38:33 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:38:39 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:38:45 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:38:51 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:38:51 [INFO] Total raw trades fetched: 0
10:38:51 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-02 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:37:09 [INFO] === Polymarket Wallet Screener ===
10:37:09 [INFO]   Min trades: 20
10:37:09 [INFO]   Min win rate: 55%
10:37:09 [INFO]   Min PnL: $1000
10:37:09 [INFO]   Fetch limit: 1000 trades
10:37:09 [INFO]   Top wallets: 20
10:37:09 [INFO]   Markets to scan: 30
10:37:09 [INFO] Fetching active markets...
10:37:09 [INFO] Found 60 token IDs across 30 markets
10:37:15 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:37:21 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:37:27 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:37:33 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:37:39 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:37:45 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:37:46 [INFO] Total raw trades fetched: 0
10:37:46 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-03 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:18:25 [INFO] === Polymarket Wallet Screener ===
12:18:25 [INFO]   Min trades: 20
12:18:25 [INFO]   Min win rate: 55%
12:18:25 [INFO]   Min PnL: $1000
12:18:25 [INFO]   Fetch limit: 1000 trades
12:18:25 [INFO]   Top wallets: 20
12:18:25 [INFO]   Markets to scan: 30
12:18:25 [INFO] Fetching active markets...
12:18:25 [INFO] Found 60 token IDs across 30 markets
12:18:31 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:18:37 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:18:43 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:18:49 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:18:55 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:19:01 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:19:01 [INFO] Total raw trades fetched: 0
12:19:01 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-04 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:20:41 [INFO] === Polymarket Wallet Screener ===
11:20:41 [INFO]   Min trades: 20
11:20:41 [INFO]   Min win rate: 55%
11:20:41 [INFO]   Min PnL: $1000
11:20:41 [INFO]   Fetch limit: 1000 trades
11:20:41 [INFO]   Top wallets: 20
11:20:41 [INFO]   Markets to scan: 30
11:20:41 [INFO] Fetching active markets...
11:20:41 [INFO] Found 60 token IDs across 30 markets
11:20:46 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:20:52 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:20:58 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:21:04 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:21:10 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:21:16 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:21:17 [INFO] Total raw trades fetched: 0
11:21:17 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-05 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:17:07 [INFO] === Polymarket Wallet Screener ===
11:17:07 [INFO]   Min trades: 20
11:17:07 [INFO]   Min win rate: 55%
11:17:07 [INFO]   Min PnL: $1000
11:17:07 [INFO]   Fetch limit: 1000 trades
11:17:07 [INFO]   Top wallets: 20
11:17:07 [INFO]   Markets to scan: 30
11:17:07 [INFO] Fetching active markets...
11:17:07 [INFO] Found 60 token IDs across 30 markets
11:17:13 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:17:20 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:17:26 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:17:33 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:17:40 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:17:46 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:17:47 [INFO] Total raw trades fetched: 0
11:17:47 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-06 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
11:18:44 [INFO] === Polymarket Wallet Screener ===
11:18:44 [INFO]   Min trades: 20
11:18:44 [INFO]   Min win rate: 55%
11:18:44 [INFO]   Min PnL: $1000
11:18:44 [INFO]   Fetch limit: 1000 trades
11:18:44 [INFO]   Top wallets: 20
11:18:44 [INFO]   Markets to scan: 30
11:18:44 [INFO] Fetching active markets...
11:18:44 [INFO] Found 60 token IDs across 30 markets
11:18:49 [INFO]   Fetched 10/60 tokens, 0 trades so far...
11:18:55 [INFO]   Fetched 20/60 tokens, 0 trades so far...
11:19:01 [INFO]   Fetched 30/60 tokens, 0 trades so far...
11:19:07 [INFO]   Fetched 40/60 tokens, 0 trades so far...
11:19:13 [INFO]   Fetched 50/60 tokens, 0 trades so far...
11:19:19 [INFO]   Fetched 60/60 tokens, 0 trades so far...
11:19:19 [INFO] Total raw trades fetched: 0
11:19:19 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-07 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:57:20 [INFO] === Polymarket Wallet Screener ===
09:57:20 [INFO]   Min trades: 20
09:57:20 [INFO]   Min win rate: 55%
09:57:20 [INFO]   Min PnL: $1000
09:57:20 [INFO]   Fetch limit: 1000 trades
09:57:20 [INFO]   Top wallets: 20
09:57:20 [INFO]   Markets to scan: 30
09:57:20 [INFO] Fetching active markets...
09:57:20 [INFO] Found 60 token IDs across 30 markets
09:57:26 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:57:32 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:57:39 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:57:45 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:57:52 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:57:58 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:57:59 [INFO] Total raw trades fetched: 0
09:57:59 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-08 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:33:27 [INFO] === Polymarket Wallet Screener ===
09:33:27 [INFO]   Min trades: 20
09:33:27 [INFO]   Min win rate: 55%
09:33:27 [INFO]   Min PnL: $1000
09:33:27 [INFO]   Fetch limit: 1000 trades
09:33:27 [INFO]   Top wallets: 20
09:33:27 [INFO]   Markets to scan: 30
09:33:27 [INFO] Fetching active markets...
09:33:27 [INFO] Found 60 token IDs across 30 markets
09:33:34 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:33:40 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:33:47 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:33:53 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:34:00 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:34:07 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:34:07 [INFO] Total raw trades fetched: 0
09:34:07 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-09 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:34:32 [INFO] === Polymarket Wallet Screener ===
09:34:32 [INFO]   Min trades: 20
09:34:32 [INFO]   Min win rate: 55%
09:34:32 [INFO]   Min PnL: $1000
09:34:32 [INFO]   Fetch limit: 1000 trades
09:34:32 [INFO]   Top wallets: 20
09:34:32 [INFO]   Markets to scan: 30
09:34:32 [INFO] Fetching active markets...
09:34:32 [INFO] Found 60 token IDs across 30 markets
09:34:38 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:34:44 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:34:50 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:34:56 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:35:01 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:35:07 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:35:08 [INFO] Total raw trades fetched: 0
09:35:08 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-10 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:12:52 [INFO] === Polymarket Wallet Screener ===
10:12:52 [INFO]   Min trades: 20
10:12:52 [INFO]   Min win rate: 55%
10:12:52 [INFO]   Min PnL: $1000
10:12:52 [INFO]   Fetch limit: 1000 trades
10:12:52 [INFO]   Top wallets: 20
10:12:52 [INFO]   Markets to scan: 30
10:12:52 [INFO] Fetching active markets...
10:12:52 [INFO] Found 60 token IDs across 30 markets
10:12:58 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:13:04 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:13:11 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:13:17 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:13:24 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:13:31 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:13:31 [INFO] Total raw trades fetched: 0
10:13:31 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-11 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:56:27 [INFO] === Polymarket Wallet Screener ===
09:56:27 [INFO]   Min trades: 20
09:56:27 [INFO]   Min win rate: 55%
09:56:27 [INFO]   Min PnL: $1000
09:56:27 [INFO]   Fetch limit: 1000 trades
09:56:27 [INFO]   Top wallets: 20
09:56:27 [INFO]   Markets to scan: 30
09:56:27 [INFO] Fetching active markets...
09:56:27 [INFO] Found 60 token IDs across 30 markets
09:56:32 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:56:38 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:56:44 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:56:50 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:56:56 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:57:02 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:57:03 [INFO] Total raw trades fetched: 0
09:57:03 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-12 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:58:02 [INFO] === Polymarket Wallet Screener ===
09:58:02 [INFO]   Min trades: 20
09:58:02 [INFO]   Min win rate: 55%
09:58:02 [INFO]   Min PnL: $1000
09:58:02 [INFO]   Fetch limit: 1000 trades
09:58:02 [INFO]   Top wallets: 20
09:58:02 [INFO]   Markets to scan: 30
09:58:02 [INFO] Fetching active markets...
09:58:02 [INFO] Found 60 token IDs across 30 markets
09:58:08 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:58:14 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:58:21 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:58:27 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:58:34 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:58:40 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:58:41 [INFO] Total raw trades fetched: 0
09:58:41 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-13 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:59:48 [INFO] === Polymarket Wallet Screener ===
09:59:48 [INFO]   Min trades: 20
09:59:48 [INFO]   Min win rate: 55%
09:59:48 [INFO]   Min PnL: $1000
09:59:48 [INFO]   Fetch limit: 1000 trades
09:59:48 [INFO]   Top wallets: 20
09:59:48 [INFO]   Markets to scan: 30
09:59:48 [INFO] Fetching active markets...
09:59:48 [INFO] Found 60 token IDs across 30 markets
09:59:54 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:00:01 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:00:07 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:00:14 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:00:20 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:00:27 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:00:27 [INFO] Total raw trades fetched: 0
10:00:27 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-14 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:55:50 [INFO] === Polymarket Wallet Screener ===
09:55:50 [INFO]   Min trades: 20
09:55:50 [INFO]   Min win rate: 55%
09:55:50 [INFO]   Min PnL: $1000
09:55:50 [INFO]   Fetch limit: 1000 trades
09:55:50 [INFO]   Top wallets: 20
09:55:50 [INFO]   Markets to scan: 30
09:55:50 [INFO] Fetching active markets...
09:55:50 [INFO] Found 60 token IDs across 30 markets
09:55:56 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:56:02 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:56:08 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:56:14 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:56:20 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:56:26 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:56:26 [INFO] Total raw trades fetched: 0
09:56:26 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-15 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:21:23 [INFO] === Polymarket Wallet Screener ===
09:21:23 [INFO]   Min trades: 20
09:21:23 [INFO]   Min win rate: 55%
09:21:23 [INFO]   Min PnL: $1000
09:21:23 [INFO]   Fetch limit: 1000 trades
09:21:23 [INFO]   Top wallets: 20
09:21:23 [INFO]   Markets to scan: 30
09:21:23 [INFO] Fetching active markets...
09:21:23 [INFO] Found 60 token IDs across 30 markets
09:21:30 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:21:36 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:21:43 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:21:49 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:21:56 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:22:02 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:22:03 [INFO] Total raw trades fetched: 0
09:22:03 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-16 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:22:50 [INFO] === Polymarket Wallet Screener ===
09:22:50 [INFO]   Min trades: 20
09:22:50 [INFO]   Min win rate: 55%
09:22:50 [INFO]   Min PnL: $1000
09:22:50 [INFO]   Fetch limit: 1000 trades
09:22:50 [INFO]   Top wallets: 20
09:22:50 [INFO]   Markets to scan: 30
09:22:50 [INFO] Fetching active markets...
09:22:50 [INFO] Found 60 token IDs across 30 markets
09:22:56 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:23:02 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:23:08 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:23:14 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:23:20 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:23:26 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:23:26 [INFO] Total raw trades fetched: 0
09:23:26 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-17 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:36:25 [INFO] === Polymarket Wallet Screener ===
09:36:25 [INFO]   Min trades: 20
09:36:25 [INFO]   Min win rate: 55%
09:36:25 [INFO]   Min PnL: $1000
09:36:25 [INFO]   Fetch limit: 1000 trades
09:36:25 [INFO]   Top wallets: 20
09:36:25 [INFO]   Markets to scan: 30
09:36:25 [INFO] Fetching active markets...
09:36:25 [INFO] Found 60 token IDs across 30 markets
09:36:31 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:36:38 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:36:44 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:36:50 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:36:57 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:37:03 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:37:04 [INFO] Total raw trades fetched: 0
09:37:04 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-18 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:27:51 [INFO] === Polymarket Wallet Screener ===
09:27:51 [INFO]   Min trades: 20
09:27:51 [INFO]   Min win rate: 55%
09:27:51 [INFO]   Min PnL: $1000
09:27:51 [INFO]   Fetch limit: 1000 trades
09:27:51 [INFO]   Top wallets: 20
09:27:51 [INFO]   Markets to scan: 30
09:27:51 [INFO] Fetching active markets...
09:27:51 [INFO] Found 60 token IDs across 30 markets
09:27:57 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:28:04 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:28:10 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:28:17 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:28:24 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:28:30 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:28:31 [INFO] Total raw trades fetched: 0
09:28:31 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-19 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:29:08 [INFO] === Polymarket Wallet Screener ===
09:29:08 [INFO]   Min trades: 20
09:29:08 [INFO]   Min win rate: 55%
09:29:08 [INFO]   Min PnL: $1000
09:29:08 [INFO]   Fetch limit: 1000 trades
09:29:08 [INFO]   Top wallets: 20
09:29:08 [INFO]   Markets to scan: 30
09:29:08 [INFO] Fetching active markets...
09:29:08 [INFO] Found 60 token IDs across 30 markets
09:29:14 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:29:20 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:29:27 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:29:33 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:29:40 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:29:46 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:29:47 [INFO] Total raw trades fetched: 0
09:29:47 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-20 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:29:14 [INFO] === Polymarket Wallet Screener ===
09:29:14 [INFO]   Min trades: 20
09:29:14 [INFO]   Min win rate: 55%
09:29:14 [INFO]   Min PnL: $1000
09:29:14 [INFO]   Fetch limit: 1000 trades
09:29:14 [INFO]   Top wallets: 20
09:29:14 [INFO]   Markets to scan: 30
09:29:14 [INFO] Fetching active markets...
09:29:14 [INFO] Found 60 token IDs across 30 markets
09:29:20 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:29:27 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:29:33 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:29:40 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:29:47 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:29:53 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:29:54 [INFO] Total raw trades fetched: 0
09:29:54 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-21 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:31:56 [INFO] === Polymarket Wallet Screener ===
09:31:56 [INFO]   Min trades: 20
09:31:56 [INFO]   Min win rate: 55%
09:31:56 [INFO]   Min PnL: $1000
09:31:56 [INFO]   Fetch limit: 1000 trades
09:31:56 [INFO]   Top wallets: 20
09:31:56 [INFO]   Markets to scan: 30
09:31:56 [INFO] Fetching active markets...
09:31:57 [INFO] Found 60 token IDs across 30 markets
09:32:03 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:32:09 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:32:16 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:32:22 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:32:29 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:32:36 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:32:36 [INFO] Total raw trades fetched: 0
09:32:36 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-22 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:22:36 [INFO] === Polymarket Wallet Screener ===
09:22:36 [INFO]   Min trades: 20
09:22:36 [INFO]   Min win rate: 55%
09:22:36 [INFO]   Min PnL: $1000
09:22:36 [INFO]   Fetch limit: 1000 trades
09:22:36 [INFO]   Top wallets: 20
09:22:36 [INFO]   Markets to scan: 30
09:22:36 [INFO] Fetching active markets...
09:22:36 [INFO] Found 60 token IDs across 30 markets
09:22:42 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:22:48 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:22:54 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:23:00 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:23:06 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:23:12 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:23:12 [INFO] Total raw trades fetched: 0
09:23:12 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-23 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:23:14 [INFO] === Polymarket Wallet Screener ===
09:23:14 [INFO]   Min trades: 20
09:23:14 [INFO]   Min win rate: 55%
09:23:14 [INFO]   Min PnL: $1000
09:23:14 [INFO]   Fetch limit: 1000 trades
09:23:14 [INFO]   Top wallets: 20
09:23:14 [INFO]   Markets to scan: 30
09:23:14 [INFO] Fetching active markets...
09:23:15 [INFO] Found 60 token IDs across 30 markets
09:23:20 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:23:27 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:23:33 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:23:39 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:23:45 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:23:52 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:23:52 [INFO] Total raw trades fetched: 0
09:23:52 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-24 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:41:38 [INFO] === Polymarket Wallet Screener ===
09:41:38 [INFO]   Min trades: 20
09:41:38 [INFO]   Min win rate: 55%
09:41:38 [INFO]   Min PnL: $1000
09:41:38 [INFO]   Fetch limit: 1000 trades
09:41:38 [INFO]   Top wallets: 20
09:41:38 [INFO]   Markets to scan: 30
09:41:38 [INFO] Fetching active markets...
09:41:38 [INFO] Found 60 token IDs across 30 markets
09:41:44 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:41:50 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:41:56 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:42:02 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:42:08 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:42:14 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:42:14 [INFO] Total raw trades fetched: 0
09:42:14 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-25 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:30:57 [INFO] === Polymarket Wallet Screener ===
09:30:57 [INFO]   Min trades: 20
09:30:57 [INFO]   Min win rate: 55%
09:30:57 [INFO]   Min PnL: $1000
09:30:57 [INFO]   Fetch limit: 1000 trades
09:30:57 [INFO]   Top wallets: 20
09:30:57 [INFO]   Markets to scan: 30
09:30:57 [INFO] Fetching active markets...
09:30:57 [INFO] Found 60 token IDs across 30 markets
09:31:02 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:31:08 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:31:14 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:31:20 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:31:26 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:31:32 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:31:32 [INFO] Total raw trades fetched: 0
09:31:32 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-26 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
09:36:30 [INFO] === Polymarket Wallet Screener ===
09:36:30 [INFO]   Min trades: 20
09:36:30 [INFO]   Min win rate: 55%
09:36:30 [INFO]   Min PnL: $1000
09:36:30 [INFO]   Fetch limit: 1000 trades
09:36:30 [INFO]   Top wallets: 20
09:36:30 [INFO]   Markets to scan: 30
09:36:30 [INFO] Fetching active markets...
09:36:30 [INFO] Found 60 token IDs across 30 markets
09:36:36 [INFO]   Fetched 10/60 tokens, 0 trades so far...
09:36:43 [INFO]   Fetched 20/60 tokens, 0 trades so far...
09:36:50 [INFO]   Fetched 30/60 tokens, 0 trades so far...
09:36:56 [INFO]   Fetched 40/60 tokens, 0 trades so far...
09:37:03 [INFO]   Fetched 50/60 tokens, 0 trades so far...
09:37:09 [INFO]   Fetched 60/60 tokens, 0 trades so far...
09:37:10 [INFO] Total raw trades fetched: 0
09:37:10 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-27 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
19:24:19 [INFO] === Polymarket Wallet Screener ===
19:24:19 [INFO]   Min trades: 20
19:24:19 [INFO]   Min win rate: 55%
19:24:19 [INFO]   Min PnL: $1000
19:24:19 [INFO]   Fetch limit: 1000 trades
19:24:19 [INFO]   Top wallets: 20
19:24:19 [INFO]   Markets to scan: 30
19:24:19 [INFO] Fetching active markets...
19:24:19 [INFO] Found 60 token IDs across 30 markets
19:24:25 [INFO]   Fetched 10/60 tokens, 0 trades so far...
19:24:32 [INFO]   Fetched 20/60 tokens, 0 trades so far...
19:24:39 [INFO]   Fetched 30/60 tokens, 0 trades so far...
19:24:46 [INFO]   Fetched 40/60 tokens, 0 trades so far...
19:24:52 [INFO]   Fetched 50/60 tokens, 0 trades so far...
19:24:59 [INFO]   Fetched 60/60 tokens, 0 trades so far...
19:25:00 [INFO] Total raw trades fetched: 0
19:25:00 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-28 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
20:39:32 [INFO] === Polymarket Wallet Screener ===
20:39:32 [INFO]   Min trades: 20
20:39:32 [INFO]   Min win rate: 55%
20:39:32 [INFO]   Min PnL: $1000
20:39:32 [INFO]   Fetch limit: 1000 trades
20:39:32 [INFO]   Top wallets: 20
20:39:32 [INFO]   Markets to scan: 30
20:39:32 [INFO] Fetching active markets...
20:39:33 [INFO] Found 60 token IDs across 30 markets
20:39:39 [INFO]   Fetched 10/60 tokens, 0 trades so far...
20:39:46 [INFO]   Fetched 20/60 tokens, 0 trades so far...
20:39:52 [INFO]   Fetched 30/60 tokens, 0 trades so far...
20:39:59 [INFO]   Fetched 40/60 tokens, 0 trades so far...
20:40:05 [INFO]   Fetched 50/60 tokens, 0 trades so far...
20:40:12 [INFO]   Fetched 60/60 tokens, 0 trades so far...
20:40:12 [INFO] Total raw trades fetched: 0
20:40:12 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-29 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:08:31 [INFO] === Polymarket Wallet Screener ===
14:08:31 [INFO]   Min trades: 20
14:08:31 [INFO]   Min win rate: 55%
14:08:31 [INFO]   Min PnL: $1000
14:08:31 [INFO]   Fetch limit: 1000 trades
14:08:31 [INFO]   Top wallets: 20
14:08:31 [INFO]   Markets to scan: 30
14:08:31 [INFO] Fetching active markets...
14:08:31 [INFO] Found 60 token IDs across 30 markets
14:08:37 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:08:43 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:08:49 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:08:55 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:09:01 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:09:07 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:09:07 [INFO] Total raw trades fetched: 0
14:09:07 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-30 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:15:03 [INFO] === Polymarket Wallet Screener ===
14:15:03 [INFO]   Min trades: 20
14:15:03 [INFO]   Min win rate: 55%
14:15:03 [INFO]   Min PnL: $1000
14:15:03 [INFO]   Fetch limit: 1000 trades
14:15:03 [INFO]   Top wallets: 20
14:15:03 [INFO]   Markets to scan: 30
14:15:03 [INFO] Fetching active markets...
14:15:03 [INFO] Found 60 token IDs across 30 markets
14:15:09 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:15:16 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:15:22 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:15:29 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:15:35 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:15:42 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:15:42 [INFO] Total raw trades fetched: 0
14:15:42 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-08-31 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
16:39:52 [INFO] === Polymarket Wallet Screener ===
16:39:52 [INFO]   Min trades: 20
16:39:52 [INFO]   Min win rate: 55%
16:39:52 [INFO]   Min PnL: $1000
16:39:52 [INFO]   Fetch limit: 1000 trades
16:39:52 [INFO]   Top wallets: 20
16:39:52 [INFO]   Markets to scan: 30
16:39:52 [INFO] Fetching active markets...
16:39:52 [INFO] Found 60 token IDs across 30 markets
16:39:59 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:40:05 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:40:12 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:40:18 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:40:25 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:40:31 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:40:32 [INFO] Total raw trades fetched: 0
16:40:32 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-01 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:53:23 [INFO] === Polymarket Wallet Screener ===
13:53:23 [INFO]   Min trades: 20
13:53:23 [INFO]   Min win rate: 55%
13:53:23 [INFO]   Min PnL: $1000
13:53:23 [INFO]   Fetch limit: 1000 trades
13:53:23 [INFO]   Top wallets: 20
13:53:23 [INFO]   Markets to scan: 30
13:53:23 [INFO] Fetching active markets...
13:53:23 [INFO] Found 60 token IDs across 30 markets
13:53:28 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:53:34 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:53:40 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:53:47 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:53:53 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:53:59 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:53:59 [INFO] Total raw trades fetched: 0
13:53:59 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-02 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:11:39 [INFO] === Polymarket Wallet Screener ===
13:11:39 [INFO]   Min trades: 20
13:11:39 [INFO]   Min win rate: 55%
13:11:39 [INFO]   Min PnL: $1000
13:11:39 [INFO]   Fetch limit: 1000 trades
13:11:39 [INFO]   Top wallets: 20
13:11:39 [INFO]   Markets to scan: 30
13:11:39 [INFO] Fetching active markets...
13:11:39 [INFO] Found 60 token IDs across 30 markets
13:11:45 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:11:51 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:11:58 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:12:04 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:12:10 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:12:17 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:12:17 [INFO] Total raw trades fetched: 0
13:12:17 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-03 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:12:48 [INFO] === Polymarket Wallet Screener ===
13:12:48 [INFO]   Min trades: 20
13:12:48 [INFO]   Min win rate: 55%
13:12:48 [INFO]   Min PnL: $1000
13:12:48 [INFO]   Fetch limit: 1000 trades
13:12:48 [INFO]   Top wallets: 20
13:12:48 [INFO]   Markets to scan: 30
13:12:48 [INFO] Fetching active markets...
13:12:48 [INFO] Found 60 token IDs across 30 markets
13:12:53 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:12:59 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:13:05 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:13:11 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:13:17 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:13:23 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:13:24 [INFO] Total raw trades fetched: 0
13:13:24 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-04 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.2
  Max Latency Ms                 0.2
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:06:22 [INFO] === Polymarket Wallet Screener ===
13:06:22 [INFO]   Min trades: 20
13:06:22 [INFO]   Min win rate: 55%
13:06:22 [INFO]   Min PnL: $1000
13:06:22 [INFO]   Fetch limit: 1000 trades
13:06:22 [INFO]   Top wallets: 20
13:06:22 [INFO]   Markets to scan: 30
13:06:22 [INFO] Fetching active markets...
13:06:22 [INFO] Found 60 token IDs across 30 markets
13:06:28 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:06:35 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:06:41 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:06:48 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:06:54 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:07:01 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:07:01 [INFO] Total raw trades fetched: 0
13:07:01 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-05 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:19:20 [INFO] === Polymarket Wallet Screener ===
12:19:20 [INFO]   Min trades: 20
12:19:20 [INFO]   Min win rate: 55%
12:19:20 [INFO]   Min PnL: $1000
12:19:20 [INFO]   Fetch limit: 1000 trades
12:19:20 [INFO]   Top wallets: 20
12:19:20 [INFO]   Markets to scan: 30
12:19:20 [INFO] Fetching active markets...
12:19:20 [INFO] Found 60 token IDs across 30 markets
12:19:26 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:19:32 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:19:39 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:19:46 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:19:52 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:19:59 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:19:59 [INFO] Total raw trades fetched: 0
12:19:59 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-06 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:34:38 [INFO] === Polymarket Wallet Screener ===
12:34:38 [INFO]   Min trades: 20
12:34:38 [INFO]   Min win rate: 55%
12:34:38 [INFO]   Min PnL: $1000
12:34:38 [INFO]   Fetch limit: 1000 trades
12:34:38 [INFO]   Top wallets: 20
12:34:38 [INFO]   Markets to scan: 30
12:34:38 [INFO] Fetching active markets...
12:34:38 [INFO] Found 60 token IDs across 30 markets
12:34:44 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:34:50 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:34:56 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:35:02 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:35:08 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:35:14 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:35:14 [INFO] Total raw trades fetched: 0
12:35:14 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-07 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:44:00 [INFO] === Polymarket Wallet Screener ===
14:44:00 [INFO]   Min trades: 20
14:44:00 [INFO]   Min win rate: 55%
14:44:00 [INFO]   Min PnL: $1000
14:44:00 [INFO]   Fetch limit: 1000 trades
14:44:00 [INFO]   Top wallets: 20
14:44:00 [INFO]   Markets to scan: 30
14:44:01 [INFO] Fetching active markets...
14:44:01 [INFO] Found 60 token IDs across 30 markets
14:44:07 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:44:13 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:44:19 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:44:26 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:44:32 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:44:38 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:44:39 [INFO] Total raw trades fetched: 0
14:44:39 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-08 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:15:43 [INFO] === Polymarket Wallet Screener ===
13:15:43 [INFO]   Min trades: 20
13:15:43 [INFO]   Min win rate: 55%
13:15:43 [INFO]   Min PnL: $1000
13:15:43 [INFO]   Fetch limit: 1000 trades
13:15:43 [INFO]   Top wallets: 20
13:15:43 [INFO]   Markets to scan: 30
13:15:43 [INFO] Fetching active markets...
13:15:43 [INFO] Found 60 token IDs across 30 markets
13:15:49 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:15:55 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:16:02 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:16:08 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:16:14 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:16:21 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:16:21 [INFO] Total raw trades fetched: 0
13:16:21 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-09 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:20:47 [INFO] === Polymarket Wallet Screener ===
13:20:47 [INFO]   Min trades: 20
13:20:47 [INFO]   Min win rate: 55%
13:20:47 [INFO]   Min PnL: $1000
13:20:47 [INFO]   Fetch limit: 1000 trades
13:20:47 [INFO]   Top wallets: 20
13:20:47 [INFO]   Markets to scan: 30
13:20:47 [INFO] Fetching active markets...
13:20:48 [INFO] Found 60 token IDs across 30 markets
13:20:54 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:21:00 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:21:07 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:21:13 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:21:20 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:21:26 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:21:27 [INFO] Total raw trades fetched: 0
13:21:27 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-10 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:18:02 [INFO] === Polymarket Wallet Screener ===
13:18:02 [INFO]   Min trades: 20
13:18:02 [INFO]   Min win rate: 55%
13:18:02 [INFO]   Min PnL: $1000
13:18:02 [INFO]   Fetch limit: 1000 trades
13:18:02 [INFO]   Top wallets: 20
13:18:02 [INFO]   Markets to scan: 30
13:18:02 [INFO] Fetching active markets...
13:18:02 [INFO] Found 60 token IDs across 30 markets
13:18:08 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:18:14 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:18:24 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:18:31 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:18:37 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:18:44 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:18:45 [INFO] Total raw trades fetched: 0
13:18:45 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-11 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:11:54 [INFO] === Polymarket Wallet Screener ===
13:11:54 [INFO]   Min trades: 20
13:11:54 [INFO]   Min win rate: 55%
13:11:54 [INFO]   Min PnL: $1000
13:11:54 [INFO]   Fetch limit: 1000 trades
13:11:54 [INFO]   Top wallets: 20
13:11:54 [INFO]   Markets to scan: 30
13:11:54 [INFO] Fetching active markets...
13:11:54 [INFO] Found 60 token IDs across 30 markets
13:12:00 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:12:07 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:12:13 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:12:19 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:12:25 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:12:31 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:12:32 [INFO] Total raw trades fetched: 0
13:12:32 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-12 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:35:48 [INFO] === Polymarket Wallet Screener ===
12:35:48 [INFO]   Min trades: 20
12:35:48 [INFO]   Min win rate: 55%
12:35:48 [INFO]   Min PnL: $1000
12:35:48 [INFO]   Fetch limit: 1000 trades
12:35:48 [INFO]   Top wallets: 20
12:35:48 [INFO]   Markets to scan: 30
12:35:48 [INFO] Fetching active markets...
12:35:49 [INFO] Found 60 token IDs across 30 markets
12:35:54 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:36:00 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:36:06 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:36:12 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:36:18 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:36:24 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:36:24 [INFO] Total raw trades fetched: 0
12:36:24 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-13 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:36:46 [INFO] === Polymarket Wallet Screener ===
13:36:46 [INFO]   Min trades: 20
13:36:46 [INFO]   Min win rate: 55%
13:36:46 [INFO]   Min PnL: $1000
13:36:46 [INFO]   Fetch limit: 1000 trades
13:36:46 [INFO]   Top wallets: 20
13:36:46 [INFO]   Markets to scan: 30
13:36:46 [INFO] Fetching active markets...
13:36:46 [INFO] Found 60 token IDs across 30 markets
13:36:52 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:36:59 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:37:06 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:37:12 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:37:19 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:37:25 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:37:26 [INFO] Total raw trades fetched: 0
13:37:26 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-14 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:36:32 [INFO] === Polymarket Wallet Screener ===
15:36:32 [INFO]   Min trades: 20
15:36:32 [INFO]   Min win rate: 55%
15:36:32 [INFO]   Min PnL: $1000
15:36:32 [INFO]   Fetch limit: 1000 trades
15:36:32 [INFO]   Top wallets: 20
15:36:32 [INFO]   Markets to scan: 30
15:36:32 [INFO] Fetching active markets...
15:36:32 [INFO] Found 60 token IDs across 30 markets
15:36:38 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:36:45 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:36:51 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:36:58 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:37:05 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:37:12 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:37:12 [INFO] Total raw trades fetched: 0
15:37:12 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-15 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:07:55 [INFO] === Polymarket Wallet Screener ===
14:07:55 [INFO]   Min trades: 20
14:07:55 [INFO]   Min win rate: 55%
14:07:55 [INFO]   Min PnL: $1000
14:07:55 [INFO]   Fetch limit: 1000 trades
14:07:55 [INFO]   Top wallets: 20
14:07:55 [INFO]   Markets to scan: 30
14:07:55 [INFO] Fetching active markets...
14:07:56 [INFO] Found 60 token IDs across 30 markets
14:08:02 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:08:08 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:08:14 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:08:21 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:08:27 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:08:33 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:08:34 [INFO] Total raw trades fetched: 0
14:08:34 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-16 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:59:55 [INFO] === Polymarket Wallet Screener ===
13:59:55 [INFO]   Min trades: 20
13:59:55 [INFO]   Min win rate: 55%
13:59:55 [INFO]   Min PnL: $1000
13:59:55 [INFO]   Fetch limit: 1000 trades
13:59:55 [INFO]   Top wallets: 20
13:59:55 [INFO]   Markets to scan: 30
13:59:55 [INFO] Fetching active markets...
13:59:55 [INFO] Found 60 token IDs across 30 markets
14:00:01 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:00:08 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:00:14 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:00:21 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:00:27 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:00:34 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:00:34 [INFO] Total raw trades fetched: 0
14:00:34 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-17 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:03:57 [INFO] === Polymarket Wallet Screener ===
14:03:57 [INFO]   Min trades: 20
14:03:57 [INFO]   Min win rate: 55%
14:03:57 [INFO]   Min PnL: $1000
14:03:57 [INFO]   Fetch limit: 1000 trades
14:03:57 [INFO]   Top wallets: 20
14:03:57 [INFO]   Markets to scan: 30
14:03:57 [INFO] Fetching active markets...
14:03:58 [INFO] Found 60 token IDs across 30 markets
14:04:03 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:04:09 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:04:15 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:04:21 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:04:27 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:04:33 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:04:34 [INFO] Total raw trades fetched: 0
14:04:34 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-18 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:20:22 [INFO] === Polymarket Wallet Screener ===
13:20:22 [INFO]   Min trades: 20
13:20:22 [INFO]   Min win rate: 55%
13:20:22 [INFO]   Min PnL: $1000
13:20:22 [INFO]   Fetch limit: 1000 trades
13:20:22 [INFO]   Top wallets: 20
13:20:22 [INFO]   Markets to scan: 30
13:20:22 [INFO] Fetching active markets...
13:20:23 [INFO] Found 60 token IDs across 30 markets
13:20:29 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:20:35 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:20:42 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:20:48 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:20:55 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:21:01 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:21:02 [INFO] Total raw trades fetched: 0
13:21:02 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-19 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:50:54 [INFO] === Polymarket Wallet Screener ===
12:50:54 [INFO]   Min trades: 20
12:50:54 [INFO]   Min win rate: 55%
12:50:54 [INFO]   Min PnL: $1000
12:50:54 [INFO]   Fetch limit: 1000 trades
12:50:54 [INFO]   Top wallets: 20
12:50:54 [INFO]   Markets to scan: 30
12:50:54 [INFO] Fetching active markets...
12:50:54 [INFO] Found 60 token IDs across 30 markets
12:50:59 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:51:05 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:51:11 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:51:17 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:51:23 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:51:29 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:51:30 [INFO] Total raw trades fetched: 0
12:51:30 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-20 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:25:35 [INFO] === Polymarket Wallet Screener ===
13:25:35 [INFO]   Min trades: 20
13:25:35 [INFO]   Min win rate: 55%
13:25:35 [INFO]   Min PnL: $1000
13:25:35 [INFO]   Fetch limit: 1000 trades
13:25:35 [INFO]   Top wallets: 20
13:25:35 [INFO]   Markets to scan: 30
13:25:35 [INFO] Fetching active markets...
13:25:35 [INFO] Found 60 token IDs across 30 markets
13:25:40 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:25:46 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:25:52 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:25:58 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:26:04 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:26:10 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:26:11 [INFO] Total raw trades fetched: 0
13:26:11 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-21 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:36:56 [INFO] === Polymarket Wallet Screener ===
15:36:56 [INFO]   Min trades: 20
15:36:56 [INFO]   Min win rate: 55%
15:36:56 [INFO]   Min PnL: $1000
15:36:56 [INFO]   Fetch limit: 1000 trades
15:36:56 [INFO]   Top wallets: 20
15:36:56 [INFO]   Markets to scan: 30
15:36:56 [INFO] Fetching active markets...
15:36:56 [INFO] Found 60 token IDs across 30 markets
15:37:02 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:37:08 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:37:14 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:37:20 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:37:27 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:37:33 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:37:34 [INFO] Total raw trades fetched: 0
15:37:34 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-22 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:51:31 [INFO] === Polymarket Wallet Screener ===
13:51:31 [INFO]   Min trades: 20
13:51:31 [INFO]   Min win rate: 55%
13:51:31 [INFO]   Min PnL: $1000
13:51:31 [INFO]   Fetch limit: 1000 trades
13:51:31 [INFO]   Top wallets: 20
13:51:31 [INFO]   Markets to scan: 30
13:51:31 [INFO] Fetching active markets...
13:51:31 [INFO] Found 60 token IDs across 30 markets
13:51:37 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:51:43 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:51:49 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:51:55 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:52:01 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:52:07 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:52:07 [INFO] Total raw trades fetched: 0
13:52:07 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-23 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:02:56 [INFO] === Polymarket Wallet Screener ===
14:02:56 [INFO]   Min trades: 20
14:02:56 [INFO]   Min win rate: 55%
14:02:56 [INFO]   Min PnL: $1000
14:02:56 [INFO]   Fetch limit: 1000 trades
14:02:56 [INFO]   Top wallets: 20
14:02:56 [INFO]   Markets to scan: 30
14:02:56 [INFO] Fetching active markets...
14:02:57 [INFO] Found 60 token IDs across 30 markets
14:03:03 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:03:09 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:03:16 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:03:22 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:03:29 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:03:35 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:03:36 [INFO] Total raw trades fetched: 0
14:03:36 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-24 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:59:09 [INFO] === Polymarket Wallet Screener ===
13:59:09 [INFO]   Min trades: 20
13:59:09 [INFO]   Min win rate: 55%
13:59:09 [INFO]   Min PnL: $1000
13:59:09 [INFO]   Fetch limit: 1000 trades
13:59:09 [INFO]   Top wallets: 20
13:59:09 [INFO]   Markets to scan: 30
13:59:09 [INFO] Fetching active markets...
13:59:09 [INFO] Found 60 token IDs across 30 markets
13:59:15 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:59:21 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:59:27 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:59:33 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:59:39 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:59:45 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:59:45 [INFO] Total raw trades fetched: 0
13:59:45 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-25 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:23:46 [INFO] === Polymarket Wallet Screener ===
14:23:46 [INFO]   Min trades: 20
14:23:46 [INFO]   Min win rate: 55%
14:23:46 [INFO]   Min PnL: $1000
14:23:46 [INFO]   Fetch limit: 1000 trades
14:23:46 [INFO]   Top wallets: 20
14:23:46 [INFO]   Markets to scan: 30
14:23:46 [INFO] Fetching active markets...
14:23:46 [INFO] Found 60 token IDs across 30 markets
14:23:51 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:23:57 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:24:03 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:24:09 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:24:15 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:24:21 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:24:22 [INFO] Total raw trades fetched: 0
14:24:22 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-26 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:35:50 [INFO] === Polymarket Wallet Screener ===
13:35:50 [INFO]   Min trades: 20
13:35:50 [INFO]   Min win rate: 55%
13:35:50 [INFO]   Min PnL: $1000
13:35:50 [INFO]   Fetch limit: 1000 trades
13:35:50 [INFO]   Top wallets: 20
13:35:50 [INFO]   Markets to scan: 30
13:35:50 [INFO] Fetching active markets...
13:35:50 [INFO] Found 60 token IDs across 30 markets
13:35:56 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:36:03 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:36:09 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:36:16 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:36:22 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:36:29 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:36:30 [INFO] Total raw trades fetched: 0
13:36:30 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-27 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:31:50 [INFO] === Polymarket Wallet Screener ===
14:31:50 [INFO]   Min trades: 20
14:31:50 [INFO]   Min win rate: 55%
14:31:50 [INFO]   Min PnL: $1000
14:31:50 [INFO]   Fetch limit: 1000 trades
14:31:50 [INFO]   Top wallets: 20
14:31:50 [INFO]   Markets to scan: 30
14:31:50 [INFO] Fetching active markets...
14:31:50 [INFO] Found 60 token IDs across 30 markets
14:31:56 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:32:02 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:32:09 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:32:15 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:32:22 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:32:28 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:32:29 [INFO] Total raw trades fetched: 0
14:32:29 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-28 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
17:18:02 [INFO] === Polymarket Wallet Screener ===
17:18:02 [INFO]   Min trades: 20
17:18:02 [INFO]   Min win rate: 55%
17:18:02 [INFO]   Min PnL: $1000
17:18:02 [INFO]   Fetch limit: 1000 trades
17:18:02 [INFO]   Top wallets: 20
17:18:02 [INFO]   Markets to scan: 30
17:18:02 [INFO] Fetching active markets...
17:18:02 [INFO] Found 60 token IDs across 30 markets
17:18:08 [INFO]   Fetched 10/60 tokens, 0 trades so far...
17:18:15 [INFO]   Fetched 20/60 tokens, 0 trades so far...
17:18:21 [INFO]   Fetched 30/60 tokens, 0 trades so far...
17:18:27 [INFO]   Fetched 40/60 tokens, 0 trades so far...
17:18:34 [INFO]   Fetched 50/60 tokens, 0 trades so far...
17:18:40 [INFO]   Fetched 60/60 tokens, 0 trades so far...
17:18:40 [INFO] Total raw trades fetched: 0
17:18:40 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-29 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:19:33 [INFO] === Polymarket Wallet Screener ===
15:19:33 [INFO]   Min trades: 20
15:19:33 [INFO]   Min win rate: 55%
15:19:33 [INFO]   Min PnL: $1000
15:19:33 [INFO]   Fetch limit: 1000 trades
15:19:33 [INFO]   Top wallets: 20
15:19:33 [INFO]   Markets to scan: 30
15:19:33 [INFO] Fetching active markets...
15:19:34 [INFO] Found 60 token IDs across 30 markets
15:19:40 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:19:47 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:19:53 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:20:00 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:20:07 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:20:13 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:20:14 [INFO] Total raw trades fetched: 0
15:20:14 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-09-30 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:33:45 [INFO] === Polymarket Wallet Screener ===
15:33:45 [INFO]   Min trades: 20
15:33:45 [INFO]   Min win rate: 55%
15:33:45 [INFO]   Min PnL: $1000
15:33:45 [INFO]   Fetch limit: 1000 trades
15:33:45 [INFO]   Top wallets: 20
15:33:45 [INFO]   Markets to scan: 30
15:33:45 [INFO] Fetching active markets...
15:33:45 [INFO] Found 60 token IDs across 30 markets
15:33:51 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:33:57 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:34:03 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:34:09 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:34:15 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:34:21 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:34:22 [INFO] Total raw trades fetched: 0
15:34:22 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-01 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:57:57 [INFO] === Polymarket Wallet Screener ===
15:57:57 [INFO]   Min trades: 20
15:57:57 [INFO]   Min win rate: 55%
15:57:57 [INFO]   Min PnL: $1000
15:57:57 [INFO]   Fetch limit: 1000 trades
15:57:57 [INFO]   Top wallets: 20
15:57:57 [INFO]   Markets to scan: 30
15:57:57 [INFO] Fetching active markets...
15:57:58 [INFO] Found 60 token IDs across 30 markets
15:58:04 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:58:11 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:58:18 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:58:24 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:58:31 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:58:38 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:58:38 [INFO] Total raw trades fetched: 0
15:58:38 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-02 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:18:15 [INFO] === Polymarket Wallet Screener ===
15:18:15 [INFO]   Min trades: 20
15:18:15 [INFO]   Min win rate: 55%
15:18:15 [INFO]   Min PnL: $1000
15:18:15 [INFO]   Fetch limit: 1000 trades
15:18:15 [INFO]   Top wallets: 20
15:18:15 [INFO]   Markets to scan: 30
15:18:15 [INFO] Fetching active markets...
15:18:15 [INFO] Found 60 token IDs across 30 markets
15:18:22 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:18:28 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:18:35 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:18:41 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:18:48 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:18:55 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:18:55 [INFO] Total raw trades fetched: 0
15:18:55 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-03 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:07:39 [INFO] === Polymarket Wallet Screener ===
14:07:39 [INFO]   Min trades: 20
14:07:39 [INFO]   Min win rate: 55%
14:07:39 [INFO]   Min PnL: $1000
14:07:39 [INFO]   Fetch limit: 1000 trades
14:07:39 [INFO]   Top wallets: 20
14:07:39 [INFO]   Markets to scan: 30
14:07:39 [INFO] Fetching active markets...
14:07:39 [INFO] Found 60 token IDs across 30 markets
14:07:45 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:07:51 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:07:57 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:08:04 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:08:10 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:08:16 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:08:17 [INFO] Total raw trades fetched: 0
14:08:17 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-04 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:34:44 [INFO] === Polymarket Wallet Screener ===
14:34:44 [INFO]   Min trades: 20
14:34:44 [INFO]   Min win rate: 55%
14:34:44 [INFO]   Min PnL: $1000
14:34:44 [INFO]   Fetch limit: 1000 trades
14:34:44 [INFO]   Top wallets: 20
14:34:44 [INFO]   Markets to scan: 30
14:34:44 [INFO] Fetching active markets...
14:34:44 [INFO] Found 60 token IDs across 30 markets
14:34:50 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:34:56 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:35:03 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:35:09 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:35:15 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:35:21 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:35:22 [INFO] Total raw trades fetched: 0
14:35:22 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-05 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
17:47:32 [INFO] === Polymarket Wallet Screener ===
17:47:32 [INFO]   Min trades: 20
17:47:32 [INFO]   Min win rate: 55%
17:47:32 [INFO]   Min PnL: $1000
17:47:32 [INFO]   Fetch limit: 1000 trades
17:47:32 [INFO]   Top wallets: 20
17:47:32 [INFO]   Markets to scan: 30
17:47:32 [INFO] Fetching active markets...
17:47:32 [INFO] Found 60 token IDs across 30 markets
17:47:38 [INFO]   Fetched 10/60 tokens, 0 trades so far...
17:47:45 [INFO]   Fetched 20/60 tokens, 0 trades so far...
17:47:51 [INFO]   Fetched 30/60 tokens, 0 trades so far...
17:47:58 [INFO]   Fetched 40/60 tokens, 0 trades so far...
17:48:04 [INFO]   Fetched 50/60 tokens, 0 trades so far...
17:48:10 [INFO]   Fetched 60/60 tokens, 0 trades so far...
17:48:11 [INFO] Total raw trades fetched: 0
17:48:11 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-06 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:39:55 [INFO] === Polymarket Wallet Screener ===
15:39:55 [INFO]   Min trades: 20
15:39:55 [INFO]   Min win rate: 55%
15:39:55 [INFO]   Min PnL: $1000
15:39:55 [INFO]   Fetch limit: 1000 trades
15:39:55 [INFO]   Top wallets: 20
15:39:55 [INFO]   Markets to scan: 30
15:39:55 [INFO] Fetching active markets...
15:39:55 [INFO] Found 60 token IDs across 30 markets
15:40:01 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:40:07 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:40:13 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:40:20 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:40:27 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:40:33 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:40:33 [INFO] Total raw trades fetched: 0
15:40:33 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-07 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
16:03:29 [INFO] === Polymarket Wallet Screener ===
16:03:29 [INFO]   Min trades: 20
16:03:29 [INFO]   Min win rate: 55%
16:03:29 [INFO]   Min PnL: $1000
16:03:29 [INFO]   Fetch limit: 1000 trades
16:03:29 [INFO]   Top wallets: 20
16:03:29 [INFO]   Markets to scan: 30
16:03:29 [INFO] Fetching active markets...
16:03:29 [INFO] Found 60 token IDs across 30 markets
16:03:34 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:03:40 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:03:46 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:03:52 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:03:59 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:04:05 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:04:05 [INFO] Total raw trades fetched: 0
16:04:05 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-08 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
16:05:25 [INFO] === Polymarket Wallet Screener ===
16:05:25 [INFO]   Min trades: 20
16:05:25 [INFO]   Min win rate: 55%
16:05:25 [INFO]   Min PnL: $1000
16:05:25 [INFO]   Fetch limit: 1000 trades
16:05:25 [INFO]   Top wallets: 20
16:05:25 [INFO]   Markets to scan: 30
16:05:25 [INFO] Fetching active markets...
16:05:25 [INFO] Found 60 token IDs across 30 markets
16:05:32 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:05:39 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:05:46 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:05:52 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:05:59 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:06:06 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:06:06 [INFO] Total raw trades fetched: 0
16:06:06 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-09 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:47:31 [INFO] === Polymarket Wallet Screener ===
15:47:31 [INFO]   Min trades: 20
15:47:31 [INFO]   Min win rate: 55%
15:47:31 [INFO]   Min PnL: $1000
15:47:31 [INFO]   Fetch limit: 1000 trades
15:47:31 [INFO]   Top wallets: 20
15:47:31 [INFO]   Markets to scan: 30
15:47:31 [INFO] Fetching active markets...
15:47:31 [INFO] Found 60 token IDs across 30 markets
15:47:38 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:47:44 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:47:51 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:47:58 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:48:04 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:48:11 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:48:11 [INFO] Total raw trades fetched: 0
15:48:11 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-10 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:59:51 [INFO] === Polymarket Wallet Screener ===
14:59:51 [INFO]   Min trades: 20
14:59:51 [INFO]   Min win rate: 55%
14:59:51 [INFO]   Min PnL: $1000
14:59:51 [INFO]   Fetch limit: 1000 trades
14:59:51 [INFO]   Top wallets: 20
14:59:51 [INFO]   Markets to scan: 30
14:59:51 [INFO] Fetching active markets...
14:59:51 [INFO] Found 60 token IDs across 30 markets
14:59:57 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:00:03 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:00:10 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:00:16 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:00:23 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:00:30 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:00:30 [INFO] Total raw trades fetched: 0
15:00:30 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-11 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:18:20 [INFO] === Polymarket Wallet Screener ===
15:18:20 [INFO]   Min trades: 20
15:18:20 [INFO]   Min win rate: 55%
15:18:20 [INFO]   Min PnL: $1000
15:18:20 [INFO]   Fetch limit: 1000 trades
15:18:20 [INFO]   Top wallets: 20
15:18:20 [INFO]   Markets to scan: 30
15:18:20 [INFO] Fetching active markets...
15:18:20 [INFO] Found 60 token IDs across 30 markets
15:18:26 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:18:32 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:18:38 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:18:45 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:18:51 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:18:57 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:18:58 [INFO] Total raw trades fetched: 0
15:18:58 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-12 — Automated Pipeline Run

**New PMXT files:** 0

### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
18:31:44 [INFO] === Polymarket Wallet Screener ===
18:31:44 [INFO]   Min trades: 20
18:31:44 [INFO]   Min win rate: 55%
18:31:44 [INFO]   Min PnL: $1000
18:31:44 [INFO]   Fetch limit: 1000 trades
18:31:44 [INFO]   Top wallets: 20
18:31:44 [INFO]   Markets to scan: 30
18:31:45 [INFO] Fetching active markets...
18:31:45 [INFO] Found 60 token IDs across 30 markets
18:31:51 [INFO]   Fetched 10/60 tokens, 0 trades so far...
18:31:57 [INFO]   Fetched 20/60 tokens, 0 trades so far...
18:32:03 [INFO]   Fetched 30/60 tokens, 0 trades so far...
18:32:10 [INFO]   Fetched 40/60 tokens, 0 trades so far...
18:32:16 [INFO]   Fetched 50/60 tokens, 0 trades so far...
18:32:22 [INFO]   Fetched 60/60 tokens, 0 trades so far...
18:32:23 [INFO] Total raw trades fetched: 0
18:32:23 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-13 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
16:41:28 [INFO] === Polymarket Wallet Screener ===
16:41:28 [INFO]   Min trades: 20
16:41:28 [INFO]   Min win rate: 55%
16:41:28 [INFO]   Min PnL: $1000
16:41:28 [INFO]   Fetch limit: 1000 trades
16:41:28 [INFO]   Top wallets: 20
16:41:28 [INFO]   Markets to scan: 30
16:41:28 [INFO] Fetching active markets...
16:41:28 [INFO] Found 60 token IDs across 30 markets
16:41:35 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:41:41 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:41:48 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:41:54 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:42:01 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:42:08 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:42:08 [INFO] Total raw trades fetched: 0
16:42:08 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-14 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:17:59 [INFO] === Polymarket Wallet Screener ===
14:17:59 [INFO]   Min trades: 20
14:17:59 [INFO]   Min win rate: 55%
14:17:59 [INFO]   Min PnL: $1000
14:17:59 [INFO]   Fetch limit: 1000 trades
14:17:59 [INFO]   Top wallets: 20
14:17:59 [INFO]   Markets to scan: 30
14:17:59 [INFO] Fetching active markets...
14:17:59 [INFO] Found 60 token IDs across 30 markets
14:18:06 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:18:13 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:18:19 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:18:26 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:18:33 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:18:39 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:18:40 [INFO] Total raw trades fetched: 0
14:18:40 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-15 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:52:48 [INFO] === Polymarket Wallet Screener ===
13:52:48 [INFO]   Min trades: 20
13:52:48 [INFO]   Min win rate: 55%
13:52:48 [INFO]   Min PnL: $1000
13:52:48 [INFO]   Fetch limit: 1000 trades
13:52:48 [INFO]   Top wallets: 20
13:52:48 [INFO]   Markets to scan: 30
13:52:48 [INFO] Fetching active markets...
13:52:48 [INFO] Found 60 token IDs across 30 markets
13:52:53 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:52:59 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:53:05 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:53:11 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:53:18 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:53:24 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:53:24 [INFO] Total raw trades fetched: 0
13:53:24 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-16 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:43:04 [INFO] === Polymarket Wallet Screener ===
13:43:04 [INFO]   Min trades: 20
13:43:04 [INFO]   Min win rate: 55%
13:43:04 [INFO]   Min PnL: $1000
13:43:04 [INFO]   Fetch limit: 1000 trades
13:43:04 [INFO]   Top wallets: 20
13:43:04 [INFO]   Markets to scan: 30
13:43:04 [INFO] Fetching active markets...
13:43:05 [INFO] Found 60 token IDs across 30 markets
13:43:11 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:43:17 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:43:23 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:43:30 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:43:36 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:43:42 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:43:43 [INFO] Total raw trades fetched: 0
13:43:43 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-17 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:39:55 [INFO] === Polymarket Wallet Screener ===
12:39:55 [INFO]   Min trades: 20
12:39:55 [INFO]   Min win rate: 55%
12:39:55 [INFO]   Min PnL: $1000
12:39:55 [INFO]   Fetch limit: 1000 trades
12:39:55 [INFO]   Top wallets: 20
12:39:55 [INFO]   Markets to scan: 30
12:39:55 [INFO] Fetching active markets...
12:39:55 [INFO] Found 60 token IDs across 30 markets
12:40:01 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:40:07 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:40:14 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:40:21 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:40:27 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:40:34 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:40:34 [INFO] Total raw trades fetched: 0
12:40:34 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-18 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
12:56:55 [INFO] === Polymarket Wallet Screener ===
12:56:55 [INFO]   Min trades: 20
12:56:55 [INFO]   Min win rate: 55%
12:56:55 [INFO]   Min PnL: $1000
12:56:55 [INFO]   Fetch limit: 1000 trades
12:56:55 [INFO]   Top wallets: 20
12:56:55 [INFO]   Markets to scan: 30
12:56:55 [INFO] Fetching active markets...
12:56:55 [INFO] Found 60 token IDs across 30 markets
12:57:01 [INFO]   Fetched 10/60 tokens, 0 trades so far...
12:57:07 [INFO]   Fetched 20/60 tokens, 0 trades so far...
12:57:14 [INFO]   Fetched 30/60 tokens, 0 trades so far...
12:57:20 [INFO]   Fetched 40/60 tokens, 0 trades so far...
12:57:26 [INFO]   Fetched 50/60 tokens, 0 trades so far...
12:57:32 [INFO]   Fetched 60/60 tokens, 0 trades so far...
12:57:33 [INFO] Total raw trades fetched: 0
12:57:33 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-19 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
16:08:58 [INFO] === Polymarket Wallet Screener ===
16:08:58 [INFO]   Min trades: 20
16:08:58 [INFO]   Min win rate: 55%
16:08:58 [INFO]   Min PnL: $1000
16:08:58 [INFO]   Fetch limit: 1000 trades
16:08:58 [INFO]   Top wallets: 20
16:08:58 [INFO]   Markets to scan: 30
16:08:58 [INFO] Fetching active markets...
16:08:58 [INFO] Found 60 token IDs across 30 markets
16:09:04 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:09:11 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:09:17 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:09:24 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:09:31 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:09:37 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:09:38 [INFO] Total raw trades fetched: 0
16:09:38 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-20 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:03:20 [INFO] === Polymarket Wallet Screener ===
14:03:20 [INFO]   Min trades: 20
14:03:20 [INFO]   Min win rate: 55%
14:03:20 [INFO]   Min PnL: $1000
14:03:20 [INFO]   Fetch limit: 1000 trades
14:03:20 [INFO]   Top wallets: 20
14:03:20 [INFO]   Markets to scan: 30
14:03:20 [INFO] Fetching active markets...
14:03:20 [INFO] Found 60 token IDs across 30 markets
14:03:26 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:03:32 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:03:39 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:03:46 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:03:52 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:03:59 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:03:59 [INFO] Total raw trades fetched: 0
14:03:59 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-21 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:19:00 [INFO] === Polymarket Wallet Screener ===
14:19:00 [INFO]   Min trades: 20
14:19:00 [INFO]   Min win rate: 55%
14:19:00 [INFO]   Min PnL: $1000
14:19:00 [INFO]   Fetch limit: 1000 trades
14:19:00 [INFO]   Top wallets: 20
14:19:00 [INFO]   Markets to scan: 30
14:19:00 [INFO] Fetching active markets...
14:19:00 [INFO] Found 60 token IDs across 30 markets
14:19:06 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:19:13 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:19:19 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:19:26 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:19:33 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:19:39 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:19:40 [INFO] Total raw trades fetched: 0
14:19:40 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-22 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:18:39 [INFO] === Polymarket Wallet Screener ===
14:18:39 [INFO]   Min trades: 20
14:18:39 [INFO]   Min win rate: 55%
14:18:39 [INFO]   Min PnL: $1000
14:18:39 [INFO]   Fetch limit: 1000 trades
14:18:39 [INFO]   Top wallets: 20
14:18:39 [INFO]   Markets to scan: 30
14:18:39 [INFO] Fetching active markets...
14:18:39 [INFO] Found 60 token IDs across 30 markets
14:18:45 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:18:52 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:18:59 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:19:05 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:19:12 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:19:18 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:19:19 [INFO] Total raw trades fetched: 0
14:19:19 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-23 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### Wallet screening
```
14:01:29 [INFO] === Polymarket Wallet Screener ===
14:01:29 [INFO]   Min trades: 20
14:01:29 [INFO]   Min win rate: 55%
14:01:29 [INFO]   Min PnL: $1000
14:01:29 [INFO]   Fetch limit: 1000 trades
14:01:29 [INFO]   Top wallets: 20
14:01:29 [INFO]   Markets to scan: 30
14:01:30 [INFO] Fetching active markets...
14:01:30 [INFO] Found 60 token IDs across 30 markets
14:01:35 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:01:41 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:01:47 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:01:53 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:01:59 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:02:05 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:02:06 [INFO] Total raw trades fetched: 0
14:02:06 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-24 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:04:10 [INFO] === Polymarket Wallet Screener ===
13:04:10 [INFO]   Min trades: 20
13:04:10 [INFO]   Min win rate: 55%
13:04:10 [INFO]   Min PnL: $1000
13:04:10 [INFO]   Fetch limit: 1000 trades
13:04:10 [INFO]   Top wallets: 20
13:04:10 [INFO]   Markets to scan: 30
13:04:10 [INFO] Fetching active markets...
13:04:10 [INFO] Found 60 token IDs across 30 markets
13:04:16 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:04:22 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:04:28 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:04:33 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:04:39 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:04:45 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:04:46 [INFO] Total raw trades fetched: 0
13:04:46 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-25 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
13:32:09 [INFO] === Polymarket Wallet Screener ===
13:32:09 [INFO]   Min trades: 20
13:32:09 [INFO]   Min win rate: 55%
13:32:09 [INFO]   Min PnL: $1000
13:32:09 [INFO]   Fetch limit: 1000 trades
13:32:09 [INFO]   Top wallets: 20
13:32:09 [INFO]   Markets to scan: 30
13:32:09 [INFO] Fetching active markets...
13:32:09 [INFO] Found 60 token IDs across 30 markets
13:32:15 [INFO]   Fetched 10/60 tokens, 0 trades so far...
13:32:21 [INFO]   Fetched 20/60 tokens, 0 trades so far...
13:32:28 [INFO]   Fetched 30/60 tokens, 0 trades so far...
13:32:35 [INFO]   Fetched 40/60 tokens, 0 trades so far...
13:32:42 [INFO]   Fetched 50/60 tokens, 0 trades so far...
13:32:48 [INFO]   Fetched 60/60 tokens, 0 trades so far...
13:32:49 [INFO] Total raw trades fetched: 0
13:32:49 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-26 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:47:39 [INFO] === Polymarket Wallet Screener ===
15:47:39 [INFO]   Min trades: 20
15:47:39 [INFO]   Min win rate: 55%
15:47:39 [INFO]   Min PnL: $1000
15:47:39 [INFO]   Fetch limit: 1000 trades
15:47:39 [INFO]   Top wallets: 20
15:47:39 [INFO]   Markets to scan: 30
15:47:39 [INFO] Fetching active markets...
15:47:40 [INFO] Found 60 token IDs across 30 markets
15:47:46 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:47:52 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:47:59 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:48:05 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:48:12 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:48:18 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:48:19 [INFO] Total raw trades fetched: 0
15:48:19 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-27 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:05:27 [INFO] === Polymarket Wallet Screener ===
15:05:27 [INFO]   Min trades: 20
15:05:27 [INFO]   Min win rate: 55%
15:05:27 [INFO]   Min PnL: $1000
15:05:27 [INFO]   Fetch limit: 1000 trades
15:05:27 [INFO]   Top wallets: 20
15:05:27 [INFO]   Markets to scan: 30
15:05:27 [INFO] Fetching active markets...
15:05:27 [INFO] Found 60 token IDs across 30 markets
15:05:33 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:05:39 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:05:45 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:05:51 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:05:57 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:06:03 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:06:04 [INFO] Total raw trades fetched: 0
15:06:04 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-28 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:41:58 [INFO] === Polymarket Wallet Screener ===
15:41:58 [INFO]   Min trades: 20
15:41:58 [INFO]   Min win rate: 55%
15:41:58 [INFO]   Min PnL: $1000
15:41:58 [INFO]   Fetch limit: 1000 trades
15:41:58 [INFO]   Top wallets: 20
15:41:58 [INFO]   Markets to scan: 30
15:41:58 [INFO] Fetching active markets...
15:41:58 [INFO] Found 60 token IDs across 30 markets
15:42:05 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:42:11 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:42:18 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:42:24 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:42:31 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:42:37 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:42:38 [INFO] Total raw trades fetched: 0
15:42:38 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-29 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:48:19 [INFO] === Polymarket Wallet Screener ===
15:48:19 [INFO]   Min trades: 20
15:48:19 [INFO]   Min win rate: 55%
15:48:19 [INFO]   Min PnL: $1000
15:48:19 [INFO]   Fetch limit: 1000 trades
15:48:19 [INFO]   Top wallets: 20
15:48:19 [INFO]   Markets to scan: 30
15:48:19 [INFO] Fetching active markets...
15:48:19 [INFO] Found 60 token IDs across 30 markets
15:48:25 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:48:32 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:48:39 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:48:45 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:48:52 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:48:58 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:48:59 [INFO] Total raw trades fetched: 0
15:48:59 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-30 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:29:44 [INFO] === Polymarket Wallet Screener ===
15:29:44 [INFO]   Min trades: 20
15:29:44 [INFO]   Min win rate: 55%
15:29:44 [INFO]   Min PnL: $1000
15:29:44 [INFO]   Fetch limit: 1000 trades
15:29:44 [INFO]   Top wallets: 20
15:29:44 [INFO]   Markets to scan: 30
15:29:44 [INFO] Fetching active markets...
15:29:45 [INFO] Found 60 token IDs across 30 markets
15:29:51 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:29:57 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:30:03 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:30:10 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:30:16 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:30:22 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:30:23 [INFO] Total raw trades fetched: 0
15:30:23 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-10-31 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
14:58:37 [INFO] === Polymarket Wallet Screener ===
14:58:37 [INFO]   Min trades: 20
14:58:37 [INFO]   Min win rate: 55%
14:58:37 [INFO]   Min PnL: $1000
14:58:37 [INFO]   Fetch limit: 1000 trades
14:58:37 [INFO]   Top wallets: 20
14:58:37 [INFO]   Markets to scan: 30
14:58:37 [INFO] Fetching active markets...
14:58:37 [INFO] Found 60 token IDs across 30 markets
14:58:43 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:58:49 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:58:55 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:59:02 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:59:08 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:59:14 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:59:15 [INFO] Total raw trades fetched: 0
14:59:15 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-01 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:42:55 [INFO] === Polymarket Wallet Screener ===
15:42:55 [INFO]   Min trades: 20
15:42:55 [INFO]   Min win rate: 55%
15:42:55 [INFO]   Min PnL: $1000
15:42:55 [INFO]   Fetch limit: 1000 trades
15:42:55 [INFO]   Top wallets: 20
15:42:55 [INFO]   Markets to scan: 30
15:42:55 [INFO] Fetching active markets...
15:42:56 [INFO] Found 60 token IDs across 30 markets
15:43:02 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:43:08 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:43:15 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:43:21 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:43:28 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:43:34 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:43:35 [INFO] Total raw trades fetched: 0
15:43:35 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-02 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
19:05:28 [INFO] === Polymarket Wallet Screener ===
19:05:28 [INFO]   Min trades: 20
19:05:28 [INFO]   Min win rate: 55%
19:05:28 [INFO]   Min PnL: $1000
19:05:28 [INFO]   Fetch limit: 1000 trades
19:05:28 [INFO]   Top wallets: 20
19:05:28 [INFO]   Markets to scan: 30
19:05:28 [INFO] Fetching active markets...
19:05:28 [INFO] Found 60 token IDs across 30 markets
19:05:34 [INFO]   Fetched 10/60 tokens, 0 trades so far...
19:05:40 [INFO]   Fetched 20/60 tokens, 0 trades so far...
19:05:46 [INFO]   Fetched 30/60 tokens, 0 trades so far...
19:05:53 [INFO]   Fetched 40/60 tokens, 0 trades so far...
19:05:59 [INFO]   Fetched 50/60 tokens, 0 trades so far...
19:06:05 [INFO]   Fetched 60/60 tokens, 0 trades so far...
19:06:06 [INFO] Total raw trades fetched: 0
19:06:06 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-03 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
16:47:53 [INFO] === Polymarket Wallet Screener ===
16:47:53 [INFO]   Min trades: 20
16:47:53 [INFO]   Min win rate: 55%
16:47:53 [INFO]   Min PnL: $1000
16:47:53 [INFO]   Fetch limit: 1000 trades
16:47:53 [INFO]   Top wallets: 20
16:47:53 [INFO]   Markets to scan: 30
16:47:53 [INFO] Fetching active markets...
16:47:53 [INFO] Found 60 token IDs across 30 markets
16:47:59 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:48:06 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:48:12 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:48:19 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:48:25 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:48:32 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:48:32 [INFO] Total raw trades fetched: 0
16:48:32 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-04 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
16:48:15 [INFO] === Polymarket Wallet Screener ===
16:48:15 [INFO]   Min trades: 20
16:48:15 [INFO]   Min win rate: 55%
16:48:15 [INFO]   Min PnL: $1000
16:48:15 [INFO]   Fetch limit: 1000 trades
16:48:15 [INFO]   Top wallets: 20
16:48:15 [INFO]   Markets to scan: 30
16:48:15 [INFO] Fetching active markets...
16:48:15 [INFO] Found 60 token IDs across 30 markets
16:48:21 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:48:27 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:48:34 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:48:40 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:48:47 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:48:53 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:48:54 [INFO] Total raw trades fetched: 0
16:48:54 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-05 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
17:03:49 [INFO] === Polymarket Wallet Screener ===
17:03:49 [INFO]   Min trades: 20
17:03:49 [INFO]   Min win rate: 55%
17:03:49 [INFO]   Min PnL: $1000
17:03:49 [INFO]   Fetch limit: 1000 trades
17:03:49 [INFO]   Top wallets: 20
17:03:49 [INFO]   Markets to scan: 30
17:03:49 [INFO] Fetching active markets...
17:03:50 [INFO] Found 60 token IDs across 30 markets
17:03:56 [INFO]   Fetched 10/60 tokens, 0 trades so far...
17:04:02 [INFO]   Fetched 20/60 tokens, 0 trades so far...
17:04:09 [INFO]   Fetched 30/60 tokens, 0 trades so far...
17:04:15 [INFO]   Fetched 40/60 tokens, 0 trades so far...
17:04:22 [INFO]   Fetched 50/60 tokens, 0 trades so far...
17:04:28 [INFO]   Fetched 60/60 tokens, 0 trades so far...
17:04:29 [INFO] Total raw trades fetched: 0
17:04:29 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-06 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
16:33:40 [INFO] === Polymarket Wallet Screener ===
16:33:40 [INFO]   Min trades: 20
16:33:40 [INFO]   Min win rate: 55%
16:33:40 [INFO]   Min PnL: $1000
16:33:40 [INFO]   Fetch limit: 1000 trades
16:33:40 [INFO]   Top wallets: 20
16:33:40 [INFO]   Markets to scan: 30
16:33:40 [INFO] Fetching active markets...
16:33:40 [INFO] Found 60 token IDs across 30 markets
16:33:46 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:33:53 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:34:00 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:34:06 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:34:13 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:34:20 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:34:20 [INFO] Total raw trades fetched: 0
16:34:20 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-07 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:23:08 [INFO] === Polymarket Wallet Screener ===
15:23:08 [INFO]   Min trades: 20
15:23:08 [INFO]   Min win rate: 55%
15:23:08 [INFO]   Min PnL: $1000
15:23:08 [INFO]   Fetch limit: 1000 trades
15:23:08 [INFO]   Top wallets: 20
15:23:08 [INFO]   Markets to scan: 30
15:23:08 [INFO] Fetching active markets...
15:23:08 [INFO] Found 60 token IDs across 30 markets
15:23:14 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:23:21 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:23:28 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:23:34 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:23:41 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:23:48 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:23:48 [INFO] Total raw trades fetched: 0
15:23:48 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-08 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:44:36 [INFO] === Polymarket Wallet Screener ===
15:44:36 [INFO]   Min trades: 20
15:44:36 [INFO]   Min win rate: 55%
15:44:36 [INFO]   Min PnL: $1000
15:44:36 [INFO]   Fetch limit: 1000 trades
15:44:36 [INFO]   Top wallets: 20
15:44:36 [INFO]   Markets to scan: 30
15:44:37 [INFO] Fetching active markets...
15:44:37 [INFO] Found 60 token IDs across 30 markets
15:44:42 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:44:48 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:44:55 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:45:01 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:45:07 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:45:13 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:45:13 [INFO] Total raw trades fetched: 0
15:45:13 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-09 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
19:27:13 [INFO] === Polymarket Wallet Screener ===
19:27:13 [INFO]   Min trades: 20
19:27:13 [INFO]   Min win rate: 55%
19:27:13 [INFO]   Min PnL: $1000
19:27:13 [INFO]   Fetch limit: 1000 trades
19:27:13 [INFO]   Top wallets: 20
19:27:13 [INFO]   Markets to scan: 30
19:27:13 [INFO] Fetching active markets...
19:27:13 [INFO] Found 60 token IDs across 30 markets
19:27:18 [INFO]   Fetched 10/60 tokens, 0 trades so far...
19:27:24 [INFO]   Fetched 20/60 tokens, 0 trades so far...
19:27:30 [INFO]   Fetched 30/60 tokens, 0 trades so far...
19:27:36 [INFO]   Fetched 40/60 tokens, 0 trades so far...
19:27:42 [INFO]   Fetched 50/60 tokens, 0 trades so far...
19:27:48 [INFO]   Fetched 60/60 tokens, 0 trades so far...
19:27:49 [INFO] Total raw trades fetched: 0
19:27:49 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-10 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
16:45:11 [INFO] === Polymarket Wallet Screener ===
16:45:11 [INFO]   Min trades: 20
16:45:11 [INFO]   Min win rate: 55%
16:45:11 [INFO]   Min PnL: $1000
16:45:11 [INFO]   Fetch limit: 1000 trades
16:45:11 [INFO]   Top wallets: 20
16:45:11 [INFO]   Markets to scan: 30
16:45:11 [INFO] Fetching active markets...
16:45:12 [INFO] Found 60 token IDs across 30 markets
16:45:17 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:45:23 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:45:29 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:45:35 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:45:41 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:45:47 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:45:48 [INFO] Total raw trades fetched: 0
16:45:48 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-11 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
16:51:08 [INFO] === Polymarket Wallet Screener ===
16:51:08 [INFO]   Min trades: 20
16:51:08 [INFO]   Min win rate: 55%
16:51:08 [INFO]   Min PnL: $1000
16:51:08 [INFO]   Fetch limit: 1000 trades
16:51:08 [INFO]   Top wallets: 20
16:51:08 [INFO]   Markets to scan: 30
16:51:08 [INFO] Fetching active markets...
16:51:08 [INFO] Found 60 token IDs across 30 markets
16:51:14 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:51:20 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:51:27 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:51:33 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:51:39 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:51:46 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:51:46 [INFO] Total raw trades fetched: 0
16:51:46 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-12 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
17:18:29 [INFO] === Polymarket Wallet Screener ===
17:18:29 [INFO]   Min trades: 20
17:18:29 [INFO]   Min win rate: 55%
17:18:29 [INFO]   Min PnL: $1000
17:18:29 [INFO]   Fetch limit: 1000 trades
17:18:29 [INFO]   Top wallets: 20
17:18:29 [INFO]   Markets to scan: 30
17:18:29 [INFO] Fetching active markets...
17:18:29 [INFO] Found 60 token IDs across 30 markets
17:18:35 [INFO]   Fetched 10/60 tokens, 0 trades so far...
17:18:41 [INFO]   Fetched 20/60 tokens, 0 trades so far...
17:18:47 [INFO]   Fetched 30/60 tokens, 0 trades so far...
17:18:53 [INFO]   Fetched 40/60 tokens, 0 trades so far...
17:18:59 [INFO]   Fetched 50/60 tokens, 0 trades so far...
17:19:05 [INFO]   Fetched 60/60 tokens, 0 trades so far...
17:19:06 [INFO] Total raw trades fetched: 0
17:19:06 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-13 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
16:54:39 [INFO] === Polymarket Wallet Screener ===
16:54:39 [INFO]   Min trades: 20
16:54:39 [INFO]   Min win rate: 55%
16:54:39 [INFO]   Min PnL: $1000
16:54:39 [INFO]   Fetch limit: 1000 trades
16:54:39 [INFO]   Top wallets: 20
16:54:39 [INFO]   Markets to scan: 30
16:54:39 [INFO] Fetching active markets...
16:54:39 [INFO] Found 60 token IDs across 30 markets
16:54:45 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:54:51 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:54:58 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:55:04 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:55:11 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:55:17 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:55:18 [INFO] Total raw trades fetched: 0
16:55:18 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-14 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
15:30:09 [INFO] === Polymarket Wallet Screener ===
15:30:09 [INFO]   Min trades: 20
15:30:09 [INFO]   Min win rate: 55%
15:30:09 [INFO]   Min PnL: $1000
15:30:09 [INFO]   Fetch limit: 1000 trades
15:30:09 [INFO]   Top wallets: 20
15:30:09 [INFO]   Markets to scan: 30
15:30:09 [INFO] Fetching active markets...
15:30:09 [INFO] Found 60 token IDs across 30 markets
15:30:15 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:30:21 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:30:27 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:30:33 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:30:39 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:30:45 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:30:46 [INFO] Total raw trades fetched: 0
15:30:46 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-15 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
16:01:48 [INFO] === Polymarket Wallet Screener ===
16:01:48 [INFO]   Min trades: 20
16:01:48 [INFO]   Min win rate: 55%
16:01:48 [INFO]   Min PnL: $1000
16:01:48 [INFO]   Fetch limit: 1000 trades
16:01:48 [INFO]   Top wallets: 20
16:01:48 [INFO]   Markets to scan: 30
16:01:48 [INFO] Fetching active markets...
16:01:48 [INFO] Found 60 token IDs across 30 markets
16:01:54 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:01:59 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:02:05 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:02:11 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:02:17 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:02:23 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:02:24 [INFO] Total raw trades fetched: 0
16:02:24 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-16 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
19:12:38 [INFO] === Polymarket Wallet Screener ===
19:12:38 [INFO]   Min trades: 20
19:12:38 [INFO]   Min win rate: 55%
19:12:38 [INFO]   Min PnL: $1000
19:12:38 [INFO]   Fetch limit: 1000 trades
19:12:38 [INFO]   Top wallets: 20
19:12:38 [INFO]   Markets to scan: 30
19:12:38 [INFO] Fetching active markets...
19:12:38 [INFO] Found 60 token IDs across 30 markets
19:12:44 [INFO]   Fetched 10/60 tokens, 0 trades so far...
19:12:50 [INFO]   Fetched 20/60 tokens, 0 trades so far...
19:12:56 [INFO]   Fetched 30/60 tokens, 0 trades so far...
19:13:02 [INFO]   Fetched 40/60 tokens, 0 trades so far...
19:13:08 [INFO]   Fetched 50/60 tokens, 0 trades so far...
19:13:14 [INFO]   Fetched 60/60 tokens, 0 trades so far...
19:13:15 [INFO] Total raw trades fetched: 0
19:13:15 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-17 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
18:05:38 [INFO] === Polymarket Wallet Screener ===
18:05:38 [INFO]   Min trades: 20
18:05:38 [INFO]   Min win rate: 55%
18:05:38 [INFO]   Min PnL: $1000
18:05:38 [INFO]   Fetch limit: 1000 trades
18:05:38 [INFO]   Top wallets: 20
18:05:38 [INFO]   Markets to scan: 30
18:05:38 [INFO] Fetching active markets...
18:05:38 [INFO] Found 60 token IDs across 30 markets
18:05:44 [INFO]   Fetched 10/60 tokens, 0 trades so far...
18:05:50 [INFO]   Fetched 20/60 tokens, 0 trades so far...
18:05:57 [INFO]   Fetched 30/60 tokens, 0 trades so far...
18:06:03 [INFO]   Fetched 40/60 tokens, 0 trades so far...
18:06:10 [INFO]   Fetched 50/60 tokens, 0 trades so far...
18:06:16 [INFO]   Fetched 60/60 tokens, 0 trades so far...
18:06:16 [INFO] Total raw trades fetched: 0
18:06:16 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-18 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
17:45:32 [INFO] === Polymarket Wallet Screener ===
17:45:32 [INFO]   Min trades: 20
17:45:32 [INFO]   Min win rate: 55%
17:45:32 [INFO]   Min PnL: $1000
17:45:32 [INFO]   Fetch limit: 1000 trades
17:45:32 [INFO]   Top wallets: 20
17:45:32 [INFO]   Markets to scan: 30
17:45:32 [INFO] Fetching active markets...
17:45:32 [INFO] Found 60 token IDs across 30 markets
17:45:37 [INFO]   Fetched 10/60 tokens, 0 trades so far...
17:45:43 [INFO]   Fetched 20/60 tokens, 0 trades so far...
17:45:50 [INFO]   Fetched 30/60 tokens, 0 trades so far...
17:45:56 [INFO]   Fetched 40/60 tokens, 0 trades so far...
17:46:02 [INFO]   Fetched 50/60 tokens, 0 trades so far...
17:46:08 [INFO]   Fetched 60/60 tokens, 0 trades so far...
17:46:08 [INFO] Total raw trades fetched: 0
17:46:08 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-19 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
17:56:39 [INFO] === Polymarket Wallet Screener ===
17:56:39 [INFO]   Min trades: 20
17:56:39 [INFO]   Min win rate: 55%
17:56:39 [INFO]   Min PnL: $1000
17:56:39 [INFO]   Fetch limit: 1000 trades
17:56:39 [INFO]   Top wallets: 20
17:56:39 [INFO]   Markets to scan: 30
17:56:39 [INFO] Fetching active markets...
17:56:39 [INFO] Found 60 token IDs across 30 markets
17:56:50 [INFO]   Fetched 10/60 tokens, 0 trades so far...
17:56:57 [INFO]   Fetched 20/60 tokens, 0 trades so far...
17:57:03 [INFO]   Fetched 30/60 tokens, 0 trades so far...
17:57:10 [INFO]   Fetched 40/60 tokens, 0 trades so far...
17:57:16 [INFO]   Fetched 50/60 tokens, 0 trades so far...
17:57:22 [INFO]   Fetched 60/60 tokens, 0 trades so far...
17:57:23 [INFO] Total raw trades fetched: 0
17:57:23 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-20 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
17:29:44 [INFO] === Polymarket Wallet Screener ===
17:29:44 [INFO]   Min trades: 20
17:29:44 [INFO]   Min win rate: 55%
17:29:44 [INFO]   Min PnL: $1000
17:29:44 [INFO]   Fetch limit: 1000 trades
17:29:44 [INFO]   Top wallets: 20
17:29:44 [INFO]   Markets to scan: 30
17:29:44 [INFO] Fetching active markets...
17:29:44 [INFO] Found 60 token IDs across 30 markets
17:29:50 [INFO]   Fetched 10/60 tokens, 0 trades so far...
17:29:56 [INFO]   Fetched 20/60 tokens, 0 trades so far...
17:30:03 [INFO]   Fetched 30/60 tokens, 0 trades so far...
17:30:09 [INFO]   Fetched 40/60 tokens, 0 trades so far...
17:30:16 [INFO]   Fetched 50/60 tokens, 0 trades so far...
17:30:23 [INFO]   Fetched 60/60 tokens, 0 trades so far...
17:30:23 [INFO] Total raw trades fetched: 0
17:30:23 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-21 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
16:34:22 [INFO] === Polymarket Wallet Screener ===
16:34:22 [INFO]   Min trades: 20
16:34:22 [INFO]   Min win rate: 55%
16:34:22 [INFO]   Min PnL: $1000
16:34:22 [INFO]   Fetch limit: 1000 trades
16:34:22 [INFO]   Top wallets: 20
16:34:22 [INFO]   Markets to scan: 30
16:34:22 [INFO] Fetching active markets...
16:34:22 [INFO] Found 60 token IDs across 30 markets
16:34:28 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:34:34 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:34:40 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:34:46 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:34:52 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:34:58 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:34:58 [INFO] Total raw trades fetched: 0
16:34:58 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-22 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
16:51:42 [INFO] === Polymarket Wallet Screener ===
16:51:42 [INFO]   Min trades: 20
16:51:42 [INFO]   Min win rate: 55%
16:51:42 [INFO]   Min PnL: $1000
16:51:42 [INFO]   Fetch limit: 1000 trades
16:51:42 [INFO]   Top wallets: 20
16:51:42 [INFO]   Markets to scan: 30
16:51:42 [INFO] Fetching active markets...
16:51:42 [INFO] Found 60 token IDs across 30 markets
16:51:48 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:51:54 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:52:01 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:52:08 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:52:14 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:52:21 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:52:21 [INFO] Total raw trades fetched: 0
16:52:21 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-23 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
20:49:55 [INFO] === Polymarket Wallet Screener ===
20:49:55 [INFO]   Min trades: 20
20:49:55 [INFO]   Min win rate: 55%
20:49:55 [INFO]   Min PnL: $1000
20:49:55 [INFO]   Fetch limit: 1000 trades
20:49:55 [INFO]   Top wallets: 20
20:49:55 [INFO]   Markets to scan: 30
20:49:55 [INFO] Fetching active markets...
20:49:55 [INFO] Found 60 token IDs across 30 markets
20:50:01 [INFO]   Fetched 10/60 tokens, 0 trades so far...
20:50:07 [INFO]   Fetched 20/60 tokens, 0 trades so far...
20:50:14 [INFO]   Fetched 30/60 tokens, 0 trades so far...
20:50:20 [INFO]   Fetched 40/60 tokens, 0 trades so far...
20:50:26 [INFO]   Fetched 50/60 tokens, 0 trades so far...
20:50:33 [INFO]   Fetched 60/60 tokens, 0 trades so far...
20:50:33 [INFO] Total raw trades fetched: 0
20:50:33 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-24 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
19:53:41 [INFO] === Polymarket Wallet Screener ===
19:53:41 [INFO]   Min trades: 20
19:53:41 [INFO]   Min win rate: 55%
19:53:41 [INFO]   Min PnL: $1000
19:53:41 [INFO]   Fetch limit: 1000 trades
19:53:41 [INFO]   Top wallets: 20
19:53:41 [INFO]   Markets to scan: 30
19:53:41 [INFO] Fetching active markets...
19:53:41 [INFO] Found 60 token IDs across 30 markets
19:53:47 [INFO]   Fetched 10/60 tokens, 0 trades so far...
19:53:53 [INFO]   Fetched 20/60 tokens, 0 trades so far...
19:54:00 [INFO]   Fetched 30/60 tokens, 0 trades so far...
19:54:07 [INFO]   Fetched 40/60 tokens, 0 trades so far...
19:54:13 [INFO]   Fetched 50/60 tokens, 0 trades so far...
19:54:20 [INFO]   Fetched 60/60 tokens, 0 trades so far...
19:54:20 [INFO] Total raw trades fetched: 0
19:54:20 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-25 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
18:57:16 [INFO] === Polymarket Wallet Screener ===
18:57:16 [INFO]   Min trades: 20
18:57:16 [INFO]   Min win rate: 55%
18:57:16 [INFO]   Min PnL: $1000
18:57:16 [INFO]   Fetch limit: 1000 trades
18:57:16 [INFO]   Top wallets: 20
18:57:16 [INFO]   Markets to scan: 30
18:57:17 [INFO] Fetching active markets...
18:57:17 [INFO] Found 60 token IDs across 30 markets
18:57:23 [INFO]   Fetched 10/60 tokens, 0 trades so far...
18:57:30 [INFO]   Fetched 20/60 tokens, 0 trades so far...
18:57:36 [INFO]   Fetched 30/60 tokens, 0 trades so far...
18:57:43 [INFO]   Fetched 40/60 tokens, 0 trades so far...
18:57:50 [INFO]   Fetched 50/60 tokens, 0 trades so far...
18:57:56 [INFO]   Fetched 60/60 tokens, 0 trades so far...
18:57:57 [INFO] Total raw trades fetched: 0
18:57:57 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-26 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
18:47:54 [INFO] === Polymarket Wallet Screener ===
18:47:54 [INFO]   Min trades: 20
18:47:54 [INFO]   Min win rate: 55%
18:47:54 [INFO]   Min PnL: $1000
18:47:54 [INFO]   Fetch limit: 1000 trades
18:47:54 [INFO]   Top wallets: 20
18:47:54 [INFO]   Markets to scan: 30
18:47:54 [INFO] Fetching active markets...
18:47:54 [INFO] Found 60 token IDs across 30 markets
18:48:00 [INFO]   Fetched 10/60 tokens, 0 trades so far...
18:48:06 [INFO]   Fetched 20/60 tokens, 0 trades so far...
18:48:13 [INFO]   Fetched 30/60 tokens, 0 trades so far...
18:48:19 [INFO]   Fetched 40/60 tokens, 0 trades so far...
18:48:26 [INFO]   Fetched 50/60 tokens, 0 trades so far...
18:48:32 [INFO]   Fetched 60/60 tokens, 0 trades so far...
18:48:33 [INFO] Total raw trades fetched: 0
18:48:33 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-27 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
18:39:42 [INFO] === Polymarket Wallet Screener ===
18:39:42 [INFO]   Min trades: 20
18:39:42 [INFO]   Min win rate: 55%
18:39:42 [INFO]   Min PnL: $1000
18:39:42 [INFO]   Fetch limit: 1000 trades
18:39:42 [INFO]   Top wallets: 20
18:39:42 [INFO]   Markets to scan: 30
18:39:42 [INFO] Fetching active markets...
18:39:42 [INFO] Found 60 token IDs across 30 markets
18:39:48 [INFO]   Fetched 10/60 tokens, 0 trades so far...
18:39:54 [INFO]   Fetched 20/60 tokens, 0 trades so far...
18:40:01 [INFO]   Fetched 30/60 tokens, 0 trades so far...
18:40:07 [INFO]   Fetched 40/60 tokens, 0 trades so far...
18:40:14 [INFO]   Fetched 50/60 tokens, 0 trades so far...
18:40:20 [INFO]   Fetched 60/60 tokens, 0 trades so far...
18:40:21 [INFO] Total raw trades fetched: 0
18:40:21 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-28 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
17:20:12 [INFO] === Polymarket Wallet Screener ===
17:20:12 [INFO]   Min trades: 20
17:20:12 [INFO]   Min win rate: 55%
17:20:12 [INFO]   Min PnL: $1000
17:20:12 [INFO]   Fetch limit: 1000 trades
17:20:12 [INFO]   Top wallets: 20
17:20:12 [INFO]   Markets to scan: 30
17:20:12 [INFO] Fetching active markets...
17:20:12 [INFO] Found 60 token IDs across 30 markets
17:20:17 [INFO]   Fetched 10/60 tokens, 0 trades so far...
17:20:23 [INFO]   Fetched 20/60 tokens, 0 trades so far...
17:20:29 [INFO]   Fetched 30/60 tokens, 0 trades so far...
17:20:35 [INFO]   Fetched 40/60 tokens, 0 trades so far...
17:20:41 [INFO]   Fetched 50/60 tokens, 0 trades so far...
17:20:47 [INFO]   Fetched 60/60 tokens, 0 trades so far...
17:20:48 [INFO] Total raw trades fetched: 0
17:20:48 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-29 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
17:24:04 [INFO] === Polymarket Wallet Screener ===
17:24:04 [INFO]   Min trades: 20
17:24:04 [INFO]   Min win rate: 55%
17:24:04 [INFO]   Min PnL: $1000
17:24:04 [INFO]   Fetch limit: 1000 trades
17:24:04 [INFO]   Top wallets: 20
17:24:04 [INFO]   Markets to scan: 30
17:24:04 [INFO] Fetching active markets...
17:24:05 [INFO] Found 60 token IDs across 30 markets
17:24:10 [INFO]   Fetched 10/60 tokens, 0 trades so far...
17:24:16 [INFO]   Fetched 20/60 tokens, 0 trades so far...
17:24:22 [INFO]   Fetched 30/60 tokens, 0 trades so far...
17:24:28 [INFO]   Fetched 40/60 tokens, 0 trades so far...
17:24:34 [INFO]   Fetched 50/60 tokens, 0 trades so far...
17:24:40 [INFO]   Fetched 60/60 tokens, 0 trades so far...
17:24:41 [INFO] Total raw trades fetched: 0
17:24:41 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-11-30 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
21:55:36 [INFO] === Polymarket Wallet Screener ===
21:55:36 [INFO]   Min trades: 20
21:55:36 [INFO]   Min win rate: 55%
21:55:36 [INFO]   Min PnL: $1000
21:55:36 [INFO]   Fetch limit: 1000 trades
21:55:36 [INFO]   Top wallets: 20
21:55:36 [INFO]   Markets to scan: 30
21:55:36 [INFO] Fetching active markets...
21:55:36 [INFO] Found 60 token IDs across 30 markets
21:55:42 [INFO]   Fetched 10/60 tokens, 0 trades so far...
21:55:48 [INFO]   Fetched 20/60 tokens, 0 trades so far...
21:55:54 [INFO]   Fetched 30/60 tokens, 0 trades so far...
21:56:00 [INFO]   Fetched 40/60 tokens, 0 trades so far...
21:56:06 [INFO]   Fetched 50/60 tokens, 0 trades so far...
21:56:12 [INFO]   Fetched 60/60 tokens, 0 trades so far...
21:56:12 [INFO] Total raw trades fetched: 0
21:56:12 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-02 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
06:29:25 [INFO] === Polymarket Wallet Screener ===
06:29:25 [INFO]   Min trades: 20
06:29:25 [INFO]   Min win rate: 55%
06:29:25 [INFO]   Min PnL: $1000
06:29:25 [INFO]   Fetch limit: 1000 trades
06:29:25 [INFO]   Top wallets: 20
06:29:25 [INFO]   Markets to scan: 30
06:29:25 [INFO] Fetching active markets...
06:29:25 [INFO] Found 60 token IDs across 30 markets
06:29:31 [INFO]   Fetched 10/60 tokens, 0 trades so far...
06:29:38 [INFO]   Fetched 20/60 tokens, 0 trades so far...
06:29:45 [INFO]   Fetched 30/60 tokens, 0 trades so far...
06:29:51 [INFO]   Fetched 40/60 tokens, 0 trades so far...
06:29:58 [INFO]   Fetched 50/60 tokens, 0 trades so far...
06:30:04 [INFO]   Fetched 60/60 tokens, 0 trades so far...
06:30:05 [INFO] Total raw trades fetched: 0
06:30:05 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-03 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.1
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
10:56:34 [INFO] === Polymarket Wallet Screener ===
10:56:34 [INFO]   Min trades: 20
10:56:34 [INFO]   Min win rate: 55%
10:56:34 [INFO]   Min PnL: $1000
10:56:34 [INFO]   Fetch limit: 1000 trades
10:56:34 [INFO]   Top wallets: 20
10:56:34 [INFO]   Markets to scan: 30
10:56:34 [INFO] Fetching active markets...
10:56:34 [INFO] Found 60 token IDs across 30 markets
10:56:40 [INFO]   Fetched 10/60 tokens, 0 trades so far...
10:56:46 [INFO]   Fetched 20/60 tokens, 0 trades so far...
10:56:52 [INFO]   Fetched 30/60 tokens, 0 trades so far...
10:56:58 [INFO]   Fetched 40/60 tokens, 0 trades so far...
10:57:05 [INFO]   Fetched 50/60 tokens, 0 trades so far...
10:57:11 [INFO]   Fetched 60/60 tokens, 0 trades so far...
10:57:11 [INFO] Total raw trades fetched: 0
10:57:11 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-04 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
17:40:52 [INFO] === Polymarket Wallet Screener ===
17:40:52 [INFO]   Min trades: 20
17:40:52 [INFO]   Min win rate: 55%
17:40:52 [INFO]   Min PnL: $1000
17:40:52 [INFO]   Fetch limit: 1000 trades
17:40:52 [INFO]   Top wallets: 20
17:40:52 [INFO]   Markets to scan: 30
17:40:52 [INFO] Fetching active markets...
17:40:52 [INFO] Found 60 token IDs across 30 markets
17:40:57 [INFO]   Fetched 10/60 tokens, 0 trades so far...
17:41:03 [INFO]   Fetched 20/60 tokens, 0 trades so far...
17:41:10 [INFO]   Fetched 30/60 tokens, 0 trades so far...
17:41:16 [INFO]   Fetched 40/60 tokens, 0 trades so far...
17:41:22 [INFO]   Fetched 50/60 tokens, 0 trades so far...
17:41:28 [INFO]   Fetched 60/60 tokens, 0 trades so far...
17:41:28 [INFO] Total raw trades fetched: 0
17:41:28 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-05 — Automated Pipeline Run

**New PMXT files:** 0

### calibration strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           990.0
  Unrealized Pnl                 -0.09
  Total Value                    999.91
  Return Pct                     -0.0
  Total Trades                   2
  Resolved                       0
  Open Positions                 2
  Avg Latency Ms                 0.0
  Max Latency Ms                 0.1
  Avg Slippage Bps               100.0
  Max Slippage Bps               150.0
  Sim Duration                   2026-04-08 08:50:29 UTC
```
### markov strategy
```
  SIMULATION RESULTS
======================================================================
  Capital                        1000.0
  Cash                           979.86
  Unrealized Pnl                 -1.2
  Total Value                    998.66
  Return Pct                     -0.1
  Total Trades                   6
  Resolved                       2
  Open Positions                 4
  Wins                           1
  Losses                         1
  Win Rate                       50.0
  Total Pnl                      -0.14
  Avg Pnl                        -0.07
```
### Wallet screening
```
17:42:29 [INFO] === Polymarket Wallet Screener ===
17:42:29 [INFO]   Min trades: 20
17:42:29 [INFO]   Min win rate: 55%
17:42:29 [INFO]   Min PnL: $1000
17:42:29 [INFO]   Fetch limit: 1000 trades
17:42:29 [INFO]   Top wallets: 20
17:42:29 [INFO]   Markets to scan: 30
17:42:29 [INFO] Fetching active markets...
17:42:29 [INFO] Found 60 token IDs across 30 markets
17:42:35 [INFO]   Fetched 10/60 tokens, 0 trades so far...
17:42:41 [INFO]   Fetched 20/60 tokens, 0 trades so far...
17:42:47 [INFO]   Fetched 30/60 tokens, 0 trades so far...
17:42:53 [INFO]   Fetched 40/60 tokens, 0 trades so far...
17:43:00 [INFO]   Fetched 50/60 tokens, 0 trades so far...
17:43:06 [INFO]   Fetched 60/60 tokens, 0 trades so far...
17:43:06 [INFO] Total raw trades fetched: 0
17:43:06 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-06 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
17:37:39 [INFO] === Polymarket Wallet Screener ===
17:37:39 [INFO]   Min trades: 20
17:37:39 [INFO]   Min win rate: 55%
17:37:39 [INFO]   Min PnL: $1000
17:37:39 [INFO]   Fetch limit: 1000 trades
17:37:39 [INFO]   Top wallets: 20
17:37:39 [INFO]   Markets to scan: 30
17:37:39 [INFO] Fetching active markets...
17:37:39 [INFO] Found 60 token IDs across 30 markets
17:37:45 [INFO]   Fetched 10/60 tokens, 0 trades so far...
17:37:51 [INFO]   Fetched 20/60 tokens, 0 trades so far...
17:37:57 [INFO]   Fetched 30/60 tokens, 0 trades so far...
17:38:03 [INFO]   Fetched 40/60 tokens, 0 trades so far...
17:38:10 [INFO]   Fetched 50/60 tokens, 0 trades so far...
17:38:16 [INFO]   Fetched 60/60 tokens, 0 trades so far...
17:38:16 [INFO] Total raw trades fetched: 0
17:38:16 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-07 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
22:26:30 [INFO] === Polymarket Wallet Screener ===
22:26:30 [INFO]   Min trades: 20
22:26:30 [INFO]   Min win rate: 55%
22:26:30 [INFO]   Min PnL: $1000
22:26:30 [INFO]   Fetch limit: 1000 trades
22:26:30 [INFO]   Top wallets: 20
22:26:30 [INFO]   Markets to scan: 30
22:26:30 [INFO] Fetching active markets...
22:26:30 [INFO] Found 60 token IDs across 30 markets
22:26:36 [INFO]   Fetched 10/60 tokens, 0 trades so far...
22:26:42 [INFO]   Fetched 20/60 tokens, 0 trades so far...
22:26:48 [INFO]   Fetched 30/60 tokens, 0 trades so far...
22:26:54 [INFO]   Fetched 40/60 tokens, 0 trades so far...
22:27:00 [INFO]   Fetched 50/60 tokens, 0 trades so far...
22:27:06 [INFO]   Fetched 60/60 tokens, 0 trades so far...
22:27:06 [INFO] Total raw trades fetched: 0
22:27:06 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-08 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
21:06:41 [INFO] === Polymarket Wallet Screener ===
21:06:41 [INFO]   Min trades: 20
21:06:41 [INFO]   Min win rate: 55%
21:06:41 [INFO]   Min PnL: $1000
21:06:41 [INFO]   Fetch limit: 1000 trades
21:06:41 [INFO]   Top wallets: 20
21:06:41 [INFO]   Markets to scan: 30
21:06:41 [INFO] Fetching active markets...
21:06:41 [INFO] Found 60 token IDs across 30 markets
21:06:46 [INFO]   Fetched 10/60 tokens, 0 trades so far...
21:06:53 [INFO]   Fetched 20/60 tokens, 0 trades so far...
21:06:59 [INFO]   Fetched 30/60 tokens, 0 trades so far...
21:07:05 [INFO]   Fetched 40/60 tokens, 0 trades so far...
21:07:11 [INFO]   Fetched 50/60 tokens, 0 trades so far...
21:07:17 [INFO]   Fetched 60/60 tokens, 0 trades so far...
21:07:17 [INFO] Total raw trades fetched: 0
21:07:17 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-09 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
23:52:08 [INFO] === Polymarket Wallet Screener ===
23:52:08 [INFO]   Min trades: 20
23:52:08 [INFO]   Min win rate: 55%
23:52:08 [INFO]   Min PnL: $1000
23:52:08 [INFO]   Fetch limit: 1000 trades
23:52:08 [INFO]   Top wallets: 20
23:52:08 [INFO]   Markets to scan: 30
23:52:08 [INFO] Fetching active markets...
23:52:08 [INFO] Found 60 token IDs across 30 markets
23:52:14 [INFO]   Fetched 10/60 tokens, 0 trades so far...
23:52:21 [INFO]   Fetched 20/60 tokens, 0 trades so far...
23:52:27 [INFO]   Fetched 30/60 tokens, 0 trades so far...
23:52:34 [INFO]   Fetched 40/60 tokens, 0 trades so far...
23:52:40 [INFO]   Fetched 50/60 tokens, 0 trades so far...
23:52:47 [INFO]   Fetched 60/60 tokens, 0 trades so far...
23:52:47 [INFO] Total raw trades fetched: 0
23:52:47 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-11 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
02:16:53 [INFO] === Polymarket Wallet Screener ===
02:16:53 [INFO]   Min trades: 20
02:16:53 [INFO]   Min win rate: 55%
02:16:53 [INFO]   Min PnL: $1000
02:16:53 [INFO]   Fetch limit: 1000 trades
02:16:53 [INFO]   Top wallets: 20
02:16:53 [INFO]   Markets to scan: 30
02:16:53 [INFO] Fetching active markets...
02:16:53 [INFO] Found 60 token IDs across 30 markets
02:16:59 [INFO]   Fetched 10/60 tokens, 0 trades so far...
02:17:06 [INFO]   Fetched 20/60 tokens, 0 trades so far...
02:17:12 [INFO]   Fetched 30/60 tokens, 0 trades so far...
02:17:19 [INFO]   Fetched 40/60 tokens, 0 trades so far...
02:17:25 [INFO]   Fetched 50/60 tokens, 0 trades so far...
02:17:32 [INFO]   Fetched 60/60 tokens, 0 trades so far...
02:17:33 [INFO] Total raw trades fetched: 0
02:17:33 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-12 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
02:06:06 [INFO] === Polymarket Wallet Screener ===
02:06:06 [INFO]   Min trades: 20
02:06:06 [INFO]   Min win rate: 55%
02:06:06 [INFO]   Min PnL: $1000
02:06:06 [INFO]   Fetch limit: 1000 trades
02:06:06 [INFO]   Top wallets: 20
02:06:06 [INFO]   Markets to scan: 30
02:06:06 [INFO] Fetching active markets...
02:06:07 [INFO] Found 60 token IDs across 30 markets
02:06:12 [INFO]   Fetched 10/60 tokens, 0 trades so far...
02:06:18 [INFO]   Fetched 20/60 tokens, 0 trades so far...
02:06:24 [INFO]   Fetched 30/60 tokens, 0 trades so far...
02:06:30 [INFO]   Fetched 40/60 tokens, 0 trades so far...
02:06:36 [INFO]   Fetched 50/60 tokens, 0 trades so far...
02:06:42 [INFO]   Fetched 60/60 tokens, 0 trades so far...
02:06:42 [INFO] Total raw trades fetched: 0
02:06:42 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-13 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
00:49:50 [INFO] === Polymarket Wallet Screener ===
00:49:50 [INFO]   Min trades: 20
00:49:50 [INFO]   Min win rate: 55%
00:49:50 [INFO]   Min PnL: $1000
00:49:50 [INFO]   Fetch limit: 1000 trades
00:49:50 [INFO]   Top wallets: 20
00:49:50 [INFO]   Markets to scan: 30
00:49:50 [INFO] Fetching active markets...
00:49:51 [INFO] Found 60 token IDs across 30 markets
00:49:57 [INFO]   Fetched 10/60 tokens, 0 trades so far...
00:50:03 [INFO]   Fetched 20/60 tokens, 0 trades so far...
00:50:10 [INFO]   Fetched 30/60 tokens, 0 trades so far...
00:50:17 [INFO]   Fetched 40/60 tokens, 0 trades so far...
00:50:24 [INFO]   Fetched 50/60 tokens, 0 trades so far...
00:50:30 [INFO]   Fetched 60/60 tokens, 0 trades so far...
00:50:31 [INFO] Total raw trades fetched: 0
00:50:31 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-14 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
00:27:21 [INFO] === Polymarket Wallet Screener ===
00:27:21 [INFO]   Min trades: 20
00:27:21 [INFO]   Min win rate: 55%
00:27:21 [INFO]   Min PnL: $1000
00:27:21 [INFO]   Fetch limit: 1000 trades
00:27:21 [INFO]   Top wallets: 20
00:27:21 [INFO]   Markets to scan: 30
00:27:21 [INFO] Fetching active markets...
00:27:22 [INFO] Found 60 token IDs across 30 markets
00:27:28 [INFO]   Fetched 10/60 tokens, 0 trades so far...
00:27:34 [INFO]   Fetched 20/60 tokens, 0 trades so far...
00:27:41 [INFO]   Fetched 30/60 tokens, 0 trades so far...
00:27:48 [INFO]   Fetched 40/60 tokens, 0 trades so far...
00:27:54 [INFO]   Fetched 50/60 tokens, 0 trades so far...
00:28:01 [INFO]   Fetched 60/60 tokens, 0 trades so far...
00:28:01 [INFO] Total raw trades fetched: 0
00:28:01 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-15 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
06:01:58 [INFO] === Polymarket Wallet Screener ===
06:01:58 [INFO]   Min trades: 20
06:01:58 [INFO]   Min win rate: 55%
06:01:58 [INFO]   Min PnL: $1000
06:01:58 [INFO]   Fetch limit: 1000 trades
06:01:58 [INFO]   Top wallets: 20
06:01:58 [INFO]   Markets to scan: 30
06:01:58 [INFO] Fetching active markets...
06:01:58 [INFO] Found 60 token IDs across 30 markets
06:02:04 [INFO]   Fetched 10/60 tokens, 0 trades so far...
06:02:09 [INFO]   Fetched 20/60 tokens, 0 trades so far...
06:02:15 [INFO]   Fetched 30/60 tokens, 0 trades so far...
06:02:21 [INFO]   Fetched 40/60 tokens, 0 trades so far...
06:02:27 [INFO]   Fetched 50/60 tokens, 0 trades so far...
06:02:33 [INFO]   Fetched 60/60 tokens, 0 trades so far...
06:02:34 [INFO] Total raw trades fetched: 0
06:02:34 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-16 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
04:03:38 [INFO] === Polymarket Wallet Screener ===
04:03:38 [INFO]   Min trades: 20
04:03:38 [INFO]   Min win rate: 55%
04:03:38 [INFO]   Min PnL: $1000
04:03:38 [INFO]   Fetch limit: 1000 trades
04:03:38 [INFO]   Top wallets: 20
04:03:38 [INFO]   Markets to scan: 30
04:03:38 [INFO] Fetching active markets...
04:03:38 [INFO] Found 60 token IDs across 30 markets
04:03:43 [INFO]   Fetched 10/60 tokens, 0 trades so far...
04:03:49 [INFO]   Fetched 20/60 tokens, 0 trades so far...
04:03:55 [INFO]   Fetched 30/60 tokens, 0 trades so far...
04:04:01 [INFO]   Fetched 40/60 tokens, 0 trades so far...
04:04:07 [INFO]   Fetched 50/60 tokens, 0 trades so far...
04:04:13 [INFO]   Fetched 60/60 tokens, 0 trades so far...
04:04:13 [INFO] Total raw trades fetched: 0
04:04:13 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-16 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
19:15:38 [INFO] === Polymarket Wallet Screener ===
19:15:38 [INFO]   Min trades: 20
19:15:38 [INFO]   Min win rate: 55%
19:15:38 [INFO]   Min PnL: $1000
19:15:38 [INFO]   Fetch limit: 1000 trades
19:15:38 [INFO]   Top wallets: 20
19:15:38 [INFO]   Markets to scan: 30
19:15:38 [INFO] Fetching active markets...
19:15:38 [INFO] Found 60 token IDs across 30 markets
19:15:44 [INFO]   Fetched 10/60 tokens, 0 trades so far...
19:15:50 [INFO]   Fetched 20/60 tokens, 0 trades so far...
19:15:56 [INFO]   Fetched 30/60 tokens, 0 trades so far...
19:16:02 [INFO]   Fetched 40/60 tokens, 0 trades so far...
19:16:08 [INFO]   Fetched 50/60 tokens, 0 trades so far...
19:16:14 [INFO]   Fetched 60/60 tokens, 0 trades so far...
19:16:15 [INFO] Total raw trades fetched: 0
19:16:15 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-17 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
15:35:23 [INFO] === Polymarket Wallet Screener ===
15:35:23 [INFO]   Min trades: 20
15:35:23 [INFO]   Min win rate: 55%
15:35:23 [INFO]   Min PnL: $1000
15:35:23 [INFO]   Fetch limit: 1000 trades
15:35:23 [INFO]   Top wallets: 20
15:35:23 [INFO]   Markets to scan: 30
15:35:23 [INFO] Fetching active markets...
15:35:23 [INFO] Found 60 token IDs across 30 markets
15:35:29 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:35:36 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:35:43 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:35:49 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:35:56 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:36:02 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:36:03 [INFO] Total raw trades fetched: 0
15:36:03 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-18 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
15:34:17 [INFO] === Polymarket Wallet Screener ===
15:34:17 [INFO]   Min trades: 20
15:34:17 [INFO]   Min win rate: 55%
15:34:17 [INFO]   Min PnL: $1000
15:34:17 [INFO]   Fetch limit: 1000 trades
15:34:17 [INFO]   Top wallets: 20
15:34:17 [INFO]   Markets to scan: 30
15:34:17 [INFO] Fetching active markets...
15:34:17 [INFO] Found 60 token IDs across 30 markets
15:34:23 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:34:30 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:34:36 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:34:43 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:34:49 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:34:56 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:34:56 [INFO] Total raw trades fetched: 0
15:34:56 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-19 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
14:51:19 [INFO] === Polymarket Wallet Screener ===
14:51:19 [INFO]   Min trades: 20
14:51:19 [INFO]   Min win rate: 55%
14:51:19 [INFO]   Min PnL: $1000
14:51:19 [INFO]   Fetch limit: 1000 trades
14:51:19 [INFO]   Top wallets: 20
14:51:19 [INFO]   Markets to scan: 30
14:51:19 [INFO] Fetching active markets...
14:51:19 [INFO] Found 60 token IDs across 30 markets
14:51:25 [INFO]   Fetched 10/60 tokens, 0 trades so far...
14:51:32 [INFO]   Fetched 20/60 tokens, 0 trades so far...
14:51:38 [INFO]   Fetched 30/60 tokens, 0 trades so far...
14:51:45 [INFO]   Fetched 40/60 tokens, 0 trades so far...
14:51:51 [INFO]   Fetched 50/60 tokens, 0 trades so far...
14:51:58 [INFO]   Fetched 60/60 tokens, 0 trades so far...
14:51:58 [INFO] Total raw trades fetched: 0
14:51:58 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-20 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
15:01:14 [INFO] === Polymarket Wallet Screener ===
15:01:14 [INFO]   Min trades: 20
15:01:14 [INFO]   Min win rate: 55%
15:01:14 [INFO]   Min PnL: $1000
15:01:14 [INFO]   Fetch limit: 1000 trades
15:01:14 [INFO]   Top wallets: 20
15:01:14 [INFO]   Markets to scan: 30
15:01:14 [INFO] Fetching active markets...
15:01:14 [INFO] Found 60 token IDs across 30 markets
15:01:20 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:01:26 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:01:33 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:01:40 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:01:46 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:01:53 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:01:53 [INFO] Total raw trades fetched: 0
15:01:53 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-21 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
18:35:02 [INFO] === Polymarket Wallet Screener ===
18:35:02 [INFO]   Min trades: 20
18:35:02 [INFO]   Min win rate: 55%
18:35:02 [INFO]   Min PnL: $1000
18:35:02 [INFO]   Fetch limit: 1000 trades
18:35:02 [INFO]   Top wallets: 20
18:35:02 [INFO]   Markets to scan: 30
18:35:02 [INFO] Fetching active markets...
18:35:02 [INFO] Found 60 token IDs across 30 markets
18:35:08 [INFO]   Fetched 10/60 tokens, 0 trades so far...
18:35:14 [INFO]   Fetched 20/60 tokens, 0 trades so far...
18:35:21 [INFO]   Fetched 30/60 tokens, 0 trades so far...
18:35:28 [INFO]   Fetched 40/60 tokens, 0 trades so far...
18:35:34 [INFO]   Fetched 50/60 tokens, 0 trades so far...
18:35:41 [INFO]   Fetched 60/60 tokens, 0 trades so far...
18:35:41 [INFO] Total raw trades fetched: 0
18:35:41 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-22 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
16:27:59 [INFO] === Polymarket Wallet Screener ===
16:27:59 [INFO]   Min trades: 20
16:27:59 [INFO]   Min win rate: 55%
16:27:59 [INFO]   Min PnL: $1000
16:27:59 [INFO]   Fetch limit: 1000 trades
16:27:59 [INFO]   Top wallets: 20
16:27:59 [INFO]   Markets to scan: 30
16:27:59 [INFO] Fetching active markets...
16:28:00 [INFO] Found 60 token IDs across 30 markets
16:28:06 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:28:12 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:28:19 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:28:26 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:28:32 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:28:39 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:28:39 [INFO] Total raw trades fetched: 0
16:28:39 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-23 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
16:15:12 [INFO] === Polymarket Wallet Screener ===
16:15:12 [INFO]   Min trades: 20
16:15:12 [INFO]   Min win rate: 55%
16:15:12 [INFO]   Min PnL: $1000
16:15:12 [INFO]   Fetch limit: 1000 trades
16:15:12 [INFO]   Top wallets: 20
16:15:12 [INFO]   Markets to scan: 30
16:15:12 [INFO] Fetching active markets...
16:15:12 [INFO] Found 60 token IDs across 30 markets
16:15:18 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:15:24 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:15:30 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:15:36 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:15:42 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:15:48 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:15:49 [INFO] Total raw trades fetched: 0
16:15:49 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-24 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
16:05:59 [INFO] === Polymarket Wallet Screener ===
16:05:59 [INFO]   Min trades: 20
16:05:59 [INFO]   Min win rate: 55%
16:05:59 [INFO]   Min PnL: $1000
16:05:59 [INFO]   Fetch limit: 1000 trades
16:05:59 [INFO]   Top wallets: 20
16:05:59 [INFO]   Markets to scan: 30
16:05:59 [INFO] Fetching active markets...
16:05:59 [INFO] Found 60 token IDs across 30 markets
16:06:05 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:06:11 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:06:17 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:06:23 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:06:29 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:06:35 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:06:36 [INFO] Total raw trades fetched: 0
16:06:36 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-25 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
16:12:27 [INFO] === Polymarket Wallet Screener ===
16:12:27 [INFO]   Min trades: 20
16:12:27 [INFO]   Min win rate: 55%
16:12:27 [INFO]   Min PnL: $1000
16:12:27 [INFO]   Fetch limit: 1000 trades
16:12:27 [INFO]   Top wallets: 20
16:12:27 [INFO]   Markets to scan: 30
16:12:27 [INFO] Fetching active markets...
16:12:27 [INFO] Found 60 token IDs across 30 markets
16:12:33 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:12:39 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:12:45 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:12:52 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:12:58 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:13:04 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:13:05 [INFO] Total raw trades fetched: 0
16:13:05 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-26 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
15:30:09 [INFO] === Polymarket Wallet Screener ===
15:30:09 [INFO]   Min trades: 20
15:30:09 [INFO]   Min win rate: 55%
15:30:09 [INFO]   Min PnL: $1000
15:30:09 [INFO]   Fetch limit: 1000 trades
15:30:09 [INFO]   Top wallets: 20
15:30:09 [INFO]   Markets to scan: 30
15:30:09 [INFO] Fetching active markets...
15:30:10 [INFO] Found 60 token IDs across 30 markets
15:30:15 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:30:21 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:30:27 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:30:33 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:30:39 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:30:45 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:30:46 [INFO] Total raw trades fetched: 0
15:30:46 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-27 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
15:50:35 [INFO] === Polymarket Wallet Screener ===
15:50:35 [INFO]   Min trades: 20
15:50:35 [INFO]   Min win rate: 55%
15:50:35 [INFO]   Min PnL: $1000
15:50:35 [INFO]   Fetch limit: 1000 trades
15:50:35 [INFO]   Top wallets: 20
15:50:35 [INFO]   Markets to scan: 30
15:50:35 [INFO] Fetching active markets...
15:50:35 [INFO] Found 60 token IDs across 30 markets
15:50:41 [INFO]   Fetched 10/60 tokens, 0 trades so far...
15:50:47 [INFO]   Fetched 20/60 tokens, 0 trades so far...
15:50:54 [INFO]   Fetched 30/60 tokens, 0 trades so far...
15:51:00 [INFO]   Fetched 40/60 tokens, 0 trades so far...
15:51:06 [INFO]   Fetched 50/60 tokens, 0 trades so far...
15:51:13 [INFO]   Fetched 60/60 tokens, 0 trades so far...
15:51:13 [INFO] Total raw trades fetched: 0
15:51:13 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-28 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
19:42:53 [INFO] === Polymarket Wallet Screener ===
19:42:53 [INFO]   Min trades: 20
19:42:53 [INFO]   Min win rate: 55%
19:42:53 [INFO]   Min PnL: $1000
19:42:53 [INFO]   Fetch limit: 1000 trades
19:42:53 [INFO]   Top wallets: 20
19:42:53 [INFO]   Markets to scan: 30
19:42:53 [INFO] Fetching active markets...
19:42:53 [INFO] Found 60 token IDs across 30 markets
19:42:59 [INFO]   Fetched 10/60 tokens, 0 trades so far...
19:43:06 [INFO]   Fetched 20/60 tokens, 0 trades so far...
19:43:12 [INFO]   Fetched 30/60 tokens, 0 trades so far...
19:43:19 [INFO]   Fetched 40/60 tokens, 0 trades so far...
19:43:26 [INFO]   Fetched 50/60 tokens, 0 trades so far...
19:43:32 [INFO]   Fetched 60/60 tokens, 0 trades so far...
19:43:33 [INFO] Total raw trades fetched: 0
19:43:33 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-29 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
16:56:09 [INFO] === Polymarket Wallet Screener ===
16:56:09 [INFO]   Min trades: 20
16:56:09 [INFO]   Min win rate: 55%
16:56:09 [INFO]   Min PnL: $1000
16:56:09 [INFO]   Fetch limit: 1000 trades
16:56:09 [INFO]   Top wallets: 20
16:56:09 [INFO]   Markets to scan: 30
16:56:09 [INFO] Fetching active markets...
16:56:09 [INFO] Found 60 token IDs across 30 markets
16:56:14 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:56:20 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:56:27 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:56:33 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:56:39 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:56:45 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:56:45 [INFO] Total raw trades fetched: 0
16:56:45 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-30 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
19:40:34 [INFO] === Polymarket Wallet Screener ===
19:40:34 [INFO]   Min trades: 20
19:40:34 [INFO]   Min win rate: 55%
19:40:34 [INFO]   Min PnL: $1000
19:40:34 [INFO]   Fetch limit: 1000 trades
19:40:34 [INFO]   Top wallets: 20
19:40:34 [INFO]   Markets to scan: 30
19:40:34 [INFO] Fetching active markets...
19:40:34 [INFO] Found 60 token IDs across 30 markets
19:40:40 [INFO]   Fetched 10/60 tokens, 0 trades so far...
19:40:47 [INFO]   Fetched 20/60 tokens, 0 trades so far...
19:40:53 [INFO]   Fetched 30/60 tokens, 0 trades so far...
19:41:00 [INFO]   Fetched 40/60 tokens, 0 trades so far...
19:41:06 [INFO]   Fetched 50/60 tokens, 0 trades so far...
19:41:13 [INFO]   Fetched 60/60 tokens, 0 trades so far...
19:41:14 [INFO] Total raw trades fetched: 0
19:41:14 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2026-12-31 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
16:57:27 [INFO] === Polymarket Wallet Screener ===
16:57:27 [INFO]   Min trades: 20
16:57:27 [INFO]   Min win rate: 55%
16:57:27 [INFO]   Min PnL: $1000
16:57:27 [INFO]   Fetch limit: 1000 trades
16:57:27 [INFO]   Top wallets: 20
16:57:27 [INFO]   Markets to scan: 30
16:57:27 [INFO] Fetching active markets...
16:57:27 [INFO] Found 60 token IDs across 30 markets
16:57:32 [INFO]   Fetched 10/60 tokens, 0 trades so far...
16:57:38 [INFO]   Fetched 20/60 tokens, 0 trades so far...
16:57:44 [INFO]   Fetched 30/60 tokens, 0 trades so far...
16:57:50 [INFO]   Fetched 40/60 tokens, 0 trades so far...
16:57:56 [INFO]   Fetched 50/60 tokens, 0 trades so far...
16:58:02 [INFO]   Fetched 60/60 tokens, 0 trades so far...
16:58:03 [INFO] Total raw trades fetched: 0
16:58:03 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```

## 2027-01-01 — Automated Pipeline Run

**New PMXT files:** 0

### Wallet screening
```
17:04:17 [INFO] === Polymarket Wallet Screener ===
17:04:17 [INFO]   Min trades: 20
17:04:17 [INFO]   Min win rate: 55%
17:04:17 [INFO]   Min PnL: $1000
17:04:17 [INFO]   Fetch limit: 1000 trades
17:04:17 [INFO]   Top wallets: 20
17:04:17 [INFO]   Markets to scan: 30
17:04:17 [INFO] Fetching active markets...
17:04:17 [INFO] Found 60 token IDs across 30 markets
17:04:23 [INFO]   Fetched 10/60 tokens, 0 trades so far...
17:04:29 [INFO]   Fetched 20/60 tokens, 0 trades so far...
17:04:36 [INFO]   Fetched 30/60 tokens, 0 trades so far...
17:04:42 [INFO]   Fetched 40/60 tokens, 0 trades so far...
17:04:49 [INFO]   Fetched 50/60 tokens, 0 trades so far...
17:04:55 [INFO]   Fetched 60/60 tokens, 0 trades so far...
17:04:56 [INFO] Total raw trades fetched: 0
17:04:56 [ERROR] No trades returned. The CLOB API may not expose wallet addresses in this endpoint. Consider using Polygon RPC or Dune Analytics as alternative data sources.
```
