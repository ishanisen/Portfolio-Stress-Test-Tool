# Portfolio Stress Test Tool

A Monte Carlo stress tester for the Dalhousie Investment Society's portfolios. It answers three questions:

1. How are our portfolios doing?
2. Are we managing risk properly?
3. Could our portfolios survive a serious market crash?

The tool reads each fund's trade log and simulates 10,000 possible futures for the portfolio. It can use calm-market behaviour or the volatility and correlations of a past crisis (dot-com, 2008, COVID). It then reports how much could be lost. Everything runs from saved files and free Yahoo Finance prices, so no Bloomberg terminal is needed.

## Quick start

Requires Python 3.11+ (developed on 3.13).

```powershell
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Put the funds' trade logs (`.xlsx`) in `data/trade_logs/`, then start the dashboard:

```powershell
streamlit run app.py
```

It opens at http://localhost:8501. The first run downloads price history from 1999 onwards and saves it, which can take a minute. Later runs reuse the saved prices.

## How it works

```
trade log ──> holdings ──> price history ──> calibration ──> simulation ──> risk metrics ──> dashboard
 (.xlsx)     (signed %     (Yahoo Finance,    (volatility,     (10,000 GBM      (VaR, ES,
              of NAV)       with proxies)      correlation)     paths)           drawdown)
```

1. **Holdings.** Open trades are read from the fund's trade log and turned into signed weights as a share of NAV (shorts are negative). Open trades in the same ticker are added together.
2. **Prices.** Each holding gets a daily price history. Stocks use their own ticker, and futures and FX pairs are mapped automatically. Bonds and other instruments Yahoo cannot price use a stand-in from the proxy map (see below).
3. **Calibration.** Volatility and correlations come from the scenario's window of history. Correlations use Ledoit-Wolf shrinkage, which keeps the matrix valid even for short crisis windows.
4. **Simulation.** Correlated geometric Brownian motion, buy-and-hold, with no rebalancing. Uninvested NAV is cash earning zero.
5. **Metrics.** Losses at the end of the horizon, and drawdowns along the way, measured across all simulated paths.

### Scenarios

| Scenario | Calibration window |
|---|---|
| Normal market | Last 2 years of data |
| Dot-com crash | 2000-03-10 to 2002-10-09 |
| 2008 financial crisis | 2007-10-09 to 2009-03-09 |
| COVID crash | 2020-02-19 to 2020-03-23 |

A crisis scenario changes the model's **inputs** (volatility and correlation), not just its label. By default every scenario uses a **1-month horizon** (21 trading days) and **zero expected return**. That way the results show what volatility and correlation alone can do, and scenarios can be compared side by side.

### Risk metrics

All figures are shares of NAV, with losses shown as positive numbers.

| Metric | Meaning |
|---|---|
| VaR 95% / 99% | Loss exceeded in only 1 in 20 (or 1 in 100) simulated periods |
| Expected shortfall 95% / 99% | Average loss in the worst 5% (or 1%) of periods |
| Chance of a loss | Share of periods that end below where they started |
| Worst drawdown | Largest peak-to-trough fall along any simulated path |
| Risk contribution | Each position's share of portfolio variance (hedges are negative) |

## The dashboard

- **Sidebar.** Pick a saved fund, or upload a trade log (`.xlsx`, or a CSV export of the Trade Log sheet) or a holdings CSV. Choose the scenario, horizon, number of simulations, expected-return setting, random seed, loss limit, FX rates to CAD (fetched live, editable) and any trades to leave out.
- **Headline.** A one-sentence summary, a check of VaR and expected shortfall against the loss limit, and the key metrics.
- **Tabs:**
  - **Simulated paths:** a fan chart of percentile bands.
  - **Loss distribution:** a histogram with VaR, ES and the loss limit marked.
  - **Risk by holding:** each position's risk contribution, with a holdings table.
  - **Correlation:** a heatmap.
  - **Compare scenarios:** all four scenarios with the same settings.
  - **Data checks:** rows left out, warnings, and an editor for the proxy map.
- Results can be downloaded as JSON or saved to `results/`.

## Command line

The same stress test runs without the dashboard:

```powershell
python -m src.runner long_short --scenario gfc
python -m src.runner global_macro --scenario all --fx USD=1.4245 EUR=1.5579
python -m src.runner commodities --scenario covid --horizon 63 --sims 25000
```

The first argument is a portfolio name (`long_short`, `commodities`, `global_macro`) or a path to a trade log. Run `python -m src.runner --help` for every option. Results are saved to `results/<portfolio>_<scenario>.json`.

From Python:

```python
from src.runner import run_stress_test
results = run_stress_test("long_short", scenario="gfc", fx_to_cad={"USD": 1.4245})
```

## Data

```
data/
├── trade_logs/      the funds' .xlsx trade logs (git-ignored)
├── proxy_map.csv    stand-in price tickers for holdings Yahoo cannot price
└── prices/          downloaded price cache (git-ignored; delete to force a fresh download)
results/             saved results (git-ignored)
```

### Trade logs

The format is detected from the columns, and the runner finds each fund's log by file name. "long" and "short" find the long/short log, "commodit" the commodities log, and "macro" the global macro log. Only rows with Status **Open** are used. Open rows the engine cannot use are skipped and listed with a reason, so one bad row never stops the whole portfolio:

- options (they need a delta-adjusted size first)
- spread / pairs trades (log each leg on its own row)
- rows with no trade ID, ticker, direction or size
- single trades over 50% of NAV (almost always a units mistake)

Sizes are taken from **% of NAV**. If that is blank, they are worked out from notional ÷ NAV or price × quantity ÷ NAV. The fund's NAV and position limits are read from the Fund Parameters sheet. Sizes the log keeps in another currency are converted to CAD with the FX rates you give.

### Holdings CSV

A simpler alternative to a trade log, which can be uploaded in the dashboard:

```csv
ticker,weight_pct_nav,name,sector
MU,8.3,Micron Technology,Technology
PEP,-1.2,PepsiCo,Consumer Staples
```

`weight_pct_nav` is the signed % of NAV (shorts negative). Weights do not need to add up to 100, because the rest is treated as cash.

### Proxy map

`data/proxy_map.csv` says which Yahoo Finance ticker stands in for a holding:

```csv
holding,price_ticker,history_proxy,note
T 4.75 09/30/28,SHY,VFISX,Short Treasury: 1-3y Treasury ETF; Vanguard fund before 2002
MRNA,MRNA,XLV,IPO Dec 2018; US health care ETF before that
```

- **price_ticker** is the price series used for the holding. Without a row in the map, these rules apply:
  - futures codes such as `GCZ6` use the continuous front month (`GC=F`)
  - FX pairs such as `GBP/CAD` use the spot rate (`GBPCAD=X`)
  - stocks use their own ticker
  - bonds always need a row in the map
- **history_proxy** fills in the years before a holding started trading, so crisis windows can still use it. The holding's own prices are always used for every day it actually traded.

The map can be edited in the dashboard's **Data checks** tab. The current map is a first pass by asset class and should be reviewed. Holdings that share a proxy move together exactly in the simulation.

## Limitations

- **Normal returns.** Geometric Brownian motion assumes calm, normally distributed returns, so it tends to **understate crash losses** and fat tails. The crisis scenarios reduce this by using crisis volatility and correlation, but do not remove it.
- **Short windows.** The COVID window has only about 23 trading days, so its estimates are less precise.
- **No currency risk.** Prices are in each holding's own currency, so FX moves are not simulated, only used to convert position sizes.
- **Proxies are approximations.** A bond priced with a bond ETF behaves like the ETF, not the specific issue.
- **Buy and hold.** Positions are fixed at the start, with no rebalancing, stops or roll costs.
- **Options are left out** until they are logged with a delta-adjusted size.

## Project structure

```
app.py                 Streamlit dashboard (layout only)
src/
├── data_loader.py     read and check trade logs and holdings CSVs
├── prices.py          map holdings to price tickers, download and cache prices
├── calibration.py     volatility, correlation and drift for each scenario
├── simulation.py      correlated GBM Monte Carlo engine
├── metrics.py         VaR, expected shortfall, drawdown, risk contribution
├── runner.py          the full pipeline, from trade log to results (also a CLI)
└── dashboard.py       dashboard helpers and charts
tests/                 pytest suite (no internet needed)
```

## Tests

```powershell
python -m pytest
```

The tests use small generated trade logs and fake prices, so they run offline. `tests/test_dashboard.py` also runs `app.py` headless with Streamlit's AppTest.
