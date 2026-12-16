<img src="xva_app/assets/mark.svg" alt="" width="44" align="left">

# xVA · Counterparty Risk & Pricing

**What is a new trade worth inside an existing netting set?** This Streamlit application prices USD and EUR swaps, European swaptions and EUR/USD forwards, measures future exposure and shows how a proposed trade changes the bank's risk, funding and capital charges.

In the opening example, a USD 50m payer swap costs **54,332 USD** in standalone adjustments. Adding it to an existing agreement **improves** the bank's valuation by **51,201 USD** at the clean par coupon. The difference comes from the positions already on the book.

[Open the live demo](https://xva-calculator.streamlit.app/) · [Run locally](#run-locally) · [Price the swap](#price-the-swap) · [Validation](#validation) · [Technical guides](#technical-guides)

![Synthetic portfolio with the exposure distribution, signed valuation bridge, counterparty concentration and proposed trade](guide/images/overview.png)

*Independent project by Lucas-Aleksander Fürjes. The screenshots and examples use fictional counterparties and a deterministic synthetic market. No subscription, account or external data file is required.*

## Run locally

From the repository root, use a fresh Python 3.11–3.13 environment. The installation includes the numerical library, interface, reporting packages and local fonts.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -I -c "import xva_core.engine, xva_app.views"
streamlit run xva_app/app.py
```

Open [localhost:8501](http://localhost:8501). The first page is already valued. **Follow the trade** explains the opening example in five steps. For PowerShell, private workbook setup, Community Cloud and rollback see the [operator guide](guide/deployment.md).

For a terminal run, the following commands reproduce the default price and optionally write the PDF, Excel, CSV and replay files into an ignored directory.

```sh
python examples/run_demo.py --solve
python examples/run_demo.py --solve --out local/demo
```

## Price the swap

Open **Deal pricing**. The bank pays fixed for five years on USD 50m with Aster Metals under AST-01. The book already includes a larger receive-fixed swap. The proposal starts at the clean par rate of 3.56038%. The current and proposed portfolios use the same event dates and random innovations.

![Pre-trade ticket with before and after exposure, a repriced break-even coupon and the contribution of each adjustment](guide/images/incremental.png)

| Bank-side result | Before | After | Change |
|---|---:|---:|---:|
| CVA | −94,519 | −63,218 | +31,301 |
| DVA | +27,428 | +13,153 | −14,275 |
| FVA | −23,578 | −15,804 | +7,774 |
| MVA | −2,811 | −2,811 | 0 |
| KVA | −97,645 | −71,244 | +26,401 |
| **Total xVA, USD** | **−191,126** | **−139,924** | **+51,201** |
| Peak PFE 95% | 6.63m | 3.44m | −3.19m |
| SA-CCR EAD | 5.98m | 4.43m | −1.55m |

Amounts are rounded separately. The positive incremental xVA has a paired Monte Carlo standard error of 595 USD. The loss of some DVA offsets part of the CVA, funding and capital improvements. The total shared-set effect relative to trading alone is **105,533 USD**. Removing collateral from the CVA comparison isolates **66,714 USD** of netting benefit.

1. With the ticket at par, each coupon bp is worth 22,702.68 USD. Holding the incremental adjustment fixed gives **+2.255 bp** and an indicative coupon of **3.58294%**. The bank can afford to pay a higher coupon because the hedge saves costs elsewhere.
2. Select **Solve with repricing**. Updating exposure and costs at each strike gives **3.58441%**, or **+2.403 bp**. The fixed-sample residual is −0.38 USD. This numerical tolerance excludes market and model uncertainty.
3. Switch the bank to receive fixed or try a different agreement. Check the exposure shape and credit terms before booking. **Add to portfolio** commits the ticket and any revised terms to the current session.

See the [calculation and sign conventions](guide/economics.md) for the corresponding EUR/USD pip conversion and the distinction between clean, bilateral and internally adjusted prices.

## Read the exposure

![Profile with current and unsecured exposure, positive and negative means, quantiles and the separate CVA effects of netting and margin](guide/images/exposure.png)

In **Exposure → Profile → No CSA**, the dashed unsecured 95% quantile peaks at 11.35m USD. With the current agreements it peaks at 6.63m. The two peaks occur at different dates. The **95% CI** view adds the sampling error of the 95% PFE and the EPE. The steps in the lines reflect settlements and margin flows. Economic PFE is a path quantile, while the regulatory measure in **SA-CCR** is a supervisory add-on times a multiplier.

| Explore | What to try |
|---|---|
| **Portfolio** | Edit, duplicate or remove a position. Import files in local mode. Load *Offset & netting* and move one swap to the other legal set, or *Rate options* to see sold and bought swaptions under a CSA. |
| **Deal pricing** | Compare standalone, matched before and after books. Inspect clean value, incremental xVA, EAD and the all-in rate, outright or premium. Price a swaption against its ATM volatility. |
| **Exposure** | Change the call frequency, threshold, minimum transfer, margin period or initial margin. Examine balances and remove-one-trade contributions. |
| **xVA** | Reconcile five components, compare wrong-way dependence with independence and inspect sampling intervals. |
| **Risk & stress** | Run 12 stress scenarios and 12 finite differences, inspect four curve families by tenor or target one client's credit. |
| **Market data** | Inspect par, zero, discount, forward, CDS and survival curves, FX volatilities, swaption residuals and assumed parameters. |
| **SA-CCR** | Trace signed effective notionals to hedging sets, replacement cost, multiplier and capped EAD. |
| **Methods** | Check equations, assumptions, run settings, identifiers and model limits. |
| **Export** | Download a reconciled PDF, Excel workbook, position and exposure CSVs or a synthetic replay JSON. |

## Financial scope

* **Market and measure.** One overnight curve per currency projects and discounts swaps whose floating coupons compound SOFR or €STR in arrears. Two curve-fitted one-factor Hull–White processes drive rates. EUR/USD is lognormal under the USD measure, with a spot volatility term structure bootstrapped to ten ATM quotes and a foreign-rate quanto correction. The joint Gaussian step includes both integrated rates. Future clean marks use conditional bonds and the interest accrued so far. European swaptions have a closed form in the same model and settle into the underlying swap.
* **Credit and collateral.** Refit piecewise-constant hazards to running CDS quotes. Base defaults compete independently of each other and of markets. Offset within each agreement before applying collateral. Accrue reusable USD VM, track MTA history and include unpaid cash through close-out. IM is fixed, symmetric and segregated. A separate wrong-way stress preserves marginal survival.
* **Valuation.** Bank-side adjusted value equals clean MTM plus signed CVA, DVA, FVA, MVA and KVA. Discount stochastic exposures path by path. The default opening book has 1,582,721.46 USD clean and 1,391,595.80 USD adjusted. FVA, MVA and KVA represent explicit internal policies.
* **Limits.** No separate projection curve, cross-currency basis, volatility smile, Bermudan exercise, actual business-day calendar, dynamic SIMM, recursive funding or full capital projection. The SA-CCR calculation covers a defined bilateral rates and FX subset. It does not certify regulatory compliance, produce RWA or provide executable quotes.

### Market data and privacy

**Synthetic Demo** runs offline after installation. **Custom Market Data** accepts a documented CSV or XLSX table. The separate **Local Market Snapshot** workflow requires an opted-in loopback server. A missing volatility remains visible. An IBOR swaption grid cannot calibrate an overnight index by relabelling it.

The public demo uses synthetic quotes and history. It accepts no file uploads. Use fictional trade terms only. Portfolio files, custom market tables and histories require the same local setup as snapshots. Keep confidential files outside the repository and work on a trusted local machine. The application disables downloads for imported markets and applied user histories. See [market conventions](guide/market.md) and [local setup](guide/deployment.md#private-snapshot-on-a-trusted-machine).

## Architecture

`xva_core` holds contracts, curves, conditional pricers, simulation, collateral, economics, SA-CCR, scenario analysis and reporting. Python programs can use the engine without Streamlit. `xva_app` owns navigation, session state, charts and presentation. A successful revaluation invalidates dependent analyses. Display controls reuse stored results. [Module map and examples](guide/architecture.md).

```python
from xva_core.curves import synthetic_market
from xva_core.deal import incremental
from xva_core.domain import Settings
from xva_core.portfolios import candidate, preset

market = synthetic_market()
book = preset("Cross-asset", market)
settings = Settings(paths=2048, seed=1729)
deal = incremental(book, candidate(book, market, settings), market, settings)
print(deal.delta.items(), deal.shift, deal.uncertainty.se)
```

## Validation

```sh
python -m pip install ".[ui,dev,benchmark,browser]"
python -I -c "import xva_core.engine, xva_app.views"
python -m ruff check .
python -m ruff format --check .
python -m mypy xva_core xva_app
python -m pytest -q -W error --cov=xva_core --cov-branch --cov-fail-under=95
python -m playwright install chromium
python examples/check_browser.py --exercise
python examples/cross_check.py --paths 16384
python examples/check_numerics.py --runs 16
python examples/benchmark.py --paths 2048 --repeat 5 --full
```

The [workflow](https://github.com/L-A-Furjes/xva-calculator/actions/workflows/ci.yml) runs **more than 430 tests** on Python 3.11, 3.12 and 3.13, with **98% core coverage including branches**. Comparisons include QuantLib bonds, swaps and swaptions, analytic exposure benchmarks, future-path perturbation, a cash and margin ledger, and Basel examples.

[A second implementation](examples/cross_check.py) values three books again from the raw quotes, with its own curves, paths, prices and margin calls. The nine simulated charges agree within 2.2 standard errors at 16,384 paths on each side. Writing it exposed a 6% bias in the FVA of daily margined sets, now corrected. See [replication, sampling error and browser checks](guide/validation.md).

On macOS arm64, CPython 3.11.15, NumPy 2.4.6 and SciPy 1.17.1, the 2,048-path case with 906 state dates took a median **0.216 s** for one portfolio and **0.293 s** for a three-book ticket over five warm repetitions. These figures exclude imports and UI rendering. For sensitivity review, use multiple seeds and larger runs. The 99th percentile is sparse at the demo size.

## Technical guides

| Topic | Guide |
|---|---|
| What changed and why | [Audit](guide/audit.md) · [Architecture and file formats](guide/architecture.md) |
| Instrument and model definitions | [Market construction](guide/market.md) · [Conditional pricing](guide/model.md) |
| Portfolio economics | [Credit, margin, funding and pricing](guide/economics.md) · [SA-CCR](guide/capital.md) |
| Reconciliation | [PDF report](guide/pdf.md) · [Excel workbook](guide/excel.md) |
| Verification and release | [Validation](guide/validation.md) · [Deployment and recovery](guide/deployment.md) |

## Selected references

The model follows [Hull and White on interest-rate derivatives](https://doi.org/10.1093/rfs/3.4.573) and the deterministic-volatility case of [Grzelak and Oosterlee on FX and stochastic rates](https://ir.cwi.nl/pub/18789/18789D.pdf#page=6). Credit timing follows [Brigo, Buescu and Morini](https://arxiv.org/abs/1106.3496). The discussion of internal charges draws on [Albanese, Caenazzo and Crépey](https://link.springer.com/article/10.1186/s41546-017-0019-2). The regulatory calculation refers to the [Basel Framework CRE52](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/52/inforce/2023-01-01/published/2020-06-05) and [CRE99 examples](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/99/inforce/2023-01-01/published/2020-03-27).

[MIT licence](LICENSE) · Local font files carry their own [Inter](xva_app/static/Inter-LICENSE.txt) and [IBM Plex](xva_app/static/IBMPlexMono-LICENSE.txt) licences.
