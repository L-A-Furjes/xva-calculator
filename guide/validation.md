# Validation and reproducibility

Version 2.0.0 was checked locally, on GitHub Actions and through the [public demo](https://xva-calculator.streamlit.app/). The automated suite includes the optional QuantLib comparisons. Browser interactions, workbook recalculation and print layout were checked separately.

## Reproduce the checks

From the repository root in an isolated Python environment, install the pinned UI first. The benchmark extra installs QuantLib. The optional browser check requires a Chromium installation.

```sh
python -m pip install -r requirements.txt
python -m pip install ".[ui,dev,benchmark,browser]"
python -I -c "import xva_core.engine, xva_app.views"
python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m mypy xva_core xva_app
python -m pytest -q -W error --cov=xva_core --cov-branch --cov-fail-under=95 --cov-report=term-missing
python -m playwright install chromium
python examples/check_browser.py --exercise
```

On a machine with Google Chrome installed, `python examples/check_browser.py --channel chrome --exercise` uses that browser. The script starts a temporary server on loopback and closes it on exit. To inspect the wider coverage boundary, run `python -m pytest -q -W error --cov=xva_core --cov=xva_app --cov-branch`.

| Local environment | Cases passed | Core coverage including branches |
|---|---:|---:|
| CPython 3.11.15, macOS arm64 | 350 | 98.01% |
| CPython 3.12.16, macOS arm64 | 350 | 98.01% |
| CPython 3.13.5, macOS arm64 | 350 | 98.01% |

These initial runs preceded four additional checks on the file controls. With those checks, the release passed 354 tests on CPython 3.11.15 locally and on each of Python 3.11, 3.12 and 3.13 on [Linux runners](https://github.com/L-A-Furjes/xva-calculator/actions/runs/49773450581). Core coverage including branches was 98.01% in each run. A subsequent regression test checks that an isolated launcher uses the current checkout for the UI and the pricing engine on repeated runs. The browser check exercises a synthetic-only server and a separate loopback process with file imports enabled.

Coverage measures executed source. On Python 3.11 the core report counted 3,981 statements with 49 missed and 1,094 branch opportunities with 50 missed. Coverage.py combines the two counts. With the interface also included the rounded score was **91%**. The browser process is outside that measurement. The [original line coverage](audit.md) used an older codebase and a different denominator.

## Independent tests

| Question | Check |
|---|---|
| Can a mark see future rates? | [Contracts](../tests/test_pricing_contracts.py) truncate and alter future states and replace discount histories. Tests also cover stub accruals, overnight compounding, pre/post payment marks, zero values at par, expired trades and two QuantLib swaps, one of them seasoned with past fixings. |
| Are options priced and exercised correctly? | [Swaption tests](../tests/test_swaptions.py) integrate the payoff directly for 20 contracts, including negative strikes and zero mean reversion, and compare six prices with QuantLib. They check payer less receiver against the swap on each path, the martingale through exercise, the value at expiry and the CRE99 delta. |
| Is the joint transition correct? | [Dynamics](../tests/test_pricing_dynamics.py) integrate all 25 covariance entries independently, including mixed endpoints and integrals. Check tiny and long steps, zero mean reversion, positive discounts, singular correlations and failure at overflow. |
| Is the foreign measure change correct? | Test that both a discounted domestic bond and a spot-converted EUR bond retain their time-zero expectation. Reconcile discounted cash plus remaining mark in both currencies. |
| Does market data enter the model? | [Market tests](../tests/test_curves_calibration.py) rebuild curves, reprice calibration inputs, check fitted parameters and handle absent or incompatible quotes. [FX tests](../tests/test_fx_vol.py) recover a known volatility step function and reprice all ten ATM quotes by direct quadrature. |
| Do loss and funding ledgers reconcile? | [Independent ledger](../tests/test_independent_engine.py) reconstructs mixed-currency exposures, default legs and transfer costs. [Portfolio tests](../tests/test_portfolio_engine.py) cover legal separation, margin and limiting cases. |
| Are the finite differences comparable? | [Scenario tests](../tests/test_scenarios.py) check zero shocks, bucket changes, bump sizes, name-specific credit, reuse versus full revaluation and a ticket on an extended horizon. |
| What happens at numerical boundaries? | [Additional checks](../tests/test_review_math.py) cover between-call exposure, maturity and MPOR coincidences, MTA cancellation, tiny deals, signs and exact economic offsets in KVA. |
| Is the regulatory arithmetic traceable? | [Capital tests](../tests/test_capital.py) check published CRE99 examples, deltas, time buckets, full cap recomputation, collateral orientation and hedging-set separation. See [Basel scope](capital.md). |
| Can a bad upload change the book? | [Domain and storage](../tests/test_domain_and_io.py), [quote parsing](../tests/test_curves_inputs.py), [historical samples](../tests/test_curves_history.py) and [Streamlit sessions](../tests/test_streamlit_app.py) test malformed inputs, replay, state isolation and failed edits. |
| Can an export use another run? | [PDF](../tests/test_report_pdf.py) and [Excel](../tests/test_report_excel.py) tests reconcile outputs and reject inconsistent valuation identities and restricted results. |

### Analytic benchmarks

The following measurements use the flat-curve fixtures and fixed seeds in [the dynamics tests](../tests/test_pricing_dynamics.py). They are independent of the demonstration market. Against QuantLib 1.44, 112 conditional bonds at maturity 8.83 years gave maximum absolute price errors of $1.23\times10^{-12}$ for USD and $7.58\times10^{-12}$ for EUR, rounded up. Across 12 domestic and converted-asset martingale checks the largest absolute deviation was 1.84 paired standard errors.

A forward to buy EUR 1m at 1.22 for delivery in year 7 has positive discounted exposure equal in expectation to an option price. Integrate the forward factor loadings directly and apply the Black expression. Separately, a one-payment payer swap can be checked against a bond put. Both comparisons use 32,768 paths.

| Check | Analytic USD | Monte Carlo USD | Paired SE | Error / SE |
|---|---:|---:|---:|---:|
| FX at 1.70 years | 80,763.91 | 80,398.20 | 414.14 | −0.88 |
| FX at 4.25 years | 118,781.22 | 118,249.45 | 789.16 | −0.67 |
| FX before delivery | 157,716.04 | 157,436.36 | 1,240.71 | −0.23 |
| EUR swap at expiry | 98,425.37 | 98,521.75 | 748.34 | +0.13 |

A small error in one random sample is not a proof of unbiasedness. The distributional checks complement exact identities, independent numerical integrations and information-set tests. QuantLib is a reference for selected instruments, not an independent end-to-end xVA engine.

## Demonstration price

Run `python examples/run_demo.py --solve` with the bundled **Cross-asset** market dated 30 September 2026. The synthetic book has nine trades, three names and three sets. Defaults use 2,048 paths, seed 1729 and 12 regular intervals per year. There are 926 state dates and 93 report nodes after events. The sample fingerprint is `4e4a45f3b7fe`. No external market file is involved.

| Signed bridge | USD |
|---|---:|
| Clean | 1,582,721.46 |
| CVA | −92,960.61 |
| DVA | +26,599.81 |
| FVA | −23,390.30 |
| MVA | −2,811.45 |
| KVA | −97,660.84 |
| Total xVA | −190,223.38 |
| Adjusted | 1,392,498.08 |

The portfolio xVA sampling interval is [−191,848.67, −188,598.09]. The ticket is a 5Y payer swap for USD 50m in AST-01 at the clean par coupon. Its incremental xVA is +50,953.56 with paired SE 593.29 and 95% interval [+49,789.36, +52,117.77]. The fixed-adjustment quote gives +2.2444 bp over par. Repricing each trial gives +2.3911 bp, a final coupon of 3.5842943% and residual −0.39 USD. The conditional SE of the frozen shift is about 0.026 bp. This does not measure uncertainty in the model or the repriced root.

All sums are computed before display rounding. The five individual adjustments shown to cents may differ from their displayed total by one cent. Software versions, BLAS implementations and rounding at discontinuities can affect replication.

## Sampling versus time discretisation

Run `python examples/check_numerics.py --runs 16`. The sample unit is the average of a path and its antithetic partner. For $n$ pairs of total costs $Y_i$, the standard error is $s(Y)/\sqrt n$ with sample standard deviation. The interval uses the two-sided Student quantile with $n-1$ degrees of freedom. Apply the same calculation to **within-pair changes** for a ticket. Date-wise EPE intervals are pointwise and do not give a simultaneous curve band.

The 95% PFE has its own pointwise interval. The share of paths above the quantile is averaged within each pair, and its Student margin selects the two order statistics that bound the estimate. [A test](../tests/test_portfolio_engine.py) applies it to distributions with a known quantile, including one where both partners of a pair are equal, and finds the truth inside on about 95% of the dates. At 2,048 paths the peak of 6.68m USD comes with an interval from 6.21m to 6.98m.

| Nested paths | xVA in USD | SE in USD | 95% interval |
|---:|---:|---:|---:|
| 128 | −191,190.56 | 3,472.21 | [−198,129.22, −184,251.89] |
| 512 | −189,905.87 | 1,596.42 | [−193,049.71, −186,762.03] |
| 2,048 | −190,223.38 | 828.26 | [−191,848.67, −188,598.09] |
| 8,192 | −190,370.01 | 409.27 | [−191,172.40, −189,567.62] |
| 16,384 | −189,951.49 | 285.11 | [−190,510.38, −189,392.60] |

These estimates are prefixes of **one** 16,384-path run. The rows are dependent. A separately launched job with a different final batch width can draw a different prefix. Within each common-scenario comparison the grid, batch plan, count and seed agree. An empirical 99th percentile with 2,048 paths is supported by only about 20 upper-tail observations per date. Investigate it with larger samples and multiple seeds.

Each of the following rows combines 16 independent runs of 2,048 paths. Grids use different seeds. Changing the time mesh changes the Brownian coupling. The second SE estimate uses the sample dispersion of the 16 run means divided by four.

| Regular steps / year | State dates | Mean xVA | Pair SE | Replicate SE | Mean CVA | Average EPE |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1,124 | −189,924.90 | 202.37 | 249.12 | −92,517.19 | 1,142,180 |
| 12 | 926 | −189,816.15 | 201.57 | 166.53 | −92,401.15 | 1,141,423 |
| 24 | 1,548 | −190,175.92 | 204.03 | 136.99 | −92,781.09 | 1,145,553 |
| 52 | 2,966 | −190,149.79 | 203.67 | 249.53 | −92,766.97 | 1,145,077 |

The monthly and weekly averages differ by about 334 USD against a combined sampling SE of 287 USD. These runs do not establish an error bound on grid bias. Four regular steps can require more dates than twelve because the [grid](../xva_core/engine/grid.py) detects poor coverage of the time since a VM transfer. Its 7% trigger checks a square-root call-age proxy only. Actual jumps, sparse changes in MTA status and close-out payments warrant separate controls.

## Measured runtime

```sh
python examples/benchmark.py --paths 512 --repeat 5
python examples/benchmark.py --paths 2048 --repeat 5 --full
python examples/benchmark.py --paths 8192 --repeat 5
```

Wall-clock seconds after imports, five repetitions on one macOS arm64 machine, CPython 3.11.15, NumPy 2.4.6 and SciPy 1.17.1. Same synthetic book and 926 state dates. The benchmark warms the simulation first. Portfolio time excludes the interface, browser, network and export generation.

| Paths | Batches | Portfolio median [min, max] | Three-book ticket median [min, max] | Client CS01 median |
|---:|---:|---:|---:|---:|
| 512 | 1 | 0.0620 [0.0619, 0.0712] | 0.0763 [0.0758, 0.0769] | 0.0099 |
| 2,048 | 2 | 0.1945 [0.1928, 0.1963] | 0.2471 [0.2450, 0.2583] | 0.0104 |
| 8,192 | 8 | 0.7496 [0.7465, 0.7539] | 0.9531 [0.9497, 0.9694] | 0.0100 |

At 2,048 paths a synthetic market rebuild took a median 0.0090 s, 11 stress tests 1.4315 s and 12 sensitivities 1.4351 s. The credit-only calculation reuses the already discounted bases. A profile of the earlier implementation highlighted repeated bond evaluation. Pricing only the rows needed by each set reduced work while preserving the joint event grid. These are local observations without a hosted latency or concurrent-user guarantee.

## Browser and report checks

The application was exercised in headless Chrome with desktop viewports of 1,440 × 900, 1,920 × 1,080 and 1,280 × 800, plus 820 × 1,180 and 390 × 844. Both palettes were checked across all nine pages. A separate resize pass covered 28 widths between 320 and 1,680 px per page. Wide tables have their own horizontal scroll region. Tests covered navigation, edits, a new position, margin changes, running a simulation, quote solving, scenarios, imports, failures and downloads.

Independent runs in Playwright WebKit 27.2 checked the same 45 viewport and page combinations in the dark theme and exercised the quote, booking, CSV restoration, CSA comparison, risk analysis, five downloads and private import guard. Emulated iPhone 13 and Pixel 7 sessions in WebKit and Chrome also completed all nine pages, solved the coupon and compared agreements using touch events. These runs used macOS browser engines. Physical phones and native iOS Safari were outside the test environment.

### Hosted release check

On 16 December 2026, fresh signed-out sessions opened the public URL on desktop Chrome, emulated iPhone 13 in WebKit and emulated Pixel 7 in Chrome. All nine views loaded in each session. The synthetic book returned the signed totals above. The touch sessions solved the coupon at 3.5843% and compared collateral agreements. On desktop, reversing the swap changed incremental xVA to −56,411 USD. Reversing it back, booking the new trade and resetting the book restored the original nine positions. None of these sessions showed a file input.

The five downloads were retrieved from the hosted application. The PDF had 10 pages, and the 12-sheet workbook reconciled to the locally regenerated main figures to the cent. The positions CSV and scenario JSON reproduced the synthetic inputs. Across all 93 exposure dates the largest absolute difference from a local run was below USD 0.04. The scenario grid ID matched. The valuation hash includes unrounded market data and can differ across platforms.

### Local report checks

The synthetic end-to-end run generated a 10-page PDF and 12-sheet workbook with the proposal, 11 stresses and 12 sensitivities included. The PDF was rasterised and visually inspected. A separate spreadsheet engine recalculated 245 formulas, reconciled 2,033 numeric cells and propagated then reversed a test input change. LibreOffice supplied a print check. Native Microsoft Excel was not part of this test. The CSV and JSON files were checked against regenerated outputs and the portfolio worksheet was reimported. See [workbook](excel.md) and [report](pdf.md) for the calculation boundary.
