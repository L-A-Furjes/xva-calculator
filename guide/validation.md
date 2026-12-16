# Validation and reproducibility

These results belong to version 2.1.0. The automated suite runs on every push, on Python 3.11, 3.12 and 3.13, and includes the optional QuantLib comparisons. A browser check and the workbook recalculation complete it.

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
python examples/cross_check.py --paths 16384
```

On a machine with Google Chrome installed, `python examples/check_browser.py --channel chrome --exercise` uses that browser. The script starts a temporary server on loopback and closes it on exit. To inspect the wider coverage boundary, run `python -m pytest -q -W error --cov=xva_core --cov=xva_app --cov-branch`.

On CPython 3.11.15 and macOS arm64 the suite passed **432 tests** with **98.13% coverage of the numerical core, branches included**. The [workflow](https://github.com/L-A-Furjes/xva-calculator/actions/workflows/ci.yml) repeats it on Linux for the three Python versions and fails below 95%. Coverage measures executed source, so the interface that only runs in a browser is outside that figure. The [original line coverage](audit.md) used an older codebase and a different denominator.

## Independent tests

| Question | Check |
|---|---|
| Does other code reach the same charges? | [A second implementation](#a-second-implementation) values three demo books from the raw quotes. [The suite](../tests/test_cross_check.py) repeats a short run each time. |
| Can a mark see future rates? | [Contracts](../tests/test_pricing_contracts.py) truncate and alter future states and replace discount histories. Tests also cover stub accruals, overnight compounding, pre/post payment marks, zero values at par, expired trades and two QuantLib swaps, one of them seasoned with past fixings. |
| Are options priced and exercised correctly? | [Swaption tests](../tests/test_swaptions.py) integrate the payoff directly for 14 contracts in two models, including negative and extreme strikes and zero mean reversion, and compare six prices with QuantLib. They check payer less receiver against the swap on each path, the martingale through exercise, the value at expiry and the CRE99 delta. |
| Is the joint transition correct? | [Dynamics](../tests/test_pricing_dynamics.py) integrate all 25 covariance entries independently, including mixed endpoints and integrals. Check tiny and long steps, zero mean reversion, positive discounts, singular correlations and failure at overflow. |
| Is the foreign measure change correct? | Test that both a discounted domestic bond and a spot-converted EUR bond retain their time-zero expectation. Reconcile discounted cash plus remaining mark in both currencies. |
| Does market data enter the model? | [Market tests](../tests/test_curves_calibration.py) rebuild curves, reprice calibration inputs, check fitted parameters and handle absent or incompatible quotes. [FX tests](../tests/test_fx_vol.py) recover a known volatility step function and reprice all ten ATM quotes by direct quadrature. |
| Do loss and funding ledgers reconcile? | [Independent ledger](../tests/test_independent_engine.py) reconstructs mixed-currency exposures, default legs and transfer costs. [Portfolio tests](../tests/test_portfolio_engine.py) cover legal separation, margin and limiting cases. |
| Are the finite differences comparable? | [Scenario tests](../tests/test_scenarios.py) check zero shocks, bucket changes, bump sizes, name-specific credit, reuse versus full revaluation and a ticket on an extended horizon. |
| What happens at numerical boundaries? | [Additional checks](../tests/test_review_math.py) compare funding and close-out losses between calls with the continuous integral for several call calendars. They also cover maturity and MPOR coincidences, MTA cancellation, tiny deals, signs and exact economic offsets in KVA. |
| Is the regulatory arithmetic traceable? | [Capital tests](../tests/test_capital.py) check published CRE99 examples, deltas, time buckets, full cap recomputation, collateral orientation and hedging-set separation. See [Basel scope](capital.md). |
| Can a bad upload change the book? | [Domain and storage](../tests/test_domain_and_io.py), [quote parsing](../tests/test_curves_inputs.py), [historical samples](../tests/test_curves_history.py) and [Streamlit sessions](../tests/test_streamlit_app.py) test malformed inputs, replay, state isolation and failed edits. |
| Can an export use another run? | [PDF](../tests/test_report_pdf.py) and [Excel](../tests/test_report_excel.py) tests reconcile outputs and reject inconsistent valuation identities and restricted results. Every formula of a full workbook is recalculated from its typed cells and compared with the stored value. |

### A second implementation

[`examples/cross_check.py`](../examples/cross_check.py) values a book again in one file of about 370 lines. It takes the quotes, contracts, settings and Hull–White parameters from the library and nothing else. It bootstraps the curves and the FX volatility with its own root searches, simulates three time steps in every business day, prices each trade directly, integrates swaption payoffs numerically and keeps a daily margin ledger. It draws different random numbers. MVA and KVA do not depend on the paths and are left out.

| 16,384 paths on each side | Engine, USD | Second code, USD | Gap / SE |
|---|---:|---:|---:|
| Cross-asset CVA | −94,536 | −94,335 | −0.42 |
| Cross-asset DVA | +27,432 | +27,378 | +0.27 |
| Cross-asset FVA | −23,593 | −23,537 | −0.49 |
| Daily margin CVA | −16,386 | −16,363 | −1.01 |
| Daily margin DVA | +8,742 | +8,724 | +1.54 |
| Daily margin FVA | −1,457 | −1,454 | −2.20 |
| Rate options CVA | −21,194 | −21,480 | +1.61 |
| Rate options DVA | +18,974 | +18,750 | +1.38 |
| Rate options FVA | −5,132 | −5,197 | +1.68 |

The three gaps on **Rate options** share the same paths and the same sign. A larger run with other seeds, 65,536 paths on each side, brought them down to −0.39, +0.82 and −0.05 standard errors.

The comparison found a bias that version 2.0 had as well. With daily calls and no threshold, the funding need restarts at zero after each call. The engine samples each month once and did so too often in the first hours after a call. FVA on **Daily margin** was −1,364, about 6% too small. The engine now [places its integration dates](economics.md#3-default-and-survival-weights) to sample the whole call cycle. Standard errors on this book are so small that the remaining gap of 3 USD is still visible.

Both codes share the model, its parameters and the contract definitions. Agreement supports the implementation. It says nothing about the choice of model.

### Analytic benchmarks

The following measurements use the flat-curve fixtures and fixed seeds in [the dynamics tests](../tests/test_pricing_dynamics.py). They are independent of the demonstration market. Against QuantLib 1.44, 112 conditional bonds at maturity 8.83 years gave maximum absolute price errors of $1.23\times10^{-12}$ for USD and $7.58\times10^{-12}$ for EUR, rounded up. Across 30 domestic, EUR and converted-asset martingale checks the largest absolute deviation was 1.84 paired standard errors.

A forward to buy EUR 1m at 1.22 for delivery in year 7 has positive discounted exposure equal in expectation to an option price. Integrate the forward factor loadings directly and apply the Black expression. Separately, a one-payment payer swap can be checked against a bond put. Both comparisons use 32,768 paths.

| Check | Analytic USD | Monte Carlo USD | Paired SE | Error / SE |
|---|---:|---:|---:|---:|
| FX at 1.70 years | 80,763.91 | 80,398.20 | 414.14 | −0.88 |
| FX at 4.25 years | 118,781.22 | 118,249.45 | 789.16 | −0.67 |
| FX before delivery | 157,716.04 | 157,436.36 | 1,240.71 | −0.23 |
| EUR swap at expiry | 98,425.37 | 98,521.75 | 748.34 | +0.13 |

A small error in one random sample is not a proof of unbiasedness. The distributional checks complement exact identities, independent numerical integrations and information-set tests. QuantLib is a reference for selected instruments, not an independent end-to-end xVA engine.

## Demonstration price

Run `python examples/run_demo.py --solve` with the bundled **Cross-asset** market dated 30 September 2026. The synthetic book has nine trades, three names and three sets. Defaults use 2,048 paths, seed 1729 and 12 regular intervals per year. There are 906 state dates and 93 report nodes after events. The scenario grid is `043bb7472b6e`, as shown in **Methods** and in the footer of the PDF. No external market file is involved.

| Signed bridge | USD |
|---|---:|
| Clean | 1,582,721.46 |
| CVA | −94,518.55 |
| DVA | +27,427.93 |
| FVA | −23,578.38 |
| MVA | −2,811.42 |
| KVA | −97,645.23 |
| Total xVA | −191,125.66 |
| Adjusted | 1,391,595.80 |

The portfolio xVA sampling interval is [−192,760.69, −189,490.64]. The ticket is a 5Y payer swap for USD 50m in AST-01 at the clean par coupon. Its incremental xVA is +51,201.41 with paired SE 594.98 and 95% interval [+50,033.88, +52,368.93]. The fixed-adjustment quote gives +2.2553 bp over par. Repricing each trial gives +2.4027 bp, a final coupon of 3.5844106% and residual −0.38 USD. The conditional SE of the frozen shift is about 0.026 bp. This does not measure uncertainty in the model or the repriced root.

All sums are computed before display rounding. The five individual adjustments shown to cents may differ from their displayed total by one cent. Software versions, BLAS implementations and rounding at discontinuities can affect replication.

## Sampling versus time discretisation

Run `python examples/check_numerics.py --runs 16`. The sample unit is the average of a path and its antithetic partner. For $n$ pairs of total costs $Y_i$, the standard error is $s(Y)/\sqrt n$ with sample standard deviation. The interval uses the two-sided Student quantile with $n-1$ degrees of freedom. Apply the same calculation to **within-pair changes** for a ticket. Date-wise EPE intervals are pointwise and do not give a simultaneous curve band.

The 95% PFE has its own pointwise interval. The share of paths above the quantile is averaged within each pair, and its Student margin selects the two order statistics that bound the estimate. [A test](../tests/test_portfolio_engine.py) applies it to distributions with a known quantile, including one where both partners of a pair are equal, and finds the truth inside on about 95% of the dates. At 2,048 paths the peak of 6.63m USD comes with an interval from 6.35m to 6.88m.

| Nested paths | xVA in USD | SE in USD | 95% interval |
|---:|---:|---:|---:|
| 128 | −192,006.35 | 3,413.13 | [−198,826.95, −185,185.75] |
| 512 | −190,568.07 | 1,640.88 | [−193,799.47, −187,336.67] |
| 2,048 | −191,125.66 | 833.22 | [−192,760.69, −189,490.64] |
| 8,192 | −191,347.87 | 408.01 | [−192,147.80, −190,547.95] |
| 16,384 | −191,154.22 | 282.47 | [−191,707.94, −190,600.50] |

These estimates are prefixes of **one** 16,384-path run. The rows are dependent. A separately launched job with a different final batch width can draw a different prefix. Within each common-scenario comparison the grid, batch plan, count and seed agree. An empirical 99th percentile with 2,048 paths is supported by only about 20 upper-tail observations per date. Investigate it with larger samples and multiple seeds.

Each of the following rows combines 16 independent runs of 2,048 paths. Grids use different seeds. Changing the time mesh changes the Brownian coupling. The second SE estimate uses the sample dispersion of the 16 run means divided by four.

| Regular steps / year | State dates | Mean xVA | Pair SE | Replicate SE | Mean CVA | Average EPE |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 518 | −191,429.85 | 203.18 | 251.43 | −94,873.23 | 1,173,239 |
| 12 | 906 | −191,224.86 | 200.11 | 192.02 | −94,634.95 | 1,170,623 |
| 24 | 1,537 | −191,484.27 | 204.88 | 208.92 | −94,896.15 | 1,173,709 |
| 52 | 2,919 | −190,967.29 | 202.99 | 214.47 | −94,275.52 | 1,166,507 |

The monthly and weekly averages differ by about 258 USD against a combined sampling SE of 285 USD. These runs do not establish an error bound on grid bias. The integration dates inside each margin cycle follow a [square-root rule](economics.md#3-default-and-survival-weights) that assumes a smooth diffusion between calls. Actual jumps, sparse changes in MTA status and close-out payments warrant separate controls.

## Measured runtime

```sh
python examples/benchmark.py --paths 512 --repeat 5
python examples/benchmark.py --paths 2048 --repeat 5 --full
python examples/benchmark.py --paths 8192 --repeat 5
```

Wall-clock seconds after imports, five repetitions on one macOS arm64 machine, CPython 3.11.15, NumPy 2.4.6 and SciPy 1.17.1. Same synthetic book and 906 state dates. The benchmark warms the simulation first. Portfolio time excludes the interface, browser, network and export generation.

| Paths | Batches | Portfolio median [min, max] | Three-book ticket median [min, max] | Client CS01 median |
|---:|---:|---:|---:|---:|
| 512 | 1 | 0.0692 [0.0689, 0.0701] | 0.0892 [0.0889, 0.0895] | 0.0102 |
| 2,048 | 2 | 0.2157 [0.2151, 0.2161] | 0.2932 [0.2916, 0.2962] | 0.0101 |
| 8,192 | 8 | 0.8382 [0.8365, 0.8523] | 1.1475 [1.1454, 1.1562] | 0.0104 |

At 2,048 paths a synthetic market rebuild took a median 0.0093 s, 12 stress tests 1.7979 s and 12 sensitivities 1.5809 s. The credit-only calculation reuses the already discounted bases. A profile of the earlier implementation highlighted repeated bond evaluation. Pricing only the rows needed by each set reduced work while preserving the joint event grid. These are local observations without a hosted latency or concurrent-user guarantee.

## Browser and report checks

`examples/check_browser.py --exercise` opens the nine pages in Chrome at 1,440 × 900, 1,920 × 1,080, 1,280 × 800, 820 × 1,180 and 390 × 844. It compares the signed totals on screen with the engine, retrieves the five downloads, solves the coupon, books and resets the trade, compares agreements and runs the sensitivities. A touch session checks the chart controls on a phone-sized screen. The guided example is followed on desktop and phone sizes inside a page that adds the toolbar of Community Cloud, so the guide and its panel must stay clear of it. A second server with the local opt-in restores a portfolio from its CSV file. The workflow repeats this on Linux.

For version 2.1 a separate pass covered 29 widths between 320 and 1,680 px on every page in both palettes. No page overflowed or reported a browser error. Wide tables have their own horizontal scroll region. Version 2.0 was also checked in Playwright WebKit 27.2, and that run has not been repeated. Physical phones and native iOS Safari were outside the test environment.

The full report is a 10-page PDF and a 12-sheet workbook with the proposal, 12 stresses and 12 sensitivities. The PDF was rasterised and inspected page by page. [A test](../tests/test_report_excel.py) recalculates every workbook formula from its typed cells, compares it with the stored value and follows a changed input to the front page. Microsoft Excel itself was not part of these checks. See [workbook](excel.md) and [report](pdf.md) for the calculation boundary.

After each release, open the public URL signed out and compare the opening totals with the [table above](#demonstration-price). The scenario grid should match. The valuation identifier includes unrounded market data and can differ across platforms.
