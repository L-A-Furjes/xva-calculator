# Audit of the earlier implementation

The comparison starts from Git revision `8fdf841`. The original interface launched and completed a synthetic simulation. All 75 original tests passed on Python 3.13.5. The reported core line coverage was 62.12%, above its configured 60% threshold and below the former README claim of over 80%. Those checks did not establish the information set used by a future mark.

The scope retained is a bank's exposure on vanilla swaps and deliverable EUR/USD forwards, collateral, bilateral adjustments, stress and an educational SA-CCR analysis. The old Python internals, configuration and saved-state formats have changed. The application still starts at `xva_app/app.py`. Version 2 uses new, explicit data contracts with [Python examples](../examples/run_demo.py).

## A reproducible look-ahead test

Two paths have identical observations up to time 0.5. Use times $(0,0.5,1)$, USD realised discount factors $(1,e^{-0.01},e^{-0.02})$ and $(1,e^{-0.01},e^{-0.05})$, EUR discount factors equal to one, and spot 1.10. Only the **last** USD observation changes. The older `calculate_mtm` functions produced these USD marks at time 0.5.

| Position | Path A | Path B |
|---|---:|---:|
| USD 10m, 1Y payer swap, semiannual, 2% | 496.68 | 296,026.66 |
| Buy EUR 10m at 1.10, 1Y | 109,451.83 | 431,316.17 |

In `instruments/irs.py` and `instruments/fxforward.py` the future discount-account ratio effectively revealed the rest of the path. Conditional and realised discount factors agree only under special conditions. Taking a positive part of this noisy quantity also changes exposure, even where an unconditional pricing identity might appear to hold.

The [replacement pricer](../xva_core/pricing/instruments.py) uses conditional zero-coupon bonds, the observed spot and interest already accrued. [Tests](../tests/test_pricing_contracts.py) truncate or corrupt future paths. They also change the realised discount account separately. At a shared observation the clean marks must agree. Realised discounts have a different role in a discounted expectation and in the explicit unpaid-cash ledger during close-out.

A three-month swap with six-month payment frequency previously failed with `IndexError` when the regular date list was empty. The new schedule contains a three-month stub and uses its actual accrual fraction. A known floating coupon survives between reset and payment. At payment the mark is ex-cash and the cash ledger records the transfer.

## Other findings and replacements

| Area | Finding at the reference revision | Control in the current version |
|---|---|---|
| Rates and market inputs | `build_market_config` reused `theta_d` for the initial and discount rate. The interface could show calibration data without using the full curve. | Bootstrap each OIS curve, fit the Hull–White shift, reprice calibration instruments and bump actual quote pillars. |
| FX and correlation | Domestic and foreign short-rate scenarios and spot required a common measure, including the foreign-rate drift adjustment. | Joint Gaussian transition for both states, their integrals and FX noise. Test converted asset martingales and singular correlation boundaries. |
| Observation times | A display preset changed timing and suppressed VM to obtain a bell shape. | Use contractual dates, default knots, funding and margin events and documented integration refinements. Keep coupon jumps. |
| Collateral | Threshold and MTA were applied to the level of exposure in the target calculation. | Set the target from the threshold only, test the transfer against accrued VM and carry skipped calls forward. |
| CVA and DVA | The application supplied a mean discount factor separately from expected exposure. | Discount losses per path and apply mutually exclusive bank-first and client-first default weights. |
| Transfer costs | Independent modules used assumptions that were difficult to reconcile to one quoted trade. | Reconcile five signed entries and expose the joint-survival, funding, IM and capital bases. Show the difference between a frozen and a repriced quote. |
| Sensitivities | A bumped calculation could cap the path count at 2,000. The credit bump changed intensity directly. | Match grid, count and seed. Shock par CDS spreads and refit the hazard curve. Compare reused discount bases to full revaluation and require a zero-shock identity. |
| Capital | The older maturity factor grew up to the square root of five. Class aggregation missed signed hedging-set rules. | Apply distinct maturity factors, duration, direction, interest-rate buckets, FX grouping, collateral, multiplier and a recomputed unmargined cap. Check published Basel examples. |
| Interface | A 3,845-line script mixed pricing, state, plots and reporting. | Route nine views from one small entry point. Keep the numerical package independent of Streamlit and verify actual browser flows. |

## Failures found while testing the redesign

* An MPOR ending on a payment could omit the cash flow when different floating-point additions represented the same date. All contractual events now use a common clock. A [regression](../tests/test_review_math.py) checks the rounded midpoint and an exact final payment.
* A margin calendar aligned with all observation dates could hide between-call risk. Integration points that cover each call cycle evenly and additional pre-payment observations address that aliasing. The [grid](../xva_core/engine/grid.py) explains the rule.
* Linear run-off to the latest maturity of an entire set could reprice old capital when adding a tiny long-dated trade. Allocation now uses net obligations per economic schedule. Tests cover a matched pair, a split notional and the remaining fixed receipt at different strikes.
* Standardising a round-off residual after a full VM call could create apparent wrong-way risk. At a settled target the implementation uses the algebraic residual and leaves effectively deterministic drivers untilted.
* Repricing after an incomplete ticket edit could leave a stale ticket in another view. The session distinguishes a validated deal, a pending edit and an invalid ticket. The invalid state blocks a stale trade preview and related reporting.

## What version 2.1 changed

Three changes to the model and the engine moved the published figures. Each row adds one of them, at the default 2,048 paths and seed.

| USD | Cross-asset CVA | Cross-asset xVA | Daily margin CVA | Daily margin FVA |
|---|---:|---:|---:|---:|
| Version 2.0 | −92,961 | −190,223 | −14,416 | −1,240 |
| Overnight coupons compounded in arrears | −94,720 | −191,373 | −16,026 | −1,344 |
| FX volatility fitted to all ten ATM quotes | −95,068 | −191,535 | −16,380 | −1,364 |
| Integration dates spread over each call cycle | −94,519 | −191,126 | −16,403 | −1,459 |

* **Coupons in arrears.** Version 2.0 fixed each floating coupon at the start of its period, as an IBOR swap does. A SOFR or €STR coupon stays open until the period ends. A swap then keeps the full rate risk of its fixed leg, on average a quarter of a year more duration with semiannual coupons. This weighs most on a daily margined book, where exposure comes from moves during the close-out period.
* **FX volatility.** A single spot volatility, set at the one-year quote, overpriced short options and underpriced long ones. A piecewise-constant term structure now reprices every ATM quote.
* **Integration dates.** A [second implementation](validation.md#a-second-implementation) showed that FVA was about 6% too small on daily margined sets.

Version 2.1 also prices European swaptions and adds a stress in which rates fall while credit, volatility and funding worsen. It shows the sampling interval of the 95% PFE. The opening example comes with a five-step walkthrough.

See [validation evidence](validation.md), [market inputs](market.md), [pricing dynamics](model.md), [economic conventions](economics.md) and [capital scope](capital.md). Passing these tests supports the stated product set. It does not resolve modelling, legal or data-quality risk.
