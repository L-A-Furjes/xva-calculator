# Market data and calibration

The engine builds two discount curves, a reference counterparty CDS strip, a bank CDS strip and a set of dynamics. **One overnight curve per currency** projects and discounts local cash flows. FX spot is USD per EUR. The model assumes zero cross-currency basis. Its collateral and settlement assumptions must be checked before interpreting a price discrepancy as an arbitrage.

| Origin | Pricing inputs | What remains a model choice |
|---|---|---|
| Synthetic Demo | Independently generated SOFR, €STR, CDS, spot, FX vol and normal swaption quotes | Correlations, recovery, funding and capital terms |
| Local Market Snapshot | Dated local observations from the `Export` worksheet | Missing USD swaptions and incompatible EUR IBOR swaptions lead to explicit rate parameter assumptions |
| Custom Market Data | Validated user observations with a declared basis and units | Incomplete or incompatible calibration sets use the assumptions below |

## Input and privacy boundary

The public example is deterministic and runs without a data feed. File uploads require the [private local setup](deployment.md#private-snapshot-on-a-trusted-machine). Its rates, credit, FX and normal vol shapes are specified in [demo.py](../xva_core/curves/demo.py). Generating a template always reads this synthetic market. Both local imports return `Market.private == True`. The readers operate on bytes in memory, retain no uploaded files and never put user data in the shared synthetic cache. Treat quotes, tickers, portfolios, fitted parameters, screenshots and reports derived from local inputs as private. Run private files only on a trusted local server. A browser upload to a hosted app would transfer the file to its server.

The shared reader accepts a UTF-8 comma-delimited CSV or a plain `.xlsx` workbook. Use up to 4 MiB compressed, 24 MiB expanded, 512 workbook parts, 2,048 observations and 48 columns. It reads [stored cell values](https://openpyxl.readthedocs.io/en/stable/api/openpyxl.reader.excel.html) in [read-only mode](https://openpyxl.readthedocs.io/en/stable/optimized.html), without preserving external links. It cannot evaluate Excel formulas or verify the freshness of cached results. Recalculate and save a values-only copy before import. Blank fields are missing, including uncalculated formulas with no stored values. Zero is a valid numeric quote where the model admits it.

### Custom template

```python
from pathlib import Path
from xva_core.curves import custom_template, load_custom

data = custom_template()
market = load_custom(data)
assert market.available == len(market.quotes)
# Optional local copy for editing
Path("custom_market.csv").write_bytes(data)
```

Use these headers on row 1 of the first worksheet or CSV, one row per quote.

```text
as_of,family,tenor,swap,value,unit,source,review,end_date
```

- `as_of` is a single ISO date (YYYY-MM-DD) or an Excel date for the whole market. `source` identifies the observation.
- `tenor` accepts an integer and D, W, M or Y. Model time uses days divided by 365, weeks times 7/365, months divided by 12 or whole years, up to 50 years. Spot requires `SPOT`. Use the option expiry for swaptions and the underlying tenor in `swap`. Leave `swap` blank on other rows.
- `value` uses a decimal point. No percent sign or thousands separator. The `unit` column identifies the normalized convention. `review` and `end_date` are optional columns. Review defaults to `Pending`. Use `Reviewed` to record a manual check.
- The minimum input is one usable quote for each OIS currency, each CDS strip and spot. A single term structure pillar triggers a flat extrapolation warning. Missing optional observations remain visible, with an explicit assumption or an unavailable comparison.

| Family | Required unit | Interpretation |
|---|---|---|
| `OIS_USD`, `OIS_EUR` | `rate` | SOFR and €STR par fixed rates in decimals. 0.03 means 3% |
| `FX_SPOT`, `FX_FORWARD` | `USD/EUR` | Outright USD price of one EUR |
| `FX_VOL` | `vol` | ATM annualized lognormal vol. 0.10 means 10% |
| `CDS_CP`, `CDS_BANK` | `spread` | USD running par spread with no upfront. 0.01 means 100 bp |
| `SWAPTION_SOFR`, `SWAPTION_ESTR` | `rate/sqrt(yr)` | Physical ATM normal vol on the named overnight index with matching discounting. 0.008 means 80 bp/√year |
| `SWAPTION_EUR_IBOR`, `SWAPTION_USD` | `rate/sqrt(yr)` | EUR IBOR or unconfirmed USD basis, for display only |

The importer rejects duplicate economic maturities, including aliases such as 12M and 1Y, unknown families, conflicting bases in one currency, malformed dates and inconsistent units. Unit checks apply broad bounds to decimal quotes. They allow OIS rates from −25% to 50%, USD per EUR from 0.1 to 10, CDS from 0% to 100%, positive FX volatility up to 100% and positive normal volatility up to 0.20 rate units per √year. These are input safeguards. A plausible number with a mislabeled convention can still pass. Verify the source definition.

### Local workbook

The local reader expects worksheet `Export`, headers in row 5 and records beginning in row 6. It reads to the end of the data. The other tabs supply no pricing inputs.

```text
family,tenor,swap,value,unit,source,review,update_date,end_date,ticker,field,check,raw_used,raw_unit,capture_date,capture_time,time_zone
```

`value` is already normalized. If `raw_used` is present, the reader independently checks the raw unit and conversion. Percent quotes use a factor of 0.01. CDS and normal vol in basis points use 0.0001. EUR/USD points use spot plus 0.0001 times points. The resulting figure must agree with `value` within relative tolerance $10^{-8}$ or absolute tolerance $10^{-9}$. No second conversion enters pricing. Missing raw values are flagged. The source review state remains separate from the mechanical checks.

Populated rows must have an update or capture date. The latest effective date sets valuation, taking update first and capture as fallback. A mix within five calendar days produces a warning. A larger gap blocks import. A capture clock without time zone is flagged. Non-spot end dates, when provided, must match the declared maturity within seven calendar days of the nominal term and fall after the effective date. A populated non-spot quote expiring on or before the snapshot date is rejected. Spot settlement may be zero to seven days later. The source dates are quality checks. They do not determine payment schedules. Review holiday rolls, spot lags, day counts and CDS roll dates separately.

The source's EUR normal grid refers to IBOR projection and discounting. Loading it never calibrates €STR or SOFR. Unconfirmed USD observations also remain outside the fit. Missing surface values carry `None` and no numerical residual. To fit compatible overnight data, use an explicit custom family.

## OIS curves

Let $D(T)=P(0,T)$, $D(0)=1$. Under immediate start, no payment lag and the same projection and discount curve, the floating leg telescopes to $1-D(T)$. The annual fixed leg has a final short stub when needed. For each par quote $K_T$, solve

$$
K_T \sum_{i=1}^{n} \delta_i D(T_i) = 1-D(T).
$$

Interpolate linearly in $\log D$. A missing annual coupon between two quoted maturities depends on the segment currently being solved. The scalar [Brent solve](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.brentq.html) therefore fits a constant instantaneous forward on each new interval while keeping earlier nodes fixed. The search bracket is −1 to +1 per year. Negative rates and discount factors above one are allowed. The final forward extends flat beyond the last quote. A long extrapolated trade inherits that assumption.

Continuous zero and interval forward rates are $-\log D(T)/T$ and $\log[D(u)/D(v)]/(v-u)$. At time zero use the first instantaneous forward. Each OIS reprice must recover its quote within $10^{-10}$ in decimal rate units. A par quote bump rebuilds the curve and revalues live instruments. The dynamics stay fixed under an isolated rate shock. See [A QuantLib Guide on bootstrapping](https://www.quantlibguide.com/Curve%20bootstrapping.html).

## Credit calibration

The counterparty and bank each have a USD running par spread strip. The market import tests both with 40% recovery. At valuation the engine recalibrates each name after its spread shift and recovery selection. Multiple names may share one reference quote strip. Do not interpret that as independent observed market data for every name.

Assume a deterministic piecewise-constant hazard $h$, independent of rates, and recovery $R$. Survival is $Q(t)=\exp[-\int_0^t h(u)\,du]$. Each new non-negative hazard fits a zero-upfront spread $s$ by setting the two legs equal,

$$
(1-R)\int_0^T D(t)Q(t)h(t)\,dt =
s\left[
\sum_i \delta_i D(T_i)Q(T_i)
+\int_0^T (t-T_{\mathrm{prev}})D(t)Q(t)h(t)\,dt
\right].
$$

Premium is quarterly in model years with a short final stub. The second premium term accrues from the previous coupon to default. Protection and accrued premium settle at default. To integrate exactly, split at every discount, credit and payment knot. Within each segment of length $\Delta$, let $z=(f+h)\Delta$ where $f$ is the constant forward. The normalized moments are

$$
I_0(z)=\frac{1-e^{-z}}{z}, \qquad
I_1(z)=\frac{1-(1+z)e^{-z}}{z^2}.
$$

Apply $D(a)Q(a)h\Delta I_0$ to protection before LGD at segment start $a$. The corresponding accrued premium basis is $D(a)Q(a)h\Delta[(a-T_{\mathrm{prev}})I_0+\Delta I_1]$. At zero the moments are 1 and 1/2. For small arguments the implementation uses [exprel](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.exprel.html) for the zeroth moment and a Taylor expansion for the first.

The search rejects infeasible curves instead of allowing negative hazards. The annual hazard search bracket ends at 100. The last fitted hazard extends flat. Positive spreads and 100% recovery are inconsistent. Shifting a CDS quote by one basis point and recalibrating changes survival and produces a CS01. Adding one basis point to the hazard would represent a different risk.

This is a continuous-time model with simplified quarterly dates. It omits standard coupon/upfront conversion, IMM roll conventions, step-in and cash settlement lags, day-count adjustments and holiday calendars. For the market-standard distinctions see Richard White, [The Pricing and Risk Management of Credit Default Swaps](https://quant.opengamma.io/Pricing-and-Risk-Management-of-Credit-Default-Swaps-OpenGamma.pdf), sections 4–5.

## Hull–White fit and residuals

Each currency has a constant mean reversion $a$ and volatility $\sigma$. For a European payer swaption with expiry $E$ and annual underlying payments $T_i$, define the forward par coupon $K$ and annuity $A$,

$$
A=\sum_i \delta_i D(T_i), \qquad K=\frac{D(E)-D(T_n)}{A}.
$$

The underlying starts on exercise. Under the expiry-forward measure, a single standard normal $Z$ drives all bond prices,

$$
P(E,T_i)=\frac{D(T_i)}{D(E)} \exp(-v_i Z-v_i^2/2),\qquad
v_i=\sigma \frac{1-e^{-a(T_i-E)}}{a}\sqrt{\frac{1-e^{-2aE}}{2a}}.
$$

Put $c_i=K\delta_i+\mathbf{1}_{i=n}$ and $w_i=c_i D(T_i)/D(E)$. At par the weights sum to one. Solve $\sum_i w_i\exp(-v_i z_*-v_i^2/2)=1$ for the common exercise boundary. Integrating the payer payoff over $Z>z_*$ gives the exact model price and its ATM Bachelier inversion,

$$
V=D(E)\sum_i w_i\left[\Phi(-z_*)-\Phi(-z_*-v_i)\right],
\qquad \sigma_N=\frac{V\sqrt{2\pi}}{A\sqrt{E}}.
$$

This one-dimensional boundary is equivalent to the Jamshidian approach for the standard positive-coupon case. See Marc Henrard, [Hull–White One Factor Model, section 6](https://quant.opengamma.io/Hull-White-One-Factor-Model-OpenGamma.pdf).

The [bounded least-squares fit](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html) minimizes equally weighted squared differences in normal volatility across available quotes. The optimizer starts at the fallback parameters below and may converge to a local minimum. Each residual is $10^4(\sigma_N^{model}-\sigma_N^{quote})$ in bp/√year. RMSE is the square root of the mean squared residual. The search bounds are 0.001–1 per year for $a$ and 0.0001–0.06 for $\sigma$. Bound hits and RMSE above 25% of quote RMS trigger review notices. A fit requires four compatible points across at least two final maturities, full underlying coverage by the OIS curve and a full-rank parameter Jacobian. A constant two-parameter model cannot reproduce arbitrary surface shapes.

| Explicit fallback | Mean reversion per year | Short-rate vol in bp/√year |
|---|---:|---:|
| USD | 0.075 | 105 |
| EUR | 0.095 | 85 |

Fallbacks apply when quotes are missing, incompatible, insufficient or fail numerical calibration. The application reports why the fit is unavailable. Replacing a model parameter through a user override does not change the evidence for the original calibration.

## FX parity and volatility

The EUR/USD outright reference is $F(0,T)=S_0D_{EUR}(T)/D_{USD}(T)$. The observed forwards are an independent comparison. The app does not force both local curves to match FX quotes or fit a basis spread. An outright more than 10% from parity fails the input check. Smaller residuals can reflect basis, settlement, calendar or data differences. See the [BIS discussion of covered interest parity and basis](https://www.bis.org/publications/qr-201609/covered-interest-parity-lost-understanding-cross-currency-basis).

By default, the ATM volatility nearest one year sets the flat **spot diffusion** parameter. A tie selects the shorter tenor. Missing all FX volatilities triggers an explicit 10% assumption. A decline in observed ATM total variance prompts a convention check. These diagnostics do not calibrate a smile or local volatility.

The spot diffusion differs from the Black volatility of a forward under stochastic rates. `market.fx_vols` pairs observations with a flat diffusion reference. For model-implied volatility use `xva_core.pricing.fx_forward_vol(model, expiry, maturity)`, which includes both rate dynamics and their correlations with FX.

### Optional fit to Black variances

Use **Market data → FX → Apply FX fit and run**, or `Settings(fit_fx=True)`. The source is still synthetic or imported, independently of this modelling choice. The fit assumes an ATM Black volatility strip with immediate delivery at option expiry. Check the original delta, settlement and ATM conventions before using imported data. With fixed rate dynamics and correlations, the instantaneous forward loadings on the three Brownian motions at time $u$ are

$$
\ell(u,T)=(\sigma_d B_{a_d}(T-u),-\sigma_e B_{a_e}(T-u),x).
$$

This follows from the [forward FX dynamics of Grzelak and Oosterlee](https://ir.cwi.nl/pub/18789/18789D.pdf#page=8) for constant spot diffusion $x$. If $R$ denotes the Brownian correlation matrix, the annualised Black variance for expiry $T_i$ is

$$
v_i(x)=\frac{1}{T_i}\int_0^{T_i} \ell(u,T_i) R \ell(u,T_i)^\top \,du
       =x^2+2b_i x+c_i.
$$

The [fitter](../xva_core/pricing/fx_fit.py) recovers the coefficients from the exact Gaussian covariance. It minimises $\sum_i(v_i(x)-q_i^2)^2$ over $0\le x\le 1$, where $q_i$ is the observed annualised Black volatility in decimals. All quoted expiries carry equal weight in **variance** space. Check the real roots of the cubic derivative and the two boundary values. The application rejects boundary solutions and ambiguous minima. At least two distinct expiries are required.

The display reports errors in **volatility** units, $10^4(\sqrt{v_i(x)}-q_i)$, and their root mean square. This secondary metric can increase even when the variance objective falls. A single diffusion can leave material residuals. The [independent tests](../tests/test_fx_fit.py) use direct numerical integration of the three loadings and a separate scalar optimiser. A change to base-case correlations refits an active strip. Isolated risk shocks freeze the other fitted parameters. The FX vega in the risk page bumps the spot diffusion by one percentage point.

## Historical estimates

`historical_estimate(usd, eur, fx, rate_percent=True)` accepts three byte strings. Each file has `date,rate` headers and one daily level per ISO date. Use two comparable rate series and the USD price of one EUR. With the default setting, 3.5 in either rate file means 3.5%. Set `rate_percent=False` for decimals. The FX input always uses outright levels. `historical_template()` returns three synthetic CSVs with jointly simulated observations in USD, EUR and FX order.

Historical changes measure the physical sample. Risk-neutral calibration uses instrument prices. The historical function returns descriptive statistics only. An explicit override treats a chosen estimate as a scenario assumption. A yield of a given maturity need not have the same volatility as the instantaneous Hull–White driver.

The calculation aligns all three series on shared weekdays before differencing, excludes weekends and leaves gaps unfilled. At least five common observations are required. For each of $n$ changes $x_i=(\Delta r_{USD},\Delta r_{EUR},\Delta\log S)$ spanning $d_i$ weekdays, estimate drift $\mu=\sum x_i/\sum d_i$ and innovations $u_i=(x_i-d_i\mu)/\sqrt{d_i}$. The annualized covariance is

$$
\widehat\Sigma=\frac{250}{n-1}\sum_{i=1}^{n} u_i u_i^\top.
$$

Regular daily data give the usual sample covariance times 250. Volatilities are the square roots of its diagonal. The three off-diagonal correlations share a common observation window. A series with no measurable variation cannot supply a correlation and blocks the estimate. The reader flags samples shorter than 250 changes, unmatched observations, excluded weekends, weekday gaps and nearly singular correlation matrices. This approximation ignores market holidays, asynchronous closes, mean reversion and volatility clustering.

## Reproduce the checks

```bash
python -m pytest -q tests/test_curves_calibration.py tests/test_curves_inputs.py tests/test_curves_history.py
```

The tests recover known flat curves, including negative rates and short stubs, check all repricing errors, compare credit prices with independent continuous integration and recover known Hull–White parameters. They check ATM prices against Gaussian quadrature even at zero mean reversion. Installing the optional `benchmark` extra enables a QuantLib Jamshidian comparison under matching annual schedules. File tests construct artificial data in memory and cover malformed headers, units, dates, duplicates, partial surfaces, parity and missing values. Integration tests move individual OIS and CDS spreadsheet cells and scale a custom SOFR volatility surface. They verify the resulting changes in clean value, CVA and PFE on a fixed transaction and random stream.
