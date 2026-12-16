# From a clean mark to a bank-side quote

All values are in USD from the bank's perspective. A positive clean mark is a receivable. **CVA, FVA, MVA and KVA enter with negative signs. DVA enters with a positive sign.** A positive *change* to any signed adjustment improves the bank's value.

```math
V_{\mathrm{credit}}=V_{\mathrm{clean}}+\mathrm{CVA}+\mathrm{DVA},
\qquad
V_{\mathrm{adjusted}}=V_{\mathrm{credit}}+\mathrm{FVA}+\mathrm{MVA}+\mathrm{KVA}.
```

The first line of reasoning is a bilateral default valuation with a clean close-out. The second adds explicit internal transfer charges. A desk would have to agree how these costs enter its quotes, financial statements and limits. A market exit price cannot be inferred from these assumptions alone.

## 1. Three views of exposure

Let $V_j(t)$ be the ex-cash clean mark of position $j$ and $V_s(t)=\sum_{j\in s}V_j(t)$ the sum within an enforceable agreement $s$. Compute each quantity **on each scenario**. The baseline uses [conditional marks under the USD measure](model.md).

| View | Positive side before taking expectations | Use |
|---|---|---|
| Gross | $\sum_j(V_j)^+$ | Cost of ignoring all offsets |
| Netted, unsecured | $\sum_s(V_s)^+$ | Economic value of the legal perimeter |
| Current CSA | $\sum_s X_s^+$ | Residual risk under the actual margin terms |

Here $x^+=\max(x,0)$. For the negative side use positive magnitudes of the opposite exposures and then attach a minus sign to the displayed ENE. Two sets under the same name can default together without offsetting each other. FX and rates offset only inside the same legal set.

For a portfolio path total $X^+=\sum_s X_s^+$ the chart calls $\mathbb E[X^+(t)]$ **EPE at time t**, also called positive EE. Its companion is $\mathrm{ENE}(t)=-\mathbb E[\sum_s X_s^-(t)]\le0$. Their sum is the signed residual expectation. The chart convention distinguishes this term structure from **average EPE**, which approximates $`T^{-1}\int_0^T\mathrm{EPE}(u)\,du`$ with one point per interval over the joint comparison horizon. These are economic measures under the pricing distribution. There is no regulatory effective EE calculation here.

PFE is the empirical 95th or 99th percentile of the **sum on each path** at a report date, using linear interpolation between adjacent order statistics. Peak PFE is the maximum of those date-wise quantiles. It can miss excursions between observations. It differs from both a quantile of pathwise maxima and the PFE add-on in [SA-CCR](capital.md). A difference of peaks can compare different dates.

### A controlled comparison

On the synthetic Cross-asset book, gross CVA is −263,193. Enforceable offsets improve CVA by 54,903 to −208,291. Current margin terms improve it by another 113,772 to −94,519. These are signed differences of pathwise loss estimates under the same defaults and market draws.

| Same trades and dates | Average EPE | Peak PFE 95% | CVA |
|---|---:|---:|---:|
| Gross | 3,550,693 | 13,747,781 | −263,193 |
| Netted, unsecured | 2,755,599 | 11,354,985 | −208,291 |
| Current CSA | 1,168,744 | 6,633,613 | −94,519 |

Netting cannot increase the sum of positive parts for the same marks. A CSA comparison also changes the loss horizon, the transfer history and funding. A particular collateral change need not lower every metric. See [the numerical checks](validation.md) for reproduction settings.

## 2. Margin, calls and close-out

The [collateral ledger](../xva_core/engine/collateral.py) uses a 250-business-day year, two-way USD cash VM, a symmetric threshold $H$ and minimum transfer amount $M$. A positive balance $C$ means cash held. At a settled call the target is

```math
C^*(t)=\mathrm{sign}(V_s(t))(|V_s(t)|-H)^+.
```

Before the next call accrue the previous balance at the USD money-market rate. With path discount account $D(t)$, its current amount is $C(t_{\mathrm{last}})D(t_{\mathrm{last}})/D(t)$. Transfer the **full difference** only when $|C^*-C_{\mathrm{accrued}}|\ge M$. A sub-cent tolerance treats numerical ties consistently. The first call settles against the analytical initial mark. VM is released after final settlement. For a nonzero MTA every intervening call matters. With zero MTA the most recent call suffices.

For example, with $V=1.20$ million, $H=0.25$ million, $M=0.10$ million and an accrued balance of $0.90$ million, the target is $0.95$ million. The transfer due is $0.05$ million, so the bank still holds $0.90$ million. Testing the MTA against the gross mark would transfer cash incorrectly.

The economic MPOR input is a **post-default** close-out lag. Stale VM from time since the last call adds a separate gap. No more calls occur after default. For $u=\min(t+L/250,T_s)$ value the following at default, under the risk-free replacement convention.

```math
R_s(t)=\frac{D(u)V_s(u)+\sum_{t\lt v\le u}D(v)\,\mathrm{CF}_s(v)}{D(t)} .
```

The default-time mark is ex-cash. A coupon or FX settlement strictly after default, including one at close, is owed and enters the unpaid ledger once. This use of later realised states is confined to the loss during close-out. A clean mark at $t$ can never use later realisations. With zero lag or unsecured trading, $R_s=V_s(t)$.

Both parties post the same fixed segregated IM $I_s$ until final maturity. Only the defaulting party's deposit protects the survivor. There is no reuse of IM, dynamic SIMM, separate independent amount, transfer delay, haircuts, disputes, excess-IM investment spread or optimisation across currencies.

```math
X_s^+(t)=[R_s(t)-C_s(t)-I_s]^+,\qquad
X_s^-(t)=[-R_s(t)+C_s(t)-I_s]^+ .
```

The two nonnegative loss magnitudes serve different defaults. The bank's own posted IM does not cancel the protection of the counterparty's IM. The value in the funding desk before default is different again.

## 3. Default and survival weights

The [credit bootstrap](market.md) produces deterministic piecewise-constant hazards. The bank and each client have independent first default times in the base calculation, independent of the market path. The treatment is bilateral per name. There is no portfolio copula, joint-default atom or loss distribution over simultaneous defaults.

On interval $[t_i,t_{i+1}]$ let $h_c,h_b$ be its client and bank intensities, $S_c,S_b$ their survival probabilities at the left endpoint and $\delta_i$ the interval width. Include every credit knot. With $h=h_c+h_b$ define

```math
L_i=S_cS_b\frac{1-e^{-h\delta_i}}{h},\qquad
p_{c,i}=h_cL_i,\qquad p_{b,i}=h_bL_i.
```

At zero combined intensity the continuous limit is $L_i=S_cS_b\delta_i$. The [implementation](../xva_core/engine/credit.py) uses a stable exponential ratio. $L_i$ measures expected time alive during the interval and $p_{c,i}+p_{b,i}$ equals the joint survival drop. Charging both marginal default distributions in full would allow a second default after termination. See [Brigo, Buescu and Morini on first-to-default timing](https://arxiv.org/abs/1106.3496).

Evaluate the loss or funding basis once per interval, at $m_i$. Write $\langle Y\rangle_i=\mathbb E^{Q_d}[D(m_i)Y(m_i)]$. **Discount inside each path** before averaging. Replacing this by the product of means loses the covariance between discount and exposure. The intensity integral is exact on its segment. The exposure integral still has discretisation error.

Without margin $m_i$ is the midpoint. Under margin its place in the call cycle matters. After a full VM transfer the funding need restarts near zero and grows roughly like the square root of time, so midpoints that fall just after the calls understate FVA. Each $m_i$ therefore [moves by at most half a cycle](../xva_core/engine/grid.py). This keeps two running integrals close to their exact values for every call calendar in the book, the phase within the cycle and the square root of that phase. Close-out losses add the MPOR to the time since the call and are almost linear in the phase. [Tests](../tests/test_review_math.py) compare funding and losses with the continuous integral for daily, weekly and ten-day calls.

### Credit and own default

For a single set with recoveries $R_c$ and $R_b$,

```math
\mathrm{CVA}=-(1-R_c)\sum_i p_{c,i}\langle X_s^+\rangle_i,\qquad
\mathrm{DVA}=+(1-R_b)\sum_i p_{b,i}\langle X_s^-\rangle_i.
```

Client spreads, recovery, rate and FX risk, concentration and CSA terms drive CVA. DVA prices the own-default leg on negative cash flows. An improvement in DVA is not a cash hedge. A spread shock on either obligor can move *both* terms through the survival race.

### Internal charges

Use annual spreads $f$ for pure treasury liquidity and $f_I$ for posted IM. Denote the capital ratio by $k$, the hurdle by $r_K$, and the deterministic projected exposure proxy by $A_s(t)$.

```math
\begin{aligned}
\mathrm{FVA}&=-f\sum_i L_i\langle(V_s-C_s)^+\rangle_i,\\
\mathrm{MVA}&=-f_I\sum_i L_i P_d(0,m_i)I_s(m_i),\\
\mathrm{KVA}&=-kr_K\sum_i L_i P_d(0,m_i)A_s(m_i).
\end{aligned}
```

* **FVA** is a one-sided carry charge on current positive unsecured funding. VM is reusable under these assumptions. There is no own-credit component in $f$, spread benefit on surplus cash, funding netting across sets or recursive funding of the adjustments. A treasury quote embedding the bank's default spread could double count DVA.
* **MVA** funds posted segregated IM only. Funding before default uses the current mark, so neither the close-out gap nor posted IM is charged twice. Here MVA depends on the IM amount, its lifetime, discount, joint survival and dedicated funding spread.
* **KVA** is a charge on an illustrative capital commitment. It allocates today's [SA-CCR EAD](capital.md) across groups sharing product, currency, start and payment schedule. For each group $g$, set $`w_g=\max(\mathrm{SF}_g|\sum_{j\in g}D^{\mathrm{eff}}_j|,\sum_{j\in g}V_j(0))`$. Here $D^{\mathrm{eff}}$ denotes signed supervisory effective notional. Keep the contractual maturity factors even if the EAD cap binds. Aggregate matching obligations before taking absolute amounts. Then

```math
A_s(t)=\mathrm{EAD}_s(0)\frac{\sum_g w_g(1-t/T_g)^+}{\sum_g w_g}.
```

A zero EAD gives zero allocation. This [linear run-off](../xva_core/engine/runoff.py) recognises different horizons, preserves an offsetting pair and retains a positive residual fixed receipt. There is no future Basel revaluation, counterparty risk weight, CVA capital, economic loss simulation or capital funding relief. The ratio and hurdle are assumptions. They should be specified by the institution for its own purposes.

Because IM and the run-off are deterministic, their discount expectation equals the initial USD bond. Adding all three charges is a transparent policy choice. For broader frameworks see [Albanese, Caenazzo and Crépey on bilateral portfolios](https://link.springer.com/article/10.1186/s41546-017-0019-2) and [Green and Kenyon on KVA](https://arxiv.org/abs/1405.0515). The simplified charges here do not implement those papers' full replication frameworks.

## 4. Pricing the next trade

For portfolio $B$ and ticket $q$, let $X$ be the signed sum of the five adjustments. Reprice $B$, $B+q$ and $q$ alone under the target agreement on a **common grid with common innovations**. A new maturity or call date may extend the union. Always subtract the matched before leg.

| Quantity | Calculation | Interpretation |
|---|---|---|
| Incremental xVA | $X(B+q)-X(B)$ | Amount attributable to adding the ticket |
| Standalone xVA | $X(q)$ | Cost with the entire agreement applied to the ticket alone |
| Shared-set effect | $\Delta X-X(q)$ | Includes netting, VM, fixed IM, funding and capital |
| Unsecured CVA netting benefit | $\Delta\mathrm{CVA}_u-\mathrm{CVA}_u(q)$ | Isolates offsets without collateral |
| Adjusted ticket PV | $V_q(0)+\Delta X$ | Value at the entered strike |
| Leave-one-out contribution | $`X(B)-X(B\setminus\{q\})`$ | Reversal of adding an existing trade, generally non-additive |

For $s=+1$ the bank pays fixed or buys EUR. For $s=-1$ it receives fixed or sells EUR. Define $U$ as the positive USD annuity including notional, or the EUR amount times the USD discount factor for FX. Clean value is $sU(K_{\mathrm{par}}-K)$. The [quote conversion](model.md#translating-a-usd-adjustment-into-a-quote) uses $\mathrm{PV01}=10^{-4}U$ and frozen shift $s\Delta X/\mathrm{PV01}$ in bp or pips. This PV01 is the magnitude of the **coupon or outright** sensitivity. A market IR01 bumps curve quotes. A swaption quotes a premium in bp of notional. The bank pays at most the adjusted value of an option it buys and asks at least that amount for one it sells.

For a repriced break-even on a swap or a forward, the [solver](../xva_core/deal.py) evaluates $V_q(K)+\Delta X(K)$ at each candidate strike. A secant step proposes the next strike. Success requires a fresh residual within the smaller of USD 0.50 and 0.01 bp or pip in value by default. An MTA jump can prevent this, and a local solution need not be unique. This tolerance concerns the numerical root of a fixed simulation. It does not imply sub-dollar statistical accuracy. An option premium settles today and leaves the exposure unchanged, so its first quote is already the solution.

## 5. Risk and wrong-way dependence

[Risk shocks](../xva_core/risk.py) are forward finite differences in USD, stressed minus base. Curve and CDS shocks operate on par quotes followed by a rebuild. A client recovery shock keeps spreads fixed and rebuilds hazards. Rate volatilities, mean reversion and correlations other than the specified input remain frozen. ATM FX quotes also stay put, so a shock to rates or correlations bootstraps the spot volatility again. A seed alone is insufficient if event dates differ, so the simulation fingerprint must match.

| Output | Shift |
|---|---|
| USD or EUR IR01 | +1 bp to OIS quotes in that currency |
| Client or bank CS01 | +1 bp to the respective CDS strip |
| Pillar sensitivities | +1 bp to one par instrument, or +1 percentage point to one ATM FX quote |
| FX delta | EUR/USD +1% relative |
| FX vega | ATM FX volatility quotes +1 percentage point |
| USD or EUR rate vol | Absolute rate diffusion +1 bp |
| Funding or IM funding | +1 bp to its spread |
| Client recovery | +1 percentage point |
| Correlation | USD rate / spot Brownian correlation +0.01 |

Full revaluation applies to changes in market paths. Under independence, pure credit and financing shocks can reuse cached pathwise-discounted bases and replace only the weights. Invalid curves and correlation matrices are rejected. A bucket sum need not equal a parallel bump when the response is nonlinear. The scenarios are deterministic experiments without occurrence probabilities or prescribed hedges.

The [wrong-way diagnostic](../xva_core/diagnostics.py) tilts only client CVA. At each **left** endpoint the driver is the sum over that name's sets of $[V_s-C_s-I_s]^+$. Use information available then, before any future MPOR loss. Standardise across scenarios and clip at ±3. With current path survival $Q_{i,p}$, solve for $a_i$ so that

```math
\lambda_{i,p}\delta_i=a_i\exp(\beta z_{i,p}),\qquad
\frac1N\sum_p Q_{i,p}\exp(-\lambda_{i,p}\delta_i)=S_c(t_{i+1}).
```

If the driver has negligible variance, retain the deterministic intensity. Weight discounted losses by pathwise client-first probabilities, keeping the bank independent. This preserves unconditional survival on the simulation grid. It does not refit stochastic discounted CDS premiums. The exposure loading is a user stress parameter, with no estimation from default history. See [Hull and White on wrong-way risk](https://ideas.repec.org/a/taf/ufajxx/v68y2012i5p58-69.html) for the modelling problem.

On the synthetic book, $\beta=0$ restores −94,519. At $+0.6$ CVA is −170,620 and at $-0.6$ it is −53,514. The largest absolute survival error in these cases is below $10^{-14}$. Dependence moved default mass towards different market states while leaving the marginal curve almost unchanged. This diagnostic leaves the booked transfer price unchanged.
