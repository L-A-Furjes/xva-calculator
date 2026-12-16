# SA-CCR for bilateral rates and FX

The capital view measures **exposure at default (EAD)** in USD at the valuation date. A netting set with a negative mark can still have positive EAD. The bank may face a positive replacement cost by the time it closes out a defaulted portfolio.

The rules below implement a defined subset of [Basel Framework CRE52](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/52/inforce/2023-01-01/published/2020-06-05). This educational calculation does not establish regulatory compliance. EAD is an exposure measure. Calculating risk-weighted assets or a bank's actual capital requirement would require further inputs and rules.

## Reading the result

| Quantity | Meaning |
|---|---|
| Replacement cost (RC) | Positive exposure under the applicable regulatory collateral formula |
| Add-on | Sum of prescribed risk amounts after eligible offsets |
| Regulatory PFE | Add-on scaled by the excess-collateral multiplier |
| Monte Carlo PFE | An empirical quantile of positive exposure at a specified future date, shown in the exposure view |
| EAD | 1.4 times the sum of RC and regulatory PFE, subject to the margined cap |

Calculate each enforceable netting set separately and sum **final** EADs. Grouping by counterparty alone would allow impermissible offsets across different agreements. The application assumes the legal prerequisites in CRE52.7–8 hold for every designated set. Put trades in separate sets if netting cannot be recognised.

## Worked example

Take the two USD swaps from [CRE99.22–38](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/99/inforce/2023-01-01/published/2020-03-27). The 10-year USD 10m payer is marked at +30,000 and the four-year USD 10m receiver at −20,000. The table compares this **USD subset** under two agreements. The weekly case assumes all 10,000 of net MTM has been received as variation margin (VM), zero threshold, zero minimum transfer amount (MTA) and zero initial margin (IM).

| USD except factors | Unsecured | Weekly VM |
|---|---:|---:|
| Maturity factor | 1.000000 | 0.354965 |
| 10-year signed effective notional | 78,693,868 | 27,933,552 |
| 4-year signed effective notional | −36,253,849 | −12,868,840 |
| Effective notional of USD hedging set | 59,269,963 | 21,038,750 |
| Add-on | 296,349.82 | 105,193.75 |
| RC | 10,000.00 | 0.00 |
| Multiplier | 1.00 | 1.00 |
| **EAD** | **428,889.74** | **147,271.25** |

The receive-fixed position partially hedges the payer because they sit in different maturity buckets. Weekly margin reduces the risk horizon to 14 business days here. The selected USD hedge amounts match CRE99.37–38 and CRE99.83–88 to the precision of the published tables. The last row is specific to these two swaps and the stated agreements. The published examples also hold a EUR receiver swaption. The [swaption tests](../tests/test_swaptions.py) price all three trades and recover its delta of −0.2694 and effective notionals of −10,083 and −3,579 thousand under the two agreements.

## From trades to the add-on

Dates are year fractions measured from valuation. The convention is 250 business days per year. For a swap or a forward the supervisory delta $\delta_i$ is +1 for paying fixed or buying EUR and −1 for receiving fixed or selling EUR. Use the foreign principal translated at today's USD-per-EUR spot for EUR notionals, including FX forwards. The strike affects the clean mark.

**Adjusted notional** (CRE52.31–39). For a swap starting at $S$ and ending at $E$, use the supervisory duration

```math
SD = \max\left(\frac{10}{250},\frac{\exp(-0.05 S)-\exp(-0.05 E)}{0.05}\right).
```

A swaption uses the dates of its underlying swap, so $S$ is the expiry and $E$ the last payment. The rates adjusted notional is $d=N_{USD}SD$. For a forward, $d=N_{EUR}S_{FX}$, with no duration scaling.

**Option delta** (CRE52.38–40 and 52.72). A payer swaption is a call on the swap rate and a receiver is a put. With today's forward swap rate $F$, strike $K$, expiry $T$ and the prescribed volatility $`\sigma=50\%`$,

```math
\delta=\pm\,\Phi\left(\pm\,\frac{\ln\frac{F+\lambda}{K+\lambda}+\frac12\sigma^2T}{\sigma\sqrt T}\right).
```

Inside $\Phi$ the sign is plus for a payer and minus for a receiver. Outside it is plus for a bought payer or a sold receiver. The shift $\lambda$ keeps the logarithm defined when a rate or a strike is not positive. FAQ2 of CRE52.40 asks for one value per currency. The engine takes $`\lambda=\max(0.10\%-\text{lowest }F\text{ or }K,\,0)`$ across every swaption in that currency, with the 0.10% level of Article 5 of [Regulation (EU) 2021/931](https://eur-lex.europa.eu/eli/reg_del/2021/931/oj). It is zero on the demo books. This delta is a supervisory input. The sensitivity of the simulated price is different.

**Maturity factor** (CRE52.48–53). For an unmargined trade with remaining maturity $M$, $MF=\sqrt{\min(1,\max(10/250,M))}$. A forward-starting swap uses the time to final maturity for $M$. So does a swaption, since exercise settles into the swap (CRE52.31). The start date enters duration separately.

For bilateral VM, take the larger of the estimated margin period of risk and the supervisory floor in business days. The economic input is the lag $L$ from default to close-out. The [CRE50.19](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/50/inforce/2019-12-15/published/2024-07-05) horizon starts at the last collateral observation. With calls every $f$ business days the application uses $L+f-1$ as an estimate on a discrete business-day clock, including re-hedging in $L$. This timing approximation assumes no disputes or settlement delays. The floor is $9+f$, including ten days for daily calls. The engine imposes a further minimum of 20 days above 5,000 trades. Thus a 25-day close-out lag with weekly calls uses 29 days, above the 14-day floor. The regulatory maturity factor is

```math
MF=\frac{3}{2}\sqrt{\frac{MPOR_{\mathrm{days}}}{250}}.
```

The engine applies this supervisory floor independently of the economic collateral lag. Each trade contributes a signed effective notional $D_i=\delta_i d_i MF_i$.

**Hedging sets** (CRE52.45 and 52.56–59). For each rates currency, sum signed effective notionals by end date into $D_1$ (under one year), $D_2$ (one through five years inclusive) and $D_3$ (over five years). With the cross-bucket offset option, its add-on is

```math
0.005\sqrt{D_1^2+D_2^2+D_3^2+1.4(D_1 D_2+D_2 D_3)+0.6 D_1 D_3}.
```

For EUR/USD, sum across all maturities before taking the absolute value. The FX add-on is $0.04\left|\sum_i D_i\right|$. Add the rates and FX hedging-set amounts without further diversification to obtain $A$.

## From collateral to EAD

Let $V$ be the sum of signed clean marks and $I$ the net independent collateral amount (NICA). In the supported two-way segregated cash arrangement, the bank can seize the counterparty's IM on default. Its own posted IM is bankruptcy remote and excluded from NICA (CRE52.16–17). Thus $I$ equals the received IM even when each party posts the same amount. Positive VM denotes cash received and negative VM denotes cash posted.

| Treatment | Eligible collateral $C$ | RC under CRE52.10 and 52.18 |
|---|---|---|
| Unmargined | $I$ | $\max(V-C,0)$ |
| Margined | $I+VM$ | $\max(V-C,TH+MTA-I,0)$ |

For an unsecured agreement entered in the application, $I=0$. The unmargined comparison used for the cap can retain positive IM from a margined agreement.

The threshold $TH$ and MTA apply to the counterparty's obligation to post. The multiplier uses the signed amount $V-C$ before the RC floor (CRE52.20–23).

```math
m=\min\left(1,0.05+0.95\exp\left(\frac{V-C}{2\cdot0.95\cdot A}\right)\right),
\qquad PFE=mA.
```

At zero add-on, PFE is exactly zero. For display, the multiplier follows its limit at fixed $V-C$ as $A$ approaches zero from above, giving 0.05 for a negative balance and 1 otherwise.

Compute $1.4(RC+PFE)$ on each applicable basis. CRE52.2 caps the margined result at the same set's unmargined EAD. For this comparison the engine retains NICA, excludes VM and recomputes RC, each maturity factor, the add-on and the multiplier. This treatment of VM follows the interpretation in [EBA Q&A 2023_6962](https://www.eba.europa.eu/single-rule-book-qa/qna/view/publicId/2023_6962) for the corresponding CRR cap. The cap can bind with large thresholds or very short maturities. A cap can also mask economic exposure on excess VM posted.

The [implementation](../xva_core/capital/saccr.py) retains the full unmargined comparison on a margined result. Its headline EAD reflects the cap, while the RC and PFE in the contractual breakdown remain unchanged. [Regression tests](../tests/test_capital.py) check both treatments, the two published RC examples in CRE99.99–104 using equivalent net inputs, offset signs, maturity boundaries and separation by legal agreement.

## Scope limits

The engine covers fixed-notional USD and EUR vanilla swaps, European swaptions settled into them and EUR/USD forwards, with one agreement per netting set. It assumes liquid, daily-marked bilateral trades, eligible USD cash, full collateral enforceability and no repeated margin disputes. It does not evaluate legal opinions, non-cash or currency-mismatch haircuts, one-way terms, shared collateral, central clearing, Bermudan, cash-settled or FX options, basis trades, illiquidity or dispute extensions. Local implementations of Basel can differ. The internal KVA estimate uses separate economic assumptions and must be read independently of this EAD calculation.

## How KVA uses EAD

The [capital allocation](../xva_core/engine/runoff.py) groups trades within the agreement by product, currency, start and payment dates. For group $g$, let $V_i$ be each signed clean USD mark. The weight and declining exposure base are

```math
w_g = \max\left( \left|\sum_{i\in g}D_i SF_i\right|,\ \sum_{i\in g}V_i \right),\qquad
A(t) = EAD(0)\frac{\sum_g w_g(1-t/T_g)^+}{\sum_g w_g}.
```

The first term removes opposing same-schedule positions before aggregation. The second keeps a positive fixed receivable eligible when opposite principals cancel at different strikes. The **contractual** maturity factors determine the weights even when the unmargined cap binds. This keeps the weights continuous through the cap. The final capped EAD sets the total. If EAD is zero, the entire proxy is zero.

Each weight runs down linearly to the last payment of its schedule. KVA applies the capital ratio and annual hurdle to this base, integrating with USD discounting and joint survival. This is a desk allocation policy, with no projected portfolio recalculation. A swaption keeps its weight until the last payment of the swap, without any probability that it lapses. In another example, opposite EUR/USD forwards of equal EUR principal can have zero current EAD at par despite different maturities. After the shorter forward settles, the remaining leg can generate capital that this proxy misses. The reported EAD precedes any accounting CVA write-down adjustment under [CRE51](https://www.bis.org/committees/bcbs/basel-framework/standard/cre/51/inforce/2023-01-01/published/2020-03-27). No accounting write-down is supplied. See the [valuation guide](economics.md) for the other adjustments.
