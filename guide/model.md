# Conditional pricing under the USD measure

The bank reports in USD. Positive value means an asset to the bank. All marks are free of valuation adjustments. At a future date the replacement value includes the accrued part of any unpaid coupon. The [instrument pricer](../xva_core/pricing/instruments.py) reads each money-market account from the [simulator](../xva_core/pricing/gaussian.py) up to the observation date and never beyond it.

## Contract conventions

| Item | Implementation |
|---|---|
| Rates | One OIS curve per currency for projection and discounting, USD SOFR and EUR €STR |
| IRS | Constant principal, overnight rate compounded over each period and paid in arrears on the same dates as fixed coupons |
| Swaption | European option to enter the swap above on its start date, settled into that swap. The premium is paid today |
| FX forward | Deliverable EUR against USD. Spot and strike are USD per EUR. The EUR amount is the notional |
| Dates | Year fractions from today, start at or after zero, short final period permitted |
| Settlement | No payment lag. A mark at a cash-flow date excludes the payment unless `before_payment=True` |
| Currency conversion | A EUR mark uses contemporaneous spot. A realised EUR cash flow uses spot on its own payment date |

The OIS curve of each currency projects and discounts both legs, as for a cleared SOFR or €STR swap. Floating coupons are **compounded in arrears**. The model uses the continuous limit of daily compounding, without a lookback, lockout or payment delay. At a 4% rate the limit moves a one-year coupon by about 0.02 bp. Actual holiday calendars, fixings before time zero, separate IBOR projection curves and cross-currency basis are outside this model. The same clean curves apply under every CSA. The collateral engine changes exposure and funding terms without switching the underlying discount convention. Read [market construction and calibration](market.md) before interpreting a quote residual.

## Why the exposure mark is conditional

For a payment of one unit of domestic currency at $T$, the value at $t$ is

```math
P_d(t,T)=\mathbb E^{Q_d}\left[\frac{D_d(T)}{D_d(t)}\mid\mathcal F_t\right],
\qquad D_d(t)=\exp\left(-\int_0^t r_d(u)\,du\right).
```

A single realised ratio contains rate shocks after $t$. Substituting it for the conditional expectation changes the distribution of marks. This matters even if the unconditional discounted mean is correct. Convex positive-part operations can turn that extra noise into an upward exposure bias.

The pricer only reads current rate factors, current FX spot, interest compounded up to $t$ and today's fitted curves. The exposure engine uses realised $D_d(t)$ to discount the resulting pathwise amounts. For example, the discounted positive exposure before collateral is $\mathbb E[D_d(t)\max(V_t,0)]$. Separating the expectation into a product of averages would discard dependence between rates and exposure.

An economic close-out **after** default can involve a later date. A simulated margin period of risk therefore uses later marks and any unpaid cash flows for a realised loss calculation. It leaves the pre-default clean mark unchanged.

## Hull–White curve fit

Use $i=d$ for USD and $i=e$ for EUR. Define

```math
B_a(u)=\frac{1-e^{-au}}{a}, \qquad B_0(u)=u,\qquad
f_i(0,t)=-\partial_t\log P_i(0,t).
```

Under its local money-market measure each short rate has the [Hull–White extended Vasicek form](https://doi.org/10.1093/rfs/3.4.573)

```math
r_i(t)=f_i(0,t)+\frac{\sigma_i^2}{2}B_{a_i}(t)^2+x_i(t),
\qquad dx_i=-a_i x_i\,dt+\sigma_i\,dW_i,\qquad x_i(0)=0.
```

A constant-parameter Vasicek short rate generates its own initial term structure. Here the deterministic shift fits the entire input discount curve. Integrating the initial forward uses differences of log discount factors, so the simulator never has to differentiate an interpolated curve at its knots. The constant speed $a_i$ is per year and $\sigma_i$ is an absolute rate volatility per square root of a year.

Writing $b=B_{a_i}(T-t)$, the [conditional bond](../xva_core/pricing/rates.py) is

```math
P_i(t,T)=\frac{P_i(0,T)}{P_i(0,t)}
\exp\left[-b x_i(t)-\frac{\sigma_i^2}{2}
\left(bB_{a_i}(t)^2+b^2B_{2a_i}(t)\right)\right].
```

This gives $P_i(t,t)=1$ and recovers every initial discount factor at $t=0$. The EUR formula still values a bond in EUR. The **distribution of its state** changes under the common USD measure.

## Currency and measure change

Under $Q_d$, let $S$ be USD per EUR and let $\rho_{de}$, $\rho_{dx}$ and $\rho_{ex}$ denote instantaneous correlations of the two rate drivers and the spot FX driver. The dynamics are

```math
\begin{aligned}
dx_d &= -a_d x_d\,dt+\sigma_d\,dW_d,\\
dx_e &= (-a_e x_e-\rho_{ex}\sigma_e\sigma_x)\,dt+\sigma_e\,dW_e,\\
d\log S &= (r_d-r_e-\tfrac12\sigma_x^2)\,dt+\sigma_x\,dW_x.
\end{aligned}
```

The spot volatility $\sigma_x$ is a step function of time, [bootstrapped to the ATM strip](market.md#spot-volatility). The foreign drift adjustment has a negative sign with this FX convention. It makes both $D_d(t)S_t$ times the EUR cash account and $D_d(t)S_tP_e(t,T)$ martingales. This is the deterministic FX volatility case of [Grzelak and Oosterlee, equations 11–14](https://ir.cwi.nl/pub/18789/18789D.pdf#page=6). Positive semidefiniteness requires each correlation to be in $[-1,1]$ and

```math
|\rho_{ex}-\rho_{de}\rho_{dx}|
\le \sqrt{(1-\rho_{de}^2)(1-\rho_{dx}^2)}.
```

The model checks this bound before simulation, including perfectly correlated cases. Correlations are assumptions unless the user supplies estimates.

## Exact simulation on an event grid

Each path has five centred unit-volatility coordinates $Y=(X_d,J_d,X_e,J_e,W_x)$. Here $`dX_i=-a_i X_i\,dt+dW_i`$ and $`dJ_i=X_i\,dt`$. Let $A$ be the resulting linear drift matrix. Let $G$ place the three-driver Brownian correlation matrix in rows and columns 1, 3 and 5, with zeros elsewhere.

For any interval of length $h$, the transition and innovation covariance are

```math
F=e^{Ah},\quad Q_h=\int_0^h e^{Au}G e^{A^\top u}\,du.
```

The [Van Loan block exponential](https://doi.org/10.1109/TAC.1978.1101743) has upper-left block $F$ and upper-right block $Q_hF^{-\top}$. The implementation composes shorter transitions for large $a_i h$ to control numerical growth in the auxiliary block. The covariance of $Y$ evolves by $C_{t+h}=F C_t F^\top+Q_h$.

To draw these innovations in a stable order, first couple three Brownian increments. Conditional on the increments, sample the two correlated Gaussian residuals of the integrated rate factors. The identity $\Delta W_i=X_i^{\mathrm{innovation}}+a_i J_i^{\mathrm{innovation}}$ then gives each endpoint. Reusing the same innovations for a volatility shock keeps unchanged factors aligned. An FX correlation shock leaves the centred USD and EUR rate drivers unchanged.

A change of spot volatility between two requested dates gets its own step, so $\sigma_x$ is constant over each transition. With $`v_i(t)=\mathrm{Var}(J_i(t))=\int_0^t B_{a_i}(u)^2\,du`$ and the mean $m_i$ of each factor under the USD measure, recover

```math
\begin{aligned}
x_i(t)&=\sigma_i X_i(t)+m_i(t),\\
I_i(t)&=\int_0^t r_i(u)\,du\\
&=-\log P_i(0,t)+\tfrac12\sigma_i^2v_i(t)+\sigma_i J_i(t)+\int_0^t m_i(u)\,du,\\
D_i(t)&=e^{-I_i(t)},\\
S_t&=S_0\exp\left[I_d(t)-I_e(t)-\tfrac12\int_0^t\sigma_x^2\,du+\int_0^t\sigma_x\,dW_x\right].
\end{aligned}
```

The USD mean is zero. Over a step of length $h$ with pull $q=-\rho_{ex}\sigma_e\sigma_x$, the EUR mean follows $m_e(t+h)=e^{-a_eh}m_e(t)+qB_{a_e}(h)$. Its integral grows by $`m_e(t)B_{a_e}(h)+q\int_0^hB_{a_e}(u)\,du`$. The last term uses $B_a'(u)=1-aB_a(u)$, so $`\int_0^h B_a(u)\,du=B_a(h)^2/2+a v(h)`$. The variance term also explains the exact initial fit. Under the local measure $m_i=0$ and the Gaussian expectation of $\exp(-\sigma_i J_i)$ cancels the convexity correction.

**Exact** applies to the joint Gaussian transition. Finite path counts, exposure dates, collateral call dates and default integration still matter. The simulator uses a local NumPy generator and antithetic pairs. The second half of each batch negates the first half's centred shocks. For an uncertainty estimate, average the two **payoffs** in each pair and compute the standard error across independent pair averages. Common-scenario comparisons require the same grid, seed, path count and batching.

## IRS valuation through accrual and payment

Write the schedule as $T_0,\dots,T_n$, where $T_0$ is the start, $\alpha_j=T_j-T_{j-1}$ and $K$ is the fixed coupon. A unit payer receives floating and pays fixed. A receiver reverses the sign. Use the local currency curve throughout this section.

Let $B_i(t)=1/D_i(t)$ be the overnight account of the swap's currency. The coupon paid at $T_j$ is

```math
R_j=\frac{B_i(T_j)}{B_i(T_{j-1})}-1.
```

It is only known at $T_j$. Before start, the floating leg is $P(t,T_0)-P(t,T_n)$. For $T_{j-1}\leq t\lt T_j$, the amount accrued so far can be rolled at the overnight rate until payment, so $1+R_j$ is worth $B_i(t)/B_i(T_{j-1})$ today. Later coupons telescope. The replacement value per unit of payer principal is

```math
V_t=\frac{B_i(t)}{B_i(T_{j-1})}-P(t,T_n)
   -K\sum_{k=j}^n\alpha_kP(t,T_k).
```

The floating leg simplifies to $1-P(t,T_n)$ **at the start of a period**. The net accrual is $B_i(t)/B_i(T_{j-1})-1-K(t-T_{j-1})$. At $T_j$ the left and right limits differ by $R_j-\alpha_jK$, which is also the amount returned by `cashflows` before multiplying by signed principal and FX. After final settlement the mark and accrual are zero. A missing accrual start raises an error. Future payment dates can be off the simulation grid for a conditional mark.

Compared with a term rate fixed in advance, inception values are identical. The difference appears after a period starts: the running coupon keeps moving with the overnight rate, so it adds some exposure between payment dates. [Lyashenko and Mercurio (2019)](https://www.risk.net/regulation/7027281/looking-forward-to-backward-looking-rates) describe the two conventions in one framework. A [test](../tests/test_pricing_contracts.py) seasons the same swap in QuantLib with 72 daily fixings and recovers each simulated mark.

The remaining swap identities follow the single-curve case in [OpenGamma, sections 2–3](https://quant.opengamma.io/Hull-White-One-Factor-Model-OpenGamma.pdf). The par coupon at inception is

```math
K_{par}=\frac{P(0,T_0)-P(0,T_n)}{\mathcal A},
\qquad \mathcal A=\sum_j\alpha_jP(0,T_j).
```

## European swaptions

A bought payer lets the bank enter the payer swap of the previous section at $T_0$. A bought receiver lets it enter the opposite swap. Settlement is physical, so an exercised option leaves a live swap until $T_n$. The premium is paid today and stays outside the exposure.

Let $c_k=K\alpha_k$ for each coupon, plus one on the last date. Exercising a payer is worth $1-\sum_kc_kP(T_0,T_k)$. A single factor moves all these bonds in the same direction, so one level $x^*$ separates exercise from abandonment. This is [Jamshidian's decomposition](https://doi.org/10.1111/j.1540-6261.1989.tb02413.x). With $\omega=+1$ for a payer and $-1$ for a receiver, the [value to the holder](../xva_core/pricing/swaption.py) per unit of principal is

```math
V_t=\omega\Big[P(t,T_0)\,\Phi(\omega d_t)-\sum_{k=1}^nc_kP(t,T_k)\,\Phi\big(\omega(d_t-b_kv_t)\big)\Big],
```

where $\tau=T_0-t$, $b_k=B_a(T_k-T_0)$ and

```math
d_t=\frac{1}{v_t}\Big[e^{-a\tau}x_t-\tfrac12\sigma^2B_a(\tau)^2-x^*\Big],\qquad v_t^2=\sigma^2B_{2a}(\tau).
```

The numerator holds the mean of $x(T_0)$ under the forward measure of the expiry. Taking $P(\cdot,T_k)$ as numeraire lowers that mean by $b_kv_t^2$, which gives the shift inside each coupon term. An option on a EUR swap is valued in EUR and converted at spot. A strike below zero turns coupons into receipts and still leaves one boundary, because the principal is paid last.

Each path decides once, at $T_0$, from the sign of $\omega(x_{T_0}-x^*)$. The position is then the swap on exercised paths and zero on the others. The decision compares clean values and ignores the holder's own credit, funding and capital costs. Before expiry a bought option cannot have a negative mark and a sold one cannot have a positive mark. After expiry both can go either way.

The ticket converts the premium to a Bachelier volatility through the swap annuity. When the expiry and tenor are on the calibration grid it also shows the quoted ATM volatility, and the difference is the [fit residual](market.md). The model has almost no smile. On the demo market its implied volatility stays within 1.5 bp of the ATM level for strikes up to 200 bp away. Bermudan exercise, cash settlement and a quoted smile are outside this version.

## FX pricing and volatility

A forward to buy $N$ EUR against USD at strike $K$ has pre-delivery mark

```math
V_t=N[S_tP_e(t,T)-KP_d(t,T)],\qquad
F(t,T)=S_t\frac{P_e(t,T)}{P_d(t,T)}.
```

At delivery the net USD cash equivalent is $N(S_T-K)$. The post-delivery mark is zero. A sell-EUR trade reverses the sign.

An option expiring at $t$ on the forward delivered at $T\geq t$ has a lognormal forward under the USD delivery-forward measure. Its annualised Black variance is

```math
\sigma_B^2(t,T)=\frac{1}{t}\int_0^t w(u)^\top Rw(u)\,du,
\quad w(u)=\begin{pmatrix}
\sigma_d B_{a_d}(T-u)\\
-\sigma_e B_{a_e}(T-u)\\
\sigma_x(u)
\end{pmatrix},
```

where $R$ is the instantaneous Brownian correlation matrix. `fx_forward_vol` obtains the rate part from $Q_t$ and adds one closed-form cross term per volatility interval. The spot volatility $\sigma_x$ can therefore differ from a quoted ATM option volatility. The comparison assumes coincident expiry and delivery unless a separate delivery is supplied. The engine has no smile dynamics or FX basis fit.

## Translating a USD adjustment into a quote

Let $s=+1$ for paying fixed or buying EUR and $s=-1$ for the opposite side. With $U$ the positive USD value of a full unit of coupon or strike, the clean USD value equals $sU(K_{par}-K)$, where $K_{par}=F(0,T)$ for FX.

| Trade | $U$ | `pv01` |
|---|---:|---:|
| USD swap | $N\mathcal A$ | USD per coupon bp |
| EUR swap | $S_0N\mathcal A$ | USD per coupon bp |
| EUR/USD forward | $NP_d(0,T)$ | USD per pip |

In each case `pv01` equals $10^{-4}U$. It measures a contractual strike change with market curves held fixed. A market IR01 requires an OIS quote shock, curve reconstruction and portfolio repricing.

A swaption quotes its premium $\pi$ as a share of notional, with $s=+1$ when the bank buys. Its clean value is $sN\pi$ in USD, where a EUR notional converts at spot, and one bp of notional replaces `pv01`. The bank breaks even at $\pi+s\Delta X/N$. The premium settles today, so moving it changes no exposure and needs no repricing.

For signed incremental adjustment $\Delta X$ on a swap or a forward, the frozen-adjustment break-even shift in bp or pips is $s\Delta X/\mathrm{pv01}$. A negative adjustment lowers the bank's payer coupon or EUR bid. An actual change in strike can alter collateral and exposure. The [deal solver](../xva_core/deal.py) therefore offers a separate repricing check of $sU(K_{par}-K)+\Delta X(K)=0$.

## Reproducing the checks

Install the optional benchmark dependency for the QuantLib comparisons. The rest of the checks run with the development dependencies.

```bash
python -m pip install ".[dev,benchmark]"
python -m pytest -q -s tests/test_pricing_contracts.py tests/test_pricing_dynamics.py tests/test_swaptions.py
```

The [contract tests](../tests/test_pricing_contracts.py) truncate whole paths after an observation time, change all later state histories and poison the realised discount account. The same-date conditional mark must survive each test. Other checks compare direct cash flows with pre/post jumps and the clean value of a forward-starting swap with [QuantLib's DiscountingSwapEngine](https://github.com/lballabio/QuantLib/blob/master/ql/pricingengines/swap/discountingswapengine.cpp).

The [swaption tests](../tests/test_swaptions.py) compare premiums with a direct integration of the payoff and with [QuantLib's Jamshidian engine](https://github.com/lballabio/QuantLib/blob/master/ql/pricingengines/swaption/jamshidianswaptionengine.cpp). On every path and date a payer less a receiver must equal the forward swap. Discounted marks plus cash must keep their initial value on average, before and after exercise.

The [dynamics tests](../tests/test_pricing_dynamics.py) integrate all 25 elements of the innovation covariance by numerical quadrature. They also compare USD and EUR conditional bond prices with [QuantLib HullWhite](https://github.com/lballabio/QuantLib/blob/master/ql/models/shortrate/onefactormodels/hullwhite.cpp) and check martingales in USD. The QuantLib 1.44 run gave a maximum absolute bond error below $8\times10^{-12}$ across 112 comparisons.

The following synthetic test run uses 32,768 paths, or 16,384 independent pairs. The FX rows use seed 767, the one-period swaption uses 232 and both five-year swaption tests use 224. Values are discounted to time zero. These are isolated validation instruments with their own inputs, independent of the demonstration portfolio.

| Positive exposure benchmark | Reference USD | Simulated USD | Paired standard error USD |
|---|---:|---:|---:|
| 7Y EUR/USD forward at 1.70Y, Black call | 80,763.91 | 80,398.20 | 414.14 |
| Same forward at 4.25Y | 118,781.22 | 118,249.45 | 789.16 |
| Same forward just before delivery | 157,716.04 | 157,436.36 | 1,240.71 |
| 2Y into 1Y EUR payer, analytic bond put | 98,425.37 | 98,521.75 | 748.34 |
| 2Y into 5Y USD payer, fitted ATM swaption | 21,203.68 | 21,269.20 | 113.99 |
| 2Y into 5Y EUR payer, fitted ATM swaption | 19,152.54 | 19,281.06 | 113.38 |

Each option benchmark checks a nonlinear positive part. A martingale check alone could miss a defect in the exposure distribution. Monte Carlo agreement quantifies sampling error within the stated model and leaves model risk, calibration uncertainty and legal close-out assumptions to separate review.
