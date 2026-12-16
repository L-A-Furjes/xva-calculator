"""Short methodology cards for a desk user, with equations and explicit limitations."""

import streamlit as st

from xva_app.design import GITHUB, Metric, note, pct, sections, stats, table, title, usd
from xva_app.state import Workspace
from xva_app.tour import start
from xva_app.views.capital import BASEL
from xva_core import __version__


def reading(ws: Workspace) -> None:
    r = ws.result
    left, right = st.columns([1.37, 1])
    with left, st.container(key="panel-method-run", height="stretch"):
        title("Reading a bank-side price", tag="USD")
        stats(
            Metric("Clean mark", usd(r.clean, full=True)),
            Metric("Signed xVA", usd(r.xva.total, full=True, signed=True)),
            Metric("Adjusted", usd(r.adjusted, full=True), tone="accent"),
        )
        note(
            "A positive value is an asset to the bank. Clean means free of xVA. Between coupon dates, the replacement mark "
            "includes accrued interest on unpaid coupons. Quoted USD amounts are rounded only for display."
        )
        table(
            ["Measure", "Meaning"],
            [
                ("EPE(t)", "Mean positive exposure at time t"),
                ("ENE(t)", "Signed mean negative exposure at time t"),
                ("Average EPE", "Time integral of EPE divided by the horizon"),
                ("PFE 95%", "95th percentile of positive exposure at a date"),
                ("Peak PFE 95%", "Maximum of those quantiles across report dates"),
                ("Regulatory PFE", "SA-CCR multiplier times supervisory add-on"),
            ],
            left=(0, 1),
        )
        note(
            "Sums across legal sets are formed on each path before taking portfolio quantiles. "
            "A portfolio peak is generally different from the sum of individual peaks.",
            "rule",
        )
    with right, st.container(key="panel-method-trace", height="stretch"):
        title("Current valuation", tag="Reproducibility")
        table(
            ["Input", "Setting"],
            [
                ("Data origin", r.market.source),
                ("Valuation", r.market.as_of),
                ("Paths", f"{r.settings.paths:,}"),
                ("Seed", str(r.settings.seed)),
                ("Intervals per year", str(r.settings.steps_per_year)),
                ("Simulation dates", f"{len(r.grid.times):,}"),
                ("Valuation time", f"{ws.elapsed:.3f} s"),
                ("Scenario grid", r.run_id),
                ("Valuation hash", r.valuation_id[:12]),
                ("Engine", __version__),
            ],
        )
        note(
            "Time measures the original calculation, including a jointly priced ticket when present. It excludes rendering. The scenario ID identifies grid, path count and seed. The valuation fingerprint also includes market inputs, "
            "settings and trade terms. Reproduce the synthetic book via Export → Scenario JSON.",
            "rule",
        )
    with st.container(key="panel-method-ticket"):
        title("An incremental quote")
        note(
            "For a proposed trade, subtract the existing portfolio xVA from the xVA after booking. "
            "The standalone charge values the ticket without the rest of the book. Their difference measures the joint effect "
            "of netting, margin, liquidity and capital. The separate unsecured CVA benefit isolates netting."
        )
        note(
            "The indicative quote converts the signed adjustment through a positive USD annuity per basis point, "
            "or the USD present value of one FX pip. The bank sign is positive for paying fixed or buying EUR. "
            "Solve with repricing updates the adjustment at each trial strike. A swaption quotes its premium in basis points "
            "of notional. The bank pays at most its adjusted value, or asks at least that amount when it sells."
        )
        st.button(
            "Follow the opening example",
            key="tour-restart-methods",
            icon=":material/arrow_forward:",
            icon_position="right",
            on_click=start,
            help="Restores the opening portfolio and ticket if they have changed.",
        )


def pricing(ws: Workspace) -> None:
    with st.container(key="panel-method-model"):
        title("Rates and FX under one USD measure")
        note(
            "Each rate has a Gaussian mean-reverting factor and a deterministic shift fitted to the full initial curve. "
            "Spot is USD per EUR. The EUR drift includes the change of numeraire to USD."
        )
        st.latex(
            r"\begin{aligned} d x_d &=-a_d x_d\,dt+\sigma_d\,dW_d\\"
            r"d x_e &=(-a_e x_e-\rho_{ex}\sigma_e\sigma_x)\,dt+\sigma_e\,dW_e\\"
            r"d\log S &=(r_d-r_e-\tfrac12\sigma_x^2)\,dt+\sigma_x\,dW_x\end{aligned}"
        )
        note(
            "The simulator jointly samples both factor endpoints, their time integrals and the spot Brownian increment. "
            "The exact Gaussian transition preserves their joint covariance. Antithetic pairs are independent sampling units."
        )
        title("Conditional marks")
        st.latex(r"P_i(t,T)=\mathbb E^{Q_i}\!\left[D_i(T)/D_i(t)\mid\mathcal F_t\right]")
        st.latex(r"V_{FX}(t)=s\,N_{EUR}\big[S_tP_e(t,T)-K P_d(t,T)\big]")
        note(
            "The pricing function uses the analytic conditional bond at t. A realised discount ratio through T would leak future "
            "innovations into today’s mark. Realised USD discount factors are used when averaging losses on each path."
        )
        title("Swap convention")
        note(
            "Each floating coupon compounds SOFR or €STR over its own period and pays at the end. Midway through a period, "
            "the interest accrued so far is known and the rest is not. Fixed and floating payments share dates, a short "
            "final period is allowed, and coupons drop out after settlement. EUR marks convert at the prevailing spot."
        )
        st.latex(
            r"V_{IRS}(t)=s\,N\Big[\tfrac{B(t)}{B(T_{j-1})}-P(t,T_n)-K\sum_{k\ge j}\alpha_kP(t,T_k)\Big]"
        )
        note(
            "Both legs use the local overnight curve. Compounding is continuous, without a lookback, lockout or payment lag. "
            "The setup omits fixings before today, full business calendars, separate IBOR forwarding, cross-currency basis, "
            "smiles and stochastic volatility.",
            "warn",
        )
        title("European swaptions")
        note(
            "The holder enters the swap at expiry when its clean value is positive, and the position then follows that swap "
            "to its last coupon. One rate factor moves every bond in the same direction, so a single level x* separates exercise "
            "from abandonment. Here ω is +1 for a payer and −1 for a receiver, c collects the coupons and the final "
            "principal, and v is the deviation of the factor at expiry."
        )
        st.latex(
            r"\begin{aligned}V_{SWPT}(t)&=s\,N\,\omega\Big[P(t,T_0)\,\Phi(\omega d)"
            r"-\sum_k c_kP(t,T_k)\,\Phi\big(\omega(d-B_kv)\big)\Big]\\"
            r"d&=\big(\mathbb E^{T_0}[x(T_0)\mid\mathcal F_t]-x^*\big)/v,\qquad B_k=B(T_k-T_0)\end{aligned}"
        )
        note(
            "The premium settles today and stays outside the exposure. A bought option keeps a positive mark until expiry. "
            "A sold option can only owe money before expiry, then becomes a swap that can go either way."
        )
    with st.container(key="panel-method-csa"):
        title("Collateral and loss exposure")
        note(
            "Net marks only inside each enforceable set. Bilateral USD VM targets the mark outside a symmetric threshold. "
            "The total transfer settles when its amount reaches the MTA. Cash earns the realised overnight rate. "
            "Currency and time inputs use USD and 250 business days per year."
        )
        st.latex(
            r"\begin{aligned}"
            r"X^+_t&=(V^{close}_t-VM_t-IM^{held}_t)^+\\"
            r"X^-_t&=(VM_t-V^{close}_t-IM^{posted}_t)^+"
            r"\end{aligned}"
        )
        note(
            "Both loss magnitudes are nonnegative. At default the margin balance freezes in discounted units. Close-out includes the later mark and unpaid cash flows "
            "through MPOR, discounted back to default. This loss can depend on events after default while the clean mark remains conditional. "
            "Surviving balances are released at the final settlement."
        )


def economics(ws: Workspace) -> None:
    s = ws.settings
    with st.container(key="panel-method-costs"):
        title("Bilateral first-to-default pricing")
        note(
            "D is the USD discount factor, Q is joint survival and h is each name’s hazard. The two default times are independent of each other and of markets in the base model. "
            "Integrate each competing default probability over every interval and sample discounted exposure once, near its midpoint. Under margin that date moves by at most half a call cycle, to sample every part of the cycle evenly."
        )
        st.latex(
            r"\begin{aligned}"
            r"Q&=Q_b Q_c\\"
            r"CVA&=-(1-R_c)\int Q h_c\,\mathbb{E}[D X^+]\,dt\\"
            r"DVA&=+(1-R_b)\int Q h_b\,\mathbb{E}[D X^-]\,dt"
            r"\end{aligned}"
        )
        note(
            "X⁺ and X⁻ are the two loss magnitudes after collateral. The displayed ENE is minus the mean of X⁻. The curves are fitted to running CDS quotes using quarterly premiums, "
            "accrual on default and piecewise-constant hazards. The dependence stress preserves marginal survival only."
        )
        title("Internal economics")
        st.latex(
            r"\begin{aligned}FVA&=-s_F\int Q\,\mathbb E[D(V-VM)^+]\,dt\\"
            r"MVA&=-s_{IM}\int Q\,P_d(0,t)\,IM^{posted}\,dt\\"
            r"KVA&=-k\,h_K\int Q\,P_d(0,t)\,A(t)\,dt\end{aligned}"
        )
        table(
            ["Cost", "Basis", "Applied assumption"],
            [
                ("FVA", "One-sided liquidity only", f"{s.funding * 1e4:.2f} bp"),
                ("MVA", "Fixed segregated IM", f"{s.im_funding * 1e4:.2f} bp"),
                ("KVA", "Capital ratio × hurdle", pct(s.capital_ratio) + " × " + pct(s.hurdle)),
            ],
            left=(0, 1),
        )
        note(
            "A(t) is a proxy for future EAD. No own default spread enters liquidity funding. Segregated IM cannot fund the clean position. "
            "Adding a longer trade may extend the funding period of all contractual IM in its set. "
            "Current EAD is allocated to matching payment schedules. Each weight is the larger of the net absolute supervisory amount and positive clean value. Each allocation runs down linearly to maturity."
        )
        note(
            "These are simplified internal charges. They omit dynamic IM, regulatory risk weights, capital tax effects, "
            "future loss of offsets when a hedge matures, recursive funding and accounting-specific fair value policy.",
            "warn",
        )


def about(ws: Workspace) -> None:
    left, right = st.columns(2)
    with left, st.container(key="panel-about", height="stretch"):
        title("xVA · Counterparty Risk & Pricing", tag=__version__)
        note("Lucas-Aleksander Fürjes · Independent personal project")
        note(
            "This research application explores a bilateral portfolio of USD and EUR swaps, European swaptions and EUR/USD forwards. "
            "The illustrative pricing policy has no institutional affiliation. No trading, regulatory filing or investment decision should rely on it."
        )
        title("Privacy")
        note(
            "The public demo generates independent fictional inputs. Only the initial synthetic run is shared between sessions. "
            "Treat browser uploads as transfers to the running server. Use a trusted local server for confidential material. "
            "Reports are disabled for imported markets."
        )
        st.link_button("Project on GitHub", GITHUB, icon=":material/open_in_new:")
    with right, st.container(key="panel-references", height="stretch"):
        title("Selected references")
        links = [
            ("Hull & White · Interest rate derivatives", "https://doi.org/10.1093/rfs/3.4.573"),
            ("Jamshidian · Options on swaps", "https://doi.org/10.1111/j.1540-6261.1989.tb02413.x"),
            ("Brigo, Buescu & Morini · Bilateral valuation", "https://arxiv.org/abs/1106.3496"),
            ("Green, Kenyon & Dennis · Cost of capital", "https://arxiv.org/abs/1405.0515"),
            ("BCBS · Basel Framework CRE52", BASEL),
            (
                "BCBS · CRE99 examples",
                "https://www.bis.org/committees/bcbs/basel-framework/standard/cre/99/inforce/2023-01-01/published/2020-03-27",
            ),
        ]
        for label, url in links:
            st.link_button(label, url, icon=":material/open_in_new:", width="stretch")
        note(
            "The implementation guide in the source distribution documents conventions, validation cases and limits."
        )


def methods(ws: Workspace) -> None:
    views = {
        "Reading the desk": reading,
        "Market model": pricing,
        "xVA equations": economics,
        "About": about,
    }
    view = sections(
        "Methodology", "Definitions, assumptions and reproducibility.", list(views), "methods"
    )
    views[view](ws)
