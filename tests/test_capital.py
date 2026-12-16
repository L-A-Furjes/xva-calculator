"""Published Basel checks, sign conventions, aggregation and cap boundaries."""

from dataclasses import replace
from math import exp, inf, nan, sqrt

import pytest

from xva_core.capital import saccr
from xva_core.domain import CSA, Trade

PAYER = Trade("A", "IRS", "Acorn", "Net", "USD", 10e6, 10, 0.03, 1)
RECEIVER = replace(PAYER, id="B", direction=-1, maturity=4)
FX = Trade("C", "FX", "Acorn", "Net", "EUR", 1e6, 1, 1.17, 1)


@pytest.mark.parametrize(
    "margined, mpor, d2, d3, effective, addon",
    [
        (False, None, -36_254, 78_694, 59_270, 296.35),
        (True, 14, -12_869, 27_934, 21_039, 105),
    ],
)
def test_basel_cre99_usd_hedging_set(
    margined: bool, mpor: int | None, d2: int, d3: int, effective: int, addon: float
) -> None:
    """CRE99.22–38 and 99.83–88, USD swaps only. Tables use USD thousands."""
    terms = CSA(margined=margined, frequency_days=5)
    vm = 10_000 if margined else 0
    r = saccr([PAYER, RECEIVER], {"A": 30_000, "B": -20_000}, terms, 1.2, vm)
    assert r.mpor_days == mpor
    assert [(leg.delta, leg.bucket) for leg in r.legs] == [(1, 3), (-1, 2)]
    assert [round(leg.duration, 2) for leg in r.legs if leg.duration] == [7.87, 3.63]
    (hs,) = r.hedging_sets
    assert hs.hedging_set == "USD"
    assert tuple(round(d / 1e3) for d in hs.buckets) == (0, d2, d3)
    assert round(hs.effective_notional / 1e3) == effective
    assert round(hs.addon / 1e3, 0 if margined else 2) == addon
    assert r.addon == hs.addon
    assert r.mtm == 10_000
    assert r.rc == 10_000 - vm
    assert r.uncapped_ead == pytest.approx(1.4 * (r.rc + hs.addon))
    # These are the USD-only figures in guide/capital.md.
    assert round(r.ead, 2) == (147_271.25 if margined else 428_889.74)


@pytest.mark.parametrize(
    "vm, nica, rc",
    [(80e6, 10e6, 0), (79.5e6, 0, 1e6)],
)
def test_basel_cre99_99_to_104_rc_inputs(vm: float, nica: float, rc: float) -> None:
    """Use equivalent net cash inputs in USD for the two RC examples."""
    terms = CSA(margined=True, mta=1e6, im=nica)
    r = saccr([PAYER], {"A": 80e6}, terms, 1.2, vm)
    assert r.collateral == vm + nica
    assert r.rc == rc


def test_fx_forward_spot_conversion_sign_and_maturity_scaling() -> None:
    short = replace(FX, id="D", direction=-1, maturity=0.25, notional=3e6)
    r = saccr([FX, short], {"C": 0, "D": 0}, CSA(), 1.2, 0)
    assert r.legs[0].adjusted_notional == 1_200_000
    assert r.legs[1].duration is r.legs[1].bucket is None
    assert r.legs[1].maturity_factor == 0.5
    assert r.legs[1].effective_notional == -1_800_000
    (hs,) = r.hedging_sets
    assert hs.hedging_set == "EUR/USD"
    assert hs.buckets == ()
    assert hs.effective_notional == -600_000
    assert r.addon == r.pfe == 24_000
    assert r.ead == 33_600


def test_ir_currencies_and_fx_do_not_offset_each_other() -> None:
    other = replace(RECEIVER, currency="EUR", maturity=10)
    r = saccr([PAYER, other, FX], {"A": 0, "B": 0, "C": 0}, CSA(), 1.2, 0)
    assert len(r.hedging_sets) == 3
    assert r.legs[1].notional_usd == 12e6
    assert r.addon == pytest.approx(22e6 * (1 - exp(-0.5)) / 0.05 * 0.005 + 48_000)


def test_ir_all_three_buckets_have_partial_offset() -> None:
    # Construct signed bucket sums of USD 1m, -2m and 3m.
    trades = [
        replace(
            PAYER,
            id=str(i),
            maturity=m,
            direction=1 if i != 2 else -1,
            notional=i * 1e6 * 0.05 / ((1 - exp(-0.05 * m)) * sqrt(min(m, 1))),
        )
        for i, m in enumerate((0.5, 1.0, 6.0), start=1)
    ]
    r = saccr(trades, {t.id: 0.0 for t in trades}, CSA(), 1.2, 0)
    (hs,) = r.hedging_sets
    assert hs.buckets == pytest.approx((1e6, -2e6, 3e6))
    assert hs.effective_notional == pytest.approx(sqrt(4.6) * 1e6)


def test_forward_start_and_duration_floor_are_independent_of_maturity_factor() -> None:
    forward = replace(PAYER, start=4.5, maturity=5)
    stub = replace(RECEIVER, start=7.999, maturity=8)
    r = saccr([forward, stub], {"A": 0, "B": 0}, CSA(), 1.15, 0)
    assert r.legs[0].duration == pytest.approx((exp(-0.225) - exp(-0.25)) / 0.05)
    assert r.legs[0].bucket == 2
    assert r.legs[1].duration == 10 / 250
    assert r.legs[1].maturity_factor == 1
    assert r.legs[1].bucket == 3


@pytest.mark.parametrize("base", [PAYER, FX])
@pytest.mark.parametrize("mtm, multiplier", [(0, 1), (-10, 0.05), (20, 1)])
def test_exact_offset_and_multiplier_limit(base: Trade, mtm: float, multiplier: float) -> None:
    hedge = replace(base, id="H", direction=-1)
    r = saccr([base, hedge], {base.id: 100 + mtm, "H": -100}, CSA(), 1.2, 0)
    assert r.addon == r.pfe == 0
    assert r.multiplier == multiplier
    assert r.ead == 1.4 * max(mtm, 0)


def test_identical_positions_double_the_addon() -> None:
    single = saccr([PAYER], {"A": 0}, CSA(), 1.1, 0)
    double = saccr([PAYER, replace(PAYER, id="B")], {"A": 0, "B": 0}, CSA(), 1.1, 0)
    assert double.addon == 2 * single.addon


def test_order_and_scale_invariance_with_cash_collateral() -> None:
    trades = [PAYER, RECEIVER, FX]
    marks = {"A": 120_000, "B": -85_000, "C": 20_000}
    csa = CSA(margined=True, threshold=10_000, im=15_000, mta=500)
    base = saccr(trades, marks, csa, 1.15, 45_000)
    other = saccr(
        [replace(t, notional=2 * t.notional) for t in reversed(trades)],
        {key: 2 * value for key, value in marks.items()},
        replace(csa, threshold=20_000, im=30_000, mta=1_000),
        1.15,
        90_000,
    )
    assert other.multiplier == base.multiplier
    assert other.ead == 2 * base.ead
    assert other.unmargined_ead == 2 * base.unmargined_ead


def test_multiplier_uses_signed_net_mark_before_the_call_floor() -> None:
    csa = CSA(margined=True, threshold=5_000, mta=500, im=1_000)
    r = saccr([FX], {"C": 20_000}, csa, 1.2, 21_000)
    assert r.rc == 4_500
    assert r.addon == pytest.approx(14_400)
    assert r.multiplier == pytest.approx(0.05 + 0.95 * exp(-2_000 / (1.9 * 14_400)))
    assert not r.capped
    assert r.ead == 1.4 * (r.rc + r.pfe)
    assert saccr([FX], {"C": -1e10}, CSA(), 1.2, 0).multiplier == 0.05


def test_posted_vm_is_negative() -> None:
    r = saccr([FX], {"C": -25_000}, CSA(margined=True), 1.2, -30_000)
    assert r.rc == 5_000
    assert r.multiplier == 1


def test_unmargined_cap_removes_vm_and_call_floor_but_keeps_nica() -> None:
    terms = CSA(margined=True, threshold=500_000, mta=5_000, im=20_000)
    r = saccr([FX], {"C": 100_000}, terms, 1.2, 10_000)
    assert r.rc == 485_000
    assert r.margined and r.capped
    cap = r.unmargined
    assert cap is not None
    assert not cap.margined and not cap.capped
    assert cap.vm == 0
    assert cap.nica == cap.collateral == 20_000
    assert cap.rc == 80_000
    assert cap.addon == cap.pfe == 48_000
    assert r.ead == r.unmargined_ead == cap.ead == 179_200
    assert r.uncapped_ead > r.ead


def test_short_dated_cap_recomputes_maturity_factor_and_multiplier() -> None:
    """CRE52.2 FAQ 1. The ten-day floor can leave margined EAD higher."""
    trade = replace(FX, maturity=1 / 250)
    r = saccr([trade], {"C": -10_000}, CSA(margined=True, mpor_days=2), 1.2, 0)
    assert r.mpor_days == 10
    assert r.legs[0].maturity_factor == pytest.approx(0.3)
    assert r.capped and r.unmargined is not None
    assert r.unmargined.legs[0].maturity_factor == 0.2
    assert r.unmargined.multiplier < r.multiplier
    assert r.ead == pytest.approx(1.4 * 9600 * (0.05 + 0.95 * exp(-10_000 / 18_240)))


@pytest.mark.parametrize("frequency,expected", [(1, 25), (5, 29), (10, 34)])
def test_mpor_above_the_floor(frequency: int, expected: int) -> None:
    # CRE50.19 starts at the last observation. In the worst business-day
    # position inside a call cycle that adds f-1 days to the close-out lag.
    terms = CSA(margined=True, frequency_days=frequency, mpor_days=25)
    r = saccr([FX], {"C": 0}, terms, 1.1, 0)
    assert r.mpor_days == expected
    assert r.legs[0].maturity_factor == pytest.approx(1.5 * sqrt(expected / 250))


def test_large_bilateral_set_has_twenty_day_floor() -> None:
    trades = [replace(FX, id=str(i)) for i in range(5001)]
    r = saccr(trades, {t.id: 0.0 for t in trades}, CSA(margined=True), 1.2, 0)
    assert r.mpor_days == 20


def test_only_the_requested_netting_set_is_valued() -> None:
    marks = {"A": 100, "B": -100}
    r = saccr([PAYER], marks, CSA(), 1.2, 0)
    assert r.mtm == 100
    for other in (replace(RECEIVER, netting_set="Other"), replace(RECEIVER, counterparty="Elm")):
        with pytest.raises(ValueError, match="legal netting set"):
            saccr([PAYER, other], marks, CSA(), 1.2, 0)


def test_invalid_or_incomplete_inputs_fail_closed() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        saccr([], {}, CSA(), 1.2, 0)
    with pytest.raises(ValueError, match="unique trade IDs"):
        saccr([PAYER, PAYER], {"A": 0}, CSA(), 1.2, 0)
    with pytest.raises(ValueError, match="Missing USD mark for A"):
        saccr([PAYER], {}, CSA(), 1.2, 0)
    with pytest.raises(ValueError, match="variation margin"):
        saccr([FX], {"C": 0}, CSA(), 1.2, -100)
    for spot in [0, -1, nan, inf, True]:
        with pytest.raises(ValueError, match="spot"):
            saccr([FX], {"C": 0}, CSA(), spot, 0)
    with pytest.raises(ValueError, match="VM"):
        saccr([FX], {"C": 0}, CSA(margined=True), 1, nan)
    with pytest.raises(ValueError, match="MTM"):
        saccr([FX], {"C": inf}, CSA(), 1, 0)
    with pytest.raises(ValueError, match="numerical range"):
        saccr([FX], {"C": 1.5e308}, CSA(), 1, 0)
    with pytest.raises(ValueError, match="numerical range"):
        saccr([PAYER, FX], {"A": 1.5e308, "C": 1.5e308}, CSA(), 1, 0)
    with pytest.raises(ValueError, match="numerical range"):
        saccr([FX], {"C": -1e308}, CSA(margined=True), 1, 1e308)
