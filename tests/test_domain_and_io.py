"""Economic input validation and private/public storage boundaries."""

import csv
import json
from dataclasses import replace
from io import BytesIO, StringIO

import pytest
import xlsxwriter

from xva_core.curves import SNAPSHOT
from xva_core.domain import CSA, Agreement, Credit, Settings
from xva_core.portfolios import next_id, preset
from xva_core.storage import import_book, load_scenario, portfolio_csv, profile_csv, scenario_json


@pytest.mark.parametrize(
    "change",
    [
        {"id": "=FORMULA()"},
        {"counterparty": "<unsafe>"},
        {"direction": 0},
        {"currency": "GBP"},
        {"product": "Option"},
        {"notional": 0},
        {"notional": float("inf")},
        {"maturity": -1},
        {"frequency": 0},
        {"start": 5.0},
        {"strike": float("nan")},
        {"product": "FX"},
        {"product": "FX", "currency": "EUR", "strike": 0},
    ],
)
def test_bad_trade(cross, change):
    with pytest.raises(ValueError):
        replace(cross.trades[0], **change)


@pytest.mark.parametrize(
    "args",
    [
        {"paths": 3},
        {"seed": -5},
        {"seed": True},
        {"steps_per_year": 0},
        {"rho_dx": 1.1},
        {"bank_recovery": 1},
        {"funding": -0.001},
        {"fx_vol": -1},
    ],
)
def test_bad_parameters(args):
    with pytest.raises(ValueError):
        Settings(**args)


@pytest.mark.parametrize(
    "args",
    [
        {"margined": 1},
        {"im": 10},
        {"margined": True, "mpor_days": -1},
        {"threshold": -1},
        {"frequency_days": 0.5},
    ],
)
def test_bad_csa(args):
    with pytest.raises(ValueError):
        CSA(**args)


def test_id_mapping_and_new_set(cross):
    t = cross.trades[0]
    with pytest.raises(ValueError, match="unique"):
        cross.with_trade(t)
    with pytest.raises(ValueError, match="owner"):
        cross.with_trade(replace(t, id="Duplicate", counterparty="Other"))
    with pytest.raises(ValueError, match="existing"):
        cross.with_trade(t, replace_id="Z")
    with pytest.raises(ValueError, match="agreement"):
        replace(cross, agreements=(*cross.agreements, cross.agreements[0]))
    with pytest.raises(ValueError, match="credit"):
        replace(cross, credits=cross.credits[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        replace(cross, credits=(*cross.credits, cross.credits[0]))
    with pytest.raises(ValueError):
        preset("Unknown", None)
    assert cross.with_trade(t, replace_id=t.id) == cross
    b = cross.with_terms(Agreement("New", "New name"), Credit())
    assert b.active == cross.active
    assert (
        b.with_terms(Agreement("New", "New name", CSA(True)), Credit())
        .agreement("New")
        .csa.margined
    )
    assert next_id(cross, "IRS") == "IRS-006"
    assert {t.side for t in cross.trades} == {"Receive fixed", "Pay fixed", "Buy EUR", "Sell EUR"}


def test_complete_round_trip(base_run):
    b, s, m = base_run.book, base_run.settings, base_run.market
    encoded = portfolio_csv(b)
    assert replace(import_book(encoded), name=b.name) == b
    payload = scenario_json(b, s, m)
    assert load_scenario(payload, m) == (b, s)
    assert "quotes" not in json.loads(payload)
    series = list(csv.DictReader(StringIO(profile_csv(base_run).decode())))
    assert max(float(x["pfe95_usd"]) for x in series) == base_run.profile.peak
    tmp = BytesIO()
    with xlsxwriter.Workbook(tmp, {"in_memory": True}) as workbook:
        worksheet = workbook.add_worksheet("Portfolio")
        for i, row in enumerate(csv.reader(StringIO(encoded.decode()))):
            worksheet.write_row(i, 0, row)
    assert replace(import_book(tmp.getvalue(), sheet="Portfolio"), name=b.name) == b


def test_swaptions_and_files_without_an_option_column(cross, demo_market):
    book = preset("Rate options", demo_market)
    assert {t.option for t in book.trades} == {"", "Payer", "Receiver"}
    assert replace(import_book(portfolio_csv(book)), name=book.name) == book
    # Version 2.0 exported the same columns without the option type.
    rows = list(csv.DictReader(StringIO(portfolio_csv(cross).decode())))
    out = StringIO()
    columns = [name for name in rows[0] if name != "option"]
    writer = csv.DictWriter(out, columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    assert replace(import_book(out.getvalue().encode()), name=cross.name) == cross


def test_ambiguous_imports_blocked(cross):
    lines = portfolio_csv(cross).decode().splitlines()
    for col, text in [
        ("threshold", "1"),
        ("margined", "maybe"),
        ("spread_bp", "7"),
        ("notional", ""),
        ("direction", ".5"),
        ("strike", "NaN"),
    ]:
        records = list(csv.reader(lines))
        records[2][records[0].index(col)] = text
        tmp = StringIO()
        csv.writer(tmp).writerows(records)
        with pytest.raises(ValueError, match="row"):
            import_book(tmp.getvalue().encode())
    with pytest.raises(ValueError, match="column"):
        import_book(b"name,trade\nSample,1")


def test_private_replay_is_disabled(base_run):
    m = replace(base_run.market, source=SNAPSHOT)
    with pytest.raises(ValueError, match="synthetic"):
        scenario_json(base_run.book, base_run.settings, m)
    with pytest.raises(ValueError, match="synthetic"):
        profile_csv(replace(base_run, market=m))
    assert all(c.spread_bp == 0 for _, c in preset("Cross-asset", m).credits)


@pytest.mark.parametrize("bad", [b"{", b"[]", b'{"version":"x","version":"z"}', b"X" * 530000])
def test_untrusted_replay(bad, demo_market):
    with pytest.raises(ValueError):
        load_scenario(bad, demo_market)


def test_unknown_version_and_limits(base_run):
    m = base_run.market
    data = json.loads(scenario_json(base_run.book, base_run.settings, m))
    for section, key, val in [
        ("book", "trades", []),
        ("settings", "paths", 10**8),
        ("settings", "seed", True),
    ]:
        before = data[section][key]
        data[section][key] = val
        with pytest.raises(ValueError):
            load_scenario(json.dumps(data).encode(), m)
        data[section][key] = before


@pytest.mark.parametrize("record", ["agreement", "csa", "credit", "trade", "settings"])
def test_missing_replay_terms_never_revert_to_defaults(base_run, record):
    r = base_run
    payload = json.loads(scenario_json(r.book, r.settings, r.market))
    b = payload["book"]
    obj, key = {
        "agreement": (b["agreements"][1], "csa"),
        "csa": (b["agreements"][1]["csa"], "mta"),
        "credit": (b["credits"][0][1], "recovery"),
        "trade": (b["trades"][0], "frequency"),
        "settings": (payload["settings"], "seed"),
    }[record]
    del obj[key]
    with pytest.raises(ValueError, match="complete field list"):
        load_scenario(json.dumps(payload).encode(), r.market)


def test_portable_scenario_must_be_replayable(base_run):
    r = base_run
    moved = replace(r.market, spot=r.market.spot * 1.1)
    with pytest.raises(ValueError, match="unshocked"):
        scenario_json(r.book, r.settings, moved)
    with pytest.raises(ValueError, match="compatible"):
        load_scenario(scenario_json(r.book, r.settings, r.market), moved)
    with pytest.raises(ValueError, match="16,384"):
        scenario_json(r.book, replace(r.settings, paths=20000), r.market)
