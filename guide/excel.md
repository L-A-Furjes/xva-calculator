# Excel valuation report

`excel_report(result, deal=None, stresses=(), sensitivities=())` returns an XLSX file in memory. It accepts completed **Synthetic Demo** valuations. Private market data, private scenario results and mismatched analyses stop the export. Trade IDs, counterparties and user-entered labels appear in the file. Check them before sharing.

## Reading the workbook

- **Summary** reports USD amounts from the bank’s perspective. Parentheses indicate negatives. Clean PV plus signed xVA equals adjusted PV. The chart uses actual model times, including off-cycle events.
- **Positions** shows gross USD notionals, clean marks and unsecured standalone CVA. **Adjustments** reconciles netting and margin effects and shows the five components by agreement. Positive effects reduce credit cost.
- **Exposure** includes every reporting date. Time-weighted mean EPE uses one point per interval. The portfolio PFE comes from joint simulated paths. The 95% confidence limits cover sampling error only.
- **SA-CCR** shows regulatory PFE, the EAD cap by agreement, hedging sets and trade factors. See the [capital guide](capital.md) for scope.
- **Assumptions**, **Market** and **Credit** record the effective inputs, seed, path count, diagnostics and [model limits](model.md). The original swaption fit precedes any overrides.
- **Ticket**, **Stress** and **Sensitivities** appear when supplied. A ticket may add event dates or revise credit and collateral terms across its three comparison books. The quote freezes xVA at the candidate strike. Each risk row gives the change from base for its stated shock.

Excel formulas update totals and reconciliations. Repricing requires the Python engine. Edit **Portfolio**, keep its row 5 headers and reimport it in a [local file session](deployment.md#private-snapshot-on-a-trusted-machine). An import can contain 1 to 100 trades and must fit the 4 MiB upload limit. For a very dense time grid, export the portfolio CSV separately. Each row repeats the active credit and collateral terms. Portfolio reimport omits inactive agreements and simulation settings. Use a scenario JSON for a full replay.

## Offline verification

Run this example with the installed package. The read-only check uses the stored formula values without launching Excel.

```python
from io import BytesIO
from math import isclose

from openpyxl import load_workbook

from xva_core.curves import synthetic_market
from xva_core.domain import Settings
from xva_core.engine.valuation import value
from xva_core.portfolios import preset
from xva_core.reporting.excel import excel_report
from xva_core.storage import import_book

market = synthetic_market()
book = preset("Cross-asset", market)
run = value(book, market, Settings(paths=512, seed=1729))
data = excel_report(run)
report = load_workbook(BytesIO(data), read_only=True, data_only=True)
try:
    assert isclose(report["Summary"]["H6"].value, run.adjusted, abs_tol=0.005)
finally:
    report.close()
assert import_book(data, sheet="Portfolio", header_row=5).trades == book.trades
```

Run `python -m pytest -q tests/test_report_excel.py` for the detailed checks. In a disposable copy, increase the first agreement’s CVA in `Adjustments!D6` by USD 1. Total xVA and adjusted PV on Summary should each rise by USD 1 while EAD stays fixed.
