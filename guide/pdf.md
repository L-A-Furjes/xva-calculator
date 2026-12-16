# PDF risk report

The report uses the **Synthetic Demo** market. It renders a completed valuation in memory and returns PDF bytes. Running the following example from an installed project writes one local file. The 512 paths keep the example quick. Increase the path count and check convergence before interpreting small changes.

```python
from pathlib import Path

from xva_core.curves import synthetic_market
from xva_core.deal import incremental
from xva_core.domain import Settings
from xva_core.engine.valuation import value
from xva_core.portfolios import candidate, preset
from xva_core.reporting.pdf import pdf_report
from xva_core.risk import sensitivities, stress_suite

market = synthetic_market()
book = preset("Cross-asset", market)
settings = Settings(paths=512, seed=1729)
result = value(book, market, settings)
ticket = incremental(book, candidate(book, market, settings), market, settings)
report = pdf_report(
    result,
    deal=ticket,
    stresses=stress_suite(result),
    sensitivities=sensitivities(result),
)
Path("xva-report.pdf").write_bytes(report)
```

Calling `pdf_report(result)` omits all three optional analyses. The last page records which were included, along with the market date, source, model settings, simulation grid, path count and seed. PDF bookmarks navigate between sections. Tables continue across pages as needed.

## Reading the report

- **Executive summary and positions** show USD values from the bank’s perspective. Signed xVA components add to clean MTM. Trade notionals remain in contract currency. A positive CVA benefit means a smaller credit cost.
- **Markets and exposure** show curve checkpoints, calibration errors, model overrides and collateral effects. The shaded band estimates a pointwise 95% interval for mean positive exposure. PFE is a quantile across paths. Its peak is the largest observed quantile on the grid.
- **Incremental pricing** compares standalone, before and after cases on common scenarios. Revised credit terms, a proposed CSA or additional event dates can change the before case relative to the overview. The indicative quote freezes incremental xVA at the ticket strike.
- **Stress and sensitivity** amounts are shocked values less base values in USD. Read each shock’s units before comparing changes.
- **Capital** shows [SA-CCR](capital.md) by enforceable netting set. Regulatory PFE uses supervisory factors. The cap applies to each final EAD. KVA uses a simplified run-off assumption.

## Limits and privacy

Sampling intervals exclude calibration, model, grid and legal uncertainty. Values are rounded for display. See the [model guide](model.md) for assumptions. The A4 report embeds Latin fonts and vector graphics. Unsupported characters are printed as Unicode code points.

The exporter rejects local and custom market inputs, including private ticket views or risk results. It also checks the valuation behind each risk run and the consistency of the ticket books. Recalculate optional analyses after editing the portfolio. Review trade IDs, portfolio names and counterparties before sharing a file, since those labels are included even with synthetic prices.
