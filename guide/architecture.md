# Application architecture

The calculation returns typed results. Streamlit, the command-line examples and both report writers consume the same objects. The core imports no Streamlit, Plotly or browser code.

```mermaid
flowchart LR
  M[Validated quotes] --> C[OIS, credit and model fit]
  B[Trades and agreements] --> G[Common event grid]
  C --> G
  G --> S[Joint USD simulation]
  S --> P[Conditional marks and cash]
  P --> V[Netting, VM and close-out]
  V --> E[Exposure and discounted bases]
  C --> W[Default and survival weights]
  B --> A[SA-CCR by set]
  A --> R[Capital run-off]
  W --> X[Signed xVA]
  R --> X
  E --> X
  X --> U[Result]
  A --> U
  U --> D[Ticket, risks and attribution]
  D --> H[Views and reports]
  U --> H
```

## Module boundaries

| Area | Entry points | Responsibility |
|---|---|---|
| Domain | [domain.py](../xva_core/domain.py), [portfolios.py](../xva_core/portfolios.py) | Validated contracts, credit terms, legal sets, settings, fictional books |
| Market | [curves](../xva_core/curves) | Tabular inputs, quality checks, two OIS curves, CDS bootstrap, ATM swaptions and historical samples |
| Dynamics and instruments | [pricing](../xva_core/pricing) | Hull–White factors, Gaussian transition, conditional bonds, swaption exercise, FX calibration, par prices and settlement ledger |
| Portfolio | [engine](../xva_core/engine) | Event grid, batch valuation, VM history, losses, discounted expectations, sampling error and signed results |
| Regulatory | [capital](../xva_core/capital) | Signed effective notionals, add-ons, RC, multiplier, PFE, cap and set EAD |
| Decision | [deal.py](../xva_core/deal.py), [risk.py](../xva_core/risk.py), [diagnostics.py](../xva_core/diagnostics.py) | Three-book comparison, quote solving, scenarios, sensitivities, marginal contributions and wrong-way stress |
| Persistence | [storage.py](../xva_core/storage.py), [reporting](../xva_core/reporting) | Position tables, synthetic replay, CSV, PDF and Excel bytes |
| Application | [app.py](../xva_app/app.py), [state.py](../xva_app/state.py), [views](../xva_app/views), [tour.py](../xva_app/tour.py) | Routing, validated session changes, lazy analysis, ticket, downloads and the guided example |
| Presentation | [design.py](../xva_app/design.py), [charts.py](../xva_app/charts.py), [desk.css](../xva_app/assets/desk.css) | Formatting, colour roles, tables, reusable plots and layout |

## One valuation from Python

```python
from dataclasses import replace
from xva_core.curves import synthetic_market
from xva_core.deal import incremental, solve_quote
from xva_core.domain import Settings
from xva_core.engine.valuation import value
from xva_core.portfolios import candidate, preset
from xva_core.risk import Shock, impact

market = synthetic_market()
book = preset("Cross-asset", market)
settings = Settings()
base = value(book, market, settings)
proposed = candidate(book, market, settings)
deal = incremental(book, proposed, market, settings)
solved = solve_quote(deal)
shock = impact(base, Shock("Aster credit", "+100 bp", cp_bp=100, client_name="Aster Metals"))
print(base.adjusted, deal.delta.total, solved.quote, shock.adjusted)

# This experiment changes one contractual input, retaining today's strike.
larger = replace(proposed, notional=75_000_000)
print(incremental(book, larger, market, settings).delta.items())
```

A shock returns changes from the base. The profile on an impact contains the stressed **level**. The pre-trade comparison owns its own before result. When a ticket changes credit, CSA or event dates its starting value can differ from Overview. The interface flags this and booking applies the revised terms to all affected trades. Use `run_many` to compare books under a shared schedule, including different margin terms.

### Data shapes and work limits

* `Grid.times` is the simulation clock. `Grid.nodes` holds report dates, and `Grid.mid` contains integration points. The clock includes actual reset, settlement, close-out and necessary VM dates. Times that denote the same event are canonicalised to eleven decimal places in years.
* A batch holds arrays of shape `(dates, paths)`. Paired paths share a Gaussian draw with opposite sign. Each set prices only the rows it needs within the joint clock. Repeated positions across comparison books reuse marks within the batch.
* The engine caps each batch at 1,024 paths, decreasing it for long grids. The size depends on the state clock. Before, after and standalone have the same batch plan. A bounded cache holds transition matrices keyed by time step, mean reversion and correlations.
* Empirical quantiles require pooled observations. The budget of 45 million positive exposure values bounds **that storage component** at about 360 MB in float64. Other matrices, reporting, the interpreter and concurrent sessions use additional memory. If multiple books cannot fit simultaneously, the engine replays the same draws in groups. An oversized individual run is rejected explicitly. The wrong-way diagnostic separately caps its retained name / interval / path count at six million.
* The five discounted bases have shape `(5, intervals)` per legal set. Under independence, pure credit or carry changes recompute their weights. A rate, FX or volatility shock rebuilds the affected paths and marks. Credit curves are refitted to the shocked quotes.

### Integrity and session lifecycle

1. A new browser session receives its own copy of the pre-valued public demo from `st.cache_data`. Only that deterministic demo enters the shared Streamlit data cache. Imported files, edits, fitted markets, reports and risk results remain session-specific.
2. A chart selector renders the stored result. Changing an input in a form waits for submission. Applying settings, booking a trade or running a market change first constructs and validates a candidate valuation. Only a successful valuation replaces the session workspace. A failed portfolio edit leaves the previous book intact.
3. A ticket runs in a separate preview. Valid changes reprice it without booking. Invalid edits prevent the previous proposal being presented as current. Rerunning the same book preserves ticket terms. Replacing the book or market starts a new proposal.
4. The guided example reads its figures from the priced ticket. It stops when the book or the ticket no longer match the opening ones, and only its **Restart** button restores them.
5. A new committed valuation clears dependent scenarios, sensitivities, comparisons, solver results and downloads. Expensive investigations run when requested. A failed shock is disclosed. A report requesting an incomplete family fails until the inputs are corrected or that section is omitted.
6. The grid fingerprint hashes simulation dates, evaluation dates, seed and count. The valuation fingerprint also captures economic inputs. [Report validation](../xva_core/reporting/validation.py) checks matching runs and consistent ticket books. These short identifiers are for reconciliation, without authentication or confidentiality guarantees.

## Position files and replay

Start the [local file session](deployment.md#private-snapshot-on-a-trusted-machine) and use **Portfolio → Import**. A trade table is a UTF-8 CSV or the first worksheet of a plain XLSX file, with row 1 containing the following fields. Download a template from a synthetic session for an executable example.

```text
id,product,counterparty,netting_set,currency,notional,maturity,strike,direction,frequency,start,option,margined,threshold,mta,frequency_days,mpor_days,im,spread_bp,recovery
```

| Fields | Contract |
|---|---|
| `id`, `counterparty`, `netting_set` | Unique position ID. A set has exactly one owner and one CSA. A name has one pair of credit terms. Text labels start with a letter or digit. |
| `product`, `currency`, `notional` | `IRS` or `SWPT` in USD or EUR, or `FX` in EUR. Enter positive amounts in currency units, including cents where required. The ticket screen expresses size in millions. |
| `strike`, `direction` | Fixed coupon in decimals or outright USD per EUR. +1 pays fixed, buys EUR or buys an option. −1 receives fixed, sells EUR or sells an option. |
| `option` | `Payer` or `Receiver` for a swaption, blank otherwise. The column can be missing from a file saved by version 2.0. |
| `start`, `maturity`, `frequency` | Years from valuation to start and final date. A swaption expires at its start and `maturity` is the end of the swap, so 1Y × 5Y has start 1 and maturity 6. Frequency is a year fraction, e.g. 0.5. For FX use start 0 and retain a valid frequency even though the forward has one settlement. |
| `margined`, `threshold`, `mta`, `im` | Boolean flag and USD amounts. Unsecured rows require zero amounts. Each side posts the stated segregated IM while the set is live. |
| `frequency_days`, `mpor_days` | Integer call interval and post-default lag in business days. Use 1 and 10 for the defaults. |
| `spread_bp`, `recovery` | Parallel shift in basis points relative to the reference client CDS curve, and recovery as a decimal, e.g. 0.40. |

Every row repeats the applicable name and set terms. Inconsistent rows are rejected as a unit. The table supports 1–100 trades. It reconstructs active agreements referenced by a position. It omits unused agreements, portfolio name, the market, simulation settings and the pending ticket. **Portfolio report** reads the exported workbook's `Portfolio` sheet at row 5.

**Saved scenario** uses `xva-scenario/2` JSON. This version requires the canonical synthetic market, engine version, reference date, full book and complete settings. Limits are 512 KiB, 100 trades, 16,384 paths and 52 regular intervals per year. It restores the base valuation, including unused terms. Risk runs, the pending proposal and any quote solution are separate analyses. Exporting a manually entered portfolio can reveal its positions even on a synthetic market. Use approved fictional books for public examples.

## Design and interaction

The header keeps portfolio, date, reporting currency, source, paths, settings and exports close to the valuation. A horizontal navigation was selected over a permanent rail after browser comparisons. It preserves room for the exposure profile and the valuation bridge on a 1,280 px display. A compact page selector replaces it on smaller screens. At narrow widths full-width panels stack and tables scroll locally. Icon-only controls retain accessible labels and tooltips.

[Theme configuration](../.streamlit/config.toml) defines the Streamlit widgets and local font faces. The [palette](../xva_app/design.py) is shared by CSS and Plotly. Inter uses tabular figures and IBM Plex Mono marks technical identifiers and numeric controls. Both font licences are included in [static](../xva_app/static). Signed figures, line styles, endpoint labels, legends, column headings and text accompany colour. Input decimal separators may follow the browser locale.

Native controls handle keyboard interaction, selection, progress, forms and dialogs. Layout selectors primarily use named `st-key-` containers. A few Streamlit shell classes, button states and KaTeX wrappers are version-sensitive. [Rerun the browser checks](validation.md) before upgrading Streamlit or Plotly. See the [Streamlit theme guide](https://docs.streamlit.io/develop/concepts/configuration/theming), [pills API](https://docs.streamlit.io/develop/api-reference/widgets/st.pills) and [Plotly API](https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart).
