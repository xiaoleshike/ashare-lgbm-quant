# Point-in-Time Feature Library

The feature phase builds `features_daily`, stored under
`data/processed/features_daily/year=YYYY/month=MM/data.parquet`.

## Availability Rules

Daily market, volume, turnover, liquidity, and rank features are available only
after the close of `trade_date`. They may be used for signals that trade no
earlier than the next trading day.

Financial features use an explicit point-in-time availability date. `f_ann_date`
is preferred because corrected statements may keep an original `ann_date` but
only become knowable later; `ann_date` is used only when `f_ann_date` is missing.
A statement row is eligible only when `availability_date <= trade_date`.

When several statement records are available for the same stock and report
period, the deterministic tie-breaker is latest availability date, then latest
`end_date`, then `report_type`, `update_flag`, and `ann_date` ordering. Later
corrections affect only feature dates on or after their own `f_ann_date`.
Cross-statement ratios such as `ocf_to_profit` first align income and cash-flow
records by the same `ts_code,end_date`; the ratio becomes available only after
both components are available, using the later component availability date.

Suspended or missing price rows are not forward-filled. Rolling windows use the
current row and prior rows only. Before calculating a batch, the builder checks
that every required open session is represented in the Universe. An absent
market-wide session would compress the rolling window even with valid prices.
The check includes the requested dates and active history after coverage starts.
A return window of W sessions needs W + 1 prices. The nested beta and residual
volatility calculation needs 2W prices. A date with no eligible stocks still
counts if its Universe rows exist. This check cannot establish the completeness
of each individual security or the validity of its adjustment factors.

## Feature Families

The production registry currently contains 153 point-in-time-safe candidate
features across these groups:

- returns and momentum;
- short-term reversal;
- trend strength;
- moving-average relative position;
- rolling high/low distance and drawdown;
- realized and downside volatility;
- candle and gap behavior;
- volume, turnover, amount, liquidity, and Amihud illiquidity;
- price-volume correlation;
- benchmark beta and residual volatility;
- market-relative momentum;
- market-wide cross-sectional percentile ranks;
- valuation;
- profitability, growth, balance-sheet quality, cash-flow quality, and changes.

The count is intentionally broad but avoids dense grids of nearly identical TA
parameters. Windows use short, medium, and long horizons: 1-5 days for reversal
and gaps, 5-60 days for liquidity and volatility, and 20-120 days for trend,
drawdown, beta, and market-relative behavior.

## Normalization

Raw price levels are not used as cross-stock signals. Price information is
expressed as returns, moving-average ratios, rolling range position, volatility,
beta, residual volatility, percentile ranks, or industry-relative values.

Valuation is expressed through inverse ratios and log market capitalization.
Cross-sectional rank features are added only for selected economically meaningful
base features rather than every generated column.

## Known Limitations

The first implementation uses pandas for correctness and testability. Large
full-history production runs may later be optimized with Polars or DuckDB.

`stock_basic.industry` is a current snapshot and is retained in
`universe_daily` only as descriptive display metadata. It is not treated as a
historical classification. Until a verified point-in-time industry membership
source is added, the production registry disables all 7
`industry_excess_ret_*`, 7 `cs_rank_industry_excess_ret_*`, and 28 `ind_rank_*`
features. Setting `features.enable_industry_features: true` fails configuration
validation rather than silently using the current industry snapshot.

Financial statement fields vary by Tushare endpoint and account permission. When
source columns are absent, the corresponding feature remains missing rather than
being inferred from future data.

`revenue_yoy` is defined as operating revenue year-over-year growth and is
sourced from Tushare `fina_indicator.or_yoy`. `fina_indicator.tr_yoy` represents
total operating revenue year-over-year growth and is not substituted into
`revenue_yoy`.

The local `fina_indicator` table does not contain `f_ann_date`, so later
revisions cannot be assigned a reliable revision availability date. The support
code can still compute direct `fina_indicator` fields for exploratory research,
but the production registry disables these features by default: `roe`, `roa`,
`grossprofit_margin`, `netprofit_margin`, `revenue_yoy`, `netprofit_yoy`,
`roe_delta`, `revenue_yoy_delta`, and `netprofit_yoy_delta`. `update_flag` is
not treated as an availability timestamp. Statement-derived features using
tables with `f_ann_date` remain enabled: `debt_to_assets`, `current_ratio`, and
`ocf_to_profit`.

## Production adjustment versions

A deployed version applies to prospective feature construction in its configured
processed root. It leaves the original raw factor table, pricing, frozen labels,
Paper ledgers and published rankings unchanged. Empty installations remain
compatible with the historical feature builder. Deploy only after source review.
A retrospective rebuild cannot establish what was known at an earlier close.

The operator supplies a reviewed directory inside the configured reports root
and its independent content digest. Its manifest binds the security mapping,
inclusive interval, original quote and factor counts, selected securities,
source identities, patch and evidence hashes. The evidence lists the exchange
sessions and the original raw partition hashes. Each patch row records the
canonical security, date, original and replacement factors and both source codes.
Use complete histories of the securities with confirmed breaks. The publisher
verifies the original partition bytes, complete parent key set, source codes,
factor values, selected security set, every adjusted reference link and the
last two provider cross-sections. A missing, partial or conflicting input stops
the release. Refer to the CLI help for each operation.

- `features adjustment-check --candidate DIR --digest SHA256` rehearses the
  release under the production read lock, including the remote anchor queries.
  Without those options it verifies the installed pointer and its version files.
- `features adjustment-release --candidate DIR --digest SHA256 --expected-active none`
  is the first installation. For subsequent versions use the current full version
  ID in place of `none`. The exclusive lock comes from the configured runs root.
  Root overrides are disallowed. Each immutable version lives under
  `feature_adjustments/versions` beside the production feature dataset. The first
  installation creates a hold, then the required marker, then atomically
  publishes the active pointer. Compare the returned version with the rehearsal.
- `features adjustment-release --expected-active ID --hold` blocks use.
  `features adjustment-release --expected-active ID --restore TARGET` verifies
  an installed version from hold, including the original parent window and
  release anchors. Do not cross a later generation's published sessions.
  Resume only after resolving the failure and revalidating the inputs. Never
  delete the pointer or change old receipts to bypass an error.

The effective date is the next verified open after installation. Source coverage
must extend through the most recent completed session. The builder blocks
historical writes to the deployed root. A narrowly scoped exception for an
unpublished close is described below. An offline feature preview before the boundary
keeps the old semantics. On a new production build, verify source identities
and exact daily content over the loaded history, including dates bound by the
previous build. Apply the approved factors only through the source cutoff.
Recheck every link through the new open and independently query the provider
over HTTPS for the release boundary while in-window, the preceding open and
the requested opens. This samples remote revisions. Changes confined to other
remote dates require a new full-window source review for discovery. An offline
preview cannot attest these remote checks.

The manifest retains raw fingerprints and adds `feature_adjustment` with the
release, history, security mapping, probe dates and new session hashes. The
feature readiness gate checks that the manifest belongs to the active version
and covers the signal date. After a version switch, the previous feature
manifest remains eligible for its own completed sessions before the new
effective date if its installed version and proof still validate. On or after
the effective date, the gate requires proof for the new version. Failures stop
the feature stage and downstream
scoring. Ingestion or Universe updates already completed earlier in the daily
run remain visible. A stage error may require reconciliation of the affected
partition before retrying. Corporate actions, taxes and position transformations
require their own qualified evidence.

## One unpublished close

If a reviewed release was installed **after the close but before that day's
production build**, leave its version and next-open effective date intact.
The following operation can authorize only the verified cutoff itself, on the
same Shanghai date at or after both 15:00 and the configured market data ready
time. A prior missed day is never eligible.

1. With the production config, run `features adjustment-check` to identify the
   active version. Run `features adjustment-close --as-of YYYYMMDD --expected-active ID`
   for a read-only preflight. This is not an offline feature preview: it checks
   the local parent history, patch and two remote factor cross-sections.
2. Review the returned session, candidate, version, prior feature manifest,
   anchors and ordinary effective date. Only with explicit operator approval,
   repeat the command with `--apply-preview-sha256 SHA256` using that exact
   preview digest. This repeats validation under the production writer lock
   and issues one dated receipt with the actual issuance time under
   `feature_adjustments/close_permits/YYYYMMDD.json`. It does not start a run.
3. Leave the single-session build to the normal scheduler. At consumption the
   builder checks the release, receipt, source history, live anchors and
   unpublished state. The manifest binds the receipt digest, both probe dates
   and the observed session. Verify the production run and its downstream
   stages separately. The next normal build checks the preceding close proof;
   it does not inherit permission for another date.

A changed input, version hold, overdue Paper order, already built feature day,
existing Paper activity or partial publication blocks the corresponding check.
Stop and preserve the evidence. Never delete a receipt, change the clock, or
reissue over a partial build. Use isolated retrospective analysis for late
signals; settlement of already frozen Paper orders is a separate operation.

## Retrospective comparison of fixed models

For a separately authorized historical diagnostic, pin the frozen source
inventory, the installed adjustment version and the exact sessions first.
Validate the original source by session, then run `repaired_rows` on that parent.
Keep this computation in an isolated reports root. A repair discovered later
cannot establish what was available at a previous close.

`features.rebuild.rebuild_market_day` uses the production warm-up for each
individual close. Supply the authenticated corrected market inputs and original
Universe, plus the archived financial subset for that day. The exact keys of
all three must agree. The output retains original missing financial values.
Do not substitute later filings or reduce the prediction set to labeled rows.

Write to an empty stage with `FeatureStore`. Retain the original Universe
partitions for the same dates, preserving any earlier schemas. Compare the
read-back with the daily frames, archived financial values and membership.
Use `features.rebuild_snapshot.seal_rebuild` with the frozen source, release,
config, input, daily output and producer hashes. Publish the verified stage
by atomic rename. Before scoring, call `load_rebuild` with that explicit
identity, session list and input bindings. It validates every partition and
returns the full Universe validation verdict and dates lacking lifecycle data.
A legacy session without lifecycle observations may be compared for ranking
only. A partially observed session blocks this comparison.

Pass the isolated root explicitly to `score_registered_model_range`. Compare
published predictions and reconstructed baseline scores before attributing
changes to the rebuilt input. Keep per-session prediction and Universe hashes
distinct from fixed model IDs, and compare filtered candidates separately
from raw rankings. This archive has no live build manifest, execution approval
or automatic effect on previous signals, observations, accounts or training.
