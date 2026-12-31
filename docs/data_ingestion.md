# Data Ingestion and Storage

Phase 1 implements the raw Tushare ingestion boundary. Unit tests use mocked API
responses only; real API checks must be marked with `@pytest.mark.integration`.

## Raw Identity and Schema Stability

Raw Tushare Parquet preserves provider `ts_code` values. Security aliases are
canonicalized only when data enters universe, feature, label, or executable research
joins. This preserves historical trading-code lineage while providing one stable
cross-source security identity. The checked-in mapping is sourced from the complete
official Beijing Stock Exchange new-old code table and carries a version plus a
content hash in every processed artifact identity.

`suspend_d.suspend_timing` and `suspend_d.suspend_type` are coerced to nullable
string dtype before future Parquet writes. An all-null monthly partition therefore
does not receive Parquet `null` physical type while another partition uses string.
Existing raw partitions are not rewritten automatically; historical repair remains
a separate reviewed migration.

Run the read-only alias consistency scan with:

```bash
ashare-quant --config config/default.yaml data security-identity-scan \
  --processed-root data/research/RESEARCH_SNAPSHOT \
  --start-date YYYYMMDD --end-date YYYYMMDD
```

Security identity and security lifecycle are separate controls. After alias validation, run the
offline lifecycle completeness audit against the exact processed research snapshot:

```bash
ashare-quant --config config/default.yaml \
  data --storage-root data_on_sata/parquet security-lifecycle-scan \
  --start-date 20100101 \
  --end-date 20260710 \
  --processed-root "$RESEARCH_PROCESSED" \
  --reports-root "$RESEARCH_REPORTS" \
  --lifecycle-policy config/security_identity/security_lifecycle_policy.json \
  --lifecycle-evidence config/security_identity/security_lifecycle_events.json
```

The command is deterministic, offline, and read-only for raw and processed data. It publishes an
immutable report under `reports_root/security_lifecycle/<scan_id>/`. A missing quote is only an
investigation candidate: it does not prove suspension or delisting. Ordinary suspension requires
`suspend_d`; historical listing suspension requires frozen verified evidence; terminal state
requires `stock_basic.delist_date`. Whole-market raw-data loss and unresolved security-specific
gaps remain blocking even though they have been classified.

`suspend_d` is interpreted as daily suspension/resumption evidence. An untimed `S` proves only
that session's full-day suspension; it does not open a persistent state until a later `R`.
Consecutive open sessions with explicit untimed `S` snapshots are compressed into one reporting
interval. A timed `S` is intraday evidence and cannot explain an entirely missing daily quote.
`R` is resume-day boundary evidence: a missing local S/R pair is diagnostic unless an actual quote
gap remains unexplained. Same-day S/R records are evaluated with timing, quote, universe, and
stronger lifecycle evidence and are not policy collisions merely because both row types exist.

The project-wide terminal contract treats `stock_basic.delist_date` as the first non-listed date:
UniverseBuilder uses `trade_date < delist_date`, the execution loader forces `is_listed=false` for
`trade_date >= delist_date`, and terminal handling additionally requires explicit delist metadata.
The last observed quote never supplies or changes this date.

The configured v3 event file is a known verified evidence set, not a claim of complete historical
coverage. Rules live separately in `security_lifecycle_policy.json`; adding verified stock-level
events requires a new append-only evidence version rather than rewriting v3.

Exchange ticker aliases and corporate code transitions are also distinct. The BSE alias artifact
normalizes alternate provider keys for one observation. A reviewed code transition has a
predecessor, successor, effective date, continuity type, and official evidence package. It is
published under the research reports root as `security_identity_transitions_v1`; SH/SZ corporate
events must not be appended to the BSE alias file. When supplied with
`--identity-transition-artifact`, the current lifecycle scanner stops expecting predecessor-code
quotes on and after the verified effective date and binds the transition artifact hash into the
scan identity. Quote history is only a consistency check and never establishes the effective date.

A provider may retain historical rows under a successor code even though the exchange still used
the predecessor on those dates. Such storage representation is normalized only by a verified,
dataset-and-date-scoped rule embedded in a newer transition artifact. The rule must reference a
frozen source-reconciliation artifact and an existing same-entity transition; it preserves the
original `source_ts_code`, rejects conflicting dual-code rows, and does not alter the exchange
effective date or authorize portfolio conversion. Universe construction and the lifecycle scanner
consume the same rule. An unsupported dataset or an unverified identity relationship fails closed.

Ordinary-suspension Universe boundary checks apply only to sessions inside the authoritative
listed lifecycle window. Provider suspension rows from a pre-listing venue history remain source
evidence, but they do not require an A-share `universe_daily` row to be marked suspended. Terminal
state continues to take precedence when a verified suspension interval overlaps the terminal
boundary.

Verified official evidence can be compiled into a partial typed runtime catalog with
`security-lifecycle-catalog-compile`. If the official index independently verifies the exact same
security, event type, and interval as the immutable base catalog, compilation retains the base
record rather than publishing a duplicate runtime event.

The runtime compiler treats the Official Index as an event stream. A verified formal suspension
start remains open until an authoritative resumption or terminal event. Resumption and terminal
days are excluded from the listing-suspension interval by resolving the previous governed open
session from `trade_cal`. Quotes and `suspend_d` resume rows cannot close a formal suspension.
Unclosed or conflicting event streams remain explicit compiler diagnostics; they are never given
an inferred end date. Base v3 rows are already runtime intervals and retain provenance when they
duplicate a compiled interval exactly.

Before rebuilding a governed research lineage, capture one coherent physical source generation
under the production writer lock:

```bash
ashare-quant --config config/default.yaml data research-source-snapshot-create \
  --source-root /path/to/canonical/parquet \
  --snapshots-root data/research/source_snapshots \
  --lifecycle-evidence /path/to/typed/events.json
```

The command derives enabled dataset dependencies from configuration and delegates inventory,
copying, capture proof, validation, and manifest-last publication to the snapshot service. The
frozen `datasets/` root, not mutable canonical raw, is the input for subsequent Universe and
lifecycle-scan commands.

Frozen provider-proven `suspend_d` repairs are activated only in an immutable derived snapshot:

```bash
ashare-quant --config config/default.yaml data research-source-snapshot-repair \
  --parent-snapshot /path/to/research_source_snapshot_PARENT \
  --repair-source-artifact /path/to/security_lifecycle_source_probe_PROBE \
  --snapshots-root data/research/source_snapshots \
  --lifecycle-evidence /path/to/new/typed/events.json
```

The parent remains unchanged. The child records exact added rows, pre/post partition hashes, the
validated provider artifact, and a new content identity. Partial evidence repairs only their
verified sessions; neighboring unexplained sessions remain unresolved.

When a blocked scan has been triaged, source completeness is investigated separately from lifecycle
truth. The explicit networked probe is the only lifecycle command that contacts Tushare; it freezes
current `suspend_d` and `daily` responses under the research reports root and never writes the raw
store:

```bash
ashare-quant --config config/default.yaml \
  data --storage-root data_on_sata/parquet security-lifecycle-source-probe \
  --triage-manifest "$TRIAGE_MANIFEST" \
  --reports-root "$RESEARCH_REPORTS"
```

`LOCAL_SUSPEND_D_INCOMPLETE` and `LOCAL_DAILY_INCOMPLETE` prove a provider/local snapshot
difference, but do not repair it. `PROVIDER_HAS_NO_SUSPEND_EVIDENCE` does not prove that a missing
quote was a suspension. Official exchange or issuer documents are frozen and hash-validated in a
separate evidence package. `security-lifecycle-resolve` reconciles the exact parent interval IDs
from triage with provider and verified official evidence; it emits repair and evidence plans but
does not update raw data, lifecycle catalogs, Universe, or model artifacts. Provider request times,
absolute paths, hostnames, tokens, and error text are excluded from logical evidence identity.

D.3.1 keeps provider completeness and lifecycle truth in separate fields. In particular,
`source_resolution=PROVIDER_HAS_NO_SUSPEND_EVIDENCE` must retain
`lifecycle_resolution=STILL_UNRESOLVED` until an official lifecycle fact covers the interval.
Partially covered parent intervals are expanded over `trade_cal`, resolved session by session, and
then compressed into deterministic child segments. Parent identity is retained and child sessions
must reconcile exactly, so one repaired date cannot incorrectly resolve an entire interval.

Official Factbooks and exchange lists can be frozen once and normalized into a reusable research
index. These commands write only below the selected reports root:

```bash
ashare-quant --config config/default.yaml data security-lifecycle-bulk-source-freeze \
  --source-json SOURCE.json --records-json NORMALIZED_ROWS.json \
  --document OFFICIAL_DOCUMENT.pdf --reports-root "$RESEARCH_REPORTS"

ashare-quant --config config/default.yaml data security-lifecycle-official-index \
  --reports-root "$RESEARCH_REPORTS" \
  --bulk-source-package BULK_PACKAGE \
  --official-evidence-package VERIFIED_EVIDENCE_PACKAGE

ashare-quant --config config/default.yaml \
  data --storage-root data_on_sata/parquet security-lifecycle-resolution-harden \
  --triage-manifest "$TRIAGE_MANIFEST" \
  --provider-probe-manifest "$SOURCE_PROBE_MANIFEST" \
  --d3-resolution-manifest "$D3_RESOLUTION_MANIFEST" \
  --official-index-manifest "$OFFICIAL_INDEX_MANIFEST" \
  --reports-root "$RESEARCH_REPORTS"
```

Only official-domain documents with an exact security and effective-date match can resolve a
segment. Discovery links and heuristic matches remain unverified. Bulk source packages, the
official index, and hardened resolution are immutable manifest-last artifacts; none of them mutates
canonical raw data or the processed universe.

Formal lifecycle evidence may start before the governed research period. The official index marks
such records as `carry_in=true`; a verified pre-period suspension start can establish the state at
`20100101`, but only a verified resumption or terminal event closes it. A quote reappearing is a
consistency observation, not a substitute for that closing evidence.

D.3.2 closes newly indexed evidence over the exact immutable D.3.1 unresolved queue:

```bash
ashare-quant --config config/default.yaml \
  data --storage-root data_on_sata/parquet security-lifecycle-evidence-close \
  --baseline-hardened-manifest BASELINE_HARDENED_MANIFEST \
  --current-hardened-manifest CURRENT_HARDENED_MANIFEST \
  --official-index-manifest OFFICIAL_INDEX_MANIFEST \
  --triage-manifest TRIAGE_MANIFEST \
  --reports-root "$RESEARCH_REPORTS"
```

Every original work-queue session must map exactly once to a current evidence child. The published
H5 reachability view covers only remaining blocking children and is informational; it never relaxes
the global lifecycle gate and does not read labels, returns, or the possibly stale model-universe
flag.

Before D.4 repairs or rebuilds, raw inputs must be materialized as a content-defined
`ResearchSourceSnapshot`. The contract uses a staging physical copy plus atomic rename and
manifest-last publication. Identity binds relative file names, content SHA256 values, dataset
fingerprints and date coverage, plus security-identity and lifecycle-evidence hashes. A manifest
that points back to mutable production files is not a reproducible snapshot. The current dependency
set is declared in `config/research_source_snapshot_contract.json`; it is derived from the actual
Universe, Feature and Label builders rather than including every configured ingestion endpoint.

The scan reports configured and observed aliases and unresolved mapped keys, and it
fails closed on canonical collisions. It does not infer unknown aliases.

## Token Handling

`TUSHARE_TOKEN` is read only from the process environment by `load_settings()`.
Do not place real tokens in YAML, `.env.example`, tests, or committed files.

## Which Update Runs?

| Entry point | Selection and end date | Repair, refresh and locking |
| --- | --- | --- |
| Standalone `data update` | Eight defaults: `stock_basic`, `trade_cal`, `daily`, `adj_factor`, `daily_basic`, `suspend_d`, `stk_limit`, `index_daily`. Without `--end-date`, uses the host's current date. | No gap repair unless requested. Existing snapshots follow the configured refresh policy. Both CLI writers (`data init`, `data update`) take the configured production lock. |
| Scheduled `pipeline production` | Same eight. Automatic invocation checks **today** against local `trade_cal` and the configured ready time; it can skip without updating. | Under the shared lock: update with gap repair, no forced snapshot refresh, validation and session-specific readiness gates. Continues into production workflows; not a maintenance shortcut. |
| Scheduled `pipeline full-update` | **All registered datasets**, even absent optional ones. Ends at the last locally known completed open session (15:00 cutoff in production timezone). | Under the shared lock: repair supported gaps, force snapshot refresh, then validate all. No dataset allowlist on this command. |

[Timer templates](../deploy/systemd) specify weekdays at 19:30 and Wed/Sun at 12:00,
respectively (Asia/Shanghai); check installed timers and invocation records rather than
assuming installation or success. A stale calendar can make production skip an open day
or full-update target an old date. Neither job's exit code certifies all datasets are fresh.

### Freshness by dataset

Use a completed exchange session and a specific consumer as the target. `data status`
inventories **all** registered datasets. Its maximum is the largest *stored value*
of the dataset's date column, not a successful-through watermark or publication time.
Interpret [configured raw readiness](../config/default.yaml) as follows:

| Dataset | Check and interpretation |
| --- | --- |
| `trade_cal` | Verify the intended date and its open/closed flag locally first. A maximum date beyond the target does not prove the target row exists. |
| `daily`, `adj_factor`, `daily_basic`, `stk_limit`, `index_daily` | Hard gate: partitions, rows and gap check **on the target session**. Daily row counts have floor/drift checks; indices also check required benchmark codes. Every daily quote must match one finite positive adjustment factor by canonical security and trade date. |
| `suspend_d` | Rows **or** explicit empty-result marker on the target session; an unmarked empty is a readiness failure. An empty result is not evidence about a particular missing quote. |
| `stock_basic` | Snapshot age is file mtime, not provider vintage. Raw freshness warns if missing or older than 14 days with the checked-in policy; default-dataset validation is a separate gate. |
| `income`, `balancesheet`, `cashflow`, `fina_indicator` | Soft warning for missing data or maximum announcement date lagging by more than 550 calendar days. One recent filing says nothing about missing issuers or revisions. These are **not** in the daily update set. |
| `namechange` | Event gate checks file existence only, not last announcement, completeness or current ST state. |
| Other optional series | No implicit raw readiness gate. Compare against the endpoint's publication cadence, exchange scope, inception and revision policy; monthly releases and sparse events need not have daily rows. Missing/empty optional datasets can validate as `skipped_optional`. |

**Update receipts are not readiness.** For incremental updates of seeded
dated tables, `provider_latest` is the largest date actually returned in this
request window (a period for monthly series, announcement date for filings).
It is not a global server watermark, first release time, or proof that every
security was returned. A skip or no observations gives no new server date.
For a dense single-session API with no overlap and an entirely empty tail,
one read-only check of the prior stored session can establish a dated anchor;
it does not rewrite history. Sparse event query receipts, snapshots, legitimate
empty event days and research request dates retain their own semantics.

- `pending_publication` / `PENDING_PUBLICATION`: trailing sessions after
  both the previous local watermark and the latest observed data remain
  unconfirmed. This is a retryable collection state, **not** a diagnosis of
  provider latency. A successful update can have pending datasets. No empty
  daily partition or completion marker is manufactured. Repeat the same
  update; inspect the logged dates and any missing exchanges. Persisting
  delays require investigation, not automatic acceptance.
- The full-update run records per-dataset observations and pending dates.
  Automatic update coverage comparisons use the latest comparable session
  for a pending pair (or UNVERIFIED). Explicit `data coverage`, `data gaps`,
  `data validate` and production checks still inspect the requested dates.
  Repair requests for trade-date and index series cover history before the
  incremental window, not the same tail twice.
- A missing new session followed by later observations in a dense update
  is an internal gap, not a publication delay. Invalid identities, request
  failures and historical conflicts are not excused. Collection can defer
  quote/factor pairing only for wholly absent trailing factor sessions; one
  factor row for a date requires checking all that date's quote keys.

Joint validation (`data validate --dataset daily --dataset adj_factor` and
post-ingestion validation when both datasets are selected) also checks stored
trade months, stopping at the first failing partition. Use the configured,
effective-dated security aliases; conflicts remain errors. A factor without
a quote is allowed and does not establish tradability. A quote without a
usable factor blocks production, even if totals and maximum dates look normal.
Single-dataset checks do not certify pairing. Gap repair by date may skip an
incomplete cross-section: compare a fresh provider response against the exact
missing keys before any authorized repair. Never assume a first-day factor is 1.

### Security and session coverage

For an offline cross-section audit, use the configured writer lock and an
inclusive window of 1–31 **calendar** days. Repeat for disjoint bounded
windows for longer histories. Require an unambiguous local exchange calendar
including closed days and at least one open session in each window.

```bash
.venv/bin/ashare-quant --config config/default.yaml data coverage \
  --start-date 20261221 --end-date 20261229 \
  --dataset daily --dataset daily_basic --dataset adj_factor --dataset stk_limit \
  --dataset stk_factor --dataset moneyflow --dataset cyq_perf --dataset cyq_chips \
  --dataset margin_detail
```

The JSON includes expected, matched, missing and extra unique securities by
day, the matched fraction and up to five missing codes. Effective aliases
apply on the session, not today. Ambiguous pairs fail the audit. Multiple
chip prices count once per security; this does not check bin completeness.
The reference for `daily` is `daily_basic` and vice versa. Other price peers
use `daily`. Paired omissions in both sources remain undetectable.
`margin_detail` uses that session's `margin_secs`, not the quote population.
Eligibility need not produce a balance. Investigate publication lag, market
scope and eligibility before calling a difference a provider error. Extra
keys alone are diagnostic, not a license to delete rows.

- Exit 0: matched all reference keys. Exit 1: at least one WARNING (some
  missing), CRITICAL (below 99% matched) or UNVERIFIED (no denominator).
  Exit 2: invalid scope, unavailable lock/calendar or ambiguous input.
  These are operational detection thresholds, not trading thresholds.
- Routine validation checks valid selected peers on the requested cutoff
  (roll back only through verified closed dates), or the latest stored
  reference date without an explicit cutoff. Post-ingestion alerts go to
  the quality JSONL; production raw freshness includes the applicable
  hard-dataset metrics under `security_coverage`. Existing quote/factor
  failures remain blocking. Coverage warnings alone neither repair nor
  authorize use. Run the explicit audit for **each historical window**;
  ordinary `gaps` and `--repair-gaps` still operate on dates/index keys
  for dense series. Sparse-event query receipts are described below.

### Event and snapshot completeness

These five feeds use the existing HTTPS client with a bounded request per
filter and page. Page size is the smaller of `data.tushare_page_size` and
the following **client** limits. A cutoff is not a publication timestamp.

| Feed | Exact filter | Client page limit |
| --- | --- | ---: |
| [pledge_stat](https://tushare.pro/document/2?doc_id=110) | reporting `end_date` | 1,000 |
| [pledge_detail](https://tushare.pro/document/2?doc_id=111) | `ann_date` | 1,000 |
| [repurchase](https://tushare.pro/document/2?doc_id=124) | `ann_date` | 2,000 (conservative, not a guaranteed server cap) |
| [stk_holdertrade](https://tushare.pro/document/2?doc_id=175) | `ann_date` | 3,000 |
| [opt_basic](https://tushare.pro/document/2?doc_id=158) | `exchange` | 1,000 (local guard) |

A full page always requires another request. Require a schema-bearing
short or empty terminal page. Reject wrong dates/exchanges, schema drift,
overlapping raw rows across pages, short pages advertising more, missing
promised data and oversized responses. Stop before offset >100,000 or
page 129 per filter. These checks cannot prove provider-side ordering,
no silent omission, or stable data during pagination.

- **Four event feeds:** use `data init` with both date bounds. Each calendar
  day, including holidays, is queried separately. Publication is atomic per
  requested month, not across months. Retry the failed month with explicit
  bounds. A cold `update` skips these feeds; a seeded update revisits up to
  seven calendar days through the last observed/requested date, then fills
  forward (31 days maximum including overlap). A stale seed requires explicit
  initialization. A confirmed empty query advances this request watermark,
  not the stored maximum event date. `data gaps` checks calendar-day receipts,
  not securities or event counts. An empty receipt is not a zero event.
  `--repair-gaps` does not initiate a historical sparse-feed backfill.
- **Options:** `init` and an authorized snapshot refresh query SSE, SZSE,
  CFFEX, DCE, CZCE, SHFE, INE and GFEX. Require all eight nonempty and
  contract codes globally unique. A missing existing code or changed known
  exchange blocks replacement. Dates do not request a historical as-of
  snapshot. Inspect product and expiry cohorts independently.

`paged_provider_observations_v1` stores canonical decoded `raw_row_json`,
`observation_hash`, `source_version`, zero-based `source_ordinal`,
`observed_at_utc`, `legacy_provenance` and `identity_status`. A version binds
the dataset, scope, schema and row multiset (including within-page repeats).
An identical replay retains the first receipt, independent of order and
page size. A changed event-day response preserves both versions, including
their common rows. **Do not sum versions or interpret raw rows as distinct
economic events.** Multiple observations per former business key or missing
key components are flagged `AMBIGUOUS`; none is selected as a winner.

The Parquet footer (`pd.read_parquet(path).attrs` on **one physical file**)
holds the version inventory, request parameters, page lengths, ordered
row hashes, continuation flags and an inventory checksum. Staged files are
read back before atomic replacement. `data validate` reconstructs these
relationships, one monthly file or full option snapshot in memory at a time.
This is a consistency check, not a signed capture of HTTP bytes.

Legacy rows remain readable with unknown observation time and no page
proof. `SOURCE_COMPLETENESS_UNVERIFIED` warns about legacy rows or an
entirely empty history. Before migrating a legacy partition or replacing
an option snapshot, retain the previous bytes under
`<storage-root>/.observation-history/<dataset>/<sha256>.parquet`, outside
active scans. Previous key-based overwrites cannot be undone by migration.
Compare a separately authorized isolated re-fetch against old rows; do not
assume either version is exhaustive.

### Operator workflow

1. **Inspect before writing.** From the repository root, run
   `.venv/bin/ashare-quant --config config/default.yaml data status`.
   Record the config, storage root, HEAD, target session, affected datasets, date bounds,
   row counts and prior update results. Check timer state and active jobs before planning
   maintenance. Do not use a broad update to discover what is missing.
2. **Diagnose locally.** Standalone `data gaps` is offline: it skips with a reason
   if the local calendar is unavailable rather than downloading one. Verify that
   local `trade_cal` covers the **entire** requested interval before relying on a
   result. A partially present calendar can silently undercount expected sessions.
   Repair/update are writer paths and can still bootstrap a calendar. Example:
   `.venv/bin/ashare-quant --config config/default.yaml data gaps --dataset daily --start-date 20240102 --end-date 20240105`.
   Inspect skipped reports as well as gaps. Use `data validate --dataset daily` for
   structural checks (whole selected history, not date-bounded);
   `pipeline readiness --as-of 20240105` also checks downstream Universe/features for that session.
3. **Authorize the smallest write.** Prefer a separate writable staging root and
   isolated config (including logs; disable background comparisons). Repeat
   `--dataset` for an explicit selection. For an approved repair, use `data init`
   with **both** bounds; `data update` takes no start bound, and `--repair-gaps`
   scans from `data.default_start_date` even on a warm store. Calendar-dependent
   downloads also select `trade_cal`; some per-code modes bootstrap their reference
   snapshot if absent. Only use a standalone canonical writer in an administratively
   exclusive maintenance window excluding **all** writers and snapshot captures.
   Checking that `paths.runs/.production.lock` is free is not mutual exclusion.
   Never remove or redirect that lock.
4. **Reconcile before reuse.** Keep per-dataset skips/messages, validation warnings,
   exact queried intervals, keys, expected versus observed sessions/entities and hashes
   of the input/output partitions. Compare changes at the affected dates; a permission
   skip, populated max date or zero exit is not a completion receipt. For governed
   research use an immutable validated generation; stage corrections separately and
   rebuild dependent artifacts under a new identity, not in the parent snapshot.

## Canonical Parquet Layout

Raw datasets are stored under `paths.parquet_store` (`data_on_sata/parquet` in
`config/default.yaml`; `data --storage-root` overrides the raw root). Relative to that root:

```text
stock_basic/snapshot=latest/data.parquet
```

Date-based datasets use month partitions:

```text
daily/year=2024/month=01/data.parquet
trade_cal/year=2024/month=01/data.parquet
```

`trade_cal` is the authoritative calendar. Daily equity endpoints are downloaded
by open trading day from `trade_cal`; `index_daily` is downloaded by configured
index codes and date range.

## Idempotency and Resume

Ordinary merges read the existing partition and keep the last incoming value for
each primary key. They do not remove keys merely absent from a newer response.
Each file replacement is atomic, not the whole job or a concurrent read/merge/write.
Replaying an interval avoids duplicate keys, **not** changed values. Snapshot
replacement and the observation-preserving `share_float` contract are exceptions.
After interruption, some dates, pages or entities may already be stored. Replay
the affected bounded interval explicitly: a later maximum from one entity can
hide an unfinished earlier entity, and gap repair cannot detect same-key revisions.

## Validation

`ashare-quant data validate` checks required columns, primary-key uniqueness,
duplicate rows, and missing open trading days for datasets that should have data
on every open day. `suspend_d` is allowed to be empty on open days because no
suspension events may occur.

## Permission Handling

Tushare account permissions can differ by endpoint. Permission failures are
reported as clear diagnostics and the affected dataset is skipped safely; other
configured datasets can continue.

## Extended Tushare Datasets

The initial default dataset set remains conservative: stock list, trading calendar,
stock daily prices, adjustment factors, daily basic indicators, suspensions, price
limits, and selected index daily bars. This prevents an accidental `data init` from
starting a very large multi-domain download.

**Cold-start hazard:** `--all-datasets` selects the active registry, not datasets already on
disk. Do not combine it with `--dataset`. On `update`, a missing maximum ordinarily
starts at `data.default_start_date` (20100101 in the checked-in config). The scheduled
full-update inherits this behavior for specs without a bounded-init guard. The three
margin additions and the ten active dated board feeds below are guarded. The
research observations require explicit selection even when seeded. Older
expensive optional feeds are not guarded.
`--end-date` is a ceiling,
not a lookback limit. `cyq_chips` can fan out across every historical code and date
split; finance permission fallback fans out per code; `share_float` iterates calendar
days and pages. Estimate requests, entitlement, disk, RAM and time to the next production
lock acquisition **before** enabling full maintenance. Pilot one endpoint over a short
interval in isolation; initialize older ranges deliberately, not via a timer surprise.

Currently configured extended datasets include:

- ETF and fund data: `fund_basic`, `fund_daily`.
- Options: `opt_basic`.
- Low-frequency quotes: `weekly`, `monthly`.
- Financial statements and forecasts: `income`, `balancesheet`, `cashflow`,
  `fina_indicator`, `forecast`, `express`.
- ST and connect references: `namechange`, `hs_const`.
- Reference data: `pledge_stat`, `pledge_detail`, `share_float`, `repurchase`,
  `stk_holdertrade`, `top_list`, `top_inst`, `margin`, `margin_detail`,
  `margin_mkt_d`, `margin_mkt_m`, `margin_secs`.
- Special datasets: `concept`, `concept_detail`, `moneyflow`, `moneyflow_hsgt`,
  `broker_recommend`, `cyq_chips`, `cyq_perf`, `stk_factor`.
- [Board quotes and constituents, rankings and limit pools](#board-sources):
  `ts_index`, `ts_daily`, `ts_member`, `ths_daily`,
  `tdx_index`, `tdx_daily`, `tdx_member`, `ths_hot`,
  `limit_list_d`, `limit_list_ths`.
- Macro data: `cn_gdp`, `cn_cpi`, `cn_ppi`, `cn_m`.
- [Research observations](#research-observations): risk warnings, disclosures,
  industry snapshots, index weights, holder reports and market events.

Tushare permissions and fields vary by account and endpoint. Permission errors are
reported per dataset and skipped safely. If Tushare changes endpoint fields, update
`src/ashare_quant/data/datasets.py` before running large downloads.

The global request ceiling is configured by `data.rate_limit_per_minute`. Endpoints
with stricter service-specific limits use `data.endpoint_rate_limits_per_minute`;
`cyq_chips` is paced at 200 requests per minute independently of the global ceiling.

### Retired Eastmoney sources

`dc_index`, `dc_daily`, `dc_member`, `dc_hot` and `moneyflow_ind_dc` are
**archive-only**, even when seeded. Scheduled full updates, `--all-datasets`
and default validation exclude them. Remove these names from old scripts:
explicit `init`, `update`, gap repair and `board-backfill --execute` reject the
whole batch before the first request. Direct Parquet store writes are also
blocked. Do not resume an old Eastmoney group.
Neither new research ranking sections nor model features may use them.
Stock `moneyflow` and THS `moneyflow_cnt_ths` remain separate active sources.

`data status` marks retired entries. Explicit `validate`, applicable `gaps`
checks and verification-only `board-backfill` still read historical data.
Use the original isolated root, dates, dataset names and quarantine flags,
without `--execute`. Prior gaps remain gaps; passing a smaller active batch
does not certify an old batch. Do not delete or rewrite historical raw files,
captures, partitions or checkpoints.

### Board sources

These are optional **raw research data**, not an input to daily production,
Universe, features, training, screening or execution. No board identity or
membership is inferred by matching names. The links are the provider
specifications, not evidence of this account's entitlements or historical depth.
See also the [Tushare research roadmap](tushare_research_roadmap.md).

| CLI dataset / Tushare specification | Slice, limits and information boundary |
|---|---|
| [ts_index](https://tushare.pro/document/2?doc_id=555), [ts_daily](https://tushare.pro/document/2?doc_id=556), [ts_member](https://tushare.pro/document/2?doc_id=557) | From 20250328, caps 3000/3000/6000. Directory and members in the morning, bars around 19:00. Historical index names and classification can be **current** metadata. Preserve the dated `count` and expose it as `item_size` for existing consumers; require agreement if both are present. Reconcile each board's membership against that count. |
| [concept = ths_index](https://tushare.pro/document/2?doc_id=259), [concept_detail = ths_member](https://tushare.pro/document/2?doc_id=261), [ths_daily](https://tushare.pro/document/2?doc_id=260) | Latest-only A-share concept directory (one request, reject a possible 5000-row truncation) and one membership snapshot by board and requested end date (6000 per page). Do **not** project that membership into history. Dated bars (3000) include other index types; updates around 19:20 and 21:00. |
| [tdx_index](https://tushare.pro/document/2?doc_id=376), [tdx_daily](https://tushare.pro/document/2?doc_id=378), [tdx_member](https://tushare.pro/document/2?doc_id=377) | Caps 1000/3000/3000. Concept directory, all-board quotes (no documented type filter), dated concept members from 20250328. Check against `idx_count`. Use the same day's directory for any concept-only view of quotes. |
| [ths_hot](https://tushare.pro/document/2?doc_id=320) | THS concept ranking. Daily requests use `is_new=Y` (limit 2000, documented update around 22:30), not a guarantee of a single time. See the separate time-aware research contract below. |
| [limit_list_d](https://tushare.pro/document/2?doc_id=298), [limit_list_ths](https://tushare.pro/document/2?doc_id=355) | From 2020 and 20231101; caps 2500/4000. Stock events, not board constituents or executable limits. Separate U/D/Z by `limit` (ST excluded by provider), and five THS pools by `limit_type` including the documented spelling `连扳池`. THS specifies personal study/research only. |

**Ingestion contract.** Use a bounded `init` (both dates) to opt in to each new
series. A cold `update`, including `--all-datasets`, skips them. A seeded
`update` replays two open sessions through the requested end. The existing
weekly full update includes seeded feeds, not feeds seeded only in an isolated
root. `--repair-gaps` additionally repairs older missing sessions starting at
the first **stored** date, not 2010. To check a missing leading interval use
explicit `gaps` dates, then a bounded `init`. The configured exchange calendar
must cover every calendar date in scope. No known inception date is inferred
from the first row. A skip, an empty day or a zero CLI exit is not proof of coverage.

Requests use the existing SDK client, retry and pacing controls. `ths_member`
and `limit_list_d` are capped locally at 200 requests/minute or the lower
configured rate. Each dated slice uses `limit/offset` up to the lesser of the
documented cap and `data.tushare_page_size`, at most 256 pages per slice.
The SDK omits [has_more](https://tushare.pro/document/1?doc_id=130); fetch
another page after every full page. Reject oversized, overlapping, wrong-date,
wrong-identity and schema-changing pages. A columnless response is ambiguous
even on the first page: the SDK can return it on HTTP failure. An empty
response with the expected key columns is distinct. A short page alone does not prove
no provider-side truncation. Dated membership requests use the same session's
directory (fetched separately on ordinary init/update). No automatic fallback
to the THS snapshot.

Never request a board page with offset above 100000, and do not treat an
offset error as a transient failure or a terminal page. TS/TDX split member
queries by dated concept (`trade_date` plus one `ts_code`, starting at offset
zero) when the directory counts would leave no room for a final
short page. The mixed TDX feed can exceed that estimate. If its last allowed
page is full, discard the entire mixed slice and restart each concept at
offset zero, then reconcile against each dated `idx_count`. Do not try the
next illegal offset, reuse partial pages, or retry validation/transport errors
as a different scope. For mixed TDX daily responses retain only dated concept keys.
A split request still has to pass every per-page, per-board and whole-day
check before storage. Do not append individual pages.

Only THS all-index daily bars also accept six-digit 700-series codes with
a B or R before the .TI suffix. The date-scoped feed and single-code
lookups returned these identities verbatim. Keep them distinct from numeric
codes. Neither the THS concept snapshot nor its hot list gains this exception.

Buffer one complete session per dataset before atomically replacing the affected
monthly partition. Base key: `trade_date,ts_code`; members add `con_code`;
pool/ranking discriminators are listed above. An omitted prior key in a
nonempty replay blocks the merge. Investigate corrections versus truncation
instead of deleting keys. All-empty days leave gaps, never completion markers.
Raw merges may revise existing values and are **not** historical as-of
snapshots. Neither membership, publication time nor the final ranking can be
assumed available at 19:30. Before research use, freeze actual availability and
revisions separately. Do not treat provider board changes as stock returns.

**Isolated operator pilot** (only after permission; one completed day, no real
data calls in the offline test suite). Check each feed's permission requirements.
Use a new root and avoid production hours. The storage override does not
redirect the configured production lock or quality logs.

```bash
set -euo pipefail
root=.local/board-pilot/raw
test ! -e "$root"
cmd=(.venv/bin/ashare-quant --config config/default.yaml data --storage-root "$root")
feeds=(--dataset ts_index --dataset ts_daily --dataset ts_member)
"${cmd[@]}" init "${feeds[@]}" --start-date 20261217 --end-date 20261217
"${cmd[@]}" gaps "${feeds[@]}" --start-date 20261217 --end-date 20261217
"${cmd[@]}" validate "${feeds[@]}"
```

Review the request count, page boundaries, per-board counts, skips and date
coverage before any expansion. After acceptance, a separate increment can use
`data --storage-root .local/board-pilot/raw update --dataset ts_index --dataset ts_daily --dataset ts_member --end-date 20261218 --repair-gaps`
with the same CLI prefix. Exercise the remaining providers separately before
canonical opt-in.

#### Resumable board segments

`data board-backfill` is separate from revision-aware `init` and `update`.
Its dated board and calendar requests use the bounded HTTPS adapter; an
explicit `has_more` on a short page cannot certify completion.
Use a dedicated isolated storage root, not the canonical root or one inside it.
Redirected calendar partitions, board partitions and checkpoint paths are
rejected before any request or segment write.
The configured production lock still applies. Schedule individual segments in
tmux outside production hours. Stop on a failed segment. Neither the command
nor this example schedules a subsequent segment.

Example for five sessions, only after operator authorization:

```bash
set -euo pipefail
cd /home/zhangkangle/workspaces/ashare-lgbm-quant
root=.local/board-history-v1
mkdir -p "$root/logs"
log=$(mktemp "$root/logs/segment-20261221-20261225.XXXXXX")
args=(.venv/bin/ashare-quant --config config/default.yaml data --storage-root "$root" board-backfill
      --start-date 20261221 --end-date 20261225)
for name in ts_index ts_daily ts_member tdx_index tdx_daily tdx_member \
            ths_daily ths_hot limit_list_ths limit_list_d; do
    args+=(--dataset "$name")
done
git rev-parse HEAD | tee "$log"
for mode in execute verify; do
    run=("${args[@]}")
    if [[ $mode == execute ]]; then run+=(--execute); fi
    printf '%q ' "${run[@]}" | tee -a "$log"
    printf '\n' | tee -a "$log"
    set +e
    "${run[@]}" 2>&1 | tee -a "$log"
    rc=("${PIPESTATUS[@]}")
    set -e
    printf 'mode=%s task=%s logger=%s\n' "$mode" "${rc[@]}" | tee -a "$log"
    [[ ${rc[0]} == 0 && ${rc[1]} == 0 ]] || exit 1
done
```

- One to seven calendar days, explicit datasets, at least one open session.
  Repeated invocations release the production lock between segments. Do not
  start before a feed's inception. Select subsets to bound cost. TS/TDX
  daily bars and membership automatically include the corresponding directory.
- Without `--execute`, verify local evidence only. With it, fill calendar
  coverage if needed. Each validated dataset/day is staged and renamed into
  `.board-checkpoints/<dataset>/<YYYYMMDD>/` with a byte hash, scope and
  directory binding. Partial pages are not cached. A failed day restarts from
  the beginning of that dataset/day; rerun the same segment to resume. Missing
  cache data cannot be certified from the final table alone. Existing damaged
  checkpoints block reuse; investigate rather than automatically replacing them.
- A segment buffers up to a week for one dataset and writes missing dates once
  per affected monthly partition, not once per day. Existing rows must agree.
  Budget for the monthly merge, staging and retained checkpoints. Completed
  datasets may remain after a failure; this is not a multi-dataset transaction.
  A PASS requires exact read-back and membership/quote checks against the
  dated directory. Confirm `sessions` and `rows` for every returned dataset
  and `fetched=0` on independent verification. Run ordinary `gaps` and
  `validate` at milestone boundaries. Do not mix backfill checkpoints with
  later revisions in the same root. They are restart data, not signed snapshots.
- This validates storage and observed coverage, **not** absence of vendor
  cross-section gaps or continuity of every price. See the
  [THS comparison and limitations](tushare_research_roadmap.md#ths-20261225).

#### Isolating dated board quote and ranking gaps

Strict mode remains the default. For isolated history only, add
`--quarantine-quote-gaps` to **both** the execute and verification commands.
An otherwise valid, terminal, nonempty quotation response that is a strict
subset of its same-day directory (`ts_daily`, `tdx_daily`) can be
isolated. This is not a rule about when new boards start trading. Do not
impute prices, reduce the denominator to yesterday's list or infer a fixed
one-session lag. Existing TDX mixed-feed handling is unchanged. Unclassified
discrepancies, malformed pages, pagination errors, failed requests, missing
dependencies or damaged files still stop the segment.

**Eastmoney archive verification only (no execution).** For `dc_daily`, use
`--quarantine-quote-gaps` for historical subsets and
`--quarantine-directory-conflicts` to verify nonempty overlapping sets with
out-of-directory codes. `board_directory_conflict_v1` records both
`missing_codes` and `extra_codes` even when row counts coincide. This is
neither a verified subset nor a reason to extend an earlier directory. Do
not trim rows or look up a later universe. Disjoint sets remain a hard error.

Use `--quarantine-ranking-gaps` to verify a historical
`dc_hot` day with exactly one missing leaderboard. Both captured queries must
return structurally valid, terminal responses. A lone nonempty ranking cannot
stand in for the other. The
`board_ranking_gap_v1` manifest binds both sets of requests and response
bytes, reports `expected` and `received` in rankings, and separately lists
`observed_rows` and `missing_rankings`. Verification reconstructs both lists
from the captured responses. No directory applies to this dataset.

For **two empty dc_hot lists**, archive verification requires one successful raw
response per distinct request (same date, market, latest flag and page size;
offset zero, popularity then rising). Both must have distinct nonempty request
IDs, matching field lists including the ranking keys and `rank_time`, empty
items, integer `count=0` and explicit `has_more=false`. Missing bytes, malformed
responses or indeterminate termination stop the segment. The separate
`board_ranking_empty_v1` receipt remains `INCOMPLETE` (expected 2, received 0,
both names missing). It is evidence of two empty replies, not evidence of a
market holiday or a valid zero-row observation. Neither a regular checkpoint
nor a partition entry is created. Strict mode still rejects this day.

**Active weekly driver.** The light group enables quote and ranking gap isolation.
The ranking option isolates duplicate `ths_hot` keys **only within the first and
terminal short page of a ranking query**.
`board_ranking_duplicate_v1` preserves every observation, duplicate codes,
distinct count and original row count. It never picks one rank. Duplicates
on a full page or across pages still fail as possible pagination errors.

- The whole affected dataset/day is excluded from both the normal checkpoint
  and monthly partition. Other valid days can be merged. The receipt reports
  only completed sessions in each dataset's counts. Exit **4** with
  `segment_validation=PARTIAL` is not success; `quarantined` gives dates,
  capture identities and either missing codes/rankings or duplicate keys.
- `_quarantine/<dataset>/<day>/<capture_id>/` contains byte-exact successful
  JSON response bodies, including any terminal empty page, and a
  manifest. For quotes, `board_quote_gap_v1` binds requests, byte hashes and the
  directory checkpoint SHA256. The manifest digest names the capture.
  Verification replays all pages offline and recomputes missing codes.
  This is diagnostic evidence, not a normal slice or a signed vendor archive.
- With the flag, rerunning a segment reuses a verified quarantine without
  querying that day again. To reassess a specific date after an upstream
  correction, separately authorize a strict single-day `board-backfill
  --execute` without the flag. Require normal read-back verification. A
  complete validated checkpoint takes precedence; old captures remain intact.
  Do not use ordinary `init`, `update` or gap repair on this dedicated root.

For serial weekly segments use the following **verification-only** example
from the project root. The driver uses `config/default.yaml`, plans the
calendar newest week first and does not start another group. The groups are
`light` (eight feeds), `tdx_member` and `ts_member` (each includes its directory).

```bash
.venv/bin/python -u scripts/data_checks/board_history.py \
  --storage-root .local/board-history-v1 --group light \
  --start-date 20261214 --end-date 20261229
```

Only with operator authorization add `--execute` and use tmux and persistent
logs. The default opening window is 21:00–09:59 Shanghai time. A separately
authorized `--daytime-date YYYYMMDD` limits starts to that date before 17:30
and to `light` only. The cutoff stops new segments, not an in-progress write.
Exit 3 on a pause or lock conflict is not completion. Resume from the
unprocessed week's end, then check the entire original range. The driver
only advances past exit 4 after a separate process reproduces the same
captures and the exact missing dataset/date pairs match the stored gaps
against both calendars. It retains exit 4 for any unresolved day in the
requested range even if final structural validation succeeds. A failed
validation or any other error must be investigated before resuming.

#### Offline review of quarantined TS quotes and THS rankings

From the project root, `scripts/data_checks/board_gap_review.py` checks
the two calendars, checkpoints and stored partitions by week under the
production snapshot lock. It does not request data. For example:

```bash
.venv/bin/python -B scripts/data_checks/board_gap_review.py freeze \
  --storage-root .local/board-history-v1 --start-date 20250328 --end-date 20261229
```

Record both returned values. Pin the manifest SHA256, then use
`verify --artifact` with that exact path. The diagnostic under
`reports/board_gap_diagnostics/` contains the session inventory and **only**
the affected captures, not a snapshot of every valid session. Verification
replays the embedded response bytes and dated TS directory slices without
needing the mutable store, and compares all three derived tables and summary.

- `quote_observations.parquet` preserves received rows and page provenance;
  `missing_quotes.parquet` holds the absent keys separately, with no prices.
- `ranking_observations.parquet` retains all historical times and ranks with
  exclusion reasons. The Shanghai 19:30 cutoff and depth 20 are diagnostic.
  A rank timestamp alone cannot establish historical receipt by the cutoff.
- A successful replay does **not** close a gap. Source status stays
  `INCOMPLETE`; neither modeling nor execution is authorized. Do not copy
  these tables into the daily store or use them as resume checkpoints.

#### Ranking time and research sections

The daily store, old checkpoints and quarantines remain unchanged.
Neither raw rankings nor the research view are enabled in the feature
registry. Declaring a ranking source disables its transforms too. Direct
feature builds reject ranking input tables.

Use [board_rankings.py](../src/ashare_quant/data/board_rankings.py) for
independent THS research. The following **archive audit** reads old DC
observations only; it does not enable new capture or research sections.
It uses a hypothetical Shanghai
19:30 cutoff (not an inferred historical signal time):

```bash
.venv/bin/python -B - <<'PY'
from datetime import datetime
from pathlib import Path
from ashare_quant.config import load_settings
from ashare_quant.data.board_rankings import historical_rankings
from ashare_quant.orchestration.lock import production_snapshot

with production_snapshot(load_settings("config/default.yaml").paths.runs):
    for study in historical_rankings(
        Path(".local/board-history-v1"), "dc_hot", "20251215",
        cutoff=datetime.fromisoformat("2025-12-15T19:30:00+08:00"), depth=100,
    ):
        print(study.identity, len(study.observations), len(study.section))
PY
```

- Historical replay checks the slice or calls the quarantine validator
  before projecting **every** available raw observation. Unrequested and
  empty rankings are distinct. Old evidence has no contemporary receipt:
  `section` is empty even if some `rank_time` values appear early enough.
- Future opt-in `capture_ranking(settings, output, dataset, day, kind, ...)` for `ths_hot` only
  requires separately authorized networking and an isolated research root.
  Before contacting the provider it rejects redirected output and any overlap
  with raw data, Parquet, processed data, model, run or Paper directories.
  It uses project HTTPS, `is_new=N`, one kind per capture, at most eight
  pages. The `board_ranking_observations_v1` manifest pins query parameters,
  response hashes and the local timestamp after the entire response. This
  timestamp bounds actual availability, not first publication. Trust the
  collection clock and retain the original manifest hash separately; hashing
  does not authenticate a fabricated receipt. Do not recapture old dates
  to claim historic availability.
- Offline `research_section(path, manifest_sha256, cutoff=..., depth=...)`
  replays a single pinned capture. The `board_ranking_section_v1` view
  binds the parent, market, kind, trade date, explicit cutoff and predeclared
  depth. Raw identity includes the page hash and zero-based row position.
  Keep every rank and time, including conflicts. The latest eligible **whole**
  time slice must have unique codes, ranks exactly 1..depth, a same-day
  provider timestamp and a verified receipt no later than the cutoff.
  Missing clocks, next-day values, conflicting clocks and incomplete groups
  cannot contribute. No last-row-per-stock merge or next-day reassignment.
  A valid list is not proof that another list was requested. Neither depth
  nor cutoff may be selected after inspecting outcomes.

**THS snapshots.** Use `--refresh-snapshots` with both names and an explicit
`--end-date` for a completed session. The directory is current, not as-of.
A board-only `ths_member` request can mix many sessions (observed on
`883300.TI`), so each board is paged with the same `trade_date=end_date`.
Require the echoed day and board on every row and unique constituent keys
across pages. Never pick a latest row, combine days or roll back a dated
snapshot. A full page requires a further request, even for an exact multiple
of the limit. An empty terminal page must retain the membership schema.
An empty board prevents replacement of the **whole** membership snapshot.
Check all boards for empty responses and report the missing codes, date and
coverage. A malformed response or interrupted page sequence is not evidence
of an empty board. Never fall back to another date or copy past constituents.

When the directory is known but coverage is incomplete, inspect the path
reported as `quarantine=` under the selected storage root:
`_quarantine/ths_member/YYYYMMDD/<manifest-sha256>/`. This is outside both
canonical dataset directories. It contains the exact directory and the
successfully paginated, date-checked boards in `directory.parquet` and
`members.parquet`. The manifest is written last, marks `INCOMPLETE`, hashes
both files and lists **every** missing board. `EMPTY_RESPONSE` allows probing
the remaining boards; `INVALID_RESPONSE` or `REQUEST_FAILED` stops the scan
and the remainder are `NOT_ATTEMPTED`. Never retain pages of a failed board.
The covered count measures board presence, not proof of per-board counts.
Repeated identical captures are verified, not overwritten. Neither readers
nor subsequent refreshes consume the quarantine. Recovery requires a fresh
complete response and never deletes older diagnostic captures.

The weekly scheduler always requests both refreshes. A failed directory
refresh blocks membership against the stale directory. With prior data,
an unsuccessful THS refresh is recorded as `refresh_failed`: continue the
other datasets, preserve the old file, and fail post-ingestion validation
and the command (exit 1). Check the run's `data_update.result.datasets`,
the failed validation stage and the data-quality error log. A cold start
without a usable prior file or a malformed response can stop ingestion
immediately. Manual/TTL policy skips and gap-check skips are not failed
refreshes. Standalone `data validate` checks stored data; it does not attest
that the last refresh succeeded. The directory and membership files are
individually atomic, not a single transaction.

`data validate --dataset concept_detail` compares distinct board coverage and
constituent counts against the stored directory. Read the **warnings** even
when the schema and key checks say valid. On 2026-12-22 the local directory
contained 395 boards, but 72,330 member rows covered 394. Board `886109.TI`
was absent; another 279 board counts differed. The snapshots need not have
been taken together. These differences are not proof of provider omissions.
An interrupted snapshot refresh must not publish partial membership, but
there is no cross-dataset atomic snapshot or independent historical proof.
Legacy snapshots without a date column remain readable with an explicit
warning. If the column exists, all rows must share one valid YYYYMMDD.
A dated response does not establish point-in-time availability or turn
this single-file snapshot into a historical membership series.

**Example: 886109.TI (2026-12-23 investigation).** The service journal
shows 101 rows on Dec 2 and zero on five subsequent undated requests from
Dec 6 through Dec 21. A later read-only probe still returned a directory
count of 101. The dated Sep 9 response matched all 101 codes in the older
backup, but Sep 10 through Dec 23 returned no rows; the last observed
[THS daily bar](https://tushare.pro/document/2?doc_id=260) was Oct 9.
On Dec 22, 394 of 395 directory codes had a bar; only this code was absent.
The comparison board 886110.TI returned 514 constituents for Dec 22.
This is a coverage discrepancy, not proof of retirement, a zero count, or
permission to reduce the required set. Escalate persistent gaps to the
provider. Recover by refreshing both datasets after the source is corrected.

### Research observations

The [Tushare roadmap](tushare_research_roadmap.md) identifies 25 active
points-based research sources. These are **explicit research downloads**, not new
Universe, training, Paper, accounting or production inputs. Use an isolated
root. Neither the default eight datasets nor the research snapshot dependency
contract changed. Unlike the dated board feeds, these sources are skipped by
`--all-datasets` and the weekly full download even after seeding. Validation
can still inspect existing files. Select a dataset by name to fetch it.

The usual environment-only `TUSHARE_TOKEN`, writer lock, data quality logs and
optional post-ingestion checks still apply. The CLI does not read the MCP
configuration. Research requests go through the existing Tushare client with
an [HTTPS POST adapter](https://tushare.pro/document/1?doc_id=130) to the
fixed provider origin, no redirects, an 8 MiB response bound and the configured
retry and pacing policy. No credential or remote error text is a CLI parameter.

| Dataset | Date passed to the provider | Scope |
|---|---|---|
| `stock_st`, `bak_basic` | `trade_date` | daily list; absence is not proof of non-ST status or delisting |
| `st` | `pub_date` | not the effective date `imp_date` |
| `disclosure_date`, `stk_holdernumber`, `stk_seasoned` | `ann_date` | latest disclosure, holder announcement or issue milestone, not report period; includes `modify_date` for disclosure plans |
| `fina_audit` | one-day announcement interval | one stock via `--source-code`; output `end_date` remains the report period |
| `index_classify` | Shanghai today only | SW2014 and SW2021, L1–L3; six responses checked as one batch |
| `index_member_all` | Shanghai today only | one stock via `--source-code`, both Y and N; no historical version inferred from interval dates |
| `index_weight` | one-day interval | one index via `--source-code`; sparse monthly observations, not every day. Check positive weights, sum 100 ± 1 percentage point and 300 constituents for CSI 300 |
| `stk_alert` | `trade_date` | response `start_date` must match; expiry is not a verified release |
| `stk_shock`, `stk_high_shock`, `block_trade` | `trade_date` | separate event feeds, no implicit deduplication of same-day reasons or trades |
| `top10_floatholders`, `fund_portfolio` | one exact quarter end via `period` | one stock or fund via `--source-code`; fund `ts_code` is not the held `symbol`. Publication may be later than period end |
| `report_rc` | `report_date` | request `create_time` explicitly, not proof of signal-time availability |
| [bse_mapping](https://tushare.pro/document/2?doc_id=375) | Shanghai today only, no date sent | acquisition and read-back require the observed Shanghai date to match the snapshot day. Unique old and new BJ codes; listing date is not the code transition date. Never inject aliases. |
| [new_share](https://tushare.pro/document/2?doc_id=123) | one-day subscription interval | query by `ipo_date`, not listing date; `issue_date` can be unknown but cannot precede subscription. Compare YYYYMMDD and YYYY-MM-DD without changing raw values. Update revisits up to 31 days through the cutoff, bounded by the first local observation; longer gaps require explicit init. |
| [daily_info](https://tushare.pro/document/2?doc_id=215) | `trade_date` | SH/SZ market and board identifiers, not securities. Overlapping categories cannot be summed as a security universe. |
| [index_dailybasic](https://tushare.pro/document/2?doc_id=128) | `trade_date` | index identity (including CSI); valuation fields can be absent. |
| [sw_daily](https://tushare.pro/document/2?doc_id=327) | `trade_date` | SW index (.SI) bars; not a point-in-time industry assignment. |
| [margin_coll](https://tushare.pro/document/2?doc_id=541) | `trade_date` | one security via `--source-code`, not the market aggregate. Use the named endpoint, not the alternative name in the example. |
| [moneyflow_cnt_ths](https://tushare.pro/document/2?doc_id=371) | `trade_date` | concept (.TI), native net flow in **100 million CNY** |
| [limit_step](https://tushare.pro/document/2?doc_id=356) | `trade_date` from 20231113 | original positive streak count; not a limit price, fill or trading eligibility |

**Window and updates.** Use both dates for init. Except snapshots and
quarterly reports, query one calendar day at a time (including weekends;
announcements need not fall on open days), at most 31 calendar days per
dataset and 32 pages per subquery, before bounded transport retries. The page
size is the smaller of the configured size and the feed cap. Overlap between
pages, unexpected identities, truncation or missing promised pages block
that slice before writing. A cold update skips. A seeded daily update normally
starts two calendar days before the same scope's last stored date, not before
its first date. For `new_share` use the longer subscription lookback above:
newer subscriptions must not hide older listings published later. A gap beyond
the 31-day request budget needs explicit bounded init chunks. Snapshots are refreshed
for today only. For quarterly data set both init dates to the same quarter end;
update requires that exact period via `--end-date` and never implies intermediate
quarters. Request prior dates/periods explicitly to check for older revisions.

**Reading results.** Native columns are retained. `source_date` is the request
date, `source_scope` the requested code or `ALL`, `source_query` the ordered
logical filters and sorted returned field names. A version hashes the request
and sorted response values, including multiplicity, not row order or retrieval
time. Key: `source_date,source_version,source_ordinal`. The first local
`observed_at_utc` survives an identical replay. Revisions append distinct
versions. A return to identical content reuses its first observation; this
is not a full history of transitions. Never sum overlapping versions or use
the first retrieval as evidence of earlier historical knowledge.
`data validate` streams rows and checks query, count, ordinal continuity and
response digest. This detects inconsistent stored rows but is not an
independently signed or immutable source snapshot.

An empty response leaves no invented event or zero position, does not
withdraw prior rows, and does not seed an update. Inspect `empty_queries`,
`skipped`, permission failures and returned dates individually. There is
no guaranteed dense date grid: `gaps` is not defined and `--repair-gaps`
does not reconstruct these feeds. A valid version is not a completeness
certificate. Do not infer chronology from the lexicographic order of hashes.

**Row quarantine for three observation feeds.** The same monthly Parquet
partition retains every native row in its original response version. The
derived `source_quality` flag is **not** a provider column and does not change
the response digest. It is computed after full pagination. Validation
rechecks the original query, row count, ordinals, all values (including
quarantined rows) and the quality decision. Bad request dates, wrong markets,
missing columns, truncated or overlapping pages still block the slice.

| Feed | Quarantined rows | Not inferred |
|---|---|---|
| `stk_holdernumber` | Null `holder_num` → `MISSING_HOLDER_NUM` | Never zero. Non-null values must still be positive integers. |
| `report_rc` | Six-character uppercase alphanumeric codes on SH/SZ/BJ that are not six digits → `INVALID_SECURITY_IDENTITY` | No mapping to a stock. Other malformed identities still fail validation. |
| `bak_basic` | Local exchange calendar explicitly closed → `NON_TRADING_DAY` | Not a session, even if the provider returns a full list. |

Before `bak_basic` init/update, populate `trade_cal` in the **same storage
root** for every calendar date requested, for `data.calendar_exchange`.
Missing, duplicate or invalid flags fail before the first `bak_basic` request.
No implicit calendar download, weekday inference or fallback to another
root. This does not restrict announcement dates on other feeds. To validate
an older isolated root without its own calendar, use a separate working copy
with the corresponding verified calendar; do not rewrite the original.

`ParquetDataStore.read_dataset(spec)` returns only usable rows, with
`source_quarantined_rows` for each version. `source_rows` and
`source_ordinal` still refer to the full response. Pass
`include_quarantined=True` to inspect all observations and reasons, including
days with no usable rows. Neither read projection can be written back as a
raw response. Direct Parquet scans are raw, **not** the filtered view.
Older files without flags are reclassified on read; disagreement with
an existing flag is an error. An identical replay preserves first observation
time. Revisions do not erase quarantined versions.

`data status` and `rows_written` describe raw storage. A wholly quarantined
day cannot seed or advance incremental updates or count as a present date.
For a mixed day valid rows remain readable, but coverage is partial.
`data validate` reports `valid_with_quarantine` and a warning with row counts,
reason counts and the first ten affected dates. Exit 0 in this case means
the raw data passed integrity checks, **not** that all rows or days are
usable. Inspect the full date list with the audit view. A new response for
an older rejected day requires an explicit bounded init; installing this
change does not re-ingest prior failed requests.

Example for an independently authorized pilot (not a scheduled job):

```bash
set -euo pipefail
root=.local/observations-pilot/raw
test ! -e "$root"
cmd=(.venv/bin/ashare-quant --config config/default.yaml data --storage-root "$root")
"${cmd[@]}" init --dataset stock_st --start-date 20250813 --end-date 20250813
"${cmd[@]}" validate --dataset stock_st
```

After checking the result, the same CLI prefix supports e.g.
`update --dataset stock_st --end-date 20250814` or a separate
`init --dataset top10_floatholders --source-code 000001.SZ --start-date 20250331 --end-date 20250331`.

### Margin source contracts

The existing [margin](https://tushare.pro/document/2?doc_id=58) series is an
exchange total; [margin_detail](https://tushare.pro/document/2?doc_id=59) is a
security observation. For these one-open-day requests ingestion fails closed at
or above 4,000 and 6,000 rows respectively, including during gap repair. A response
exactly at the limit is possibly truncated; below the cap is not proof of exchange
or security completeness. Tushare describes previous-session publication the following
morning, with Friday Shenzhen/Beijing data updated on Monday morning. A row dated
Friday is not a Friday-close signal. Even a previous-session join is only a lag
assumption unless the release was actually available by the decision cutoff.

The three additional endpoints have different grains. Check the deployed dataset
registry before selecting them: registration adds an optional endpoint to
`--all-datasets`, not to daily production, and is not evidence of backfilled history.

| Public Tushare definition | What to preserve and what not to infer |
| --- | --- |
| [margin_mkt_d: daily market statistics](https://tushare.pro/document/2?doc_id=539) | CSI-disclosed market aggregate by `trade_date`, not a per-stock balance. Preserve field-specific units: amounts in hundreds of millions of yuan, percentages and raw ratios are not interchangeable. |
| [margin_mkt_m: monthly market statistics](https://tushare.pro/document/2?doc_id=540) | Market aggregate keyed by reporting `month` (YYYYMM); not daily observations. Neither the first nor the last day of that month establishes its release time. Do not fill the reporting month with the final value. |
| [margin_secs: pre-open eligible securities](https://tushare.pro/document/2?doc_id=326) | Dated list by exchange and security, including ETFs. Preserve SSE/SZSE/BSE, provider code and session. Eligibility is neither a transaction nor a nonzero balance. Never use today's list as a historical universe or infer ineligibility from a missing/partial exchange response. |

The three specs require `init` with explicit start **and** end dates. If no local
maximum exists, `update` reports a skip for that endpoint even under `--all-datasets`;
do not count a skip as a seed. For a warm store, the two market aggregates replay from
the month **preceding the maximum stored period** through the requested end, bounded
by the configured start. The eligibility list re-requests five open sessions of
overlap, by session and exchange. None of these three fetch modes has generic
gap repair. An all-empty membership day is not a published empty list. If a
nonempty membership replay omits prior keys for that date, the merge rejects it:
investigate removal versus incomplete coverage rather than deleting missing members.
On a seeded membership update, a new trailing date with a verified empty
exchange is pending; the other exchanges for it are not stored. A columnless
SDK response is not evidence of nonpublication. A partial replay at or before
the watermark, a hole followed by a complete day, or partial initialization
still fails. Do not classify an incomplete exchange as zero eligible securities.

For an explicitly authorized pilot, select one completed session in a completed
month (example below). Use a fresh research Parquet root. The membership request
also needs the exchange calendar. `--storage-root` changes Parquet only; use a
separate config for isolated logs if needed. Inspect each result: a successful
exit with `skipped_optional` is **not** evidence of permission or returned data.

```bash
.venv/bin/ashare-quant --config config/default.yaml \
  data --storage-root .local/margin-pilot/raw init \
  --dataset margin_mkt_d --dataset margin_mkt_m --dataset margin_secs \
  --start-date 20261130 --end-date 20261130
```

For an offline retrospective coverage audit, use
[`audit_margin_coverage.py`](../scripts/data_checks/audit_margin_coverage.py)
with an explicit modeling Universe and manifest digest, frozen calendar, and
local margin detail. The output separates same-session matches, previous-session
matches and observed zeros by year and exchange. Neither join proves the initial
publication vintage or time.

For a PIT (point-in-time) claim, retain the endpoint and documentation locator,
requested slice/fields, exchange, units, reporting period, publication time **when
evidenced**, observation time/timezone and immutable source generation/hash for each
vintage. Keep these times distinct: a retrospective download proves what was seen
then, not what was known at the historical close. Preserve revised values separately
from originals. Record entitlement failures, empty slices, row caps and coverage by
exchange/date; do not coerce missing detail or membership into zero. Compare against
frozen historical Universe keys with a left join, not just surviving matched rows.
These are research provenance requirements, not metadata guaranteed by ordinary raw
upserts. Without availability evidence label the comparison retrospective, not PIT.

### `cyq_chips` row-limit protection

Tushare requires `ts_code` for `cyq_chips` and returns at most 6000 rows per
request. A response at that exact limit is treated as potentially truncated. The
ingestion service recursively splits the requested range at authoritative open
trading dates until every accepted response contains fewer than 6000 rows. If a
single trading day still reaches the limit, ingestion fails explicitly rather than
storing data whose completeness cannot be guaranteed.

For an authorized replay select only `cyq_chips` with explicit start and end dates.
Even one session can require a request per code. Rows merge by
`(ts_code, trade_date, price)`; a disappeared price bucket is not deleted.

## Request Granularity

- `stock_basic` is requested for all configured listing statuses: `L`, `D`, and `P`,
  so historical universes are not built only from currently listed stocks.
- Trade-date datasets such as `daily`, `adj_factor`, `daily_basic`, `margin_detail`,
  and `moneyflow` are requested one open trading day at a time using `trade_cal`.
- Date-range reference datasets are split into calendar-year chunks to reduce
  timeout and row-limit risk.
- `share_float` is requested once per calendar day using `ann_date`, including
  weekends and holidays. Its `start_date`/`end_date` API parameters refer to
  **unlock dates**, not announcement dates, and are therefore not sent for the
  local announcement-date update window. Future `float_date` values are retained.
  Empty announcement days are allowed; parameter and transport failures still
  stop ingestion. It uses the existing `limit`/`offset` request pattern and
  `data.tushare_page_size`, capped at the documented 6000 rows per request. A full
  page continues to the next offset; a short or empty page ends that day's query.
  Every returned row must match the requested announcement date. Oversized pages,
  overlapping/repeated full observations (including ignored offsets), schema
  changes and a 100-page per-day budget fail closed. Distinct observations of the
  same business key may occur within or across pages and are retained. Actual
  provider acceptance of pagination and date filters must still be confirmed by
  the operator's bounded live run; offline fixtures do not prove server behavior.
  The entire day's pages are buffered and checked before writing so a failed page
  cannot advance the incremental watermark past an unfinished day. Completed
  earlier days remain stored. Empty days are not persisted as a checkpoint and may
  be queried again.
- `share_float` uses the `share_float_observation_v1` raw observation contract
  described below. A structurally valid ambiguous day can be stored and the next
  date fetched; ambiguity is a separate data-quality warning, not an HTTP or
  pagination failure. Missing/null business identity still fails closed.
- Financial datasets use the account's VIP endpoints when available. They are
  queried by report quarter and paginated with `limit`/`offset`; this replaces
  thousands of per-stock requests with a small number of cross-sectional calls.
- If a VIP financial endpoint is unavailable, ingestion falls back to the ordinary
  per-stock endpoint and passes `start_date`/`end_date` to the server. The fallback
  is correct but materially slower.
- Existing snapshots follow `data.snapshot_refresh_policy`: `manual` (checked-in
  default), `always`, or `ttl_days`. `update --dataset stock_basic --refresh-snapshots`
  forces replacement on a nonempty validated response; a request error or wholly
  empty refresh preserves the old file. This is not proof that every requested
  subgroup was returned. Ordinary `init` merges keys; `opt_basic` instead
  requires the complete exchange refresh described above.

To retry a bounded announcement interval after a `share_float` parameter error:

```bash
ashare-quant --config config/default.yaml data init \
  --dataset share_float --start-date YYYYMMDD --end-date YYYYMMDD
```

Select the interval from the failed update log. This is a live provider operation;
it is not part of offline implementation tests. The provider parameter definitions
and single-request limit are documented in the
[Tushare share_float reference](https://tushare.pro/document/2?doc_id=160).

### Share-Float Raw Observations and Identity Ambiguity

The provider does not document a unique lot ID or revision order. The tuple
`(ts_code, ann_date, float_date, holder_name, share_type)` is a **business grouping
key**, not a proven unique row key. Two different quantities for this tuple may
be distinct lots or conflicting revisions; ingestion does not decide which.

Each distinct complete parsed provider row is stored separately:

| Column | Meaning |
| --- | --- |
| `observation_contract` | `share_float_observation_v1` |
| `observation_hash` | SHA256 of contract + newline + canonical `raw_row_json`; storage primary key only |
| `raw_row_json` | All returned fields and values, sorted JSON keys, UTF-8, compact separators |
| `source_requests_json` | Sorted unique endpoint/parameter references, including announcement date, limit and offset |
| `legacy_provenance` | Whether any observation source lacks known request provenance |
| `identity_variant_count` | Count of distinct observations sharing the business grouping key |
| `identity_status` | `SINGLE_OBSERVATION` or `AMBIGUOUS` when the count exceeds one |

Provider columns remain available without renaming securities, summing quantities
or selecting a preferred row. Null remains null, not zero. Numeric precision is
preserved from the SDK's parsed scalar values using Python JSON serialization;
this is **not a freeze of the original HTTP bytes**. Missing columns versus
explicit nulls, and differing numeric JSON representations, can produce distinct
observation identities. The hash includes every returned column, not just amounts.
There are no timestamps or row-order winners in observation identity.

Repeated identical rows are idempotent, not separate lot counts. Their known
request references are unioned. This is not an attempt-by-attempt request journal
and cannot prove whether two byte-identical rows represented separate lots. A
later different observation never overwrites or retires an earlier one, even if
the provider no longer returns the older value. All variants are re-annotated
after merging the partition. Source changes do not prove supersession.

Storage logs `ambiguous raw observations retained` with partition-level key and
observation counts. `data validate --dataset share_float` independently recomputes
hashes, raw/projected value correspondence, request structure and group counts.
Tampered annotations, incomplete metadata, duplicate observation hashes or
invalid provenance fail validation; ambiguity itself yields an explicit warning
also recorded in the existing data-quality logs. `ok=True` describes raw storage
integrity only, **not resolved economic identity or complete historical coverage**.
Neither identity status authorizes economic use; consumers must not sum variants
or choose the last/largest record as a resolved unlock event. No current feature
or execution consumer is added by this storage change.

Legacy partitions without metadata are adapted in memory on reads, with unknown
request provenance explicitly flagged. Reads and validation never rewrite them.
The next explicit ingestion write upgrades only affected partitions using the
existing atomic Parquet replacement, preserving every distinct surviving legacy
row. Mixed old/new partitions remain readable through `ParquetDataStore`;
external direct Parquet scans must handle the additional columns (for example,
DuckDB `union_by_name=true`). Partially present metadata is corruption, not legacy.
Missing identity fields require explicit repair, not guessed values.

Rows lost through the earlier narrower primary key or unlock-date filters cannot
be reconstructed from the remaining local rows. Recovery requires an explicitly
selected re-download interval. An ordinary update's maximum-date watermark is
not a historical completion checkpoint. This change does not automatically
rebuild history or freeze failed/partial HTTP responses, and all pages for a day
must still complete before that day's observations can be written.


## Data Quality Error Logs

### Bounded Local Status and Validation

`data gaps` compares local open sessions with observed dates only for supported
trade-date and configured-index modes. For generic non-index trade-date datasets
(including `margin` and `margin_detail`), it prunes partitions, projects just the
date column and reduces bounded `ParquetScan` batches to a set of dates. One row
on a day satisfies date presence: no new per-exchange or per-security coverage
check is implied. The existing index branch still reads the requested range into
pandas and checks each configured code after inception. Neither branch proves
that values are current; allowed empty markers can suppress retries.

These bounds do not apply to ingestion as a whole. Merges load, concatenate,
deduplicate, sort and rewrite the affected partition; one dense month can dominate
peak RSS even for a one-day retry. Per-code fetches may buffer 100 frames,
snapshot refresh assembles all pieces, and `share_float` buffers a day's pages.
Budget disk for old and replacement files together, validation temp space and any
staged copies. Start with one dataset and a short interval, measure peak RSS and
free disk, then expand sequentially. Smaller request slices are not a RAM cap.

`status` and incremental `max_date` use Parquet footer row counts and usable
non-null string date statistics. Missing or insufficient statistics fall back
to projected date batches, not a whole-history pandas frame. Directory labels
are not data dates. Empty files, union-schema missing columns, nulls, snapshot
freshness, and the public `read_dataset` API retain their existing behavior.

Except for the five paged observation feeds above, validation projects
the columns needed by its checks into batches of at most
65,536 rows. Exact primary-key checks use a private disk-backed DuckDB database,
with one worker, a 256 MB SQL memory limit, and a 16 GB spill limit. When the
intrinsic date is part of the key, normalized date-prefix hashes distribute keys
over at most 256 temporary tables. Equal keys always reach the same table;
collisions only increase work. Aggregation remains exact across files and
batches, including nulls, numeric signed zero, and string-versus-number keys.
Calendar and suspension checks also use projected batches and SQL joins.

`share_float` validates row hashes, provider bindings and request provenance in
batches, then checks complete per-file business groups in SQL. Legacy duplicates
are removed only within their original file, including for status row counts.
Validation additionally checks observation uniqueness and business-group counts
across files. SQL groups are processed in buckets derived from the announcement
month in the row, not the physical path: cross-file duplicates and business
variants still meet in the same bucket. Batch-local ambiguity annotations are
never accepted as complete group evidence. There is no fixed partition row-count
cutoff or source rewrite. Incremental `share_float` updates compute their starting
watermark from announcement-date metadata or projected batches. This shortcut
does not run the observation audit and does not replace post-download validation.

Temporary databases and spill files are removed on success or failure. They use
Python's temporary-directory selection (`TMPDIR` where configured); operators
must provision adequate **disk-backed** temporary storage, not a RAM filesystem.
The database itself can grow with projected history; the spill limit is not a
total disk quota. SQL limits are not a process-RSS cap: Arrow/Pandas batches,
variable-width rows and Parquet dictionaries also consume memory. Resource
exhaustion fails validation, rather than skipping checks or reducing history.
Fixture tests do not establish full-market runtime or disk capacity.

Each dataset logs validation start/end, elapsed seconds, and Linux RSS/high-water
RSS when available. Missing platform telemetry never changes the outcome. These
operational logs do not change data-quality or economic/execution policies.

Data ingestion commands append structured JSONL records to:

```text
logs/data_quality/YYYYMMDD/errors.jsonl
```

The log captures ingestion failures, post-ingestion validation warnings/errors,
and issues found by non-blocking cross-source checks. Raw Parquet data is not
rewritten by these checks. Any downstream cleaning must be explicit and
reproducible.

After each successful `data init` or `data update`, the CLI always runs local
validation. The optional background BaoStock comparison is controlled by
`data.run_baostock_post_ingestion_check` and is disabled by default while the
BaoStock service is unreliable. When enabled, the CLI launches
`scripts/data_checks/run_baostock_previous_day_check.py` without blocking
ingestion and logs only failures or mismatches. The comparison can still be run
manually while automatic execution is disabled.

## Raw OHLC Reliability Rule

Tushare raw `daily` rows can contain source-side OHLC inconsistencies, especially
in historical pre-BSE data mapped to current BJ codes. Keep raw data unchanged,
but apply this cleaning rule before features, labels, or backtests:

- If `trade_date < 20200101` and `high < max(open, close)`, `low > min(open, close)`,
  or `high < low`, exclude the row from research datasets.
- If `trade_date >= 20200101` and the same condition occurs, keep the raw row but
  mark it unavailable for modelling and trading logic.

This rule prevents invalid high/low values from contaminating volatility,
tradability, execution, and limit-price assumptions while preserving the canonical
raw Tushare record for audit.


## Limit Price Special Values

Keep raw `stk_limit` values unchanged, but downstream tradability logic must not
interpret special sentinel values as executable prices:

- `up_limit=99999.99` and `down_limit=0` means no price-limit bound for that
  stock-date, commonly BSE listing days or other no-limit trading sessions.
- `up_limit=0` and `down_limit=0` on rows matched by `suspend_d` means the stock
  was suspended and has no executable limit price for that date.

Feature generation and backtests should convert both cases into explicit
tradability flags instead of numeric limit prices.


## Rolling Revision Backfill

For an existing series with a five-session revision policy, incremental update
starts at the fifth open session counting back from the last open date at or
before both the local maximum and the requested end (or the earliest available
one). It fetches forward through the requested end. Ordinary dated series without
a revision policy start the next calendar day; the ordinary monthly fetch mode
starts next month. Neither rule revisits older corrections automatically.

Examples of five-session rolling-backfill datasets are `top_list`, `top_inst`, `margin`,
`margin_detail`, `moneyflow`, `moneyflow_hsgt`, `cyq_chips`, `cyq_perf`, and
`stk_factor`. This fixes cases where a date exists locally but Tushare later
adds additional rows for that same date inside the window. This does not recover
withdrawals, older back-dated changes or a complete revision history. For a
disputed date, compare frozen before/after sources and replay an explicitly
bounded interval in isolation; do not treat `--repair-gaps` as revision detection.

`top_list` uses `(ts_code, trade_date, reason)` as its canonical primary key
because the same stock can appear on the same trade date for multiple
Longhubang reasons. Fully duplicated source rows are collapsed during the
idempotent Parquet merge.

## Financial Statement Batching

`income`, `balancesheet`, `cashflow`, `fina_indicator`, `forecast`, and `express`
are downloaded through their corresponding `*_vip` endpoints by report period.
Pages contain at most `data.tushare_page_size` rows (default 6000) and are written
per nonempty filtered page. Replay interrupted slices; there is no durable
report-period/page completion checkpoint.

Financial incremental updates re-fetch announcements within
`data.finance_revision_lookback_days` (default 550 days). Report periods are
enumerated for an additional 550-day lookback because annual reports and later
corrections can be announced well after the period end. This bounded revision
window is anchored to the requested **end**, not to a stale local maximum. For
a store last updated before that window, explicitly check and backfill the
intervening announcement interval; ordinary update can jump over it.

Income, balance-sheet, and cash-flow keys include `f_ann_date` and `update_flag`;
forecast and express keys also include `update_flag`. Both original and updated
versions can coexist **when their keys differ**. A later value with the same key
replaces the prior value; `fina_indicator` has no `update_flag` in its key.
Downstream point-in-time joins must select the version available as of the research
date and must not backfill later revisions into earlier dates.

Stores created before `update_flag` became part of the financial primary keys may
have retained only one version of older revised reports. Re-querying a bounded
announcement interval can recover only versions the provider still returns.
Neither the rolling window nor a full re-download reconstructs overwritten
same-key vintages or proves when a version was first observable.

This optional benchmark makes **live provider requests**; it is not an offline
preflight. Run only with explicit authorization:

```bash
python scripts/experiments/tushare_batch_probe.py \
  --start-date 20260708 --end-date 20260709 \
  --finance-period 20260331 --finance-endpoint cashflow_vip
```

## Lifecycle Residual Triage And Universe Overlay

`security-lifecycle-triage` consumes one immutable blocked lifecycle scan and publishes
diagnostic candidate groups. A triage label such as `LIKELY_FORMAL_LISTING_SUSPENSION` is not
authoritative evidence and cannot make the lifecycle preflight pass. The offline scanner remains
the sole classifier; official exchange or issuer evidence must be frozen separately before it can
change lifecycle state.

New universe builds expose a precedence-ordered lifecycle overlay:

```text
TERMINAL > LISTING_SUSPENSION > ORDINARY_SUSPENSION > ACTIVE
```

`suspend_d` contributes only explicit untimed full-day `S` snapshots to ordinary suspension.
The versioned lifecycle evidence catalog contributes formal listing-suspension intervals.
`stock_basic.delist_date` starts terminal state on that date under the existing project contract.
Formal listing suspension remains inside the known listed lifecycle (`is_listed=true`) but is not
tradable and is excluded from the model universe. It is not terminal state.

Run residual triage without modifying source data:

```bash
ashare-quant --config config/default.yaml data security-lifecycle-triage \
  --processed-root "$RESEARCH_PROCESSED" \
  --reports-root "$RESEARCH_REPORTS" \
  --lifecycle-scan-manifest "$LIFECYCLE_SCAN_MANIFEST"
```

When a corrected lifecycle overlay changes `universe_daily`, the old universe-dependent research
lineage is not current governed evidence. The dependency chain is:

```text
universe_daily
  -> features_daily + labels_forward
  -> diagnostics
  -> governed feature-set provenance
  -> walk-forward plan
  -> horizon plan
  -> executable walk-forward evidence
```

All prior artifacts remain immutable historical evidence. Rebuild into a new isolated processed
and reports root; never rewrite the old lineage or alter hashes to force compatibility.
### Typed runtime evidence

`security-lifecycle-catalog-compile` converts only `VERIFIED` official-index rows into an
immutable, explicitly `partial` runtime catalog. Ordinary suspension and formal listing
suspension remain distinct. Terminal metadata continues to come from `stock_basic.delist_date`,
and code transitions remain in the separate identity-transition artifact. A partial catalog
does not imply full-market lifecycle PASS.

Compilation requires the governed research range and raw `trade_cal`, and should bind the selected
identity-transition artifact:

```bash
ashare-quant --config config/default.yaml data \
  --storage-root /path/to/frozen/datasets \
  security-lifecycle-catalog-compile \
  --official-index /path/to/official-index \
  --base-lifecycle-evidence /path/to/v3.json \
  --identity-transition-artifact /path/to/transitions \
  --catalog-version security_lifecycle_events_<explicit-version> \
  --start-date 20100101 --end-date 20260710 \
  --reports-root /path/to/new/reports
```

Real stock-level evidence files and official packages are intentionally local and ignored by
Git. A fresh checkout must receive explicit base-catalog, official-index, and transition-artifact
paths. Missing files fail closed; an empty catalog is not treated as complete evidence.

### Coherent research snapshots

Snapshot schema v2 captures enabled dependencies while holding the same configured production
writer lock (`paths.runs/.production.lock`). It compares the complete source inventory before
and after copying, records a generation proof, then independently validates copied bytes. A
research-only lock cannot establish source consistency.

### Open-ended raw reads

A missing start bound means all stored history through the end date; a missing
end bound means all stored partitions from the start date onward. Partition
selection is pruned by month and row selection still honors the exact inclusive
date. In particular, financial feature builds must retain earlier-month filings.
OCF/profit uses an announcement-event timeline within each report period, selecting
the latest independently available income and cash-flow version at each event.
Repairs to historical derived features require a new isolated derived snapshot;
this implementation does not rewrite existing feature partitions or retrain models.
