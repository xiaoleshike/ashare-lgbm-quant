# Production Governance Runbook

## System Overview

```text
Data
  |
Features
  |
Production Pipeline
  |
Prediction
  |
Paper Trading
  |
Monitoring
  |
Research Agent
  |
Promotion Governance
```

All commands must run from the repository root with the production virtual environment and the
same configuration used to build current artifacts. Governance commands are read-only with respect
to models, registries, trading state, and production reports. They publish audit snapshots under
`reports/governance/`.

## Daily Operation

After the configured market-data-ready time:

```bash
ashare-quant --config config/default.yaml pipeline production
```

An explicit replay uses:

```bash
ashare-quant --config config/default.yaml pipeline production --as-of YYYYMMDD
```

Expected output is a successful run manifest under `runs/` and
`reports/YYYYMMDD/production_summary.json`. A legal non-trading-day skip is not a production
publication.

Run monitoring after the production artifacts exist:

```bash
ashare-quant --config config/default.yaml monitor run --as-of YYYYMMDD
```

Generate the read-only research report:

```bash
ashare-quant --config config/default.yaml research-agent generate --as-of YYYYMMDD
```

Check the whole system:

```bash
ashare-quant --config config/default.yaml governance status
ashare-quant --config config/default.yaml governance validate-production
```

`validate-production` returns nonzero on `FAIL`. `WARNING` means the current publication remains
usable but requires operator review, such as missing optional monitoring history or a legacy
Champion without assignment history.

## Backup and Retention

Back up critical paths daily after the production run and after every governance state transition:

```text
models/registry.json
models/registry_versions/
models/champion_history/
models/promotion_requests/
models/rollback_requests/
models/challengers/ and all registered model artifact directories
runs/
reports/*/production_summary.json
reports/model_monitor/
reports/performance_observation/
reports/governance/
paper_trading/
```

Keep at least one off-host copy and retain every registry version, Champion assignment, approval,
apply, and rollback event indefinitely. Raw caches and temporary staging directories are optional;
do not back up incomplete `.*` staging directories as valid artifacts.

Restore in this order:

1. Model artifacts.
2. `registry_versions/`, `champion_history/`, promotion and rollback requests.
3. A validated `registry.json` version.
4. Production run manifests and reports.
5. Performance observations, monitoring, and Paper Trading ledgers.
6. Run `governance validate-recovery`, then `governance validate-production`.

## Safety Rules

Never manually edit `registry.json`, overwrite a model artifact, modify a historical observation,
modify an approval/promotion event, delete Champion history, or use frozen evaluation artifacts as
prospective production evidence. Do not copy a partially published directory that lacks its final
manifest.

See [model_lifecycle.md](model_lifecycle.md), [incident_response.md](incident_response.md), and
[recovery_manual.md](recovery_manual.md) for governed transitions and recovery.

For an adjustment revision on today's as-yet unpublished close, follow
[the single-close preflight](features.md#one-unpublished-close). Preserve the
installed versions, pointer, required marker and dated receipts alongside the
feature manifests. Do not advance a historical signal into the next Paper
session or run a second writer alongside the scheduler.

## Mature observation stage and current drift

The production CLI now injects `performance_observation` between shadow prediction
and monitoring, under the existing outer production writer lock. The stage reads
only successfully published historical shadow bundles whose signals can have
matured by the observation cutoff. Today's uncommitted shadow bundle is excluded.
It never trains, promotes, changes a feature set, or writes canonical labels.

### Historical Shadow Publication Lineage

A frozen shadow bundle retains its recorded `production_run_id` when a later
production rerun replaces the date-level `production_summary.json`. If the IDs
agree, observation uses the unchanged current production publication validator.
A missing, malformed or invalid current summary is not permission to bypass that
validator. Only a structurally valid summary with the expected artifact identity,
matching signal date and a non-empty different run ID selects the narrow
historical source path. This branch independently validates the original run
recorded by the frozen shadow bundle; the rerun named by the current summary is
not the source. This routing check does not establish that the rerun passed full
current production publication validation. That separation is intentional.

That path resolves exactly one run manifest under the configured runs root using
a safe explicit identifier, never a latest-run guess or arbitrary glob. It checks
the run schema, `production_daily` type, signal date, run and shadow identities,
successful run state, and exactly one successful `shadow_prediction` stage with
a successful result of the same name. The original result must independently pin
the exact frozen `manifest.json` and `predictions.parquet` physical hashes and
list their artifact paths. Logical hashes, prospective access policy and row
lineage are still checked. Rehashing modified child files and their manifest
does not replace the original publication pins. Ambiguous paths, duplicate runs,
failed stages and missing evidence remain failures.

Historical retrained and qualification sidecars require their **own two-file
publication hash bindings** in that original stage. The base bundle's bindings
cannot authorize a sidecar. Sidecar checks additionally bind the production
shadow, model/training/validation lineage, referenced validation manifest and its
children, and qualification isolation where applicable. Current producers usually
record only the base pair in that stage; an unpinned historical sidecar therefore
blocks observation explicitly. This resolver does not infer another authorization
source or silently omit that sidecar. The current-ID sidecar path is unchanged.

The resolver is read-only. It does not rewrite summaries, run records, shadow
bundles or historical observations, and it does not authorize shadow regeneration
or a new production/observation run.

Automatic observation uses contract v2. Each immutable dated observation contains
`sources/` with the exact bounded calendar, prices, adjustment factors, limits,
Universe and derived labels consumed by that batch. Existing v1 batches remain
readable and cannot be upgraded in place. Source bytes and logical hashes are
validated on read. Pending mature prediction keys are independent of outcomes;
missing returns retain their unavailable reasons. Missing source datasets or
missing signal-Universe rows block publication rather than drop prediction keys.

Before automatic label generation, each selected security must have an unambiguous
Universe row on its signal, entry and ordinary exit sessions. These dates come
from the governed calendar for that horizon, not the first and last dates in
the partition. Both `in_base_universe` and `is_suspended` must be known flags.
An explicit exclusion is valid evidence; an absent row is not. This check does
not require a quote on every session, fill missing returns, or change label
tradability rules. An unused intermediate date does not block this batch.

On `UNIVERSE_COVERAGE`, inspect the reported role, date, sample security and
affected key count. Check the actual partition rows against the frozen prediction
keys, including other horizons using the date. Do not skip keys or rerun a full
historical production day to repair a partition. Obtain separate authorization
for any input repair. A failed batch publishes nothing; a retry must recheck all
required keys. The v2 reader repeats the check against its own frozen Universe
using calendar-derived dates, so changes to live inputs cannot repair a sealed
batch. Investigate any incompatible historical batch without rewriting it.

### Shadow publication timing and historical isolation

Universe coverage does not establish when a prediction was available.
`shadow_timing_v1` classifies a complete signal/model/horizon population,
independently of security returns and label availability. The deadline is **09:30
Asia/Shanghai on the next exchange session** (the verified entry date), not
midnight, the next weekday, label maturity or the observation job's start time.

| Classification | Evidence | Prospective use |
| --- | --- | --- |
| `ON_TIME` | Original publication confirmed strictly before the deadline | Eligible; maturity and label checks still apply |
| `LATE` | Confirmed at or after the deadline, including exactly 09:30 | Retrospective diagnostics only |
| `UNVERIFIED` | Insufficient publication or session evidence | No credit; investigate separately |

A Friday job completed on Saturday, or before the next session opens after
a holiday, can qualify. A powered-off host can lead to an on-time catch-up or
a late first publication. A subsequent rerun cannot move the original timestamp.
This is an availability check, not proof that an order could have been filled.

For the base bundle use the original successful production run's
`shadow_prediction` stage end (a conservative upper bound), not the Champion
`generated_at`, the Shadow generation start, file mtime or a replacement
summary. Check the execution clock, stage chronology, run identity, both
publication hashes and the matching closed-loop receipt where present.
Retrained and qualification sidecars instead need their own post-publication
`reports/shadow_publications/<signal_date>/<shadow_run_id>.json` bound to
both files. A retry cannot issue a missing receipt. Publication lineage checks
above remain mandatory. Contradictory evidence blocks consumption; a missing
time witness on an otherwise readable legacy batch never implies it was on time.

The original observations, keys, unavailable reasons and backlog accounting
remain intact. Do not edit or republish an old date. New observation manifests
seal the batch's `shadow_timing` records; cumulative `metrics.json` seals the
history projection and the observation manifest binds its `timing_hash`.
New manual v1 batches include the bounded session sequence under the existing
calendar hash. Without that sequence legacy v1 rows cannot prove the cutoff.
The v2 reader uses its own frozen session evidence. The formal monitor derives
the classification again from sources, including pre-contract history. Its
manifest reports `shadow_timing.counts`, `available`, individual group records,
and raw versus `prospective_observations` and `prospective_available` row counts.
For incident review reconcile all three counts to the raw total, then compare
each record's source, deadline and publication time; never filter by returns.

Only eligible observations feed cumulative and monitoring performance metrics.
Retraining and operational qualification check the relevant sidecar timing;
screening needs an eligible matching H5 source. Retraining triggers and promotion
require timing-backed performance evidence, not a legacy aggregate or a global
session count. Existing historical reports are not restated, and a successful
old publication does not establish prospective eligibility. Missing evidence
requires separate review, not replay to manufacture an earlier timestamp.

### Observation coverage and monitoring

Formal performance monitoring accepts v1 and v2 together, ordered by observation
date through the requested cutoff. For v2 it verifies the sealed source inventory,
reconciles coverage and label keys, and repeats the maturity and label join using
the batch's frozen calendar and labels, not current market data or live labels.
A zero-row v2 batch seals only empty labels. It contributes a source identity,
not a return. Unknown schemas or lineage contracts block consumption.

New batches of either version declare `lineage_contract=model_signal_lineage_v1`.
Role, origin, features, component models, fusion and retraining/qualification
identities must agree for a model. Its `signals` map binds each signal date to the
production and Shadow runs, source key/file hash, prediction and Universe hashes,
native horizon and full prediction projection. Different dates can have different
eligible securities. The producer verifies the entire daily prediction key set
before selecting mature horizons; later horizons must match that same population.
Older flat records retain their per-batch Universe check and shared signal IDs are
cross-checked on overlap. They are not rewritten or credited with new evidence.
In performance metrics, `universe_hash` retains a single shared hash or, for
multiple pools, hashes the distinct `(signal_date, universe_hash)` records sorted
by date, including observations with unavailable labels.

Scheduled observations process up to eight pending signal dates in chronological
order. A separately authorized [immutable supplement](shadow_publication_qualification.md#completing-a-frozen-backlog)
can complete the pinned backlog for a published cutoff. The old monitor retains
its original population. Check the supplement and [ordinary evaluation](retraining_trigger.md#ordinary-observation-evaluation)
for the completed population. The coverage record reconciles total mature keys, previously observed keys,
new rows and remaining backlog. A failed observation stage blocks that invocation's
monitoring and retraining evaluation. Backlog permits coverage monitoring but blocks
retraining evaluation until catch-up completes. Empty performance tables explicitly
report `INSUFFICIENT_OBSERVATIONS`; they are not evidence of model health.
The standalone legacy `monitor observe` command continues to consume existing
labels; automatic label generation is wired through the locked production path.

For incident triage inspect each of `performance_observation`, `monitoring` and
`retraining_evaluation` in the exact production run manifest. Check
`result.status`, `result.metrics.component_status`, the recorded reason and
observation coverage. An outer successful Champion run can contain degraded
components. A blocked evaluation is not a decision against retraining. Verify
the failed dates and pending keys read-only before requesting a separate
authorization for any production catch-up.

Current production drift freezes a model/feature-specific deployment reference in
`reports/current_drift/references/` and immutable daily measurement samples in
`reports/current_drift/measurements/`. This baseline is the first measured deployment
session, not the original training distribution. Its first comparison is `WARMUP`;
subsequent daily PSI/KS use that frozen reference and the registered feature list.
The feature samples cover the frozen prediction keys, without label access.
Historical diagnostics remain historical: stale references do not produce current
threshold measurements. Missing/invalid measurement inputs fail the monitoring
stage instead of falling back to an old PSI value.

### Reading auxiliary drift diagnostics

For current drift only, inspect `model_monitor/<date>/monitor_summary.json`
(`drift_context`), also summarized in `monitor_report.md`. Its digest is bound
into the monitor manifest. This is **not** a replacement alert, health metric,
retraining input or suppression rule. A historical supplement never seeds the pool.

- Take the most recent 20 eligible **prior** sessions among 30 actual exchange
  sessions (require an unbroken calendar). Use only successful production
  publications and sealed monitor receipts before the next exchange open
  (09:30 Shanghai), with the same model, ordered features and fixed reference.
  Check the dated prediction keys, source hashes and measurement bytes.
  Inspect `history`, `excluded` and `sessions`; a missing report or incompatible
  scope is not a quiet observation. Insufficient history is `WARMUP`; calendar
  gaps and invalid evidence disable the auxiliary conclusion, not fixed alerts.
- For continuous features fit the same bins to the prior pooled stock-session
  observations only. Compare today's PSI, KS and missingness to that pool.
  For interpretation apply the configured severity boundaries per feature:
  three consecutive fixed critical days imply `PERSISTENT_FIXED_DRIFT`
  (possibly already absorbed by the rolling pool). Two fixed normal days then
  a critical reading against both references imply `POSSIBLE_SHORT_SHOCK`.
  Neither proves cause or recovery. A missing recent session or undefined KS
  gives `INDETERMINATE`. Review the fixed and rolling levels separately.
- For `cs_rank_positive_ret_ratio_*d` do not interpret binned PSI as a change
  in the underlying return ratio. Verify average percentile ranks within each
  frozen sample. Report ordered tie counts, largest group, missing mass and
  probability of equal ranks in two independent draws. Compare tie distributions
  using the integral of absolute quantile differences at their block midpoints
  (rank minus 1/(2n)), without bins, jitter or smoothing. This distance is in
  percentile units; compare its median to prior sessions with the historical
  pair median, not a PSI threshold. Identical tie profiles can mask different
  underlying values. No inference of direction or exact positive-day counts.

These changes take effect on a subsequent authorized production invocation. Source
implementation and fixture acceptance do not certify old Paper accounts, rewrite
historical features, backfill all observations, or authorize model selection using
prospective observations. Any historical repair must retain its parent artifacts
and use separately identified derived outputs.
