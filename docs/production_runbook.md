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

### Isolated historical label comparison

`historical_label_comparison_v1` is a retrospective research product, not an
observation repair or a second source of training data. It is never called by the
scheduler. It does not change the production label policy. Use only with separate
authorization for the exact mature cohort, outside the production writer window.

1. Inspect `monitor historical-label-compare --help`. Supply the original config,
   `--as-of` (maturity cutoff), `--run-id` and `--receipt-sha256` of the sealed
   production closed loop, `--observation-manifest-sha256` of the primary frozen
   observation batch, and `--release-version` (logical digest, not file hash)
   from that receipt's successful features build. No automatic release selection.
2. V1 supports one H60 signal cohort ending exactly on the cutoff, no backlog,
   62 verified sessions, original quoted-reference policy, and an ordinary
   single-session feature build using a release effective by the cutoff through
   the prior session. A same-close emergency permit is not a label authorization.
   Empty, mixed or incompatible batches cannot produce a comparison.
3. Under the configured production snapshot lock, revalidate the production
   publication, screening qualifications and original observation including its
   frozen source replay. Verify all prior release sessions against its parent
   and the cutoff cross-section against the receipt. A missing or revised
   cutoff input blocks capture; never substitute new raw history. Check original
   factor and quoted-price identities for the entire frozen observation scope.
4. The original and alternative chains use the same dates, securities, benchmark,
   prices, tradability and exclusion precedence. Apply whole verified histories
   and check all quote links. Rebuild and rerank the **entire frozen signal
   population** before projection; this need not include every listed security.
   Only adjustment conflicts may become available. Existing valid values and
   ranks can also change. Inspect the full difference, not just recovered keys.
5. Pass the exact returned `--artifact` and `--manifest-sha256` to
   `monitor historical-label-validate`. Validation reloads the pinned observation,
   receipt, configuration and version, uses the frozen cutoff quotes without live
   raw or active pointer reads, and reproduces every table and the summary. V1
   requires the same producer fingerprint. Retain the producer sources; future
   compatibility requires explicit review and equivalent reconstruction.

The immutable output is under `reports/research_historical_labels/`. Count
`cross_section.parquet` by security; use `prediction_links.parquet` for model
counts. The latter retains original observation IDs, **not** new observations.
`cutoff_quotes.parquet` freezes the independently verified final session.
The staged manifest binds these tables, `summary.json`, original source pins and
implementation. Never append candidate rows to the original observations or
substitute these labels in monitoring, training, trading or promotion. Later
knowledge of a revision does not establish it was available on the signal date.

### Independent observation label revision permission

`observation_label_revision_authorization_v1` grants **only** permission for
an isolated comparison of one **newly mature** cohort. It is not a live label
source. The scheduler, historical H60 comparison, production observation,
monitoring, screening, retraining, qualification and trading readers do not
consume these grants. No approval is inferred from a feature release, a
same-close emergency permit, a change in label coverage or a past comparison.

The issue window is after successful daily publication and closed-loop sealing
on the Shanghai maturity date, before local midnight. The observer runs before
the seal exists; never invoke this check from that stage. No date override.

1. With separate operator permission, inspect
   `monitor label-revision-authorization --help`. Provide `--as-of`,
   `--horizon` (one of 5, 10, 20, 60), `--run-id`, `--receipt-sha256`,
   `--observation-manifest-sha256` and `--release-version` from the same
   sealed publication and its primary observation. Without `--decision`
   this is read-only: review the scope, preview SHA256 and blank template.
   A preview is not a grant.
2. Require a successful feature build and observation, not merely exit 0.
   Replay the frozen batch and timing. Reject backlog, absent or mixed target
   cohorts, non-current exits, late, unverified or restricted Shadow signals
   in the selected cohort. Bind the whole cohort across models; never cherry-pick
   securities with missing outcomes. Preserve the original raw factors.
3. Require a regular release effective by maturity. The frozen observation
   calendar must overlap its last covered session. Reconstruct the original
   full-market chain, patch coverage and all subsequent open sessions including
   the cutoff. Check original security codes, mapping, reference prices, factor
   keys and values, probe anchors and the feature history digest. A missing tail
   day, incompatible configuration, expired window, emergency use or run conflict
   blocks issuance. No automatic fallback or re-query.
4. Only a separate human decision may populate the exact template fields
   `preview_sha256`, `decision` (`AUTHORIZE_ISOLATED_LABEL_COMPARISON`),
   `reviewed_by` and `review_reason`. After approval repeat the same command
   with `--decision` pointing to that JSON. The writer rechecks the inputs
   under the configured production lock. Exactly one immutable grant is allowed
   per maturity date and horizon; identical retries reuse it. An operator record
   is an attestation, not a cryptographic signature. Retain the returned path
   and manifest hash independently.
5. Run `monitor label-revision-authorization-validate` with that exact
   `--artifact` and `--manifest-sha256`. The isolated subtree under
   `reports/research_observation_label_authorizations` contains only the
   scope, decision, frozen tail quotes and manifest. Verification requires the
   pinned producer, original publication, observation, release, mapping and
   config. It uses neither live raw partitions nor the active release pointer.
   A producer change requires explicit compatibility review.

### Authorized dual-track comparison (manual, isolated)

Archive validation can pass after expiry. Only a separate, approved operator
run may generate a comparison. The CLI calls `require_authorization` under the
shared production snapshot lock **on the maturity day in Shanghai**, including
on retries. A preview, successful feature release or retrospective H60 result
cannot substitute for the exact grant. Do not issue or consume a grant for a
failed run, an unsealed day or a prior maturity date. Do not rerun selection
or Paper to obtain a grant.

Supply the same six independent values used in the preview, plus the exact
authorization path and its externally recorded manifest SHA256. Do not select
an authorization by scanning directories. In the following example the shell
variables are required inputs, not defaults:

```bash
.venv/bin/ashare-quant --config config/default.yaml monitor label-revision-compare \
  --as-of "${DAY:?}" --horizon "${HORIZON:?}" --run-id "${RUN_ID:?}" \
  --receipt-sha256 "${RECEIPT_SHA:?}" --observation-manifest-sha256 "${OBS_SHA:?}" \
  --release-version "${VERSION:?}" --authorization "${GRANT:?}" \
  --authorization-manifest-sha256 "${GRANT_SHA:?}"
```

Record the returned `artifact` and `manifest_sha256` independently. Validate
that exact output, even after expiry, without issuing another permission:

```bash
.venv/bin/ashare-quant --config config/default.yaml monitor label-revision-compare-validate \
  --artifact "${COMPARISON:?}" --manifest-sha256 "${COMPARISON_SHA:?}"
```

The `observation_label_comparison_v1` artifact lives only under
`paths.reports/research_observation_label_comparisons`. Both commands replay
the sealed publication, observation, grant, versioned factor parent, patch
and frozen tail. Neither reads current raw quotes or an active release pointer.
Missing or incompatible parents, code, configuration or hashes block replay.
There is no fallback to a different session, horizon or factor version.

- `cross_section.parquet` retains both statuses, prices, returns, percentiles
  and quantiles for the full eligible **frozen** signal population. It is
  not the entire exchange. Rank before projection, including unpredicted rows.
- `prediction_links.parquet` links each original prediction key to one security
  within that single date and horizon. Reconcile model counts and identities.
  Only `adjustment_chain_conflict` may become available; other exclusions and
  their nulls stay visible. Original dates, benchmark for previously available
  rows and the original frozen labels must replay exactly.
- `summary.json` separates recovered securities from recovered model keys.
  `changed_previously_available` counts changes among originally available
  predicted securities, once per security. The corresponding full-section
  counts include unpredicted securities. A rank change need not imply a
  return change. Review both, including changes to existing finite labels.

This is not a production observation or a replacement for an existing label.
The scheduler, ordinary observation readers and downstream consumers do not
load this directory. Even successful validation grants no training, promotion,
trading, historical recovery or production switch. Review actual paired results
before proposing any separate reader policy and prospective effective date.
