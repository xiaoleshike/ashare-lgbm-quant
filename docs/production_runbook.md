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

At most eight pending signal dates are processed per invocation in chronological
order. The coverage record reconciles total mature keys, previously observed keys,
new rows and remaining backlog. A failed observation stage blocks that invocation's
monitoring and retraining evaluation. Backlog permits coverage monitoring but blocks
retraining evaluation until catch-up completes. Empty performance tables explicitly
report `INSUFFICIENT_OBSERVATIONS`; they are not evidence of model health.
The standalone legacy `monitor observe` command continues to consume existing
labels; automatic label generation is wired through the locked production path.

Current production drift freezes a model/feature-specific deployment reference in
`reports/current_drift/references/` and immutable daily measurement samples in
`reports/current_drift/measurements/`. This baseline is the first measured deployment
session, not the original training distribution. Its first comparison is `WARMUP`;
subsequent daily PSI/KS use that frozen reference and the registered feature list.
The feature samples cover the frozen prediction keys, without label access.
Historical diagnostics remain historical: stale references do not produce current
threshold measurements. Missing/invalid measurement inputs fail the monitoring
stage instead of falling back to an old PSI value.

These changes take effect on a subsequent authorized production invocation. Source
implementation and fixture acceptance do not certify old Paper accounts, rewrite
historical features, backfill all observations, or authorize model selection using
prospective observations. Any historical repair must retain its parent artifacts
and use separately identified derived outputs.
