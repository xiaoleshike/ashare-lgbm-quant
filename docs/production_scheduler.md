# Production Scheduler

## Prerequisites

The scheduler uses systemd, the repository virtual environment, the existing
production lock, and the local `trade_cal`. The service user must not be root and
must be able to write `data/`, `reports/`, and `runs/`.

Create the private environment file without committing it:

```bash
cp deploy/systemd/ashare-quant.env.example deploy/systemd/ashare-quant.env
chmod 600 deploy/systemd/ashare-quant.env
vim deploy/systemd/ashare-quant.env
```

Set `TUSHARE_TOKEN` in that file. Never place the token in a unit or command line.

## Install

Review rendered units without modifying the host:

```bash
scripts/install_production_timer.sh \
  --project-dir "$PWD" \
  --user "$USER" \
  --venv "$PWD/.venv" \
  --env-file "$PWD/deploy/systemd/ashare-quant.env" \
  --dry-run
```

Install both timers:

```bash
sudo scripts/install_production_timer.sh \
  --project-dir "$PWD" \
  --user "$USER" \
  --venv "$PWD/.venv" \
  --env-file "$PWD/deploy/systemd/ashare-quant.env"
```

The production timer runs Monday through Friday at 19:30 Asia/Shanghai. The CLI
uses `trade_cal`, requires the configured 18:30 data-ready threshold, skips
non-trading days, and does not repeat an already valid publication. The full-data
timer runs Wednesday and Sunday at 12:00 and resolves its end date from
`trade_cal`; it performs all-dataset update, snapshot refresh, and gap repair.

The production command attempts the closed loop after its hard Champion path:
Shadow Prediction, performance observation, Monitoring, retraining evaluation,
Research Agent and a dated Governance snapshot. Optional components can fail
even when the daily command succeeds. Weekly operations should run `governance validate-production` and
`governance validate-recovery`; no timer may approve, apply, or roll back a model.

The separate [Shadow observation admission rules](shadow_publication_qualification.md#scheduled-consumption-safeguards-m542-c51)
use three approved review pins in `config/default.yaml`. Omitting the list disables
scheduled admission. An explicit rerun still lacks timer authority.
With approved pins enabled, check the observation coverage and timing
receipt, monitoring status and retraining restriction separately: an empty
backlog does not make observation-only history eligible for retraining.
When restricted evidence blocks requests, inspect the [ordinary evaluation](retraining_trigger.md#ordinary-observation-evaluation)
and its separate session counts. The read-only result has no training authority.

## Read-only schedule reconciliation

Before considering any recovery, run from the project directory with an explicit
inclusive local date range (example):

```bash
.venv/bin/ashare-quant --config config/default.yaml pipeline audit-schedule \
  --start-date 20260819 --end-date 20260828
```

This is an on-demand inspection, **not** a timer, an automatic backfill, or
permission to replay a date. JSON goes to stdout. Exit 0 means no findings
in the checked scope, 1 means findings (including malformed invocations), 2
means invalid inputs or no coherent snapshot, and 3 means a busy writer.
The audit opens the existing configured `paths.runs/.production.lock` read-only
with nonblocking shared flock. It does not create the file or change its owner
metadata. Avoid writer windows: the shared lock blocks writer admission.
Only eligible scheduled production retries a busy lock as described below;
other writers still fail fast.
Run and scheduler records are read from the same directory as the CLI writer
(the `runs` sibling of the Paper root). Scheduler inventory is compared before
and after inspection because invocation receipts can change outside the lock.

Read the three groups independently:

1. `schedule_status`: the configured exchange must have one explicit
   `trade_cal` row per day. Only 0 proves a closure. Missing, duplicate or
   invalid flags are `CALENDAR_UNVERIFIED`, never holidays. Automatic production
   fails on such a gap; weekly maintenance cannot roll backward across one.
   Explicit dates still go through their original session resolver.
   The detector uses the repository Asia/Shanghai timer templates, not host
   configuration or weekdays as evidence of a session. Production is due by
   19:33 on open days (19:30 plus the timer's three-minute delay allowance),
   **not** at the data-ready threshold. `NOT_DUE` is not a completed run.
   `full_update_status` uses Wed/Sun 12:03 separately, even on closed days.
2. `timer_invocations`, `manual_invocations` and `full_update_invocations`
   retain attempts, trigger day and resolved session. An automatic invocation
   must be in its own local timer slot. Dry runs do not count.
   `Persistent=true` can trigger a service on startup; it does not establish
   that each missed session ran. A later explicit manual success appears on its
   target session **without** cancelling `MISSING_INVOCATION`, a failure or a
   `CALENDAR_DISAGREEMENT`. The scan includes later trigger folders through
   today for this reason. Systemd source labels do not distinguish a manual
   service start from the timer. No invocation record does not prove the host
   was off. A historical skip conflicting with today's calendar does not prove
   which calendar was present at trigger time. `STALE_RUNNING` means no terminal
   record past the unit timeout (3h/12h), not proof a process is still alive.
3. `publication_status`: a successful invocation must link to the actual
   successful run. The publication is checked separately by its own summary
   run ID, never by mtime. Multiple successful runs remain a finding.
   `PUBLISHED_COMPLETE` covers the bound hard reports and declared stage
   outcomes, **not** downstream economic or model readiness. Inspect
   `components` for warnings, failed stages or observation backlog
   (`PUBLISHED_DEGRADED`). The audit does not recursively revalidate all
   optional outputs. Old structural-only publications without a closed loop
   are `LEGACY_UNVERIFIED`, not hash-verified. `issues` preserves concurrent
   problems even if a later attempt succeeded.

## Protecting an existing publication

The scheduler checks before each real attempt. The production pipeline checks
again **under the production writer lock before data update**, including direct
calls. Audit run/attempt records may still be created. Automatic idempotent
skip is permitted only for an existing valid publication when configured.
An explicit date or disabling the skip option is not overwrite permission
(`PUBLICATION_PROTECTED`). Partial dated evidence or a missing tree after
a successful non-dry production run blocks reuse (`PUBLICATION_INCOMPLETE`).

Once a run declares a closed loop, its immutable run-specific receipt,
projection, canonical content ID, final run reference and dated hard report
paths and SHA256 must agree. These include prediction summary, candidate,
research, production summary and, where declared, observation and Paper
reports. A `PUBLICATION_INTEGRITY_CONFLICT` blocks consumers of that publication
even if a historical process exited successfully. Inspect `differences` for
relative paths and expected/actual digests. Do not reseal changed files, use
the latest predictions, rerun Paper, or silently drop a date from observation.
Locate matching original bytes in independent backups and request a separate
review before any restoration or isolation. Manual recovery cannot confer
prospective status on late Shadow predictions.

### Standalone commands and the running owner

Independent prediction, candidate, report, explanation, decision, production
observation, Paper, monitoring and research-agent writers use the production
lock, including when the CLI selects an alternate reports root. Changing an
output path cannot change the configured lock. An uncommitted standalone draft
is not a production publication. Do not use the dated production tree for
experiments: even a partial draft blocks a new production run for that date.
A failed production attempt with a completed report stage remains evidence of a
write even if its daily directory was subsequently moved.

During production only the current locked owner, date, run and stage can use
the in-flight generation. Paper accepts the temporary summary only from its
own running pipeline. A supplied path is not ownership. Independent Paper
signal loading and monitoring check the original publication before reading
it. Neither a valid existing seal nor a failed or missing binding permits
independent rewriting of sealed reports. The candidate stage now publishes a
separate `candidates_summary.json` instead of overwriting the prediction
`summary.json`. Candidate inventory version 2 seals that copy and the
`candidate.csv` alias in addition to the original two files. Earlier receipts
remain bound only to their recorded inventory.

### Register a historical publication conflict

This is a factual register, **not recovery**. First obtain the original successful
run ID and the independently checked SHA256 of its run-specific
`closed_loop/<run_id>/manifest.json` (not the daily projection). For example,
from the repository root, for the 2026-08-28 incident:

```bash
set -euo pipefail
record=$(.venv/bin/ashare-quant --config config/default.yaml pipeline publication-incident \
  --as-of 20260828 --run-id 20260828T113052369238Z_3e61a1b1 \
  --receipt-sha256 b544a17742fc7658d4912f3794826c204c023714c2e5024d40176474b606f202)
artifact=$(printf '%s' "$record" | .venv/bin/python -c 'import json, sys; print(json.load(sys.stdin)["artifact"])')
.venv/bin/ashare-quant --config config/default.yaml pipeline publication-incident-validate \
  --artifact "$artifact"
```

Both commands take the same nonblocking shared lock as schedule reconciliation.
Busy writer: exit 3. Missing or invalid evidence: exit 2. The original summary,
run, receipt, closed-loop ID and projection must agree. The registration path
accepts **only** hard file discrepancies after those checks, not a missing
anchor, an unsealed run, an optional-only issue or a clean publication.

The only new output is an immutable directory under
`paths.reports/production_publication_incidents/`. Its manifest binds the
implementation, anchor and incident hash. `incident.json` distinguishes
components with mismatched/missing bindings from components whose recorded
files still match. This is file integrity only, not downstream eligibility.
`bindings.json` lists every pinned path and both SHA256s (null if missing).
`overlap.json` lists other production runs whose successful stages named a
changed path, even if the run later failed. An overlap is **not** proof of
writer attribution or of the bytes those stages produced. The old unpinned
candidate alias is diagnostic only.

Validation checks the exact child inventory and reconstructs the evidence
against the current files. Identical registrations reuse a verified ID; changed
evidence invalidates the current comparison and needs separate investigation.
Never replace an old registration. A successful registration or validation does
not authorize restoration, replay, Shadow qualification or date exclusion;
normal production and consumer gates do not consult the register for exceptions.

### Independent Shadow evidence

The [Shadow publication qualification contract](shadow_publication_qualification.md)
can evaluate one complete original six-model bundle against one pinned incident.
It is an offline, separate review workflow. Neither proposal nor review repairs
the publication, enables a backfill, or changes the scheduler or observation gate.
For a separately authorized observation-only recovery use the
[pinned preview and one-batch append](shadow_publication_qualification.md#observation-admission-m542-c4).
Do not rerun historical production or activate scheduled pins as a side effect.

## Operations

Manual production execution:

```bash
ashare-quant --config config/default.yaml pipeline production
ashare-quant --config config/default.yaml pipeline production --as-of 20260724
```

Manual full-data maintenance:

```bash
ashare-quant --config config/default.yaml pipeline full-update
```

Inspect timer and report state:

```bash
scripts/production_status.sh "$PWD"
systemctl list-timers --all ashare-quant-production.timer ashare-quant-full-update.timer
journalctl -u ashare-quant-production.service -n 100 --no-pager
```

A successful report requires `reports/YYYYMMDD/production_summary.json`, a
matching successful run manifest, and every referenced artifact. A zero process
exit without these checks is treated as failure. A non-trading day, pre-readiness
trigger, or already completed date is a legal skip with exit code zero.

Tushare requests already use bounded exponential retry. Scheduler-level retries
therefore default to one pipeline attempt to avoid nested retry storms. If request
retry is deliberately reduced, `production.scheduler.max_pipeline_attempts` can
be raised to at most three; only timeout, connection, rate-limit, and temporary
service failures are retried. Readiness, schema, provenance, and model failures
are never retried.

Lock contention **before the first run starts** has a separate admission budget.
Only automatic weekday production from `systemd_timer` at or after 19:30 local
time with a systemd invocation ID waits for the shared writer lock. It polls
every 30 seconds for at most one hour within the three-hour service timeout.
The original scheduler receipt retains the trigger time and service ID;
`lock_wait` records the retry count, interval and last conflict. Waiting does
not create production runs or consume pipeline attempts.

Each retry rechecks the local day, trading calendar and publication. A complete
publication follows the normal skip policy; incomplete publication, a changed
session or crossing midnight stops the invocation. Exhausted contention exits
with code 3. Never remove the lock or replay a partially executed run. Manual,
explicit-date, dry-run and weekly full-update invocations do not get this
wait, nor do lock errors after admission.

For recovery, first reconcile the exact date, invocation, run and failed stage.
Do not start the service to backfill history: it resolves the current local
date. Repair and backfill require separate authorization.

Change schedules by editing the timer templates, reinstalling, and checking
`systemctl list-timers`. Disable or re-enable without deleting files:

```bash
sudo systemctl disable --now ashare-quant-production.timer ashare-quant-full-update.timer
sudo systemctl enable --now ashare-quant-production.timer ashare-quant-full-update.timer
```

Uninstall units while preserving the private environment file and all artifacts:

```bash
sudo scripts/uninstall_production_timer.sh
```
