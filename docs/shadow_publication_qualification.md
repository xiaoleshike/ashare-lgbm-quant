# Shadow publication qualification and observation admission

`shadow_publication_qualification_v1` asks one question: is there a separately
reviewable original Shadow publication for **one** registered conflict?
The unit is the entire base bundle on one signal date. It is never a choice
of model, score, horizon, stock, mature label, or a replacement generation.

The [publication incident](production_scheduler.md#register-a-historical-publication-conflict)
still stands. A proposal is not a decision. A reviewed qualification is not an
instruction to load observations. Only the separately enabled observation path
below can use explicit approved pins. No existing
observation is deleted or reclassified, including late observations.

## Evidence needed before a proposal

1. Give the exact registered incident directory and SHA256 of its manifest.
   Under the configured production snapshot lock, validate the incident against
   the original run, summary, closed-loop receipt and projection, all current
   file bindings, and recorded overlapping runs. An overlap does not identify
   a writer. Only discrepancies in model prediction reports, candidates,
   research report, explanation, decision or production observation are in scope.
   Missing anchors, an affected Shadow or Paper component, or another type of
   conflict cannot be waived.
2. Require the original successful Shadow stage and its two independent
   bindings (run and closed loop) to the exact manifest and Parquet. Require
   a complete base directory with just those two files. Sidecars, substituted
   daily files, an unsigned copy and regenerated scores are not recovery inputs.
   Check the original readiness and access assertions, git and config provenance,
   signal coverage, row count, physical and logical hashes.
3. Reconstruct the six models: Champion, challenger H5/H10/H20/H60 and their
   percentile-mean ensemble. Validate each key set against the original Universe
   hash, model origin, native horizon, component hash, score ranks and percentiles.
   Recompute fusion scores, source bindings, ensemble ID and Shadow run ID. Use
   the registered historical challenger IDs and their manifests and feature
   lists, not today's active models or the current processed Universe.
4. Compare the original Champion file **pin** in the receipt with the Shadow
   readiness pin. Rebuild the original logical projection (trade date, security,
   score, rank) from Shadow and check the intact summary's model and candidate
   scores (absolute tolerance 1e-12). This does not recover the missing original
   production file, attest to training bytes or independently reproduce inference.
5. Reuse `shadow_timing_v1` publication proof. Require all configured exchange
   calendar dates from the open signal day through the first next open session,
   including closures, within 31 calendar days. Bind just that segment. Shadow
   stage completion must be **strictly before 09:30 Asia/Shanghai** on that
   session. A weekend catch-up can qualify for review, but an at-open or later
   publication, unknown chronology, or missing intervening date cannot. File
   times and the reason a scheduler was offline are not timing evidence.

No outcomes, labels, PnL comparisons, training, replay or provider calls are
needed. The checks attest to what the original publication recorded, not to
a clean source tree. If either run or Shadow records a dirty tree, the proposal
retains that risk. A commit ID cannot reconstruct uncommitted edits.

## Offline command contract

From the repository root, inspect the three command interfaces without publishing:

```bash
.venv/bin/ashare-quant --config config/default.yaml pipeline shadow-qualification-propose --help
.venv/bin/ashare-quant --config config/default.yaml pipeline shadow-qualification-review --help
.venv/bin/ashare-quant --config config/default.yaml pipeline shadow-qualification-validate --help
```

- `propose`: requires `--incident` and `--incident-manifest-sha256`. No date
  discovery, batch selection, output override or decision argument. Produces
  `PENDING_HUMAN_REVIEW` with `decisions=[]` and one blank template.
- `review`: requires the exact `--proposal`, `--proposal-manifest-sha256` and
  `--decision` JSON file. Use a separate copy of the template, never edit the
  immutable parent. Only a separately authorized human may supply the decision.
  A reviewed child is not a proposal and cannot be reviewed again.
- `validate`: requires `--artifact`. Reconstruct the selected version, including
  all parents. Exit 0 with `validation=PASS` means the evidence and recorded
  status were verified, even for pending or declined proposals. Invalid evidence
  exits 2; a busy production writer exits 3. Do not remove a lock or switch roots.

A decision input contains only a `decisions` array of length one. The entry
requires the exact `proposal_hash`, a nonblank `reviewed_by` and `review_reason`,
a boolean `acknowledge_dirty_source` and one `decision`:

| Decision | Status | Qualified for observation |
|---|---|---|
| None (proposal only) | PENDING_HUMAN_REVIEW | false |
| APPROVE_SHADOW_FOR_OBSERVATION | QUALIFIED_FOR_OBSERVATION_ONLY | true |
| REJECT_SHADOW | REJECT_SHADOW | false |
| REQUIRE_MORE_EVIDENCE | REQUIRE_MORE_EVIDENCE | false |

Approval of a dirty source requires explicit acknowledgement. It never waives
missing evidence or timing checks. The record binds reviewer attribution; it
does not authenticate the human. In all states, production recovery, observation
writes, execution, Paper and promotion authorizations are false.

## Persistence and revalidation

The publication commands return the exact artifact path and manifest SHA256.
Outputs are immutable under `paths.reports/shadow_publication_qualifications/`.
The content ID binds the contract, implementation, parent kind/ID/manifest
SHA256, proposal hash, and optional decision hash. The proposal hash covers the
reconstructed evidence and incident pin. A changed reason or reviewer creates
a new decision identity. New records always use the current producer. A review
of a historical proposal binds the new review producer but preserves the
proposal's original producer and signed hash.

### Producer compatibility

The qualification reader and writer share the same implementation fingerprint.
It covers the complete source files in `shadow_qualification._producer()`,
including the shared `session_calendar.py` implementation of `calendar_flags`.
The scheduler uses that same function. Changes to unrelated full-update
scheduling no longer invalidate evidence; changes to calendar interpretation
still change the fingerprint.

For each review and proposal separately, require either the current digest or
an exact **reader digest + historical producer digest** pair in
[`shadow_qualification_compatibility.py`](../src/ashare_quant/orchestration/shadow_qualification_compatibility.py).
The table is data outside the fingerprint to avoid a self-reference. The
check itself and the reconstruction code are fingerprinted. The historical
entries cover `cf501b1` (original), `a75f905` (locked observation admission)
and `7cd2b2b` (full-update change only). All three used the same calendar
function. The recorded review producer must also have been able to read
its own proposal. Of the three historical producers, only `a75f905` could
review another version (`cf501b1`). Compatibility is directional and never
transitive. No Git checkout or source substitution is required at runtime.

An unreviewed pair fails with `SHADOW_QUALIFICATION_RECONSTRUCTION_MISMATCH`.
Before adding a pair, recompute the producer digest from that revision's
exact source bytes and file inventory, review the semantic diff, and verify
the original proposal and review through scheduled admission and monitoring.
Never rewrite a manifest or pin to clear the error. A compatible reader
still rebuilds the incident, original bundle, calendar, timing, model lineage
and decision. Restoring readability does not rerun a published day or append
observations.

Staging writes `proposal.json`, `decisions.json`, `review_template.json` and
`summary.json`, then `manifest.json`. Validate before atomic publication and
on idempotent reuse. Revalidation checks the exact inventory, parent directory,
hashes and reconstructed contents. A changed underlying incident, calendar
segment, model manifest or bundle invalidates use even if child hashes were
updated. This registry references governed sources; it is not a backup.

Separate versions can coexist. No latest-wins or automatic choice among
contradictory decisions is defined. Real proposals require a separate go/no-go
review. Consumer activation and observation writes are separate decisions.

## Observation admission (M5.4.2-C4)

Use `monitor observation-recovery --help`. Supply one `--as-of YYYYMMDD`
and repeat `--qualification ID:SHA256` for each explicitly approved **review**
and its manifest digest. No directories, registry discovery, date substitutions
or latest-wins. The command defaults to a read-only preview. It does not run
the daily pipeline, publish monitoring, fetch inputs or change scheduler settings.

1. Choose a new, later, fully covered open cutoff. Check independent ingestion
   and scheduled writers first. Use only the configured reports, run evidence,
   writer lock, raw and processed roots. Compare the expected calendar and
   source inventory separately: observation covers existing Shadow predictions,
   not a claim that every exchange day has one.
2. Under a production snapshot, revalidate every named review, proposal, incident
   and original Shadow, even for not-yet-mature days. Reject pending, declined,
   duplicate dates, mixed reviews, unexpected seal errors or sidecars. Only the
   original conflicting run's bound base bundle qualifies. A registered
   conflict alone cannot admit a source. General production checks still fail.
3. Reconcile prior immutable observation keys and projections, then take the
   oldest eight **pending signal dates**, including all their newly mature
   model/stock/horizon keys. Never select by outcomes or move approved dates
   ahead. The horizon starts at T+1; immature rows stay outside mature counts.
   Freeze labels only for selected keys. Require explicit Universe evidence,
   retain unavailable labels with reasons, and audit raw and Universe partition
   inventories before/after the build. Late and unverified history stays stored
   but excluded from prospective aggregation.
4. Check `coverage`, `timing_counts`, `cumulative_timing`, `qualification_counts`,
   selected dates and the in-memory monitor aggregation. With separate write
   authority repeat the identical command **once** with
   `--apply-preview-sha256` and the returned `preview_sha256`. Rebuild under
   the configured exclusive lock. A changed plan, empty increment, existing
   or later cutoff blocks the write. Exit 2 denotes a validation failure;
   exit 3 denotes lock contention. Do not remove locks or overwrite history.
5. Check the new manifest and run `monitor performance-validate --as-of YYYYMMDD`
   for a read-only downstream check. The v2 source identity binds the optional
   `shadow_selection` screening receipt separately from `shadow_qualifications`
   for actual consumed dates. Screened dates may contribute zero rows. Consumed
   dates pin review, proposal, decision, incident, run and original files.
   Monitoring rebuilds their approvals and predictions under lock; removing
   a binding cannot turn a registered conflicting source into an ordinary one.

The schema defaults to no pins. The repository's `config/default.yaml` enables
scheduled admission with three approved reviews. A deployment lacking those
local receipts fails admission. Only after separate authorization configure `production.shadow_observation_qualifications` as a list of the same
review pins, retaining pins backing history. Only the locked production
`performance_observation` stage can use this setting. The manual legacy
`monitor observe`, ordinary Shadow loader, production seal, Paper, retraining
and promotion get no exception. A successful one-batch append does not enable
automatic catch-up, qualify later publications or repair daily reports.

## Scheduled consumption safeguards (M5.4.2-C5.1)

New deployments without review approval should start with an empty pin list.
There is no new timer or catch-up loop. A pending incident,
a qualification registry, or a previous manual append does not activate it.

With explicit pins, only the configured production writer at the observation
stage can take one batch. Require the live scheduler invocation and production
run to agree on the automatic command, invocation ID, trigger, source, service
execution ID, timezone and resolved session. The trigger must be in the
repository's weekday production slot (19:30 or later local time), on the same
date; a slot is not proof of an open session. An explicit date, manual run,
dry run or early persistent catch-up does not get this exception. This is
operational provenance, not authentication of the OS user. Explicit recovery
still needs its own preview, apply digest and write authority.

Both paths revalidate all pinned reviews and the exchange calendar, reconcile
the append-only history, and select at most eight earliest pending **signal**
dates. A later batch at a newer cutoff may add another horizon for a signal.
Do not insert before a later cutoff. The scheduled path may reuse the verified
same cutoff or publish a valid empty increment; explicit recovery may do neither.
Before publication, verify the frozen label join and combined frame, exercise
the monitor aggregation, and reread the staging tree. Rehash the six input
inventories immediately before rename; a change aborts the append. This detects
changed inputs, not a transient write that is reverted between the two checks.
Do not overlap independent ingestion with the production writer.

Read the run-specific closed-loop stage, not just the process exit code:

- Check `duration_seconds`, `memory_start` and `memory_end`. RSS is a sample;
  HWM is the process high-water mark, not an observation-only peak.
- Reconcile `total_mature_rows = previously_observed_rows + new_mature_rows
  + backlog_rows`. Between successive cutoffs, previous backlog plus the
  increase in total mature rows must equal the new batch plus remaining backlog.
  Inspect each screened date's mature, previously observed and selected counts.
  A zero selection binds the screening decision, not a grant for any rows.
- Check `batch_timing`, `cumulative_timing` and `prospective_available` separately.
  LATE and UNVERIFIED rows remain in history and never contribute to prospective
  metrics. Missing labels are not zero returns. Monitoring checks the screened
  pins, actual consumed bindings, historical counts and timing prefix on read.
- `aggregate_blocker` is diagnostic. A backlog at the cutoff blocks retraining;
  any consumption of a restricted Shadow blocks reuse of cumulative metrics
  (`SHADOW_OBSERVATION_ONLY`) even after an empty increment or zero backlog.
  Check the retraining component warning and reason independently of monitoring
  success. Both automatic and manual requests, recorded request checks and
  promotion gates enforce the restriction. No trigger policy is enabled here.
  Row-based lifecycle, qualification and screening consumers validate the
  original batch before selecting only ordinary ON_TIME rows. They retain
  their own exact lineage, session and research-window requirements.

Before a separately authorized canary, recheck the pins, writer window, calendar,
latest *covered* session and Universe/input coverage under the configured lock.
Do not decide the cutoff by directory order. Stop on a changed dependency,
unexpected component failure or a reconciliation discrepancy. A blocked trigger
does not authorize retrying a successful production date.

## Completing a frozen backlog

An explicit recovery can complete the remaining mature keys of **one** already
screened cutoff. This path requires the exact SHA-256 of the original observation
manifest, an outstanding backlog, the original review pins, identical configuration,
calendar and Shadow inventory, and no later observation cutoff. The normal scheduled
path and plain recovery retain their existing eight-day limit and date rules.

Inspect the interfaces with these read-only commands.

```bash
.venv/bin/ashare-quant --config config/default.yaml monitor observation-recovery --help
.venv/bin/ashare-quant --config config/default.yaml retraining evaluate-ordinary --help
```

1. Run the existing preview with the approved pins, adding
   `--supplement-of` followed by the SHA-256 of the explicit parent manifest.
   The supplement preview binds the source generation, historical hashes, calendar
   via the parent, screened reviews and the pending population **before** joining
   any new outcomes. Its digest identifies this plan. No new labels are published
   by a preview. A single publication accepts up to 12 chronological groups of
   up to eight pending signal dates, with all mature horizons for each date.
   It must consume the entire parent backlog. A partial plan fails.
2. Verify that previously observed rows plus planned rows equal total mature
   rows and that the source session set is the intended one. Existing predictions
   determine the population. Missing Shadow dates cannot be reconstructed from
   later quotes. A production replay is outside this procedure.
3. With write authority, repeat the preview command once with
   `--apply-preview-sha256` and the exact digest. The writer reconstructs the
   plan under the configured exclusive production lock. It validates labels,
   ranks, identity and publication timing, exercises cumulative monitoring,
   rereads staging, then rechecks the input inventory before atomic publication.
   A stale plan, lock conflict, existing supplement or validation failure prevents
   publication. Never delete an original or supplemental batch for a retry.
4. Verify the receipt and the manifest in
   `reports/performance_observation_supplements/YYYYMMDD/`. Its hash-bound selection
   policy is `complete_frozen_backlog_v1`. The parent stays unchanged and
   the original same-day monitor is reproducible. The next scheduled observation
   includes both the original and the supplement in its history, using the
   additional key `YYYYMMDD+supplement`. Missing, reordered or altered history
   blocks subsequent use. A same-day [ordinary evaluation](retraining_trigger.md#ordinary-observation-evaluation)
   must explicitly request the supplement.

### Adjusted-price consistency

New frozen observation batches record `quoted_reference_chain_v1`. For each
holding interval, compare the prior quoted close times its factor with the
current reference close times its factor on each quote after entry through
exit. The tolerance reflects half a cent for the reference price, half of
0.0001 for each factor and floating-point rounding. A break on entry is
outside the holding interval. If the whole reference column is absent, a
change in scale cannot be verified. A missing quote does not establish a
suspension. The check makes no inference about corporate actions.

An affected available label keeps its prediction key with null outcomes
and reason `adjustment_chain_conflict`. Earlier reasons remain intact.
Recompute cross-sectional ranks before filtering to prediction keys. The
reader verifies the frozen price replay and joins. When a supplement is
included, earlier v2 batches are validated against their original receipts
first. In memory, mask any previously available conflicting targets using
only their own frozen sources. Original timing receipts retain the originally
published availability. The ordinary evaluation reports the additional
historical exclusions separately. Single-batch consumers (lifecycle, qualification
and screening outcomes) also mask conflicting legacy targets after checking
the original receipt. They still use primary batches only. A supplement grants
no additional training or qualification authority. These checks leave intact every raw price,
a feature, a prediction, a historical report or the research labels store.
