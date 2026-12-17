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
a new decision identity. New records use the current producer. The locked
consumer also reconstructs the original producer from commit `cf501b1`:
two source digests are pinned, the other 19 must still match, and the full
digest must equal `65def8c041b0beea48059fd4fda8964b86c0716c5abbe78c98a5958ca12707c7`.
Neither path skips business reconstruction. Further changes need compatibility review.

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

Scheduled admission is **off by default**. Only after separate authorization
configure `production.shadow_observation_qualifications` as a list of the same
review pins, retaining pins backing history. Only the locked production
`performance_observation` stage can use this setting. The manual legacy
`monitor observe`, ordinary Shadow loader, production seal, Paper, retraining
and promotion get no exception. A successful one-batch append does not enable
automatic catch-up, qualify later publications or repair daily reports.
