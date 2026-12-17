# Shadow publication qualification (M5.4.2-C1)

`shadow_publication_qualification_v1` asks one question: is there a separately
reviewable original Shadow publication for **one** registered conflict?
The unit is the entire base bundle on one signal date. It is never a choice
of model, score, horizon, stock, mature label, or a replacement generation.

The [publication incident](production_scheduler.md#register-a-historical-publication-conflict)
still stands. A proposal is not a decision. A reviewed qualification is not an
instruction to load observations. No scheduler, observation, monitoring, Paper
or promotion consumer reads this registry for an exception. No existing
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
a new decision identity. Only the current audited implementation is supported;
a future change needs explicit compatibility review.

Staging writes `proposal.json`, `decisions.json`, `review_template.json` and
`summary.json`, then `manifest.json`. Validate before atomic publication and
on idempotent reuse. Revalidation checks the exact inventory, parent directory,
hashes and reconstructed contents. A changed underlying incident, calendar
segment, model manifest or bundle invalidates use even if child hashes were
updated. This registry references governed sources; it is not a backup.

Separate versions can coexist. No latest-wins or automatic choice among
contradictory decisions is defined. Real proposals require a separate go/no-go
review. Consumer activation, conflict arbitration and any observation writes
are separate future decisions, not part of C1.
