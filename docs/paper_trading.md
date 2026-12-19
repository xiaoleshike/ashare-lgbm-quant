# Paper Trading

The paper-trading layer converts immutable production rankings into isolated virtual
accounts. It never connects to a broker and never creates real orders.

## Accounts and Ledgers

Configuration under `paper_trading.portfolios` defines four independent accounts:
`champion_top20`, `h5_top20`, `h10_top20`, and `ensemble_top20`. Each account stores
`account.json`, `orders.parquet`, `trades.parquet`, `positions.parquet`, and
`equity_curve.parquet` under `paper_trading/<portfolio_id>/`.

Ledger rows are logically append-only. Each row has a deterministic identity, and a
repeated command either appends no rows or fails if the same identity has different
content. Publication uses a temporary Parquet file followed by atomic replacement.
Cash and positions are reconstructed by replaying prior trade and position events.

## Timing and Execution

A signal produced after close on session T creates target-weight orders for the next
open trading session. Execution uses only that session's `daily.open`, `stk_limit`,
and universe suspension/ST state. Buys at the upper limit, sells at the lower limit,
and suspended executions are rejected. Shares are rounded down to 100-share lots.
Commission and slippage apply to both sides; stamp duty applies only to sells.

Orders store the immutable rule `next_open`, not a future calendar date. On each
completed session, execution selects orders from the immediately preceding open
session. This preserves T+1 semantics without requiring `trade_cal` to contain
future sessions.

`champion_top20` consumes the published production `candidates.csv`, including its
configured A-share eligibility filters. Challenger accounts score the same-date
production feature and model universe with their own immutable model artifacts.
The ensemble averages daily percentile ranks, never raw LightGBM scores.

Last known prices may be retained for NAV marking when a current close is absent.
They are never used as an execution price.

## Commands

```bash
ashare-quant --config config/default.yaml paper-trading init
ashare-quant --config config/default.yaml paper-trading rebalance --as-of 20260724
ashare-quant --config config/default.yaml paper-trading execute --as-of 20260727
ashare-quant --config config/default.yaml paper-trading report --as-of 20260727
```

The production pipeline calls the same service API after publishing its production
summary:

```bash
ashare-quant --config config/default.yaml pipeline production --as-of 20260724
```

Daily reports are written to `reports/paper_trading_daily/YYYYMMDD/`. Orders whose
execution session has not arrived remain pending. Rejected orders are audit records;
the next production signal may create a new target order for a later session.

## Replay and Safety

All accounts use `environment=paper`, `broker_connected=false`, and
`real_orders_generated=false`. Source signal hashes connect orders, executions, and
equity events to immutable model and production artifacts. To replay independently,
use a separate `paths.paper_trading` root with the same configuration and source
artifacts.

## Session commit visibility

New executions publish `sessions/YYYYMMDD/pending.json` before ledger writes and
`commit.json` last. The commit binds the input identity and logical rows of all
three account ledgers. Readers verify these rows before using committed state.
A pending earlier session blocks cross-session execution and reporting; retry the
original session with unchanged inputs to recover. Legacy ledgers without session
markers remain readable only when position/equity runs have trade confirmations.
This compatibility check is not a retrospective certification of legacy accounts.

Every execution session records an equity row even without orders. Current quote
marks and stale carried marks are distinguished in the session commit. Reports
expose the equity date and whether it matches the requested report date. Missing
Universe or limit rows deny execution; a missing limit is not evidence of an
unrestricted trading session. Existing account fees and historical ledgers are
not migrated by this change.

## Chronological writes and missed sessions

Both direct commands and the daily pipeline check all configured accounts before
execution or rebalance. The date must be open on the configured exchange.
Missing, duplicate or invalid calendar rows cannot postpone a due order.
A partially completed multi-account open requires the original price and
configuration fingerprints for the completed accounts, too. A new
write cannot precede a later session, order or ledger row. A repeated command
must match the frozen targets or the execution receipt for the orders due at
that open. A partial session is recoverable only for its original date and inputs.

Before advancing, reconcile the last settled open with its preceding signal and
check for skipped orders through the new open. Each due order needs exactly one
receipt, including no-ops and rejections. Partial portfolio coverage blocks the
next execution. When there are no orders in any account, marking positions is
still allowed. A missing signal cannot be inferred from a day without orders.
These checks protect new writes. They do not certify older account history.

If a signal first appears after its scheduled open, preserve its actual creation
evidence and the original execution commit. The deterministic order timestamp
alone does not prove availability at the open. Never execute missed orders at a
later open or insert receipts into a closed session. Audit the entire history on
an isolated, hash-verified copy captured under the configured production lock.
For each date compare changes in cash and shares with confirmed trades, reconcile
costs, marks and equity, and distinguish hypothetical fills from original receipts.
An isolated replay cannot replace the published ledgers or qualify a model.

### Opening a fresh account

Use a separate, approved account generation and preserve the prior ledgers and
outstanding orders. Mark the initial cash-only open before creating its first
targets. Confirm each account has a committed equity row, no holdings and a
current valuation. The first purchases must occur at the next governed open.
The writer stores holdings value as a float even on a cash-only day. Otherwise
the first purchase can change an earlier zero from integer to floating point
during Parquet append, invalidating its original receipt. Existing integer-only
equity ledgers remain readable. Advancing them requires separate offline
migration review. Never rewrite their historical commit hashes.
