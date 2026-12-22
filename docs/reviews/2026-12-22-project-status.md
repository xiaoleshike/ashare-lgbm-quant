# 2026-12-22 项目现状与独立审查

基线：`main`，`5038aae28b0da4cc19c14e2e9d4c98fd2cc75f44`。日期均为上海本地日期，审计复核截至 **2026-12-22 10:47:05 +08:00**。下文源码相对 `src/ashare_quant/`，行号固定到此提交；测试、文档路径相对仓库根。

**结论**：最先要解决的是 Paper 中断恢复可以提交无成交的持仓。另有请求复验丢失子证据、复权证明与实际评分输入脱节等问题。以下反例来自隔离临时目录，不是对真实账户或模型已受损的判断。现场 18、21 日积压确为零，混合证据仍被正式重训入口拒绝；21 日有一次日程外全量成功，不能据此销掉 20 日的缺触发。

## 一、按严重性排序的发现

### P1-1　Paper 中断重试可把未成交持仓写入已提交账本

**事实**：`paper_trading/chronology.py:51-77,88-110,149-166` 用当前订单表计算到期集合，订单 ID 不含权重或排名，执行 ID 只绑定账户、日期和 ID 列表。`paper_trading/service.py:295-324,356-376,864-876` 的恢复意图绑定行情、配置和执行 ID，未绑定完整订单内容。空仓买入变为 noop 时不再生成该证券的持仓行（`:545-549,716`）；旧行仍在，提交时直接对磁盘现状取哈希（`:606-651`；`paper_trading/sessions.py:24-38,60-72`）。空追加不会检查已有多余行（`paper_trading/storage.py:33-34`）。

**已复现**：用 `tests/test_paper_trading.py:427` 的 `paper_fixture`，初始现金 100,000，`FixedSignals` 只选 `000001.SZ`。1 月 2 日 rebalance，3 日让 `_equity_row` 抛一次 OSError，留下 pending 和 positions。仅把临时订单权重从 1 改为 0，保持 ID、行情、配置不变，重试同一开盘：

| 日期 | 成交回执 | 现金 | 权益表持仓市值 | 权益 |
|---|---|---:|---:|---:|
| 2024-01-03 | noop，0 股；positions 仍有 9,900 股 | 100,000 | 0 | 100,000 |
| 2024-01-04 | 无新订单，按 9 元估值 | 100,000 | 89,100 | 189,100 |

`validate_account_history` 接受，3 日再次执行新增成交数为 0。未中断的双标的对照中，改权重使原买入 5,000 股变为 noop，删掉其中一行也可结算。现有测试覆盖原输入重试、错证券、价格和配置变化（`tests/test_paper_trading.py:225,815,848`），不覆盖此组合。

**风险与验收**：输入有损或发生变更时，回执内部哈希一致仍可能高估净值。冻结每账户完整目标集合及执行字段摘要，首次执行和恢复均对账；提交前比较本次预期与已落盘三本账的精确行集。断在各次追加后，改权重、排名或删单必须在继续写入前拒绝；原输入重试必须与无中断结果逐项一致。不要重写历史回执。

### P1-2　已建请求的证据复验比首次准入弱

**事实**：首次自动和手动请求走 `retraining/service.py:72,107`、`retraining/validators.py:41-57,157-202`，会读指标并核对观察来源。已建请求走 `service.py:145` 的 `validate_recorded_evidence`（`validators.py:91-111`），只检查当前可见的阻断项和三个顶层 manifest 的文件哈希、类型、日期。该检查被 readiness、执行前置校验复用（`retraining/readiness/service.py:212`、`retraining/execution/validator.py:63`）。

**已复现**：分别用 `tests/test_retraining_trigger.py:328` 的 `retraining_fixture(h10_alpha=0.5)` 生成临时 H10 请求。只把指标 Parquet 内 H10 的比例改为 1.0，或只把被引用的 `performance_observation/20260731` 整目录移出临时证据根。两例重新 `load_retraining_sources` 均拒绝（哈希不符、来源缺失），而 `service.validate(request_id)` 均返回 `VALID`。`tests/test_retraining_trigger.py:105-132` 改指标后测的是重新 evaluate，复验前又改了策略。

**风险与验收**：已建请求可能带着无法复核的证据通过这一关，不等于全部训练门禁已通过。复验需按请求冻结的来源重新验证其子项并对比原 evidence，不得因目录消失而解除阻断。保持策略不变，分别损坏指标、告警、观察来源，要求新建、复验、执行前置一致拒绝。

### P1-3　复权证明通过，不代表评分读取的是该次构建的特征值

**事实**：`features/adjustments.py:120-156,309-321` 校验版本、输入摘要和探针日期；`orchestration/production.py:331-355` 保存构建统计与证明，未绑定逐日输出值。`orchestration/freshness.py:306-353,471-507` 查行数、列、缺失、版本和配置；`models/inference.py:102-113,225-260,336-407` 从可变分区重读，键集合相等不保证矩阵内容相等。

**已复现**：按 `tests/test_adjustment_guard.py:247-269` 的 fixture 和模拟探针写入有效证明。保持 manifest、键、列、缺失率不变，只将 20240110 的 `000001.SZ/ret_1d` 从 0.01 改为 0.80。两次 `check_features` 都是 ready、无硬失败，实际评分读入函数 `_load_range_frames` 分别读到 0.01 和 0.80。未调用模型。现有 `tests/test_adjustment_entrypoints.py:92` 主要验证证明传递和缺失版本。

**风险与验收**：分区被等键替换或写后崩溃时，旧证明可能伴随新值被消费。绑定排序后的日级特征内容和 Universe 键，评分对实际读入的同代数据验摘要；同键改一值必须在模型加载前拒绝，同月追加另一日不应使旧日失效。

### P2-1　缺当天观察时，前一批未清的积压可从请求门禁中消失

**事实**：`monitoring/performance/loader.py:94-98` 只给同日批次赋 backlog，缺批为 None。监控仍能按历史构建（`monitoring/performance/service.py:51-58,109-116`）。`monitoring/performance_observation/admission.py:134-159` 只在 `day == as_of` 时检查积压，`retraining/validators.py:162-175` 不要求同日来源。相反，普通只读诊断明确要求同日及整数零（`retraining/ordinary.py:62-67`）。

**已复现**：`tests/test_observation_monitor_chain.py:31` 的双日 `_chain`，设 `batch_signal_dates=1`，只生成 20240116 批次（成熟 12、新增 6、积压 6）。直接 build 20240117 的监控，唯一来源是 16 日；`aggregate_blocker` 从积压变为 None，`_validate_observation_lineage` 接受 3 个模型期限组合。另用 `tests/test_scheduled_shadow_admission.py:277` 同类汇总 fixture，将有积压的唯一来源及 timing 同步移到前一天并重算摘要，达到会话门槛时 evaluate 生成了临时 H10 请求。两个反例分别验证生产者和请求消费者，并非用 6 行触发重训。

**风险与验收**：独立读旧监控或观察漏产时会把未知当零。正常生产在观察失败时另有阻断（`orchestration/production.py:911-917,960-968`），本次真实 18、21 日均有同日批次。允许展示历史诊断，但自动和手动请求应要求同日已验证的零积压；补测前日有积压、当日缺批、合法空批、显式归零四种情况。

### P2-2　独立 Shadow 写入口绕过统一写锁，也没有检查复权 hold

**事实**：`cli/__init__.py:2616-2626` 直接调 `ShadowPredictionService.predict`。该服务在 `models/shadow/service.py:99-110,150-159,217` 先做 readiness，后评分并发布，不自行持生产锁。`models/shadow/validation.py:86-92,133-145,219-257` 校验发布和嵌入 manifest，但没有调用 `verify_feature_release`。仅将活动指针置 hold 不会改变此前嵌入的 manifest。主生产路径另在 `orchestration/production.py:448,566,855` 持锁。

**已复现与静态边界**：用 `tests/test_adjustment_entrypoints.py:24` 的隔离配置持有其生产写锁。直接 `models predict` 返回 3，`models shadow-predict` 却进入 readiness，因临时根无生产摘要才返回 2。验证到锁未拦截为止；未真实评分或发布。hold 路径为静态推断：若硬发布仍有效、嵌入与当前 manifest 一致、无既有 Shadow 且其他校验通过，独立入口不会因 hold 单独拒绝。`tests/test_shadow_predictions.py:399,448` 分别替换了服务或 readiness。

**风险与验收**：独立发布可能与特征写入并发，或在暂停使用的版本上新增评分。独立写入必须用配置锁并核验有效版本，生产内复用已有 owner。持锁时改输出根也应返回 3；hold 时断言新评分和发布均未调用。已封存历史的只读验证应保持可用。

### P2-3　“历史日线内容未变”的证明范围窄于描述

**事实**：`features/adjustments.py:172-201,270-300` 的日哈希包含代码、因子、close 和 pre_close，不含 vol、amount 或开高低；`utils/manifest.py:247-264` 的普通指纹是统计信息。`features/market.py:185-193,239-245` 实际使用成交量。按 `tests/test_adjustment_guard.py:192-216` 的同键修订测试，追加 20240109 时只将 8 日 vol 从 10 改到 100，模拟探针不变，两次 `apply_release` 都通过且 proof 完全相同。

**风险与验收**：这不证明复权链断裂，但历史流动性特征可改变，不能把该证明解释为完整日线未修订。对照 `docs/features.md:139-149`，应明确仅保证复权链投影，或对构建实际消费的日线字段做独立逐日绑定；在真实滚动窗口 fixture 中验证改量、改高低价和无关追加。

## 二、真实运行对账

只读 `audit-schedule` 两次均退出 **1**（有发现，并非审计执行失败），`issue_days=2`、`invalid_invocations=[]`。以 SSE 日历、上海触发时段、调用与成功运行链接、按指定 run ID 验证的生产摘要及运行专属闭环为准。三次各复算闭环阶段中 32 项 `reports/` 文件哈希，均相符。四条生产或全量运行记录均标记 `git_dirty=true`，不能把记录的提交号当作干净源码证明。

| 12 月 | 日调度 / 发布 | 生产 run ID（记录提交） | 现场说明 |
|---|---|---|---|
| 17 | SUCCESS / PUBLISHED_DEGRADED | `20261217T113051724847Z_a902e072`（a75f905） | 观察、监控成功；重训阶段 warning，组件 failed，原因为积压 |
| 18 | SUCCESS / PUBLISHED_COMPLETE | `20261218T113159437977Z_394e950a`（8c4f96c） | 同日积压 0，普通只读诊断成功 |
| 19 | NON_TRADING_DAY / NOT_EXPECTED | 无 | 无周全量安排 |
| 20 | NON_TRADING_DAY / NOT_EXPECTED | 无 | 周全量独立判定为 MISSING_INVOCATION |
| 21 | SUCCESS / PUBLISHED_COMPLETE | `20261221T113053226992Z_70411348`（5038aae） | 同日积压 0；另有早间非计划时段全量 |
| 22 | NOT_DUE / NOT_EXPECTED | 无 | 开市日，核查时尚未到 19:33，不算完成或漏跑 |

**20 日全量的额外证据**：`runs/scheduler/20261221/20261220T235839496303Z_6099c87d.json` 链接 `runs/20261220/20261220T235840639102Z_d9e5c7a3/manifest.json`。后者的目录和 ID 使用 UTC，实际触发是 **21 日 07:58:39**，09:50:34 结束。来源 `systemd_timer`，`scheduled_slot=false`，解析到 18 日；最后 attempt、服务执行标识、运行身份、两阶段和终态一致。运行 SHA-256：`f135004f36e08480b521591101ca305e367de9eeecdde8a2e17fec802d08fa1b`。

该次 update 的 90 条结果覆盖配置的 45 个 dataset 名，57 条 skipped，29 个 dataset 有正写入量，报告合计 3,371,854 行；validate 返回 45 个 valid。不是 90 个不同数据集，也不证明每个分区齐备。20 日本地时段未见匹配调用；21 日成功与延迟唤醒相容，但不能证明触发原因、主机状态或周日按时完成（`orchestration/schedule_audit.py:59-85,120-125,153-156,241-243`）。未读取主机日志。

**组件口径**：`schedule_audit.py:181-199` 只投影阶段状态、组件状态和 backlog，不展示 warnings 列表、只读模式或请求阻断原因。三日 research agent 都是 `deterministic_fallback`，治理快照均提示旧 Registry 缺不可变版本和 Champion 指派历史。21 日更新告警所称 28 个缺交易日从 22 日开始，不能据此认定截至 21 日缺行情。建议审计输出另列 warning 数、诊断模式及 blocker，不改变既有发布等级的含义。

**Paper**：按配置四账户核对各日 commit、历史回执、前一开市日到期 ID 集合及 `preflight`，三日均无待执行计划。17、18、21 日分别有 89、92、92 条回执，其中 filled/noop/rejected 为 73/10/6、54/38/0、57/34/1；当日新订单分别 92、92、145。145 是新目标数，不是 21 日成交数。未重建历史现金流或证明历史订单未被改动。

**复权切换**：只读 `active_release` 及 `verify_feature_release` 确认版本 `e12c9a9b81a6f836e79ccda943656aea6205ed6319252147a197acaefd87a34c`，父源截至 18 日，21 日生效。21 日预测内嵌特征 manifest 与当前 manifest 相等，记录的探针日为 18、21 日；17、18 日预测无此证明。未发远端查询。特征修复不改写旧标签、Paper 或观察证据。

## 三、积压与可用观察

**队列守恒**：17 日原批 `437,619 + 245,499 + 2,352,999 = 3,036,117`。父 manifest SHA-256 为 `e1369820ed2aa33c74af04c56402a2030d00a6a67f33565b92eb83f4e854f70a`；独立 `reports/performance_observation_supplements/20261217/manifest.json` SHA-256 为 `6102305dae65a99ac086af8e569f539927bba433b210a81456d99a9ccdddbe1a`。补充批恰好承接 2,352,999 行，2,289,143 行有标签，56,145 行复权冲突。原日监控不倒改，后续监控以 `20261217+supplement` 单列来源（`monitoring/performance_observation/supplement.py:17-41,73-120`）。

| 截止日 | 累计成熟 / 原日剩余 | 主批新增 / 有标签 / 复权冲突 | 累计 ON_TIME / LATE / UNVERIFIED | 监控可用 ON_TIME | 普通目标 / 有标签 |
|---|---:|---:|---:|---:|---:|
| 17 原发布 | 3,036,117 / 2,352,999 | 245,499 / 244,486 / 0 | 555,606 / 84,564 / 42,948 | 553,800 | 阻断 |
| 18 | 3,077,985 / 0 | 41,868 / 39,682 / 2,074 | 2,700,029 / 335,008 / 42,948 | 2,641,834 | 1,493,770 / 1,464,513 |
| 21 | 3,119,787 / 0 | 41,802 / 39,559 / 2,064 | 2,728,091 / 348,748 / 42,948 | 2,667,716 | 1,507,801 / 1,477,454 |

17 日旧批尚无新复权策略，表中 0 表示原记录未分类为冲突，不代表链全部一致。按各批冻结输入重算，旧 v2 在 8 月 26、27 日和 12 月 16、17 日分别额外屏蔽 27、4、314、1,310 行，合计 1,655，其中 ON_TIME 1,543。21 日累计原有标签 3,049,252，调整后 3,047,597；及时且可用为 `2,669,259 - 1,543 = 2,667,716`，与监控指标表合计一致。新批冲突已记缺失，不再重复扣减。

**覆盖边界**：从最早观察信号 7 月 29 日到 21 日按 SSE 计 98 个开市日，H5 按下一开市日入场再持有 5 期，成熟信号最晚 12 月 11 日，共 92 个可能信号日。实际 90 日，7 月 30、31 日未见基础 Shadow manifest 或预测文件。不能用零积压证明这些日期曾发布，也不据此断言当时必须发布。H5 的 90 日中 10 日迟发、7 月 29 日无法验证、2 日仅限观察，普通可用 77 日。21 日新增 13,740 行迟发，来自 11 日 H5 的三组各 4,580 行；发布时间 15 日 16:32:24，晚于 14 日 09:30。H5 有效日数未增加。

**下游隔离**：配置的三个 review pin 重验相符。8 月 28 日和 10 月 28 日实际消费 42,615 + 33,187 = 75,802 行；12 月 14 日截至 21 日仅筛查，成熟和选中均为 0。21 日从 3,119,787 中依序排除迟发或不可验证 391,696、受限 75,802、qualification-only 0、集成 1,144,488，得普通目标 1,507,801，其中 30,347 行不可用。按模型期限重算普通可用信号日与闭环一致：

| 模型 | 18 日 | 21 日 | 策略要求 | 21 日只读结果 |
|---|---:|---:|---:|---|
| Champion H5 | 77 | 77 | 60 | TRIGGERED：feature_drift、critical_alert |
| Challenger H5 | 77 | 77 | 60 | NO_ACTION_REQUIRED |
| Challenger H10 | 72 | 73 | 60 | NO_ACTION_REQUIRED |
| Challenger H20 | 62 | 63 | 90 | INSUFFICIENT_OBSERVATIONS |
| Challenger H60 | 28 | 29 | 120 | INSUFFICIENT_OBSERVATIONS |

21 日混合监控上述五组分别为 79、79、75、65、30 日，不能代入普通诊断。18、21 日均为 `ordinary_read_only`、1 个触发、`requests_created=0`；正式 `load_retraining_sources` 在 17 日拒绝积压，在 18、21 日拒绝 `SHADOW_OBSERVATION_ONLY: cumulative metrics include a supplement`。配置报告根未见请求文件或请求历史表。对应分支见 `orchestration/production.py:960-995`、`retraining/ordinary.py:62-80,101-128`。未执行请求创建、训练或晋升来验证真实放行。

## 四、核查方法与限制

初始已修改 `.gitignore`，未跟踪 `docs/reviews/2026-12-13-project-review.md`。途中另见并行数据、CLI、测试和文档改动；未审查新板块，未处理他人改动。唯一新增为本文，无提交。主要命令：

```bash
git status --short
git branch --show-current
git log -12 --format='%H %as %s'
cat AGENTS.md
git diff --name-only 01d0916..5038aae
git show 5038aae:src/ashare_quant/cli/__init__.py | sed -n '3414,3433p'
env -i PATH=/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=2 .venv/bin/ashare-quant --config config/default.yaml pipeline audit-schedule --start-date 20261217 --end-date 20261222
git diff --check
git diff --no-index --check /dev/null docs/reviews/2026-12-22-project-status.md
```

- `git diff --check` 退出 0；未跟踪的新文档另用 `--no-index --check` 对比空文件，退出 1（内容有差异），没有空白错误输出。
- 首次审计 10:35:11。并行改动出现后，`git archive 5038aae src/ashare_quant` 经内存读取 Python 源码，不解包到工作树；调用同参数 `cli.main` 复核审计、发布、全量和正式来源阻断。真实读取分多次短时 `production_snapshot(settings.paths.runs)`，只开已有锁，非跨整个审查的单一快照。未读取凭据、未调用供应商或运行真实写任务，未做受保护目录全量前后等值证明。
- 补充检查为清空环境的 `.venv/bin/python -B -c` 内联只读调用：指定 run ID 的 `validate_production_publication`、`_linked_success`、`recorded_reviews`、`verify_supplement`、`verified_sessions`、按 90 个来源重放 `_proof`，核对 9 个批次 manifest、观察、指标和声明的冻结源文件哈希。Polars 投影核对标签状态、收益有限性及分组，旧批调用 `quarantine_legacy_frame`。没有重算全部冻结标签、全市场重建、重跑整套监控或审计全部历史经济权益。
- 小型反例全部在独立 `TemporaryDirectory(dir="/tmp")`，使用合成数据、隔离锁和模拟探针。另以 `pytest.main` 运行 `-q -p no:cacheprovider --noconftest`，临时 HOME、cwd、basetemp，禁用插件自动加载和字节码。选取 `test_paper_history.py`、`test_rebuild_snapshot.py`、`test_paper_trading.py:122,225,815,919`、`test_observation_adjustment.py` 前四例，**17 passed**。未跑全量测试或静态检查。
- 历史重建的信任边界：`features/rebuild_snapshot.py:114-158` 对调用方 bindings 做格式和相等检查，不复算档案来源。`tests/test_rebuild_snapshot.py:16` 两个临时 stage 用相同六项 bindings，封存前将其中一个 current_ratio 从 1 改为 2，两者分别生成不同 identity 并各自通过。封存后再改为 3，`load_rebuild` 拒绝，但通用 `_load_range_frames` 仍能读到 3。不是绕过已固定的 identity；说明 `docs/features.md:166-190` 要求的父源对比和评分前显式验收仍取决于调用方。建议把前置对比、固定 identity 和实际评分读入放在同一隔离验收入口。

**下一步**：仅在临时根把 P1-1 的“写完持仓后中断、订单变更、同日重试、下一日估值”固化为失败回归，先验证变更输入零追加和原样重试守恒。本文不授权补跑、修账、重训或更改发布。
