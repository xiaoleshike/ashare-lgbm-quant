# GPT 候选精筛操作说明

[设计与分阶段验收](development_plan.md) · [命令入口](../src/ashare_quant/research/screening/commands.py) · [精筛服务](../src/ashare_quant/research/screening/service.py)

保留量化原排序。READY 表示两轮逐股和证据校验完成，仅供人工复核。未接入 Paper、券商、训练、晋升或锁箱选模。
演示和测试使用合成数据，不能替代正式发布和当日登记。

## 数据和时点

- 必须给出同一份正式成功发布的日期和生产运行 ID。校验预测全集、候选、决策、解释、摘要、闭环清单与不可变副本。原清单随 Paper 状态根解析，生产锁随 `paths.runs` 解析。读取 `paths.parquet_store` 的 SSE 交易日历。
- 限定上海时间 T 日收盘后的 H5 超额收益模型。次一开市日 09:30 到期，入场后再计五个交易会话复核。交易日历断档就停止。静态网页和 Markdown 保留生成时状态，使用前按时间和正式来源重新校验。
- 来源声明的可选投影哈希必须匹配，旧发布不补取现库行情。行业缺少历史时点，财报及公告不进入远程排序。新版本可单独冻结本地人工核对说明。可用的沪深300单日收益只作市场参考。不得将同日开盘缺口当作次日开盘数据。
- 外发仅含匿名代号、信号日、期限、字段单位、获准事实、首轮结构化结果及原前五代号。代号化仍有策略泄露风险。不开工具，关闭响应存储。保留条款见 [OpenAI 数据控制](https://developers.openai.com/api/docs/guides/your-data)。
- 同日代号按日期与代码的内容哈希排序。合成样例中 `c46` 是原第 37、模型第 38。第一轮 50 只全部覆盖，第二轮复核 10 只。第五名相对成交额为 1.6 倍，首位落选为 1.2 倍。模拟结果及用量仅用于核对程序。

## 运行和复核

默认 `research.screening.mode` 为 `disabled`。在项目根运行 `.venv/bin/ashare-quant research-agent --help` 查看入口。
`--manual` 只对本次命令显式启用。不得将真实密钥作为命令参数、配置或环境变量传递。
只在已获授权的真实请求中，由服务从源码项目根下的私有普通文件 `.gpt_apikey` 读取单个密钥。
切换输出目录、配置路径或工作目录都不改变密钥来源。

| 操作 | 参数和结果 |
|---|---|
| `screen --dry-run` | 传 `--as-of` 和 `--production-run-id`，只检查本地来源、候选数、字段、时限和预估费用 |
| `screen-probe --manual` | 一次合成结构化请求。成功结果可复用，任何不确定结果必须先人工对账 |
| `screen --manual` | 同上指定日期和生产运行。须通过探测，且报告未过期。相同身份重读不触发新请求 |
| `screen-status` / `screen-validate` | 另传 `--screen-id`。前者可检查尝试状态，后者要求完整发布并重放校验 |
| `scripts/reports/render_daily_research_report.py` | 传相同三个身份参数，可选 `--config`、`--reports-root` 和 `--output`。不指定精筛身份时保留普通日报 |

## 费用和恢复

[模型和定价](https://developers.openai.com/api/docs/models/gpt-6.3-astra)与[缓存计量](https://developers.openai.com/api/docs/guides/prompt-caching)按 2026-12-15 核对。
标准短上下文按每百万 token 输入 8 美元、读取缓存 0.4 美元、默认写入缓存 10 美元、输出 40 美元。
请求前以紧凑 JSON 的 UTF-8 字节数加协议余量估算输入，按写入价格和最大输出预留。实际以供应方账单为准。
首轮 medium 上限 14,000 输出 token，二轮 high 上限 6,000，包含推理。两轮按普通 60,000 输入合计规划 1.28 美元。
探测也计入同一上海自然日 2 美元和自然月 40 美元的本地额度。禁止用换目录重置额度。

- 任务状态、首轮断点、脱敏尝试和 SQLite 用量账本位于 `paths.runs/ai_screening/`。同一任务持独立文件锁。网络请求期间不持生产锁。
- 正式目录为 `paths.reports/ai_screening/<as_of>/<screen_id>/`。子文件包括冻结事实、请求、响应、全池评审、五只名单、中文 Markdown 与最后写入的清单。展示前按当前正式发布重新核对整包。禁止覆盖、手改清单、挑选多次生成结果或回填旧日期。
- `INSUFFICIENT` 表明原池或经完整初筛的有效标的不足五只。`EXPIRED` 只供复盘。缺股、错引、伪造数值、拒答、争议和错误模型均不能生成成功榜。
- 普通两轮中，明确未受理且有 Retry-After 的限流仅允许一次自动重试。超时或崩溃后存在 `UNKNOWN` / `PENDING` 时保留预留，先核对供应方账单及尝试 ID。没有自动解锁或自动重发未知扣费请求的入口。恢复只允许复用已核验阶段。

### 第二轮恢复

默认协议为 `screen-v1`。`screen-v2` 只调整第二轮请求，按首轮已验证的支持、反证与数值方向提供可引用字段。两种协议使用相同的业务校验。失败时保留本地规则说明和脱敏诊断，禁止发布失败名单。

同一日、同一生产运行用新协议配置和 `screen --dry-run`，通过 `--resume-first` 明确指定原版精筛 ID。仅当原第二轮为已计费的 INVALID，首轮来源、请求、回执、预算账本和不可变尝试均验证一致时，才可导入首轮。未知扣费、拒答、争议、已发布或来源冲突均拒绝。恢复版有独立身份，保留原始工件。

付费恢复须单独授权并在有效期内使用 `--manual`。恢复最多新增一次第二轮请求，关闭限流自动重试。恢复报告中的费用为构成该报告的两轮费用，累计支出还需计入原先失败的第二轮。

## 调度接入

`pipeline production` 返回成功或当日 `already_successful` 后，才有可能登记精筛任务。其他生产入口、旧助手和 dry-run 不触发新调用。调度器完成主任务后才等待独立进程，子进程上限 510 秒。主流程和精筛分别查看状态。

1. 需要为下一次正式发布保留补充行情校验值时，使用 `research.screening.mode=manual`。此模式允许生产决策文件额外封存 T 日投影摘要，不自动调用模型。投影读取失败保留警告，不阻断原流程。
2. 先完成人工单日两轮验收。确认可持续外发且自动触发的运行依赖已经核实后，才在独立配置中将 `mode` 设为 `automatic`，以 `pilot.as_of`、`pilot.run_id`、`pilot.screen_id` 明确指定已审阅的早期报告。三项都属于 `research.screening`。历史试运行必须与当前协议一致且当时按时产出五只。未设置或无法验证时禁止自动外呼。
3. 工作进程仅处理当日已到就绪时间且来源与冻结包一致的任务。精筛失败不会触发生产重跑。重复调度不会重复启动同一队列项。在报告仍有效且不存在未知扣费时，可按原日期与运行 ID 用 `screen --manual` 恢复可重试环节。关闭开关停止新任务，旧报告与尝试记录保留。
4. 查看 `paths.runs/ai_screening/queue/<as_of>/<screen_id>.dispatch.json` 和对应的精筛状态。主流程退出码、任务已登记、两轮有效、可用于研究评价是四项不同检查。新版独立操作卡随精筛自动生成，整份量化日报仍按具体身份显式渲染。

### 本机启用与回退

从源码项目根启动且使用本项目的 `config/default.yaml` 时，若主配置没有显式指定 `research.screening`，加载器会检查同目录的 `screening.local.yaml`。该文件由运行用户持有，使用权限 0600，禁止符号链接，已被 Git 忽略。文件顶层只能包含 `ScreeningSettings` 字段，不能覆盖路径、账户或生产策略。使用其他主配置时不会应用它。这样调度器和隔离子进程共用本机授权，并保留原默认配置的字节哈希。

- 有效配置包括 `mode`、`prompt_version`、`pilot`、`daily_usd`、`monthly_usd` 和 `local_cards`。自动模式要求之前已审核的试运行三项身份，不得将密钥写入配置。缺文件时默认关闭，文件非法时记录 `SCREENING_LOCAL_CONFIG_INVALID` 并保持关闭。
- 使用同一工作目录和服务用户修改该文件，保留协议和试运行身份，将 `mode` 调回 `disabled` 即停止后续新任务。已在途的请求不因修改文件撤销。每次启动都会重新加载配置。查看有效设置时只打印批准公开的字段。

```bash
.venv/bin/python -I - <<'PY'
from ashare_quant.config import load_settings
s = load_settings("config/default.yaml").research.screening
print(s.mode, s.prompt_version, s.model, s.local_cards, bool(s.pilot), s.daily_usd, s.monthly_usd)
PY
```

### 本地操作卡

`local_cards: true` 在启用精筛的正式决策阶段生成 `decision.json` 的 `screening_local_review`，按证券和信号日冻结。人工说明不进入 `stocks`、远程请求和费用身份。验证时仍比对生产来源哈希、整份冻结包及报告文件。缺少该字段的旧报告维持 v1 原文，不能从当前数据库回填。新版清单为 v2，额外生成可直接打开的 `paths.reports/ai_screening/<as_of>/<screen_id>/top5.html`。静态卡片显示发布状态，过期后只供复盘。

- [个股条件](../src/ashare_quant/research/screening/conditions.py)复用获选规则和信号日证据。原已低于均线时，后续须先恢复才可能形成新的下穿。换手、量能和波动不足以判断时显示待核实。期限由交易日历确定。
- [财报核对](../src/ashare_quant/research/screening/financial.py)使用标准 550 日窗口内可核实的合并口径。原公告日和实际公告日均须严格早于信号日。按报告期及版本对齐资产负债表、现金流量表、利润表，分别说明资产负债率、经营现金流方向和现金流对利润的覆盖。缺失、口径冲突、非正分母或行业不适用时标未知。同期可核表数不能证明发行人披露完整。
- [公告核对](screening_announcements.md)要求明确的巨潮 v3 证据和时点内的人工审核。无记录、空响应和校验失败均保留未知，不会因公告来源缺失自动推断无风险。未接入无人审核的自动公告判定。
- 跨年维护先隔离获取含历史重叠的 SSE 日历，验证每天唯一、开闭市标志及前序日期，再持生产锁复核现有内容并只补缺行。使用 `resolve_sessions` 逐日验证至入场后第五个交易会话。常规行情增量不能保证未来日历覆盖，后续月份须在最早无法解析的信号日前维护。数据校验可能对未来开市日给出行情缺失提示，须按实际截止日分别核对已到期缺口。

### G5 离线验收与启用前检查

在仓库虚拟环境运行以下离线检查。使用临时目录和替代发送器，无需模型密钥。

```bash
.venv/bin/python -m pytest -q --tb=short \
  tests/test_screening_scheduler_chain.py tests/test_screening_dispatch.py \
  tests/test_screening_worker.py tests/test_screening_budget.py \
  tests/test_screening_service.py tests/test_screening_projection.py \
  tests/test_screening_records.py tests/test_screening_render.py \
  tests/test_screening_recovery.py tests/test_production_scheduler.py \
  tests/test_production_pipeline.py tests/test_render_daily_research_report.py
```

[跨日验收](../tests/test_screening_scheduler_chain.py)使用合成生产发布，调用实际 CLI、日期调度器、队列、工作进程处理函数、独立补跑、当日登记与 HTML 消费者。正常路径和凭据失败路径都使用相同的已验证试运行协议。进程启动在该测试内替换，另有[禁用模式子进程测试](../tests/test_screening_worker.py)。

| 场景 | 预期结果 |
|---|---|
| 生产成功，精筛正常 | 当日只启动一个任务，两次模拟请求均能取得临时生产锁，五张卡与当日登记一致 |
| 第二轮凭据失败 | 主流程成功，未发布五只。再次进入调度得到 `ALREADY_QUEUED`。核对失败类别后，获准的独立恢复只发送第二轮，日账本无重复收费，月账本包含此前试运行和探测 |
| 已发布后重复调度或关闭开关 | 主流程跳过已成功日期，不重跑生产或 Paper。保留原协议后仍能回读旧报告。原调度记录保留启动时那次尝试的结果，补跑结果通过 `screen-validate` 和当日登记核对 |
| 休市、日历不全、生产失败、试运行缺失、来源冲突 | 不发送模型请求。先核查日历、运行身份及队列记录，未知费用不自动重发 |

自动启用前，在准备使用的配置下以 `screen-validate` 重读指定试运行，核对协议版本、来源及完成时刻。历史报告已过期时须确认它在当时按时完成。生产日历必须能解析试运行和新信号各自的下一开市日及 H5 复核日。仅在隔离日历中通过时，不能据此启用生产自动调用。还需单独确认持续外发授权和预算，并核对调度实际使用的配置。离线通过不会修改开关。

## 前瞻对照

`screen-register` 要求预先指定 `--start`、`--end`（YYYYMMDD）、`--minimum-pairs`、`--minimum-coverage`、`--block-sessions`、`--cost-stress-bps` 及 `--max-drawdown`。
覆盖率和最大回撤按大于零且不超过一的小数登记，时间块至少五个交易会话。先在配置中指定已经确认的 pilot。正式窗口必须晚于登记日，所需 SSE 日期行必须完整。登记冻结日历、协议、模型、特征身份、政策哈希和统计规则。变更时原登记不再适用。

`screen-evaluate --study-id` 还要求 `--as-of` 指定登记期内的服务日。默认只核对服务覆盖。只有显式给出 `--attach-outcomes`，且政策明确允许 `gpt_screening_evaluation`，才会访问成熟观察。当前政策没有授予这项用途。本次未更改政策文件或登记实际研究窗口。

- 分母来自登记日历。首份及时有效名单锁定完整候选和原五只，后来选股结果不能覆盖。无报告、失败、迟到、拒答和不足均保留，不回填。静态历史报告的过期不抹去按时发布记录。
- 按计划退出日绑定同日增量成熟工件。当日工件缺失、积压到以后才产出或证据不可验证时列为不可用，不自动改用后来版本。可验证标签保留全候选，两个五只名单并集缺任何有效值时不算该日配对，不换股。
- 名单诊断按等权 H5 毛超额收益计算。调入组之和减调出组之和再除以五给出换股贡献。时间块重采样保留缺失日位置，样本和覆盖达到预设条件才报告区间。名单变动率按相邻有效会话计算。
- 尚无受控 Top5 成交与权益核算。成本、卖出延迟、净值回撤与可成交率无法从标签推断。条件式操作卡不参与同开盘价估算，保留或调整仍待人工评议。
