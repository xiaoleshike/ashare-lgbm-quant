# Tushare 增量数据与 MCP 研究路线图

更新：2026-12-31。本仓 A 股日频研究、可执行性诊断和本地人工复核。初次调研仅查代码、目录名和公开文档；后续按操作员授权，分两轮对 17 + 9 个积分接口做有界只读核验，MCP 仅远程握手与列工具。下文不授予进一步采集、采购、外发、训练或交易权限。

**已接入原始数据，尚未引入模型。** [25 项在用的显式研究源](data_ingestion.md#research-observations)不改八个默认源、不随周全量自动采集。申万行情不能代替历史行业归属。批量采集与本机临时查询走两条独立路径。

**东财五项已停用。** `dc_index`、`dc_daily`、`dc_member`、`dc_hot`、`moneyflow_ind_dc`
仅保留[历史只读核验](data_ingestion.md#retired-eastmoney-sources)，退出采集、补缺、
回填和后续研究计划。下文含东财的接口编号、样本和耗时均为历史记录，
不再据此估算当前十项板块回填预算。未解决的历史缺口不改为已完成。

## 2026-12-29 增量验收

### THS 20261225

调查对象是隔离目录的 [ths_daily](https://tushare.pro/document/2?doc_id=260)
日线，不是同花顺成分股快照。基线 `3868db2` 加本地修改。原始两日
Parquet SHA256：`4be8a59f6b68ec10122bd7400972c884a7555f18ba4d6a4520ee9a1f5eb81d0d`。
更新日志 `board_update_20261229_150300.log` SHA256：
`cbfb35b385381bda9fe4dae3a58c57469f6af677a676a45262ecda11e734e1c1`。
以下线上抽样为当时的内存只读结果，不是新的冻结源。各请求一次、不重试。

| 交易日 | 按日返回 | 相对上一样本的代码集合变化 | 交集里前收与上次收盘不符 |
|---|---:|---:|---:|
| 20261223 | 1872 | 未对照 | 未对照 |
| 20261224 | 1872 | 0 | 0 |
| 20261225 | 1581 | -291 | 0 |
| 20261228 | 1872 | +291 | 249 |

四次按日请求均小于 3000、无重复代码、无下一页。25 日、28 日与本地按
代码对照，收盘、前收、涨跌幅一致。28 日独有的 291 个代码在 23、24
日均出现过：875 系列 218 个、871 系列 56 个、700 系列 15 个、873 系列
2 个。另用 12 月 1 至 28 日单代码窗口核对两例：

- `875001.TI` 返回 19 行，跳过 25 日；28 日前收和 24 日收盘均为
  2501.827。支持供应商该日返回集合有缺口，不证明 291 个指数停发或新设。
- `700722.TI` 返回 20 行；25 日收盘 418.2554、28 日前收 416.4164、
  收盘 420.3228、供应商涨幅 0.9381%。原始值在按日和单代码口径均可复现。

249 个断点均在 700 系列（共有 450 个同系列代码）；227 个差异超过
0.01 点，13 个超过 10 bp，最大约 44.16 bp（以 28 日前收为分母）。
当日 close - pre_close 与 change 一致，按当日前收还原 pct_change 的最大误差
小于 0.00004 个百分点。改用上个切面的收盘，有 3 个涨跌方向改变。
不是本地丢页或简单四位小数舍入能够解释的；缺报、指数口径重算或供应商
修订的具体原因仍未知。保留原值；未经进一步核对不得把缺口补成零涨跌、
跨日拼接成连续价格或将这组差异作为模型收益。按日验收不证明横截面完整。

### 分段回填次序

原两日 4563 次请求约 620 秒；TS/DC 成员占 4452 次。通达信混合响应
在 offset=99000 分别返回 1345 和 2408 行，后者再增加 592 行就需要
处理满页边界。[tdx_member](https://tushare.pro/document/2?doc_id=377)
按日按板块抽查 `880904.TDX`，12 月 28 日 1249 个成员与隔离库集合相同。
到达上限后的重取路径只用离线测试，未在线触发。两日旧数据作为本地
输入重建 14 项，共 766747 行逐值相同；复验与再次执行均未请求接口。

1. 按[分段命令](data_ingestion.md#resumable-board-segments)先只读核验隔离根内
   `light` 八项。旧回执如包含东财，保留原始范围，不改写为新组的验收结果。
2. 核对各源目录、行情和成员，缺失日期、板块、目录数量不符或跨页重复均需定位。
3. 经授权后按各源可用起点分周倒排，避免生产时段。先轻量行情及榜单，
   再通达信、TS 成员，逐月执行 gaps 和 validate。完整切片可复用。

### 新增九项研究观察

项目 HTTPS 客户端每接口一次，无重试，未写入正式库。样本均非空且
未提示后续页。限额和真实权限仍可能变化，详见[字段与接口链接](data_ingestion.md#research-observations)。

| 优先级 | 接口 | 本轮样本 | 行数 | 接入限制 |
|---|---|---|---:|---|
| P0 | bse_mapping | 当日无日期过滤 | 248 | 旧码和新码各自唯一；非代码生效日证明 |
| P0 | new_share | 20261201 至 20261228 发行 | 6 | 两个上市日为空；CLI 按发行日分片 |
| P0 | daily_info | 20261228 | 12 | SH 9、SZ 3，口径交叠 |
| P0 | index_dailybasic | 20261228 | 38 | SH 14、SZ 12、CSI 12 |
| P1 | sw_daily | 20261228 | 439 | .SI 指数，不是个股 |
| P1 | margin_coll | 20261228、000001.SZ | 1 | 按参数表要求单证券；不尝试示例中的其他接口 |
| P2 | moneyflow_cnt_ths | 20261228 | 386 | 净额以亿元计 |
| 已停用 | moneyflow_ind_dc | 20261228 | 1102 | 历史样本：概念 576、行业 495、地域 31；净额以元计 |
| P2 | limit_step | 20261228 | 7 | 2 连板 5、3 连板 2，保留原始字段 |

后续操作员可分组试采。先核对返回行数、跳过与空响应，再决定是否扩展。
下例只用于新的隔离根；当天快照命令不回填历史。后续逐组将 `init`
换为 `update`，去掉 `--start-date` 并指定新的截止日和同一作用域。

```bash
cd /home/zhangkangle/workspaces/ashare-lgbm-quant
q=(.venv/bin/ashare-quant --config config/default.yaml data --storage-root .local/market-observations-v1)
today=$(TZ=Asia/Shanghai date +%Y%m%d)
"${q[@]}" init --dataset bse_mapping --start-date "$today" --end-date "$today"
"${q[@]}" init --dataset new_share --start-date 20261223 --end-date 20261223
"${q[@]}" init --dataset daily_info --dataset index_dailybasic --start-date 20261228 --end-date 20261228
"${q[@]}" init --dataset sw_daily --start-date 20261228 --end-date 20261228
"${q[@]}" init --dataset margin_coll --source-code 000001.SZ --start-date 20261228 --end-date 20261228
"${q[@]}" init --dataset moneyflow_cnt_ths --dataset limit_step --start-date 20261228 --end-date 20261228
"${q[@]}" validate --dataset bse_mapping --dataset new_share --dataset daily_info --dataset index_dailybasic \
  --dataset sw_daily --dataset margin_coll --dataset moneyflow_cnt_ths --dataset limit_step
```

## 首批 17 项调研记录

以下为 12 月 22 日及以前的基线与核验记录，不含上表的九项新数据。

### 一、去重范围与实际缺口

- 调研基线 `main@5038aae`。按[数据集注册表](../src/ashare_quant/data/datasets.py)的逻辑名、`endpoint`、`vip_endpoint` 对照[默认路径](../config/default.yaml) `data_on_sata/parquet/` 和 `data/parquet/` 的一级目录。核对时两份目录名集合均与该提交的 45 项一致。目录存在不证明是两份独立数据、全量、最新或已进入研究快照。之后板块新增 14 项，本轮再增加 17 项，注册数不是已入库数。
- 排除全部默认与可选项，包括日周月行情、日历、上市及更名、复权、停复牌、限价、指数日线、基金及期权基础表、六类财务表及 VIP 路径、股通、质押、解禁、回购、股东交易、龙虎榜、两融、资金流、金股、筹码、技术指标和宏观表。另排除已有专项入口的 [dividend](../src/ashare_quant/data/economic_event_sources.py) 和 [anns_d](../src/ashare_quant/data/terminal_announcement_sources.py)；专项探查不等于日常全量库。
- 以下 16 项已包含在本轮[板块行情实现与审查](data_ingestion.md#board-sources)范围，不再计入新增候选。特别是 `concept`、`concept_detail` 已映射到 `ths_index`、`ths_member`。

| 本轮已覆盖的 doc_id（按列内顺序对应） | 接口 |
|---|---|
| 555、556、557 | `ts_index`、`ts_daily`、`ts_member` |
| 355、298 | `limit_list_ths`、`limit_list_d` |
| 259、260、261 | `ths_index`、`ths_daily`、`ths_member` |
| 362、363、382 | `dc_index`、`dc_member`、`dc_daily` |
| 320、321 | `ths_hot`、`dc_hot` |
| 376、377、378 | `tdx_index`、`tdx_member`、`tdx_daily` |

本仓要解决的具体问题：

1. [Universe 构建器](../src/ashare_quant/universe/builder.py)按 `namechange` 展开含 ST 或“退”的名称区间，缺少更名数据时当前名回退仅面向最新日。名称近似与实际风险警示不必一致；应保留原口径并逐证券日对账，不能直接并集排除。
2. [行业特征限制](features.md)和[配置校验](../src/ashare_quant/config/settings.py)明确拒绝用当前行业快照训练。概念归属不能替代行业沿革；有纳入日也未必有当时可见的分类版本。
3. [本地财报核对](../src/ashare_quant/research/screening/financial.py)要求原、实际公告日均严格早于信号日。[公告复核](screening_announcements.md)另需冻结原文、首次可得和人工记录。事件表只提供核查线索，不能放宽任一门槛或进入[远程精筛](screening.md)。

## 二、候选接口及验收

**P0** 优先设计离线对账；**P1** 待版本与覆盖可证明后做分层诊断；**P2** 只有明确增量问题和预算才试；**暂缓** 表示当前缺少必要证据。每行链接为 Tushare 官方接口页，数字是文档所列积分，行数为单次上限，不是本账号实测。另见[积分与独立权限](https://tushare.pro/document/2?doc_id=290)和[更新说明](https://tushare.pro/document/1?doc_id=108)。未列出上限不表示无限制；总表和专页有差异时先核实，不据此推定授权。标称更新时间也不是实际到达证明。

### 优先核对：风险警示与财报

| 优先级、接口及权限 | 增量用途与禁区 | 时点、修订和最小反例测试 |
|---|---|---|
| P0 [stock_st · 每日 ST](https://tushare.pro/document/2?doc_id=397) 3000，1000 行 | 对照名称法，分证券日、类型报差异。仍是同供应商，不能单独认定历史状态、停牌或退市。 | 按 `trade_date` 留存 `type/type_name` 和每版日表。标称 09:20 更新，2000 年起且早期可能不全。测摘帽前后、仅含“退”、空日、恰满上限和迟补；未证完整的缺席不是非 ST。 |
| P0 补证 [st · 风险警示事件](https://tushare.pro/document/2?doc_id=423) 6000，1000 行 | 对有争议的日期查变更类型和原因；无权限则保留未决，不阻止单做日表对照。 | `pub_date` 是发布日，`imp_date` 是实施日。分别记录获知、实施与更正。测周五发布下周实施、撤销、同日冲突及缺实施日，不能提前变更状态。 |
| P0 [disclosure_date · 披露计划](https://tushare.pro/document/2?doc_id=162) 2000，6000 行 | 对账三表到达情况，提示预约变动或待核报告。预约到期不等于财报已知，实际日也不能替代财报版本。 | 按证券、报告期归组，显式取非默认 `modify_date`；`ann_date` 是最新披露公告日。分版冻结 `pre_date/actual_date`。测两次延期、实际日后补、同键改值：早期只能看到原预约。 |
| P1 [fina_audit · 审计意见](https://tushare.pro/document/2?doc_id=80) 2000，按股 | 在本地财报复核中标出需找原文的意见；无记录不表示标准意见，不自动剔除股票。 | 请求 `period` 为报告期，日期区间按公告筛选；响应 `end_date` 为报告期。按 `ann_date` 和首次可得分版。测同报告期更正、同日相反意见和空结果，冲突保持未知。 |

### 还原行业、基准与历史覆盖

| 优先级、接口及权限 | 增量用途与禁区 | 时点、修订和最小反例测试 |
|---|---|---|
| P1 [index_classify · 申万分类](https://tushare.pro/document/2?doc_id=181) 2000 | 为下项提供版本化层级字典，本身不是股票归属表。 | 按参数表和示例显式指定 `src=SW2014` 或 `SW2021`，不要依赖默认值或正文的 `scr` 拼写。各版保留层级、父子关系及来源摘要。测同码改名、跨版混用、缺父级，不能用新版补旧版。 |
| P1 [index_member_all · 申万成分](https://tushare.pro/document/2?doc_id=335) 2000，2000 行 | 先诊断行业覆盖和集中度，再评估是否有资格做行业中性研究。 | 默认 `is_new=Y`，需核对 Y、N 两组及 `in_date/out_date`，不能凭 N 推断全史。接口未给完整公告时间和分类版本选择保证；分别验证字典映射、出入日端点和当时版本。测重叠、空档、同日换业及未来更正，无法厘清只作回顾。 |
| P1 [index_weight · 指数权重](https://tushare.pro/document/2?doc_id=96) 2000 | 围绕配置中的沪深 300 做成分内外覆盖及主动暴露归因，不换 `index_daily` 收益基准或收窄 Universe。 | 月末最后交易日截面，非发布时间；核对指数代码映射和权重百分数，整期分版。测月底休市、缺月、重复成分、权重和异常及后来调入，禁止把月末名单铺到月初。 |
| P1 [bak_basic · 历史股票列表](https://tushare.pro/document/2?doc_id=262) 正式 5000，7000 行 | 交叉检查历史名称、上市日期及遗漏证券；不以其缺行判退市，也不用内含财务值替代公告。 | 2016 年起按日快照，保留后补差异。测起始年之前、后退市证券、换码和截断；区分来源范围外、键冲突与真实缺口。 |

### 交易约束与事件线索

| 优先级、接口及权限 | 增量用途与禁区 | 时点、修订和最小反例测试 |
|---|---|---|
| P1 有条件 [stk_premarket · 盘前股本](https://tushare.pro/document/2?doc_id=329) 单独开通，8000 行 | 与 `stk_limit`、`daily_basic` 对账限价和股本。差异送审，不能填补未知限价或授权成交。 | 2024-05-01 起，09:00、18:10 两次更新。按批次留版，历史重拉不能证明早版。测晚版改单侧限价、万股单位、盘前缺行；同一缺口通过标签、回测和 Paper 各自的规则验证。 |
| P2 [stk_auction_o · 历史开盘竞价](https://tushare.pro/document/2?doc_id=353) 单独开通，10000 行 | 对冻结的次日入场做事后容量诊断，不推断排队成交、不改变开盘成交价。 | 虽是开盘数据，标称交易日 20:00 才更新；分版记录迟补。测股与手、元与万元、停牌无量；改动下一交易日竞价，T 日排名和预测键必须不变。 |
| P1 [stk_alert · 重点提示](https://tushare.pro/document/2?doc_id=453) 6000，1000 行 | 给人工复核补充交易所提示清单，不自动禁买。 | 查询 `trade_date` 指提示起始日，输出 `end_date` 仅参考；未见发布时间不能倒推。测延期、范围重叠、起点早于查询窗，不能因当日查空就判已解除。 |
| P2 [stk_shock · 异常波动](https://tushare.pro/document/2?doc_id=451) 6000，1000 行 | 对照已有龙虎榜，找有异常公告但无榜单的事件，不等同违规。 | 输出 `trade_date` 为公告日，`period` 为异常期间；按可得公告版本记录。测一股多原因、跨日区间和公告补正，不倒填区间首日。 |
| P2 [stk_high_shock · 严重异常波动](https://tushare.pro/document/2?doc_id=452) 6000，1000 行 | 独立记录严重异常，不能由普通异常次数推算或认定停牌。 | 以公告及首次可得为界，修订另存。测两类同日并存及撤回，来源类型不能在去重时丢失。 |
| P2 [stk_seasoned · 增发进程](https://tushare.pro/document/2?doc_id=494) 2000，3000 行 | 补充解禁表之前的融资计划、变更和终止线索，不推断对价、持仓或权益。 | `first_ann_date` 不使最终 `cur_stage`、实际股数提前可见。按每一节点公告及观测版本拆分。测多方案、延期后终止、预案与实际数量不同；无法还原阶段则只看当前。 |

### 持有人、流动性与预期

| 优先级、接口及权限 | 增量用途与禁区 | 时点、修订和最小反例测试 |
|---|---|---|
| P1 [stk_holdernumber · 股东户数](https://tushare.pro/document/2?doc_id=166) 2000，3000 行 | 与股东交易互补，观察持有人分散度及披露偏差，不插值成每日真值。 | 不定期公布。请求 `enddate` 是统计截止，`end_date` 是公告查询上界；响应 `end_date` 为统计截止。按公告可得版本对齐。测迟发、同截止日追更、空值和长期未报。 |
| P2 [top10_floatholders · 十大流通股东](https://tushare.pro/document/2?doc_id=62) 2000，按股 | 分析集中度，不把退出前十视为清仓。 | 报告期筛选后按公告可得时刻整组留版。测同名异主体、榜单不全、`hold_ratio` 与 `hold_float_ratio` 分母混用、更正名单残留旧成员。 |
| P2 [fund_portfolio · 公募持仓](https://tushare.pro/document/2?doc_id=121) 5000 起 | 与基金行情分开，研究已披露持仓的重合度，不代表实时资金流。 | 季末是持仓截止，`ann_date` 后按实际可得版本用。测基金 `ts_code` 与证券 `symbol` 颠倒、同季分批披露、份额重复、更正或部分覆盖；未列不置零。 |
| P2 [block_trade · 大宗交易](https://tushare.pro/document/2?doc_id=161) 2000，1000 行 | 核查解禁前后大额转让及折溢价，营业部不等于最终持有人，成交价不是策略可用报价。 | 交易日不等于发布时间。按可得批次保留原行及重数，缺唯一流水号时不能仅按证券日去重。测同价多笔、重复拉取、撤回及万股、万元换算。 |
| P2 [report_rc · 卖方盈利预测](https://tushare.pro/document/2?doc_id=292) 2000 试用每日 10 次，正式 8000，3000 行 | 补月度金股没有的预测修订与分歧；先查覆盖偏差，不作目标价指令。 | 标称当日 21:15、次日 09:15 更新。显式取 `create_time`，区分研报日、预测期、供应商更新时间与本地可得。测同机构多期、跨页、次晨新增不进入前晚截面。 |
| 暂缓 [stk_surv · 机构调研](https://tushare.pro/document/2?doc_id=275) 5000，400 行 | 仅定位后续公告，人员及正文不外发；优先级低于有明确公告字段的事件。 | `surv_date` 为活动日期，输出字段不足以证明披露时点。测活动后多日公告、重复参会者、分页缺失及补录；无当时可得证据不入历史截面。 |

### 本账号单次探测结果

通过[官方 HTTPS](https://tushare.pro/document/1?doc_id=130)在内存中核验，未执行回填或写入正式库。全部 HTTP 200、业务码 0；表内为返回行数，不是全历史总数。“+”指服务端报告还有数据，未请求下一页。非空 14 项；其余 3 项仅证实该次请求未被拒绝、表头可读。限额和权限可能变化，不能仅凭 8000 积分或 HTTP 状态推定可用性。

| 批次 | 接口 | 本次取样（不代表 CLI 默认窗口） | 返回 | 复核重点 |
|---|---|---|---:|---|
| P0 | stock_st | trade_date=20250813 | 10+ | 类型和日期 |
| P0 | st | pub_date=20260127 | 1 | imp_date=20260128，不混用 |
| P0 | disclosure_date | ann_date=20251231 | 10+ | 指定 modify_date，样本中为空 |
| P1 | fina_audit | 000001.SZ，2025 年 3 月 | 1 | 20250315 公告，20241231 报告期 |
| P1 | index_classify | SW2021 / L1 | 31 | 尚未实测其余版本与层级 |
| P1 | index_member_all | 000001.SZ，is_new=Y | 1 | 未实测 N 组 |
| P1 | index_weight | 000300.SH，2025 年 3 月 | 300 | 截面日 20250331 |
| P1 | bak_basic | trade_date=20250331 | 10+ | 历史代码、名称及上市日 |
| P1 | stk_alert | trade_date=20260311 | 0 | 待验证非空 start_date |
| P1 | stk_holdernumber | ann_date=20250430 | 10+ | 公告和统计截止分列 |
| P2 | stk_shock | trade_date=20260416 | 10+ | 公告日及异常期间 |
| P2 | stk_high_shock | trade_date=20260227 | 1 | 与一般异常分开 |
| P2 | stk_seasoned | ann_date=20260910 | 0 | 待验证非空进程行 |
| P2 | top10_floatholders | 000001.SZ，period=20250331 | 10 | ann_date=20250419 |
| P2 | fund_portfolio | 110011.OF，period=20250331 | 0 | 待验证非空基金和持仓标识 |
| P2 | block_trade | trade_date=20250331 | 10+ | 保留相同观察重数 |
| P2 | report_rc | report_date=20220429 | 10+ | 显式取 create_time |

未尝试单独开通的 `stk_premarket`、`stk_auction_o` 和暂缓的 `stk_surv`。此次没有通过 CLI 对真实源分页或落盘；权限探测与模拟响应通过 CLI、服务、存储、复读验证是两类不同的验收。需要对空样本另选有已知披露的公开日期或季度，先核对筛选参数，再申请小样本验证；不能据此填零或删除旧版。

## 三、从采集到下游的验收

已实现[研究源分片与版本记录](../src/ashare_quant/data/research_feeds.py)、[受限传输](../src/ashare_quant/data/research_transport.py)和落盘复读检查。对有数据的分片记录本地首次观察时刻；空响应不建版本，也不证明没有事件。以下涉及正式覆盖、完整发布历史、不可变快照、下游对账和模型应用的工作尚待单独验收。

1. **复用现有链路。** [data init/update](../src/ashare_quant/cli/__init__.py) → [DataIngestionService](../src/ashare_quant/data/ingestion.py) → [TushareClient](../src/ashare_quant/data/tushare_client.py) → [ParquetDataStore](../src/ashare_quant/data/storage.py) → 校验、快照、指定读取器。默认关闭新源，显式限定证券、日期、字段和请求数，不改默认必需集。研究临时根隔离数据、日志和副作用，测试注入临时锁；改存储路径不解除真实写锁。
2. **不把请求成功当成覆盖。** 先冻结请求分母，区分交易会话、自然日公告、报告期和月度截面。校验返回日期、代码、字段、单位和重复键。满上限须按文档允许的维度拆分或验证翻页终点，无法排除截断即停止。模拟权限不足不重试、限流退避、中途断页、空批、重跑及删除更正。空响应、无权、超时、确认无事件各自计数。见[客户端测试](../tests/test_tushare_client.py)、[分页与上限测试](../tests/test_extended_datasets.py)。
3. **还原当时可见版本。** 分别记录报告期或事件日、生效区间、公布时刻、供应商更新时间、带时区的首次可得、修订关系和内容摘要。信号截止前必须已获知该版，状态类还须已经生效；计划可以提前知道，不能当作已实施。只有日期不能证明当日已知，不能用今天的重拉或固定滞后一日伪造旧版本。保留完整批次、缺失原因与撤回证据；滚动回拉、同键覆盖和修缺口都不是版本库。见[采集边界](data_ingestion.md)。
4. **独立发布与回读。** [现有快照依赖](../config/research_source_snapshot_contract.json)不自动包含新表。正式消费前单独审议依赖与版本变更，使用生产写入方实际锁或已验证不可变代次，清点前后完整库存、物理冻结、暂存回读、原子发布、清单最后写。旧版不升级；路径和抓取运行时间不作逻辑身份。按明确 ID 和哈希重读，验证旧版、空批、变更批、篡改和代次混杂均按契约处理。见[快照测试](../tests/test_research_source_snapshot.py)。
5. **证明不泄漏。** 由[研究政策](../config/research_policy.yaml)经仓库 API 判定窗口和允许的用途，不以历史留出为全新样本，不用前瞻锁箱做探索。沿冻结交易日历扰动截止后的状态、公告、行业、收益和执行尾部，早期版本、特征、候选顺序及冻结预测键须不变；标签后挂，建模与执行根分开。仅在另获授权后，才按[验证契约](research_validation.md)做时序覆盖、冗余、IC/Rank IC、稳定性、换手和同键消融；不在此阶段加因子、调阈值或宣称收益。

### 最小数据试点：两张差异表

- **ST 表。** 合成跨周末、换名、撤销警示、后退市与旧新代码并存的样例。由[现有 Universe 测试入口](../tests/test_universe.py)生成原始判断；独立按冻结的上市证券会话网格左接日表及可选事件，并另列网格外来源键。逐键分为一致、仅名称、仅日表、来源不完整或冲突，附两侧证据和生效边界。没有事件权限不得假装已核因。验收要求所有输入键和差异能逐一回溯、无重复、未决不改 `is_st`，原 Universe 不变。
- **披露表。** 合成一家公司两次延期和另一家公司三表不同步，按三个截止时刻回读。列出当时预约、当时已知实际日、可用报表版本、缺表与待核原因。以[本地消费者测试](../tests/test_screening_financial.py)复核同日公告、后续更正和无数据；历史视图不变，未知不升级为“已披露完整”，远程请求无新增字段。
- **停止点。** 人工预设的差异和未知应全部命中，重放相同输入得到相同内容，改晚版不改早版。任何漏键、误判、版本不可追溯或写入受保护状态都阻断下一步。通过仅可申请小范围数据质量核验；若只能复述已有字段且无新增可核差异，不扩大采集。

## 四、Tushare 官方 MCP 与 Codex

### 已证实和未证实的能力

[Tushare 官方 MCP 指南 553](https://tushare.pro/document/1?doc_id=553)描述的是供应商托管的远程金融数据服务，支持 SSE 和 Streamable HTTP，无需本地部署第三方同名服务。平台官方连接器和自定义 MCP 是两种入口，仍受账号及目标接口权限约束；部分上架平台提供只读 OAuth，另一些用 Token。[Tushare Skills 说明](https://tushare.pro/document/1?doc_id=554)区分了任务流程说明与取数通道，二者都不是新增数据授权。

[MCP 架构](https://modelcontextprotocol.io/docs/learn/architecture)和[工具规范](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)区分客户端、服务端、发现工具（`tools/list`）和调用工具（`tools/call`）。工具发现也会联网，不能把它当成本地静态检查。[Codex MCP 指南](https://developers.openai.com/codex/mcp/)说明客户端支持 STDIO 与 Streamable HTTP。与 Tushare 有公开依据的传输交集是后者；不由此推断仅 SSE 的地址能用。

**远程发现已验证，业务取数未验证。** 操作员授权的单次握手：initialize HTTP 200，协议 2025-06-18，initialized 202，tools/list 200，返回 300 项，无后续游标。没有调用远程业务工具。工具可见不等于有权限、免费、返回结构符合预期或与 SDK 分页等价。公开资料未证实自定义地址支持 Codex OAuth、独立限权或可审计的历史快照。

| 决策维度 | [Python SDK](https://tushare.pro/document/1?doc_id=131) + 本仓批量链 | 远程 MCP |
|---|---|---|
| 最合适的问题 | 固定接口、日期分片、批量回补、持续更新及可重放的下游读取 | 人工临时复核一个字段、一段日历或一次差异；减少一次性查询代码是否值得，需实测 |
| 覆盖与失败 | 已有全局及端点限速、错误分类、退避和部分上限检查；仍须查丢页、晚到和同键覆盖 | 先验证工具参数、截断、底层请求数及结构化返回；自然语言摘要、工具成功或 SDK 与 MCP 一致均不证明全量 |
| 复现与泄露面 | 按既有存储、来源冻结和读取器审计；SDK 本身也不能重构已覆盖历史 | 参数会到远端，结果可能进入模型上下文；工具描述、版本和结果可变，不自动具有仓库来源证明 |
| 决策 | 保留为批量采集和正式研究入口 | 非必需；不作 SDK 失败时的兜底，不挂生产、精筛、定时任务、回测、Paper 或订单 |

### 本地接入与权限边界

仅在本机受信任项目中注册 [stdio 桥接](../scripts/tushare_mcp.py)。不是全局 Codex 服务，也不是生产代理。操作员已批准收紧并迁移供应商配置；项目内旧文件名与本机 `.codex/config.toml` 已忽略，不得提交。新机器按以下方式单独配置：

1. 用当前用户的专用目录 `~/.config/ashare-lgbm-quant/`（0700），在其中将官方原始单服务器 JSON 保存为 `tushare_mcp_server.json`（0600，普通文件、单链接）。不要放在仓库、命令参数、日志、环境快照或对话。桥仅接受官方 HTTPS 路径和单个认证参数，拒绝其他主机、重定向、环境代理及命令型配置。不会为批量采集自动提供凭据。
2. 审查脚本，确认项目可信后，在本机项目的 `.codex/config.toml` 使用下面的[配置字段](https://developers.openai.com/codex/config-reference/)，把两处示例根换成该项目实际绝对路径。已有其他配置时合并，不覆盖。不要使用全局注册方式。

```toml
[mcp_servers.tushare_research]
command = "/absolute/project/.venv/bin/python"
args = ["-I", "/absolute/project/scripts/tushare_mcp.py"]
enabled_tools = ["trade_cal", "daily"]
default_tools_approval_mode = "prompt"
tool_timeout_sec = 60
```

3. 在项目根运行 `codex mcp get tushare_research` 核对 stdio、两个工具及逐次提示，重启项目会话后检查工具。启动、本地握手和本地列工具只使用静态清单，不读凭据或联网。若审批策略未生效，不执行查询。禁用时在本机表中设置 `enabled = false`，重启客户端；怀疑泄密立即撤销或轮换凭据。
4. 每次获准调用只发固定参数。上交所 `trade_cal` 取含休市日在内的连续 1–7 天、四列；`daily` 取一个沪深北代码的一天、七列。禁止传账户、候选池、持仓、订单、内部文件或研究策略。桥接用 Streamable HTTP 协商、列一次上游工具、比对指定工具输入 schema 摘要，随后至多发一次业务调用，不重试。拒绝未识别的响应、日历漏行、前序链断裂、额外字段和越界数据，不转发原始异常或上游指令。单日日线空数组不是停牌证明；日历首日前序仍需独立锚点。
5. **剩余风险。** 官方 JSON 使用带 Token 的查询串，不是 [OAuth Bearer](https://modelcontextprotocol.io/specification/2025-11-25/basic/authorization)。本地桥避免含密 URL 写入 Codex 配置，不能消除供应商侧日志风险，也不能替代主机用户隔离。不要开 HTTP 调试日志。真实查询必须逐次授权、与采集错峰、保持单一稳定出口，结果可能进入模型上下文。[远程工具风险](https://developers.openai.com/api/docs/guides/tools-connectors-mcp/)同样适用。不能接受该风险时禁用桥并等待受支持的只读授权方式。

### MCP 试点：一次日历缺口能否更快查清

**问题：** 能否更快区分正常休市、日历漏行和前序开市日错误？选已接入的[交易日历 trade_cal](https://tushare.pro/document/2?doc_id=26)作 SDK 对照，不是新增接口，也不需要股价、真实候选或持仓。完整自然日历中休市也应有行且 `is_open=0`，缺行只能报告覆盖未知。两条通道同源，只检验查询可核性和人工成本，不作独立市场证据。

| 阶段 | 限定操作与验收 | 不通过时 |
|---|---|---|
| A：离线设计 | 仅用合成的跨休市 7 个自然日、SSE、全日历，不过滤休市。预置正常、漏日、重复键、错误 `pretrade_date`、无权、截断、含诱导指令的返回；SDK 模拟结果与模拟工具返回走同一规范化核对。首日前序用已知锚点。 | 应能区分正常休市与未知，所有异常应被准确标明，零外呼、零自动执行。不通过只修订设计。 |
| B：仅发现，另批 | 认证、安全和用途审批齐备后才允许一次有界工具目录检查，预先约定发现请求上限，不取业务数据。核实真实工具名、参数 schema、能否限定上交所（`exchange=SSE`）和四列、结果上限与底层调用预算；锁定工具摘要再审。 | 无日历能力、只能返回摘要、权限过宽、目录不全或规则不透明即停，不改试别的付费接口。 |
| C：只读对照，再批 | 仅在明确允许两通道、已有权限且零新增费用时，预先批准一个政策允许的公开历史窗口。与生产错峰、同一稳定出口串行；SDK 和 MCP 各至多一次业务请求，禁止自动重试或扩窗。按 `exchange, cal_date` 对键，逐行比对 `is_open, pretrade_date`；固定日期格式、空值和排序后比摘要。 | 7 日键齐全且唯一、四列逐值相符、前序链与独立预审锚点一致、无额外调用和敏感外发才算技术通过。截断、差异或不可计量均停止，不回写日历或补洞。 |
| D：是否保留 | 对同一组盲化合成故障，交叉安排 SDK 与工具两种操作，记录正确定位数、复核总用时（含审批、脱敏）、人工步骤及额外成本。 | 只有准确率不降、总用时和人工步骤均减少、无新增费用与安全例外才建议保留人工按需入口；否则维持 SDK。单次通过不授权常开。 |

**进度：** 本地桥与[模拟测试](../tests/test_tushare_mcp.py)已经覆盖参数、日历缺口、异常响应、握手与工具变更；远程仅完成 B 的发现部分。A 的跨通道一致性与独立首日锚点、C 的真实业务查询及 D 的效率对照尚未验收。不要以目录可见替代业务成功。下一步先离线审阅 ST 差异表的合成证券日清单，MCP 对照单独申请。
