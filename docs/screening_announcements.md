# 精筛操作卡的本地公告复核

[精筛操作说明](screening.md) · [巨潮公告采集契约](official_announcement_acquisition.md) · [复核读取器](../src/ashare_quant/research/screening/announcements.py)

该模块只读取已冻结的巨潮资讯公告和逐股人工复核记录。无联网、自动分类、选股或下单动作。公告类别、标题和关键词命中都不能证明经济风险。正文、标题、链接及审核人不进入呈现文本或远程提示。

## 可用来源与缺口

使用 `official_announcement_source_v3` 查询及采集包。采集契约能重放证券代码、交易所、分页、原始响应与 PDF。它没有记录本系统的首次可得时刻，也不给出人工风险结论。这两项需要有据可查的人工声明。没有这种记录时，报告保留“公告覆盖未知”。时间与审核人是运营方的声明，读取器不能独立证明声明真实，也不根据机器文件时间倒推。

历史终止事件补证的 `anns_d` 查询按终止日向前和向后检索，不能充当逐日公告库。业绩预告、快报、解禁和持股变动等原始表也不提供这一套公告原文、首次可得时间和覆盖证明。

## 按证券和信号日登记

1. 在配置的 `paths.reports/official_announcements/` 内使用现有采集契约及独立的来源标识。查询须精确匹配含交易所后缀的证券代码，结束日为信号日，不设类别或关键词过滤。明确查询起始日。父发现包和子采集包均须保留原位，禁止路径跳转。读取器按指定身份重放校验，不自动选择目录中的其他包。
2. 核对完整分页、每一行的有效 PDF 及引用页。单次采集最多 30 个公告 ID。查询行数超过采集上限、部分下载、零条响应、缺原文或未核完全部记录时，保持覆盖未知。
3. 在有依据且人工逐条复核完成时，按 `paths.reports/official_announcements/screening/YYYYMMDD/证券代码.json` 提供一份独立记录，例如信号日为 20240705 时文件名可为 `688598.SH.json`。保留历史输入，勿将后来的复核回填到旧信号。记录按下表填写，完整的可执行合成样本见[离线测试](../tests/test_screening_announcements.py)。

| 顶层字段 | 要求 |
|---|---|
| `contract` | 固定为 `screening_announcement_review_v1` |
| `ts_code`、`as_of` | 与文件名及日期目录一致，日期为 `YYYYMMDD` |
| `source` | 相对 `paths.reports/official_announcements/` 的采集包目录，含完整工件 ID |
| `manifest_sha256` | 上述采集包内 `manifest.json` 原始字节的 SHA-256 |
| `first_available_at` | 完整采集包首次可得的时刻，带时区的 ISO 8601 时间，例如 `2024-07-05T14:00:00+08:00`。上海日期须为信号日，且不早于包中任一公告公开时间 |
| `reviewed_at`、`reviewed_by` | 带时区的复核完成时刻以及非空审核人。完成时间须在首次可得之后或相同，且不晚于上海时间信号日 15:00 |
| `findings` | 数组，与 `announcement_catalog.parquet` 的公告逐行一一对应，不允许缺项或重复 |

| 每条 finding 的字段 | 要求 |
|---|---|
| `row_sha256` | 目录表中的 `raw_row_hash`，绑定原始公告行 |
| `document_sha256`、`page` | 对应 PDF 的完整摘要及原文页码，页码从 1 开始 |
| `decision` | `earnings` 业绩风险、`unlock` 限售解禁、`sale` 股东减持、`material` 重大风险、`not_relevant` 未发现上述相关项、`withdrawn` 撤销 |
| `replaces` | 原始公告填 JSON 的 `null`。更正或撤销填被替代行的 `row_sha256`。被替代行须在同一采集包中、披露严格更早且未撤销。禁止分叉 |

人工复核须确认引用页的语义和更正关系。读取器校验页码、哈希和时序，不自动解释 PDF。结果只呈现尚未被替代的结论。即使完成全部审核，“未发现相关项”也只适用于该机构查询所覆盖的记录，查询之后的变动仍待核实。复核标识是除 `source` 路径以外的复核内容摘要，包含来源清单哈希。

## 离线核验

在项目根目录运行。测试生成临时 CNINFO 响应和 PDF，使用现有 Poppler 校验工具，不接入提供方。

```bash
.venv/bin/python -m pytest -q --tb=short tests/test_screening_announcements.py tests/test_official_announcement_acquisition.py
```

查看完整的 JSON Schema 可使用以下只读命令。

```bash
.venv/bin/python -c 'import json; from ashare_quant.research.screening.announcements import AnnouncementReview; print(json.dumps(AnnouncementReview.model_json_schema(), indent=2))'
```
