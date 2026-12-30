# rie-eval

[English](README.md) | [简体中文](README_CN.md)

[![CI](https://github.com/dioxuspress/rie-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/dioxuspress/rie-eval/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-2024_Edition-orange.svg)](https://www.rust-lang.org/)
[![Zero unwrap()](https://img.shields.io/badge/unwrap()%2Fexpect()-0_denied-brightgreen.svg)](Cargo.toml)

**全仓零 `unwrap()`、可 100% 离线复现的纯 Rust 四层 LLM/Agent 评估与共形护栏引擎**——贯通 **L1 确定性程序门禁**（严格 `deny_unknown_fields` Schema、只读 SQL 门禁、跨量纲数值与引用溯源、`SHA-256` 幂等缓存）、**L2 词法与领域计算核**（中英技术混合分词、滚动 DP `ROUGE-L`、Okapi `BM25`、组合子句极性 Diff、RAG `nDCG@k`/ALCE、纯 Rust HTML 表格 DOM + 精确 Zhang-Shasha `TEDS`、`O(T)` Agent 轨迹病理 FSM 与 Merkle 终态差异）、**L3A 双核原生 Rust 多维 `Jev` 期望打分护栏**（**Candle `0.11.0`** + **Burn `0.22.1 Flex`**）叠加 **`MAP Platt` 校准与蒙德里安分裂共形双阈值** $(\tau_{\text{low}}, \tau_{\text{high}})$、**L3B Tokio 两级信号量灰区升级**，以及 **L4 统计元评估与漂移探针**（`Rogan-Gladen`、`PPI++`、精确配对 McNemar、分层成对 Bootstrap、含平局 `Davidson-Bradley-Terry` MLE、防溢出 `Pass@k` / `Pass^k` MVUE、Cohen's $\kappa$ / PABAK、支持缺失值的 Krippendorff's $\alpha$ 与 `PSI / Jeffreys KL`）。

`rie-eval` 沿真实依赖边界拆分为 **3-Crate Rust 2024 Cargo Workspace**（`rie-eval-core` 零 ML/异步/HTTP 依赖、`rie-eval-jev` 隔离 Candle/Burn 张量引擎、`rie-eval` 装配 Tokio 四层短路级联、PyTorch L4 黄金校验器与 7 子命令生产 CLI，stripped Release 单体二进制仅 **`5.94 MiB`**）。全仓强制开启 `clippy::unwrap_used = "deny"`、`clippy::expect_used = "deny"`、`clippy::undocumented_unsafe_blocks = "deny"` 与 `rust::unsafe_op_in_unsafe_fn = "deny"`。全部 **16 项离线单测与集成测试** 以及云端 NVIDIA L4 PyTorch IEEE-754 FP32 黄金对账与压测账本均无需 Python 运行时、无需外部 API Key、零网络依赖即可本地一键复现。

- **配套八章 32 课实战专栏**：[《模型与 Agent 评估体系实战》](https://rustineverything.app/course/ai-evaluation)
- **姊妹自治 Agent 运行时**：[`dioxuspress/rie-agent`](https://github.com/dioxuspress/rie-agent)（`rie-agent × rie-eval` 执行+评估闭环护栏）
- **工程架构案例剖析**：[rustineverything.app/case/rie-agent-eval](https://rustineverything.app/case/rie-agent-eval)
- **数学原理与底层源码卷**：[概率校准与 ECE](https://rustineverything.app/ai/math/proper-scoring-calibration-ece) · [Bradley-Terry 与 nDCG](https://rustineverything.app/ai/math/bradley-terry-plackett-luce-ndcg) · [`burn`](https://rustineverything.app/docs/burn) · [`candle`](https://rustineverything.app/docs/candle) · [`tokio`](https://rustineverything.app/docs/tokio) · [`reqwest`](https://rustineverything.app/docs/reqwest) · [`tantivy`](https://rustineverything.app/docs/tantivy)

---

## 系统架构全景

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/arch.dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/arch.light.svg">
  <img alt="rie-eval v1.0.0 纯 Rust 四层 LLM 与 Agent 评估及共形护栏架构图" src="docs/images/arch.light.svg">
</picture>

---

## Workspace 结构（3 个解耦 Crate）

| Crate | 职责边界 | 解耦保证 | 测试数 |
| :--- | :--- | :--- | :---: |
| [`rie-eval-core`](crates/rie-eval-core) | 零 ML / 零异步纯 Rust 评估与统计内核：L1 严格 Schema/SQL/跨量纲数字与引用溯源 + `Sha256EvalCache`；L2 中英代码混合分词、EM、Token-F1、`ROUGE-L`、Okapi `BM25`、双重否定极性 Diff；RAG `nDCG@k`/MRR/ALCE + 纯 Rust HTML 表格 DOM 与精确 Zhang-Shasha `TEDS` + 2D `IoU`/`GIoU`；`O(T)` Agent 轨迹病理 FSM 与 Merkle 终态差异；`Rogan-Gladen`、`PPI++`、Wilson/McNemar/MDE/分层成对 Bootstrap、`MAP Platt`、ECE/Brier/AURC、蒙德里安共形双阈值、`Davidson-BT` MLE、`Pass@k`/`Pass^k` MVUE、$\kappa$/PABAK/缺失值 Krippendorff's $\alpha$、`PSI`/`Jeffreys KL` | **仅依赖 `serde`、`serde_json`、`sha2`**——零 `burn`、`candle`、`tokio`、`reqwest`、`regex`、`rand`（CI 通过 `cargo tree` 硬门禁锁定） | `12` 单测 |
| [`rie-eval-jev`](crates/rie-eval-jev) | 原生双核 L3A 多维 `Jev` 期望打分护栏头（**Candle `0.11.0`** `CandleMultiAspectJev` + **Burn `0.22.1 Flex`** `BurnMultiAspectJev`），内置二参数 Platt 校准与蒙德里安分裂共形对账 | **零 `tokio` / `reqwest` 依赖**（可独立 `cargo check -p rie-eval-jev`） | `1` 单测 |
| [`rie-eval`](crates/rie-eval) | Tokio 两级信号量四层短路级联运行时、`HttpL3bJudgeClient`（`reqwest` `rustls-tls` + 本地 `.no_proxy()` 隔离测试）、CI PR 回归阻断 Markdown 报表、NVIDIA L4 PyTorch 黄金夹具校验器（`fixtures/rie_eval_v1_golden_fixture.json`）、离线压测套件与 7 子命令生产 CLI（stripped Release `5.94 MiB`） | 仅在最外层组合 `rie-eval-core` + `rie-eval-jev` | `3` 集成/库测 |

---

## 云端 PyTorch L4 黄金对账与离线 Release 实测账本

以下全部指标均由 `python3 scripts/run_offline_benchmarks.py --profile release` 实机跑出并落盘于 [`benchmarks/offline_metrics.json`](benchmarks/offline_metrics.json)（`rustc 1.101.0`，100% 离线，0 失败），并逐项对账随仓冻结的云端 NVIDIA L4 PyTorch IEEE-754 FP32 黄金夹具（[`fixtures/rie_eval_v1_golden_fixture.json`](fixtures/rie_eval_v1_golden_fixture.json)，由 [`reference/python/export_rie_eval_v1_golden.py`](reference/python/export_rie_eval_v1_golden.py) 导出）：

### 1. 跨语言数值对账（vs NVIDIA L4 `pytorch_2.14.1+cu130`）

| 对账核 | vs PyTorch L4 最大绝对误差 | 门禁红线 | 结果 |
| :--- | :---: | :---: | :---: |
| **L3A `Candle 0.11` 多维 `Jev` 校准概率** | **`1.49 × 10⁻⁷`** | `< 1.0 × 10⁻⁶` | PASS |
| **L3A `Burn 0.22.1 Flex` 多维 `Jev` 校准概率** | **`1.19 × 10⁻⁷`** | `< 1.0 × 10⁻⁶` | PASS |
| **`Candle` vs `Burn Flex` 双核一致性偏差** | **`1.49 × 10⁻⁷`** | `< 1.0 × 10⁻⁶` | PASS |
| **`Davidson-Bradley-Terry` 132 场 MLE（`theta` / `Elo`）** | **`5.55 × 10⁻¹⁷`** / **`0.0`** | `< 1.0 × 10⁻⁹` | PASS |
| **`Pass@k` / `Pass^k` MVUE（防溢出组合比）** | **`1.11 × 10⁻¹⁶`** | `< 1.0 × 10⁻¹²` | PASS |
| **Cohen's $\kappa$ / 缺失值 Krippendorff's $\alpha$（Ordinal）** | **`0.0`** / **`1.11 × 10⁻¹⁶`** | `< 1.0 × 10⁻¹²` | PASS |
| **$\| \text{PSI} - \text{Jeffreys 对称 KL} \|$ 恒等式** | **`1.11 × 10⁻¹⁶`** | `< 1.0 × 10⁻¹²` | PASS |
| **四层短路级联重放（9 条黄金用例 + Mock L3B）** | **`9/9` 命中 · `κ = 1.0000`** | `cache_hits = 1`，`L3B = 22.2%` | PASS |

### 2. 原生 Rust Release 微基准与万题漏斗经济账

| 基准模块 | Release 平均延迟 | 吞吐量 | 工程说明 |
| :--- | :---: | :---: | :--- |
| **L1 严格 Schema + SQL + 跨量纲数字溯源** | **`4.52 µs / 条`** | `221,244 / s` | 支持 `49,152 KiB == 48 MiB` 换算与 `[1..=N]` 引用越界拦截 |
| **`SHA-256` 幂等评测缓存命中** | **`0.794 µs / 次`** | `1,260,127 / s` | 重复样本亚微秒确定性短路 |
| **L2 Okapi BM25 + ROUGE-L + 极性 Diff** | **`19.17 µs / 条`** | `52,161 / s` | 识别双重否定等价并拦截局部极性翻转 |
| **L3A `Candle 0.11` 多维 `Jev`（batch=16）** | **`2.82 µs / 条`** | `354,052 / s` | 4 维 × 5 档 Softmax 期望打分 + Platt 校准 |
| **L3A `Burn 0.22.1 Flex` 多维 `Jev`（batch=16）** | **`0.42 µs / 条`** | `2,387,644 / s` | SIMD CPU 后端，与 PyTorch L4 误差仅 `1.19e-7` |
| **`Davidson-BT` 132 场阻尼牛顿 MLE** | **`164.25 µs / 次`** | `6,088 / s` | 5 步牛顿迭代收敛（`grad_inf = 9.52e-15`） |
| **RAG `nDCG@k`/ALCE + Zhang-Shasha `TEDS`** | **`37.66 µs / 条`** | `26,555 / s` | 错行 HTML 表格：`TEDS = 0.3552` 识破 `Token-F1 = 1.0000` 幻觉 |
| **Agent 轨迹病理 FSM + 终态 Merkle Diff** | **`4.91 µs / 条`** | `203,650 / s` | 捕获 Ping-Pong 死循环、盲目重试、`test_*` 篡改与终态校验 |
| **万题四层金字塔账单（并发 32 vs 全量 L3B）** | **`75.21 s`** vs `578.13 s` | **`$8.69`** vs `$65.00` | 降本 **`7.48×`** · 提速 **`7.69×`** · 仅 **`12.67%`** 升级 L3B |
| **Release 单体产物（`rie-eval`）** | — | **`5.94 MiB`** | 零 Python 依赖单一可执行文件，内置全部 7 个 CLI 子命令 |

---

## 快速上手（100% 离线）

### 1. 格式校验、零 `unwrap()` Clippy、三 Crate 边界检查与全量 16 项测试

```bash
git clone https://github.com/dioxuspress/rie-eval.git && cd rie-eval
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo check -p rie-eval-core --all-targets
cargo check -p rie-eval-jev --all-targets
cargo test --workspace
```

### 2. 运行 7 个开箱即用生产 CLI 子命令

```bash
# 构建 stripped Release 二进制（5.94 MiB）
cargo build --release -p rie-eval --bin rie-eval

# 1) 全链路 PyTorch L4 黄金对账（双核 Jev + Davidson-BT + Pass^k + κ/α + PSI + 四层级联）
./target/release/rie-eval verify-golden

# 2) 运行四层短路级联并输出 CI PR Markdown 回归门禁报表
./target/release/rie-eval cascade --markdown

# 3) 求解含平局 Davidson-Bradley-Terry MLE Elo 天梯（支持 --input <json>）
./target/release/rie-eval arena

# 4) 计算无偏 Pass@k 与 Pass^k MVUE，定量暴露朴素插件法的 Jensen 乐观偏置
./target/release/rie-eval pass-k --n 8 --c 6 --k 5

# 5) 运行 PSI / Jeffreys 对称 KL 分布漂移探针（支持 --input <json>）
./target/release/rie-eval drift

# 6) 计算精确 Zhang-Shasha HTML 表格 TEDS 对比朴素 Bag-Token-F1（支持 --pred/@file --gt/@file）
./target/release/rie-eval teds --demo

# 7) 运行全链路离线微基准与万题漏斗经济账校验
./target/release/rie-eval bench
```

### 3. 复现并锁定离线基准账本

```bash
# Release 模式运行微基准与全量对账门禁，刷新 benchmarks/offline_metrics.json
python3 scripts/run_offline_benchmarks.py --profile release

# CI 快速校验模式（不改写 benchmarks/offline_metrics.json）
python3 scripts/run_offline_benchmarks.py --profile debug --verify-only
```

---

## 全 8 章核心评估不变量一览

配套 8 章实战专栏中的全部工程陷阱与统计红线均已固化为可复用的零 `unwrap()` Rust 内核与离线测试：

1. **L1 程序化门禁与跨量纲溯源（`gates.rs`）**：拦截未知 JSON 字段、非只读 SQL、白名单外幻觉 URL、`[1..=N]` 越界引用、金丝雀密钥泄露及量纲失真（`ERR_UNIT_SCALE_DISTORTION`），同时精确识别合法单位换算（`49,152 KiB == 48 MiB`）与单步算术推导。
2. **L2 词法与组合极性 Diff（`lexical.rs`）**：中英代码混合分词器、多重集 Token-F1、`O(min(m,n))` 滚动 DP `ROUGE-L`、Tantivy 同款 Okapi `BM25`，以及乘性否定作用域判定——区分合法双重否定等价（`严禁关闭 == 必须开启`）与真实语义极性反转。
3. **统计显著性与无偏估计（`stats.rs`）**：`Rogan-Gladen` 裁判偏置修正、`PPI++` 预测驱动方差缩减置信区间、Wilson CI、防溢出 log-gamma 精确配对 McNemar、MDE 最小可检出效应样本量与确定性 `SplitMix64` 分层成对 Bootstrap。
4. **L3A 原生双核 `Jev` 与蒙德里安共形护栏（`rie-eval-jev`、`stats.rs`）**：同构 `Candle 0.11` 与 `Burn 0.22.1 Flex` 4×5 期望打分头、斜率正则化二参数 `MAP Platt` 重校准（用于救回 `W4` 量化裁判漂移）、`ECE`/`Brier`/`NLL`/`AURC` 以及有限样本 **蒙德里安分裂共形** $(\tau_{\text{low}}, \tau_{\text{high}})$ 灰区延迟路由。
5. **RAG 四联诊断与精确 Zhang-Shasha `TEDS`（`rag_teds.rs`）**：`nDCG@k`、`MRR`、`Context Precision@K`、Markdown AST 分块完整性审计（防截断代码围栏与表格）、留一法 `ALCE` 引用召回/精度、纯 Rust HTML 表格 DOM 解析 + 精确 Zhang-Shasha 树编辑距离（错行表格 `TEDS = 0.3552` 直接击穿 `Bag-Token-F1 = 1.0000` 虚高），以及 2D `IoU`/`GIoU`。
6. **Agent 轨迹病理 FSM 与终态差异（`agent.rs`）**：单遍 `O(T)` 确定性状态机捕获 Ping-Pong 双工具死循环、盲目重试（写入后清零）、未读先写越权与 `test_*` 篡改，结合键排序规范 JSON 与 DB+FS Merkle SHA-256 终态比对消除路径误杀。
7. **竞技场排序、连续 SLA 与元评估漂移（`stats.rs`）**：阻尼牛顿-拉夫逊 `Davidson-Bradley-Terry` 含平局 MLE、防溢出 `Pass@k` / `Pass^k` MVUE（在 `n=8, c=6, k=5` 上消除 `+0.1302` Jensen 乐观偏置）、Cohen's $\kappa$ / PABAK、支持缺失标注矩阵的 Krippendorff's $\alpha$（Nominal/Ordinal/Interval）与 `PSI / Jeffreys KL` 漂移预警。
8. **Tokio 四层短路级联与 CI 门禁（`cascade.rs`、`golden.rs`）**：两级 `Semaphore` 隔离慢速 L3B 外部裁判防止饿死微秒级本地通道、`.no_proxy()` 随机端口 loopback Mock L3B 服务端实现零网 CI 闭环，以及自动生成 PR 阻断 Markdown 门禁报表。

---

## 开源协议

本项目基于 [Apache License, Version 2.0](LICENSE) 开源。
