# DeepPlanning 评测说明（EVALUATION）

首先请下载DeepPlanning数据集https://www.modelscope.cn/datasets/Qwen/DeepPlanning/files


本文档说明如何基于当前目录的数据集与脚本进行评测，覆盖：目录结构、脚本功能、参数、输出文件，以及评测指标的计算方法。

## 1. 当前目录结构与作用

数据集内容放入本文件夹下，结构类似：

- `.git/`：Git 仓库元数据。
- `.vscode/`：VS Code 配置。
- `database_level1/`：购物数据集 Level1（包含 `case_*`）。
- `database_level2/`：购物数据集 Level2（包含 `case_*`）。
- `database_level3/`：购物数据集 Level3（包含 `case_*`）。
- `database_zh/`：旅行数据集（中文，`id_*`）。
- `database_en/`：旅行数据集（英文，`id_*`）。
- `outputs_batch/`：批量评测输出（每次运行生成 `run_YYYYMMDD_HHMMSS` 目录）。
- `__pycache__/`：Python 字节码缓存。

- `run_single_tasks.py`：单条购物 + 单条旅行任务执行脚本。
- `run_batch_tasks.py`：批量抽样执行 + 报告生成脚本（推荐）。
- `evaluate_cases.py`：购物任务与标准答案的精确对比评测。
- `llm_smoketest.py`：API 连通性与简单任务烟雾测试。
- `README.md`：数据集/项目说明（保留原文件）。
- `EVALUATION.md`：本评测说明文件。

> 注：单条运行/其他输出目录（如 `outputs_debug`）会按参数自动生成。

---

## 2. 评测任务概览

### 2.1 Shopping（购物）
- **目标**：从商品库中挑选符合 query 约束的商品。
- **标准答案**：`validation_cases.json` 中的 `ground_truth_products`。
- **评测核心**：解析模型输出的 `product_id` 与标准答案对比，计算准确率指标。

### 2.2 Travel（旅行）
- **目标**：给定城市规划 1 天游玩方案（酒店 + 景点 + 餐厅）。
- **标准答案**：数据集中 **没有** ground truth。
- **评测核心**：规则合规校验（ID 合法、数量要求、预算限制），并计算合规率。

---

## 3. 主要脚本与功能

### 3.1 `run_single_tasks.py`
- 运行 1 条购物 + 1 条旅行任务
- 支持工具检索模式（`--use-tools`）
- 输出原始/可读/JSON 三种结果

### 3.2 `run_batch_tasks.py`（推荐）
- 多条数据随机抽样运行
- **默认等比例混合抽取**：
  - Shopping：`database_level1/2/3`
  - Travel：`database_zh/en`
- 生成 **中文可视化报告** `report.html`
- 输出 `report.json` 用于二次分析

### 3.3 `evaluate_cases.py`
- 仅对 Shopping 做 ground truth 精确对比
- 输出 F1/EM 等指标

### 3.4 `llm_smoketest.py`
- API 连通性检测（ping/sample/简单任务）

---

## 4. 环境变量（必需）

```powershell
$env:LLM_API_BASE="https://www.dmxapi.cn/v1/chat/completions"
$env:LLM_API_KEY="YOUR_KEY"
$env:LLM_MODEL="YOUR_MODEL"  # 如 qwen3-max-2026-01-23
```

> 注意：API Key 仅存在于环境变量中，不会写入文件。

---

## 5. 参数说明（核心）

### 5.1 `run_batch_tasks.py`
- `--shopping-count`：购物 case 数量（默认 3）
- `--travel-count`：旅行 case 数量（默认 3）
- `--shopping-root`：购物数据根目录（默认 `database_level1;database_level2;database_level3`）
- `--travel-root`：旅行数据根目录（默认 `database_zh;database_en`）
- `--seed`：随机种子（保证抽样可复现）
- `--output-dir`：输出目录（默认 `outputs_batch`）
- `--no-tools`：关闭工具检索（默认开启）
- `--auto-repair`：输出非法时自动修复
- `--max-tool-rounds`：工具调用轮数（默认 8）
- `--max-tokens`：最大输出长度（默认 1800）
- `--temperature`：采样温度（默认 0.3）
- `--timeout / --retries / --backoff`：网络/超时重试策略

示例：
```powershell
python run_batch_tasks.py --shopping-count 6 --travel-count 4 --seed 42 --auto-repair
```

### 5.2 `run_single_tasks.py`
- 支持单条任务调试
- 主要参数与 `run_batch_tasks.py` 类似

示例：
```powershell
python run_single_tasks.py --use-tools --auto-repair --output-dir outputs_debug
```

### 5.3 `evaluate_cases.py`
- 对 Shopping 输出做精确评测

示例：
```powershell
python evaluate_cases.py --case-dir database_level2/case_1 --output outputs_tools_qwen3max_v1 --report outputs_eval/report.json
```

---

## 6. 输出文件结构

批量任务输出示例：

```
outputs_batch/
  run_YYYYMMDD_HHMMSS/
    report.html
    report.json
    shopping/
      case_12/
        shopping_response_raw.txt   # 原始输出
        shopping_response.txt       # 可读 JSON
        shopping_response.json      # 标准 JSON
        shopping_messages.json
        meta.json                   # 评测元信息
    travel/
      id_0/
        travel_response_raw.txt
        travel_response.txt
        travel_response.json
        travel_messages.json
        meta.json
```

- `report.html`：中文可视化报告（总览 + 单条详情）
- `report.json`：每条任务的结构化评测结果

---

## 7. 评测指标计算方法

### 7.1 Shopping（对比标准答案）
使用 `validation_cases.json` 中 `ground_truth_products` 作为标准答案：

- 预测集合：模型输出的 `product_id`
- 标准集合：`ground_truth_products` 的 `product_id`

计算：
- **TP**：预测与标准答案交集数量
- **FP**：预测中多出的数量
- **FN**：标准答案中缺失的数量
- **Precision** = TP / (TP + FP)
- **Recall** = TP / (TP + FN)
- **F1** = 2PR / (P + R)
- **Exact Match**：预测集合与标准集合完全一致（且数量一致）
- 额外输出：`missing` / `extra` 用于定位错误

### 7.2 Travel（规则合规评估）
没有标准答案，使用规则合规率：

- **valid_ids**：POI ID 是否全部合法
- **has_hotel**：是否包含酒店
- **attractions ≥ 2**
- **restaurants ≥ 2**
- **budget_ok**：总费用 <= query 中预算（如 `budget 600`）

合规率 = 通过的规则数 / 总规则数

---

## 8. 报告中的关键字段

- **Shopping 准确率**：Precision / Recall / F1 / EM
- **Shopping 统计**：TP / FP / FN + missing/extra
- **Travel 预算通过** 与 **合规率**

---

## 9. 推荐评测流程

1. 设置环境变量
2. 批量跑一轮小样本
3. 打开 `report.html` 直观查看
4. 如需精确对比，查看 `report.json` 或使用 `evaluate_cases.py`

---

如需扩展 Travel 标准答案评测，可在数据集中补充 ground truth 并扩展评测逻辑。
