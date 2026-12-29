# 上海最低成本长期营养膳食优化

用上海市场价格与中美食物成分数据，在满足成人必需营养素、限制风险成分的前提下，计算**最低成本 / 最少食物品种**的长期膳食组合；同时支持补剂、烹饪损失缓冲、敏感性与约束瓶颈分析。

## 能力

- **纯食物优化**：`optimize.py` 用 HiGHS 解 LP（成本下界）与 MILP（限定品种数 K 的 Pareto 前沿）。
- **情景分析**：`scenarios.py` 对比男女、能量上界、胆固醇、EPA/DHA、维生素D、碘基线、烹饪缓冲与鱼价变化，输出最小品种推荐方案。
- **瓶颈分析**：`nutrient_bottlenecks.py` 逐约束放松，量化每种营养素/风险上限对成本的贡献。
- **食物 + 补剂**：`optimize_with_supplements.py` 支持周期剂量 MILP（如每 5 天 2 粒 D3）、补剂消融、价格敏感性与碘稳健性检验。
- **数据构建**：`build_dataset.py` 合并上海价格、中国食物成分表与 USDA SR Legacy，补齐缺项并输出逐食物数据来源审计；`export_tables.py` 导出 CSV。
- **缺测审计**：记录 proxy/fallback 补全项、EAA 比例补全项与仍按 0 处理的缺测项，不静默丢弃数据质量信息。

## 默认约束口径

- 30–49 岁成人 DRIs 2023（男 EER 2050 / 女 1700 kcal/d，能量固定）；全部维生素/矿物质 RNI/AI 与 UL、钠 PI-NCD≤2000 mg/d。
- 完整 AMDR：蛋白 10–20%E、可利用碳水 50–65%E、脂肪 20–30%E、SFA<10%E、反式<1%E、n-6 2.5–9%E、n-3 0.5–2%E、EPA+DHA 250–2000 mg/d。
- 一般成人默认不设膳食胆固醇硬上限；`cholesterol_limit_mg=300` 为高心血管风险情景。
- 烹饪损失缓冲仅折减食物列（维C÷1.5、B1/叶酸÷1.3），补剂不折减；补剂周期受 `max_interval_days` 限制，胶囊油脂能量计入。
- 食物总重≤2000 g/日（可食部，补剂不计入）。

## 使用

```bash
python3 -m venv .venv && .venv/bin/pip install pandas scipy
.venv/bin/python scripts/build_dataset.py
.venv/bin/python scripts/optimize.py
.venv/bin/python scripts/scenarios.py
.venv/bin/python scripts/export_tables.py
.venv/bin/python scripts/nutrient_bottlenecks.py
.venv/bin/python scripts/optimize_with_supplements.py
```

生成的 JSON/CSV/TXT 结果不纳入版本控制，可随时重跑复现。输入数据：`data/china_food_raw.json`、`data/usda/sr_legacy/`、`data/sh_prices_20261229.csv`、`data/supplements.json`、`data/glycemic_index.json`。

## 当前基准结果（男性 30–49，自动生成可复现）

| 项目 | 结果 |
|---|---:|
| 纯食物 LP（EER、全 AMDR、无胆固醇上限） | 13.840 元/日，12 种 |
| 女性纯食物 LP | 15.069 元/日，13 种 |
| 纯食物含烹饪缓冲 LP | 14.640 元/日 |
| 高心血管风险（胆固醇≤300 mg） | 15.229 元/日，11 种 |
| 推荐最小品种纯食物方案（缓冲，K=7） | 18.283 元/日，7 种 |
| 食物 + 补剂 MILP | 6.894 元/日，10 食物 + 6 补剂 |

## 局限

营养成分为数据库均值与同类 proxy 近似，未逐批检测；部分营养素（如 ala、碘、生物素）仍缺测并按 0 处理；未建模吸收率、烹调用油损耗、补剂峰值与个体代谢差异。本工具用于成本-营养优化研究，不构成临床营养处方。
