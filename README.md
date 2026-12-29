# 上海最低成本长期营养膳食优化

用上海市场价格与中美食物成分数据，在满足成人必需营养素、控制慢病风险成分（含升糖压力）的前提下，计算**最低成本 / 最少食物品种**的长期膳食组合；同时支持补剂、烹饪损失缓冲、敏感性与约束瓶颈分析。

## 能力

- **纯食物优化**：`optimize.py` 用 HiGHS 解 LP（成本下界）与 MILP（限定品种数 K 的 Pareto 前沿）。
- **情景分析**：`scenarios.py` 对比男女、能量上界、胆固醇、EPA/DHA、维生素D、碘基线、烹饪缓冲、升糖护栏开关、糖尿病严格控糖情景与鱼价变化，输出最小品种推荐方案。
- **糖尿病预防/控糖约束**：基于 `data/glycemic_index.json` 的 GI 与食物标签施加三条线性约束——日升糖负荷 `GL = Σ GI×可利用碳水/100 ≤ gl_max`、碳水加权平均 `GI ≤ avg_gi_max`、精制谷物（`refined_grain`）碳水供能比 `≤ refined_carb_pct_e_max`。默认作为预防护栏开启（`glycemic_guardrails=False` 可关闭），参数可独立覆盖；同步作用于纯食物与补剂模型。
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
- 升糖预防护栏（默认开）：日 GL≤150（预防性护栏，非 DRIs 法定 UL）、平均膳食 GI≤55（低 GI 定义，FAO/WHO 与卫健委《成人糖尿病食养指南(2023)》）、精制谷物碳水供能比≤15%E；`data/glycemic_limits` 配置阈值，自定义食物漏填 GI 时按 `default_missing_gi=100` 保守兜底。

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
| 纯食物 LP（含升糖护栏，EER、全 AMDR、无胆固醇上限） | 14.521 元/日，13 种（GL 141，平均 GI 55.0） |
| 关闭升糖护栏的旧纯食物 LP（对照） | 13.840 元/日，12 种（GL 168，平均 GI 65.6） |
| 女性纯食物 LP（含升糖护栏） | 15.257 元/日，12 种（GL 115，平均 GI 54.2） |
| 纯食物含烹饪缓冲 LP（含升糖护栏） | 15.539 元/日，14 种 |
| 高心血管风险（胆固醇≤300 mg，含升糖护栏） | 15.229 元/日，11 种 |
| 糖尿病严格控糖情景（GL≤100、GI≤55、精制≤5%E、碳水45–60%E、胆固醇≤300） | 16.693 元/日（纯食物 LP），最小 K=7 为 22.336 元/日 |
| 推荐最小品种纯食物方案（缓冲+升糖护栏，K=7） | 20.602 元/日，7 种（GL 129，平均 GI 50.3，无精制谷物） |
| 食物 + 补剂 MILP（含烹饪缓冲与升糖护栏） | 7.229 元/日，9 食物 + 6 补剂（GL 150，平均 GI 53.9） |

## 局限

营养成分为数据库均值与同类 proxy 近似，未逐批检测；GI 为文献参考近似值而非逐菜实测；部分营养素（如 ala、碘、生物素）仍缺测并按 0 处理；未建模吸收率、烹调用油损耗、补剂峰值、单餐碳水分配与个体代谢差异。GL/GI 约束只能降低升糖压力，不能预防或替代糖尿病诊疗；已确诊患者用药期间需防低血糖并遵医嘱。本工具用于成本-营养优化研究，不构成临床营养处方。
