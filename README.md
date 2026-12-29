# 上海最低成本长期营养膳食优化

用上海市场价格与中美食物成分数据，在满足必需营养素、控制慢病风险成分（含升糖压力）的前提下，计算**最低成本 / 最少食物品种**的长期膳食组合；支持补剂、烹饪损失缓冲、吸收不良修正、人群/疾病 profile、自定义食物数据、敏感性与瓶颈分析。

## 能力

- **纯食物优化**：`optimize.py` 用 HiGHS 解 LP（成本下界）与 MILP（限定品种数 K 的 Pareto 前沿）。
- **情景分析**：`scenarios.py` 对比男女、能量上界、胆固醇、EPA/DHA、维生素D、碘基线、烹饪缓冲、升糖护栏开关、糖尿病严格控糖情景与鱼价变化，输出最小品种推荐方案。
- **糖尿病预防/控糖约束**：基于 `data/glycemic_index.json` 的 GI 与食物标签施加三条线性约束——日升糖负荷 `GL = Σ GI×可利用碳水/100 ≤ gl_max`、碳水加权平均 `GI ≤ avg_gi_max`、精制谷物（`refined_grain`）碳水供能比 `≤ refined_carb_pct_e_max`。默认作为预防护栏开启（`glycemic_guardrails=False` 可关闭），参数可独立覆盖；同步作用于纯食物与补剂模型。
- **瓶颈分析**：`nutrient_bottlenecks.py` 逐约束放松，量化每种营养素/风险上限对成本的贡献。
- **食物 + 补剂**：`optimize_with_supplements.py` 支持周期剂量 MILP（如每 5 天 2 粒 D3）、补剂消融、价格敏感性与碘稳健性检验。
- **数据构建**：`build_dataset.py` 合并上海价格、中国食物成分表与 USDA SR Legacy，补齐缺项并输出逐食物数据来源审计；`export_tables.py` 导出 CSV。
- **缺测审计**：记录 proxy/fallback 补全项、EAA 比例补全项与仍按 0 处理的缺测项，不静默丢弃数据质量信息。
- **声明式人群/疾病 profile**：`scripts/profile.py` 加载 JSON profile（见 `profiles/`），支持覆盖 RNI/AI、营养上下界、AMDR、GL/GI 护栏、胆固醇上限，按名称或 `tags` 排除食物、按食物分组限克数、自定义线性约束、按补剂 ID 启停，以及食物/补剂分别设置的吸收率系数（只折减需求侧有效摄入，绝不放宽 UL 等安全上限）。
- **自定义食物数据集**：可直接用 CSV（列格式同导出的 `data/food_catalog.csv`）替换食物清单、改价格/营养/标签/上限，或用 JSON 补丁增删食物与按标签调价；无需改代码。

## 默认约束口径

- 30–49 岁成人 DRIs 2023（男 EER 2050 / 女 1700 kcal/d，能量固定）；全部维生素/矿物质 RNI/AI 与 UL、钠 PI-NCD≤2000 mg/d。
- 完整 AMDR：蛋白 10–20%E、可利用碳水 50–65%E、脂肪 20–30%E、SFA<10%E、反式<1%E、n-6 2.5–9%E、n-3 0.5–2%E、EPA+DHA 250–2000 mg/d。
- 一般成人默认不设膳食胆固醇硬上限；`cholesterol_limit_mg=300` 为高心血管风险情景。
- 烹饪损失缓冲仅折减食物列（维C÷1.5、B1/叶酸÷1.3），补剂不折减；补剂周期受 `max_interval_days` 限制，胶囊油脂能量计入。
- 食物总重≤2000 g/日（可食部，补剂不计入）。
- 升糖预防护栏（默认开）：日 GL≤150（预防性护栏，非 DRIs 法定 UL）、平均膳食 GI≤55（低 GI 定义，FAO/WHO 与卫健委《成人糖尿病食养指南(2023)》）、精制谷物碳水供能比≤15%E；阈值配置在 `data/glycemic_index.json` 的 `limits`（构建后写入 `dataset.json` 的 `glycemic_limits`），自定义食物漏填 GI 时按 `default_missing_gi=100` 保守兜底。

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
| 糖尿病严格控糖情景（GL≤100、GI≤55、精制≤5%E、碳水45–60%E、胆固醇≤300） | 16.693 元/日（纯食物 LP，无缓冲），最小 K=7 为 22.336 元/日（无缓冲） |
| 推荐最小品种纯食物方案（缓冲+升糖护栏，K=7） | 20.602 元/日，7 种（GL 129，平均 GI 50.3，无精制谷物） |
| 食物 + 补剂 MILP（含烹饪缓冲与升糖护栏） | 7.229 元/日，9 食物 + 6 补剂（GL 150，平均 GI 53.9） |

## 人群与疾病 profiles（`scripts/profile.py`）

内置示例位于 `profiles/`（参数依据卫健委 2023/2024 版成人食养指南整理；糖尿病为严格控糖参考、CKD 为非透析 IBW≈65kg 参考）：

| Profile 名 | 适用对象 | 默认模式 | LP 下界（元/日） | 最小品种方案（MILP） |
|---|---|---|---:|---|
| `healthy_male` | 健康男性 30–49 | 纯食物（含缓冲） | 15.539 | K=7，20.602 元/日 |
| `healthy_female` | 健康女性 30–49 | 纯食物（含缓冲） | 15.867 | K=7，18.252 元/日 |
| `diabetes` | 糖尿病/高血糖严格控糖 | 纯食物（含缓冲） | 17.046 | K=7，29.218 元/日 |
| `gout` | 痛风/高尿酸（非急性期） | 食物+补剂 | 12.171 | K=10，25.087 元/日 |
| `ckd_uremia` | CKD3–5 期非透析/尿毒症未透析期低蛋白 | 食物+补剂 | 16.535 | K=15（食物11+补剂4），19.316 元/日 |
| `malabsorption` | 脂溶性维生素及食物型 B12 吸收受损 | 食物+补剂 | 7.352 | K=9（食物7+补剂2），18.901 元/日 |

每个 profile JSON 内的 `notes` 字段写明医学依据、分期假设与不可省略的警示（如痛风需另保证饮水 2000–3000mL/日并戒酒、CKD 透析期需上调蛋白、吸收不良纯食物模型不可行的原因等）。

### 运行与自定义

```bash
# 查看与运行内置示例（可一次跑多个；--supplements / --no-supplements 覆盖默认模式）
.venv/bin/python scripts/profile.py --list
.venv/bin/python scripts/profile.py --profile gout
.venv/bin/python scripts/profile.py --profile diabetes --profile healthy_female --supplements --frontier --tolerance 0.05

# 自定义食物：先导出 CSV 模板（data/food_catalog.csv），改 price_kg（元/kg 可食部）、营养、cap_g、gi、tags 后传入
# CSV 中的行即全部候选食物（删掉某行即排除该食物）；新增食物可填 copy_from 列复制相近食物营养，并显式写 gi 与 tags
.venv/bin/python scripts/profile.py --profile gout --food-csv my_foods.csv
# 或用 JSON 补丁局部改价格/增删食物：{"food_updates": {"粳米": {"price_kg": 6.0}}, "remove_foods": ["羊肉(瘦)"], "price_tag_multipliers": {"meat": 1.2}, "add_foods": [{"name": "糙米", "price_kg": 7.5, "gi": 68, "tags": ["whole_grain"], "copy_from": "粳米"}]}
.venv/bin/python scripts/profile.py --profile healthy_male --food-patch my_patch.json
```

新建 profile：复制 `profiles/` 下任一 JSON 改名修改即可（也可直接传任意 JSON 文件路径给 `--profile`）。常用字段：

- `base`（`male_30_49`/`female_30_49`）、`use_supplements`、`cooking_buffer`
- `requirement_overrides`（改 RNI/AI/能量目标，蛋白与能量改动会同步联动 EAA 下界）、`nutrient_bounds`（如 `{"protein": {"ub": 45}, "p": {"ub": 900}}` 直接限定任意营养行上下界）
- `amdr_overrides`（如 `{"carb_pct_e": [45, 60]}`）、`glycemic`（`enabled/gl_max/avg_gi_max/refined_carb_pct_e_max`）、`cholesterol_limit_mg`
- `absorption`：如 `{"vit_d": 0.5, "food": {"b12": 0.4}, "supplement": {"b12": 0.8}}`（`0.5` = 吸收能力为正常成人的一半；食物与补剂可分开设定）
- `exclude_names`、`exclude_tags`、`group_limits`（按 `tags`/`names` 设 `min_g`/`max_g` 克/日范围）、`extra_constraints`（按营养项系数加权设上下限）
- `supplement_ids`、`disabled_supplements`（如 CKD 禁用含钾碘钾片）、`milp_max_k`、`notes`

也可在 Python 中直接构造模型：`DietModel(..., dataset=自定义data, requirement_overrides=..., absorption=...)` 或 `SupplementDietModel(...)`。

## 局限

营养成分为数据库均值与同类 proxy 近似，未逐批检测；GI 为文献参考近似值而非逐菜实测；部分营养素（如 ala、碘、生物素）仍缺测并按 0 处理；痛风等无定量成分数据的项目使用食物类别/标签重量上限作代理约束而非精确嘌呤计量；吸收率按常数有效摄入比例近似（未逐餐建模螯合、烹调用油损耗、补剂血药峰值与个体代谢差异）。GL/GI 约束只能降低升糖压力，不能预防或替代糖尿病诊疗；所有疾病示例 profile 均为食养指南参考参数，不构成临床处方，须在医师或临床营养师指导下使用（已确诊糖尿病用药者需防低血糖）。
