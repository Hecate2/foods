# 上海最低成本长期营养膳食优化

用上海市场价格与中美食物成分数据，在满足必需营养素、控制慢病风险成分（含升糖压力）的前提下，计算**最低成本 / 最少食物品种**的长期膳食组合；支持补剂、烹饪损失缓冲、吸收不良修正、人群/疾病 profile、自定义食物数据、敏感性与瓶颈分析。

## 能力

- **纯食物优化**：`optimize.py` 用 HiGHS 解 LP（成本下界）与 MILP（限定品种数 K 的 Pareto 前沿）。
- **情景分析**：`scenarios.py` 对比男女、能量上界、胆固醇、EPA/DHA、维生素D、碘基线、烹饪缓冲、升糖护栏开关、糖尿病严格控糖情景与鱼价变化，输出最小品种推荐方案。
- **糖尿病预防/控糖约束**：基于 `data/glycemic_index.json` 的 GI 与食物标签施加三条线性约束——日升糖负荷 `GL = Σ GI×可利用碳水/100 ≤ gl_max`、碳水加权平均 `GI ≤ avg_gi_max`、精制谷物（`refined_grain`）碳水供能比 `≤ refined_carb_pct_e_max`。默认作为预防护栏开启（`glycemic_guardrails=False` 可关闭），参数可独立覆盖；GL 与平均 GI 对食物和含碳水补剂（按补剂 `gi`）同时生效，防止碳水饮料/营养粉绕过升糖约束。
- **瓶颈分析**：`nutrient_bottlenecks.py` 逐约束放松，量化每种营养素/风险上限对成本的贡献。
- **食物 + 补剂**：`optimize_with_supplements.py` 支持周期剂量 MILP（如每 5 天 2 粒 D3，周期不超过各补剂 `max_interval_days`）、补剂消融、价格敏感性与碘稳健性检验。补剂表 `data/supplements.json` 含维D3/维C/碘钾片/硒/维E/B1/鱼油及**安素肠内营养粉剂(TP)**（`ensure_tp`，400g/罐按 60 元计 = 1.5 元/10g 份，每日整数份），另有 `opt_in` 素食专用补剂**藻油DHA+EPA**（`algae_oil_vegan`，Deva 纯素胶囊，按保守 EPA 150mg+DHA 300mg/粒、3.80 元/粒计）与小剂量**维生素B12片 25µg**（`vit_b12_25`，0.099 元/片，每日 1 片）；安素按雅培官方说明书录入宏量、维生素、矿物质，蛋白氨基酸按 84% 乳蛋白+16% 大豆分离蛋白 USDA 谱加权，未单列的蔗糖（添加糖）、SFA 等按同系标签保守上界估算并受模型上限约束，GI 取文献 Ensure 冲调液实测参考值 50。自定义补剂追踪键（如冲调水量 `brew_water_ml`）可直接用于 `extra_constraints` 限液。`opt_in` 补剂默认不进入普通模型的补剂候选，须在 profile 的 `supplement_ids` 中显式列出，因此不改变既有非素食基线结果。
- **数据构建**：`build_dataset.py` 合并上海价格、中国食物成分表与 USDA SR Legacy，补齐缺项并输出逐食物数据来源审计；`export_tables.py` 导出 CSV。
- **缺测审计**：记录 proxy/fallback 补全项、EAA 比例补全项与仍按 0 处理的缺测项，不静默丢弃数据质量信息。
- **声明式人群/疾病 profile**：`scripts/profile.py` 加载 JSON profile（见 `profiles/`），支持覆盖 RNI/AI、营养上下界、AMDR、GL/GI 护栏、胆固醇上限，按名称或 `tags` 排除食物、按食物分组限克数、自定义线性约束、按补剂 ID 启停，以及食物/补剂分别设置的吸收率系数（只折减需求侧有效摄入，绝不放宽 UL 等安全上限）。
- **自定义食物数据集**：可直接用 CSV（列格式同导出的 `data/food_catalog.csv`）替换食物清单、改价格/营养/标签/上限，或用 JSON 补丁增删食物与按标签调价；无需改代码。

## 默认约束口径

- 30–49 岁成人 DRIs 2023（男 EER 2050 / 女 1700 kcal/d，能量固定）；`female_50_64` 提供 50–64 岁女性基线（低活动 EER 1600 kcal/d、绝经后铁 RNI 12 mg/d、钙 RNI 800 mg/d，其余同 `female_30_49`）。全部维生素/矿物质 RNI/AI 与 UL、钠 PI-NCD≤2000 mg/d。
- 完整 AMDR：蛋白 10–20%E、可利用碳水 50–65%E、脂肪 20–30%E、SFA<10%E、反式<1%E、n-6 2.5–9%E、n-3 0.5–2%E、EPA+DHA 250–2000 mg/d。
- 一般成人默认不设膳食胆固醇硬上限；`cholesterol_limit_mg=300` 为高心血管风险情景。
- 烹饪损失缓冲仅折减食物列（维C÷1.5、B1/叶酸÷1.3），补剂不折减；补剂周期受 `max_interval_days` 限制，胶囊油脂能量计入。
- 食物总重≤2000 g/日（可食部，补剂不计入）。
- 升糖预防护栏（默认开）：日 GL≤150（预防性护栏，非 DRIs 法定 UL）、平均膳食 GI≤55（低 GI 定义，FAO/WHO 与卫健委《成人糖尿病食养指南(2023)》）、精制谷物碳水供能比≤15%E（仅食物）；阈值配置在 `data/glycemic_index.json` 的 `limits`（构建后写入 `dataset.json` 的 `glycemic_limits`），漏填 GI 但含可利用碳水的食物/补剂按 `default_missing_gi=100` 保守兜底。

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
| 食物 + 补剂 MILP（含烹饪缓冲与升糖护栏） | 7.229 元/日，9 食物 + 6 补剂（GL 150，平均 GI 53.9；加入安素后该基准仍不选安素、成本不变） |

## 人群与疾病 profiles（`scripts/profile.py`）

内置示例位于 `profiles/`（参数依据卫健委 2023/2024 版成人食养指南整理；糖尿病为严格控糖参考）。下表 MILP 结果均为**已证全局最优**（默认运行即产出；最小品种列给出全局最小 K 及该 K 下的最低成本，因此最小品种方案往往比最低成本 MILP 贵）：

| Profile 名 | 适用对象 | 模式 | LP 下界（元/日） | 最低成本 MILP（元/日） | 最小品种方案 |
|---|---|---|---:|---:|---|
| `healthy_male` | 健康男性 30–49 | 纯食物（含缓冲） | 15.539 | 15.596 | K=7，20.602 元/日 |
| `healthy_female` | 健康女性 30–49 | 纯食物（含缓冲） | 15.867 | 15.977 | K=7，18.252 元/日 |
| `diabetes` | 糖尿病严格控糖 | 纯食物（含缓冲） | 17.046 | 17.209 | K=7，29.218 元/日 |
| `gout` | 痛风/高尿酸（非急性期） | 食物+补剂 | 12.171 | 12.274 | K=9，28.599 元/日 |
| `ckd_uremia` | CKD3–5 期非透析/尿毒症未透析期低蛋白 | 食物+补剂 | 16.219 | 16.415 | K=12，25.094 元/日 |
| `malabsorption` | 脂溶性维生素及食物型 B12 吸收受损 | 食物+补剂 | 7.352 | 7.487 | K=8，28.451 元/日 |
| `diabetes_male` | 糖尿病男（严格控糖，开放补剂含安素） | 食物+补剂 | 10.030 | 10.089 | K=7，29.218 元/日 |
| `diabetes_female` | 糖尿病女（严格控糖，开放补剂含安素） | 食物+补剂 | 7.323 | 7.414 | K=6，25.147 元/日 |
| `diabetes_htn_hf_uremia` | 糖尿病+高血压+心衰+尿毒症（MHD 参考，排除内脏） | 食物+补剂 | 19.158 | 19.243 | K=11（含安素100g/日），28.767 元/日 |
| `female_50_64_diabetes_lacto_ovo` | 50–64岁乳蛋素食女性（忌五辛）合并2型糖尿病/脂肪肝/高尿酸/高血压减重期 | 食物+补剂 | 20.401 | 21.778 | K=13，29.781 元/日 |
| `female_50_64_diabetes_lacto_ovo_strict` | 同上，严格低SFA/GL≤60且非奶食物≤1600g、牛奶不限量强化版（内置脱脂奶食物补丁，放宽钾上限，限香菇≤50g） | 食物+补剂 | 24.582 | 25.783 | K=13，34.085 元/日 |

注：`gout`/`ckd_uremia`/`malabsorption` 的最小品种数较未引入安素时有所下降（分别由 10/15/9 降到 9/12/8），因为安素作为 1 个 SKU 可集中提供多种微量营养素；若只追价格不看品种数，最低成本解见表中 MILP 列。

三组疾病重点结论（均通过独立约束校验）：
- **糖尿病男/女**：最低成本解（男 10.089、女 7.414 元/日）本身**未选用安素（0g）**，禁用安素后成本不变（荞麦/黄豆+廉价维生素片已足够便宜，且安素受添加糖与 LA 上限约束）；若不允许任何补剂（纯食物），最低成本分别升至 17.209 与 15.949 元/日。最小品种 K=7（男）/ K=6（女）也都是纯食物方案即可达到。
- **糖尿病+高血压+心衰+尿毒症（MHD，IBW≈60kg）**：主 profile 排除猪肝以避免视黄醇顶格 UL 3000 µg（若允许猪肝，纯价格最低可降到 12.003 元/日但视黄醇与胆固醇双顶格）。在排除猪肝下**安素是刚需**：最低成本解为 **19.243 元/日**，含**安素每天 30g 粉（3 份×10g = 4.5 元，加 107.5 mL 水冲调）**、湿面条 238g、羊肉 33g、鸡蛋 47g、多种蔬菜与梨、3.91g 加碘盐，以及小剂量周期补剂（鱼油每4天3粒、D3 每3天1粒、B1 每日1片、维E 每7天1粒）；**禁用安素后即使其它药片全开，LP 松弛也无解**。若进一步严限磷到 ≤800 mg/d，则 GL≤100 不可行；把 GL 放宽至 ≤110（平均 GI 仍 ≤55）时同样无安素即无解（允许猪肝时含安素 MILP 为 17.772 元/日含安素 30g/日，排除猪肝时为 23.717 元/日含安素 60g/日）。
- 四联病 profile 的能量/蛋白按**维持性血液透析**建模；非透析 0.6 g/kg 极低蛋白（36g/d）因本食物表缺少麦淀粉/低蛋白大米主食而不可行，需先扩展食物表并遵医嘱配 α-酮酸制剂。

乳蛋素食案例（`female_50_64_diabetes_lacto_ovo`，53岁女性、BMI 25.9、腰围86cm、HbA1c 7.0%、LDL-C 4.84mmol/L、脂蛋白(a) 70.5mg/dL、尿酸443µmol/L、ALT 58/AST 46U/L、脂肪肝、颈动脉斑块、eGFR 79.86、甲状腺C-TIRADS 3类结节；仅作计算示例）：
- 建模口径：1500 kcal/d 减重目标（EER 1600）；蛋白 65–75g/d（1.0–1.2g/kg 理想体重）；碳水 45–50%E、脂肪 25–30%E、SFA<7%E、胆固醇≤300mg、添加糖≤15g；GL≤80、平均GI≤55、精制谷物≤5%E；钠≤1800mg（盐<4.6g）、钾≥3000mg、纤维≥30g、维D≥15µg；奶 300–500g、蛋≤55g、油 20–25g、果 150–200g、菜≥500g、干黄豆≤25g；`exclude_tags=["meat","fish","allium"]` 排除荤食与五辛（韭菜、蒜苔、大蒜头、洋葱），鸡蛋牛奶保留，生姜保留；`exclude_names=["酵母(干)"]`；补剂仅开放 D3、硒、维E、素食藻油DHA+EPA、B12（`opt_in`），禁用鱼油/碘钾片/安素，不补铁；`vit_d`/`vit_e` 总量上限 25µg/25mg 防止最小品种解把脂溶性补剂当脂肪来源。
- 结果：LP 下界 20.401 元/日（15 食物 + 5 补剂）；MILP 最低成本 21.778 元/日（**12 食物 + 5 补剂**，食物 2000g，胆固醇 9mg、SFA 7.0%E、GL 80、平均 GI 46.6、纤维 39.8g、蛋白 72.2g、钙 1464mg、EPA+DHA 257mg）；最小品种 K=13（8 食物 + 5 补剂）29.781 元/日；品种-成本前沿 K=13: 29.781、K=14: 27.281、K=15: 22.888、K=16: 21.823、K=17: 21.778 元/日（K≥18 因强制凑满品种数而回升）。**不开放任何补剂时 LP 无解**（植物性食物 EPA/DHA 极低——紫菜干按上限 15g/日也仅约 12mg，远不足 250mg/d；食物维D不足——鸡蛋 2µg/100g、按上限 55g/日仅约 1.1µg，远不足 15µg/d；鱼油非素食），故素食者需 D3 + 纯素藻油，B12/硒/维E按饮食与化验个体化。
- 鸡蛋变体：若把 `group:egg` 改为 `min_g=40,max_g=55` 并把 `sfa_pct_energy` 放宽到 8.5，MILP 为 18.007 元/日（13 食物 + 5 补剂，含鸡蛋 43g、燕麦 84g、黄豆 10g；胆固醇 261mg、SFA 8.46%E、GL 80、GI 47.4）。LDL-C 4.84mmol/L 者仍应优先 SFA<7%E 方案，是否加全蛋/用低脂奶与蛋清应结合心内科/营养科意见。
- 补剂参考排期（最低成本解）：D3 每5天3粒、硒每3天2片、维E每周1粒、藻油每周4粒（或每天1粒）、B12 每天1片；实际可简化为“D3 隔天1粒、硒隔天1片、维E每周1粒、藻油每天或每周4粒、B12每天1片”，并以血清 25(OH)D、B12、同型半胱氨酸、硒及肝肾功能复查调整；所有补剂不能替代降糖、降脂、降压药物，须尽快由内分泌/心内/肾内/消化/眼科/口腔科评估。

- 严格低SFA/低GL、限非奶食物总重且牛奶不限量强化版（`female_50_64_diabetes_lacto_ovo_strict`）：SFA≤4.5%E、胆固醇≤200mg、添加糖≤10g、GL≤60、平均GI≤45、精制谷物0%E、钠≤1800mg、**钾仅设≥3000mg（按用户要求去掉上限）**、钙≤1800mg、**非奶食物总重≤1600g**；脱脂纯牛奶≥300g/d 且**不设上限**，奶类通过 `weight_exempt_tags=["dairy"]` 豁免食物总重计重（仍计入全部营养、成本与分组克数）；尖椒≤50g、生姜≤30g、鲜香菇/鲜蘑菇≤50g。原数据集中乳类只有全脂纯牛奶，在SFA≤6.5%E时即不可行；补丁 `data/food_patches/skim_milk.json` 加入**光明脱脂纯牛奶**（脂肪按0.2g/100g保守计、SFA约0.1g/100g、蛋白3.2g、钙100mg/100mL，约10.3元/kg，cap_g=3000）后可行。**结果**：放宽钾、奶类不计重后GL≤60恢复可行：LP 24.582 元/日；MILP 最低成本 **25.783 元/日（17食物+4补剂，非奶1443.2g+脱脂奶636.7g=合计2079.9g，月约773元）**：脱脂纯牛奶636.7g、豇豆342.5g、苹果184.2g、草头106.3g、西红柿178.4g、纯燕麦片62.7g、胡萝卜126.9g、尖椒50g、西兰花50.6g、荞麦53.4g、内酯豆腐192.9g、生姜21.1g、芝麻酱10g、菜籽油20g、黄豆25g、梨15.8g、加碘盐3.25g；补剂 D3 每5天3粒、硒每7天4片、维E每周1粒、藻油每7天4粒（奶636.7g已提供B12约2.9µg，未选B12片；奶量<500g/d时应恢复B12 25µg每日1片）。指标：GL 60.0、平均GI 35.6、SFA 4.5%E、胆固醇12.7mg、添加糖0、蛋白75g(20%E)、碳水45%E、脂肪28.5%E、纤维43.2g、钾3886mg、钠1800mg、钙1800mg、EPA+DHA 0.26g、维D15µg、维E23.2mg、铁28.3mg；总嘌呤估算约590mg/日（内酯豆腐193mg、豇豆154mg、黄豆55mg、燕麦37mg等，均为植物来源）。最小品种K=13（9食物+4补剂）34.085元/日（该解把脱脂奶用到1189.8g、藻油1.2粒/日，仅作理论参考）。备选：GL≤65为21.741元/日（16食物+5补剂，非奶1591g+奶469g，K3654）；GL≤68为20.295元/日（14食物+5补剂，非奶1522g+奶427g，K3419）；GL≤70为19.463元/日（15食物+5补剂，非奶1472g+奶349g，K3222）；若保留钾上限3500mg，GL60仍可行但成本升至27.208元/日。若不豁免奶类计重（奶计入1600g），GL≤65不可行、GL≤70为20.401元/日（奶300g）。**医学警示**：血钾3886mg高于原3500上限，虽仍属食物钾且未超一般安全范围，但eGFR 79.86、若后续使用RAASi/ARB或血钾>5.0mmol/L，须由肾内科/营养师重新限钾并复查血钾/肾功能；避免低钠盐/含钾替代盐与含钾补剂；奶636.7mL/d应按耐受分次饮用，若喝不了可改用GL≤65或≤70方案。饮食不能替代他汀、降糖、降压药物；高LDL-C+Lp(a)升高+颈动脉斑块+糖尿病属ASCVD极高危，应尽快内分泌/心内科评估；脂肪肝需每周0.3–0.5kg稳步减重并查清ALT/AST升高原因。

每个 profile JSON 内的 `notes` 字段写明医学依据、分期假设与不可省略的警示（如心衰/尿毒症总液体须按「前一日尿量+500mL」控制而模型仅直接限制安素冲调水、禁用含钾 300mg 的碘钾片、尿毒症普通 D3 与活性维D 区别、安素非糖尿病专用配方且「严重糖代谢异常慎用」、痛风需保证饮水并戒酒等）。

### 运行与自定义

```bash
# 查看与运行内置示例（多个 --profile 默认多进程并行，本机跑 11 个默认全流程约 15 秒）
# --supplements / --no-supplements 覆盖默认模式；--jobs/-j 控制进程数（1 为串行）
.venv/bin/python scripts/profile.py --list
.venv/bin/python scripts/profile.py --profile diabetes_male
.venv/bin/python scripts/profile.py --profile diabetes_male --profile diabetes_female --profile diabetes_htn_hf_uremia
# 只要 LP 与最低成本 MILP（最快，11 个 profile 约 3 秒）：加 --no-min-k
# 可选加算：--tolerance 0.05（成本+5%容差内最少品种）、--frontier（品种数-成本前沿）、--time-limit 秒数

# 自定义食物：先导出 CSV 模板（data/food_catalog.csv），改 price_kg（元/kg 可食部）、营养、cap_g、gi、tags 后传入
# CSV 中的行即全部候选食物（删掉某行即排除该食物）；新增食物可填 copy_from 列复制相近食物营养，并显式写 gi 与 tags
.venv/bin/python scripts/profile.py --profile gout --food-csv my_foods.csv
# 或用 JSON 补丁局部改价格/增删食物：{"food_updates": {"粳米": {"price_kg": 6.0}}, "remove_foods": ["羊肉(瘦)"], "price_tag_multipliers": {"meat": 1.2}, "add_foods": [{"name": "糙米", "price_kg": 7.5, "gi": 68, "tags": ["whole_grain"], "copy_from": "粳米"}]}
.venv/bin/python scripts/profile.py --profile healthy_male --food-patch my_patch.json
```

新建 profile：复制 `profiles/` 下任一 JSON 改名修改即可（也可直接传任意 JSON 文件路径给 `--profile`）。常用字段：

- `base`（`male_30_49`/`female_30_49`/`female_50_64`）、`use_supplements`、`cooking_buffer`
- `requirement_overrides`（改 RNI/AI/能量目标，蛋白与能量改动会同步联动 EAA 下界）、`nutrient_bounds`（如 `{"protein": {"ub": 45}, "p": {"ub": 900}}` 直接限定任意营养行上下界）
- `amdr_overrides`（如 `{"carb_pct_e": [45, 60]}`）、`glycemic`（`enabled/gl_max/avg_gi_max/refined_carb_pct_e_max`）、`cholesterol_limit_mg`
- `absorption`：如 `{"vit_d": 0.5, "food": {"b12": 0.4}, "supplement": {"b12": 0.8}}`（`0.5` = 吸收能力为正常成人的一半；食物与补剂可分开设定）
- `exclude_names`、`exclude_tags`（`allium` 标签匹配韭菜/蒜苔/大蒜头/洋葱，`meat`/`fish` 匹配荤食；生姜不加 `allium`）、`group_limits`（按 `tags`/`names` 设 `min_g`/`max_g` 克/日范围）、`extra_constraints`（按营养项系数加权设上下限）
- `food_patch`（相对仓库根目录的内置食物补丁路径或路径列表，格式同 `--food-patch`；如 `data/food_patches/skim_milk.json` 为严格版提供脱脂纯牛奶）、`weight_exempt_tags`/`weight_exempt_names`（不计入食物总重上限 `max_food_g_day` 的食物标签/名称，如 `["dairy"]` 让牛奶不占食物克重；仍计入所有营养与分组克数限制）、`supplement_ids`、`disabled_supplements`（如 CKD 禁用含钾碘钾片）、`milp_max_k`、`notes`

也可在 Python 中直接构造模型：`DietModel(..., dataset=自定义data, requirement_overrides=..., absorption=...)` 或 `SupplementDietModel(...)`。

## 局限

营养成分为数据库均值与同类 proxy 近似，未逐批检测；GI 为文献参考近似值而非逐菜实测；部分营养素（如 ala、碘、生物素）仍缺测并按 0 处理；痛风等无定量成分数据的项目使用食物类别/标签重量上限作代理约束而非精确嘌呤计量；吸收率按常数有效摄入比例近似（未逐餐建模螯合、烹调用油损耗、补剂血药峰值与个体代谢差异）。GL/GI 约束只能降低升糖压力，不能预防或替代糖尿病诊疗；所有疾病示例 profile 均为食养指南参考参数，不构成临床处方，须在医师或临床营养师指导下使用（已确诊糖尿病用药者需防低血糖）。
