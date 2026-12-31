"""汇总上海食物价格 + 中国食物成分表 + USDA FoodData Central，生成优化模型输入。

价格单位统一为 元/kg（可食部重量）；食用油按 0.92 kg/L、酱油按 1.15 kg/L 折算。
营养单位统一为 每100g可食部，与 DRIs(2023) 单位一致。
"""
import json
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHINA = json.loads((ROOT / "data/china_food_raw.json").read_text(encoding="utf-8"))
GI_DATA = json.loads((ROOT / "data/glycemic_index.json").read_text(encoding="utf-8"))
SR = ROOT / "data/usda/sr_legacy/FoodData_Central_sr_legacy_food_csv_2018-04"

# ---------- 1. 解析 USDA SR Legacy ----------
USDA_NUTRIENT_IDS = {
    "energy_kcal": [1008], "protein": [1003], "fat": [1004], "carb": [1005],
    "fiber": [1079], "la": [1316, 1269, 2016], "ala": [1404],
    "epa": [1278, 2023], "dha": [1272, 2025],
    "retinol": [1105], "vit_a_rae": [1106], "vit_d": [1114], "vit_e": [1109],
    "vit_k": [1185], "b1": [1165], "b2": [1166], "niacin": [1167],
    "b6": [1175], "folate_dfe": [1190, 1187], "b12": [1178],
    "pantothenic": [1170], "biotin": [1176], "choline": [1180], "vit_c": [1162],
    "ca": [1087], "p": [1091], "k": [1092], "na": [1093], "mg": [1090],
    "fe": [1089], "i": [1100], "zn": [1095], "se": [1103], "cu": [1098], "mn": [1101],
    "his": [1221], "ile": [1212], "leu": [1213], "lys": [1214],
    "met": [1215], "cys": [1216], "phe": [1217], "tyr": [1218],
    "thr": [1211], "trp": [1210], "val": [1219],
    # 风险/限制成分
    "cholesterol": [1253], "sfa": [1258], "trans": [1257],
    "added_sugars": [1235], "alcohol": [1018],
}
usda_food = pd.read_csv(SR / "food.csv")
usda_nut = pd.read_csv(SR / "food_nutrient.csv", usecols=["fdc_id", "nutrient_id", "amount"])
usda_nut = usda_nut[usda_nut["nutrient_id"].isin(
    [n for ids in USDA_NUTRIENT_IDS.values() for n in ids])]
# 预先按 fdc_id 建索引，避免每查询一种食物都对全表做布尔过滤
USDA_BY_FDC = {
    int(fid): dict(zip(g["nutrient_id"], g["amount"]))
    for fid, g in usda_nut.groupby("fdc_id")
}


def usda_profile(fdc_id):
    if fdc_id is None:
        return {}
    by_id = USDA_BY_FDC.get(int(fdc_id), {})
    out = {}
    for key, ids in USDA_NUTRIENT_IDS.items():
        for i in ids:
            if i in by_id and pd.notna(by_id[i]):
                out[key] = float(by_id[i])
                break
    if "met" in out or "cys" in out:
        out["met_cys"] = out.get("met", 0) + out.get("cys", 0)
    if "phe" in out or "tyr" in out:
        out["phe_tyr"] = out.get("phe", 0) + out.get("tyr", 0)
    return out


def num(s):
    if s is None or s in ("", "—", "Tr", "un"):
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", str(s))
    return float(m.group()) if m else None


def china_profile(china_id):
    if china_id is None:
        return {}
    v = CHINA[str(china_id)]
    g = lambda k: num(v.get(k))
    out = {}
    e = g("energy_kj")
    if e is not None:
        out["energy_kcal"] = e / 4.184
    mapping = {
        "protein": "protein", "fat": "fat", "carb": "carb", "fiber": "fiber",
        "b1": "b1", "b2": "b2", "niacin": "niacin", "vit_c": "vit_c",
        "vit_e": "alpha_te",
        "ca": "ca", "p": "p", "k": "k", "na": "na", "mg": "mg",
        "fe": "fe", "i": "iodine", "zn": "zn", "se": "se", "cu": "cu", "mn": "mn",
    }
    for dst, src in mapping.items():
        val = g(src)
        if val is not None:
            out[dst] = val
    chol = g("cholesterol")
    if chol is not None:
        out["cholesterol"] = chol
    # 饱和脂肪酸 = 总脂肪 × 饱和脂肪酸占总脂肪酸百分比（中国食物成分表）
    fat_v, sfa_pct = g("fat"), g("sfa_pct")
    if fat_v is not None and sfa_pct is not None:
        out["sfa"] = fat_v * sfa_pct / 100.0
    # 中国食物成分表「维生素A」为视黄醇活性当量(µgRAE/RE)；无该值时按胡萝卜素保守折算
    # DRIs(2023) 脚注 e: 1 µgRAE = 1/12 µg 膳食全反式 β-胡萝卜素
    va = g("vit_a")
    car = g("carotene")
    if va is not None:
        out["vit_a_rae"] = va
    elif car is not None:
        out["vit_a_rae"] = car / 12.0
    return out


# ---------- 2. 解析上海市发改委官方价格表 ----------
price_table = pd.read_csv(ROOT / "data/sh_prices_20261229.csv", header=None)
official = {}
for c in range(2, price_table.shape[1]):
    name = str(price_table.iloc[4, c]).strip()
    spec = str(price_table.iloc[5, c]).strip()
    if name == "粳米" and "10千克" in spec:
        name = "粳米(10千克袋装)"
    unit = str(price_table.iloc[6, c]).strip()
    avg = float(price_table.iloc[7, c])
    if "500克" in unit:
        price = avg * 2.0
    elif "5升" in unit or "5L" in unit:
        price = avg / 5.0 / 0.92
    elif "10kg" in unit.lower():
        price = avg / 10.0
    else:
        raise ValueError(f"未知单位 {unit}")
    official[name] = round(price, 4)

SH_FGW = "上海市发改委《上海市主要主副食品品种价格信息表(2026-12-29)》全市监测点均价"

# 官方品种 -> (模型名, 中国食物成分表ID, USDA FDC ID)
OFFICIAL_MAP = {
    "粳米": ("粳米", 281, 169756),
    "面粉": ("面粉(富强粉)", 260, 169761),
    "切面": ("切面(湿面条)", 266, None),
    "花生油(鲁花)": ("花生油", 1500, 171410),
    "大豆油": ("大豆油", 1497, 171411),
    "鲜猪肉": ("猪肉(瘦)", 788, 168224),          # 精瘦肉
    "鲜牛肉": ("牛肉(瘦)", 830, None),            # 腱子肉
    "鲜羊肉": ("羊肉(瘦)", 850, None),
    "鸡肉": ("鸡肉(均值)", 876, 171447),
    "鸡蛋": ("鸡蛋", 978, 171287),
    "带鱼": ("带鱼", 1030, None),
    "草鱼": ("草鱼", 1003, 171952),
    "花鲢": ("鳙鱼(花鲢)", 1025, None),
    "鲫鱼": ("鲫鱼", 1021, None),
    "青菜": ("青菜(小白菜)", 452, 170390),
    "鸡毛菜": ("鸡毛菜(小白菜苗)", 452, 170390),
    "杭白菜": ("杭白菜(小白菜)", 452, 170390),
    "卷心菜": ("卷心菜(甘蓝)", 463, 169975),
    "菠菜": ("菠菜", 473, 168462),
    "芹菜": ("芹菜", 480, None),
    "生菜": ("生菜", 483, None),
    "韭菜": ("韭菜", 445, None),
    "米苋": ("苋菜", 486, None),
    "蕹菜": ("蕹菜(空心菜)", 493, None),
    "草头": ("草头(苜蓿)", 564, None),
    "大白菜": ("大白菜", 450, 169979),
    "黄瓜": ("黄瓜", 422, None),
    "西红柿": ("西红柿(番茄)", 405, 170457),
    "土豆": ("土豆(马铃薯)", 313, 170032),
    "茄子": ("茄子", 402, 169228),
    "刀豆": ("刀豆(四季豆)", 397, None),
    "萝卜": ("白萝卜", 371, 169276),
    "冬瓜": ("冬瓜", 419, None),
    "胡萝卜": ("胡萝卜(红)", 380, 170393),
    "青椒": ("青椒(甜椒)", 410, 170427),
    "尖椒": ("尖椒(青辣椒)", 409, None),
    "花菜": ("花菜(菜花)", 464, 169986),
    "莴苣": ("莴苣(莴笋)", 491, None),
    "豇豆": ("豇豆", 397, None),
    "茭白": ("茭白", 519, None),
    "鲜香菇": ("鲜香菇", 584, None),
    "鲜蘑菇": ("鲜蘑菇", 577, None),
    "蒜苔": ("蒜苔", 440, None),
    "生姜": ("生姜", 528, None),
    "蒜头": ("大蒜头", 436, None),
    "洋葱": ("洋葱", 444, None),
    "西兰花": ("西兰花", 465, 170379),
    "西葫芦": ("西葫芦", 431, None),
    "橙子": ("橙子", 704, 169097),
    "苹果": ("苹果", 613, 171688),
    "香蕉": ("香蕉", 726, 173944),
    "梨": ("梨", 630, 167776),
    "西瓜": ("西瓜", 739, 167765),
    "葡萄": ("葡萄", 684, None),
}
OFFICIAL_VARIANT = {"鲜猪肉": "精瘦肉", "鲜牛肉": "腱子肉", "鲜羊肉": "新鲜带骨", "鸡肉": "白条鸡",
                    "大豆油": "桶装一级浸出", "花生油(鲁花)": "桶装一级压榨", "粳米": "特二散装",
                    "面粉": "散装富强粉"}

# 官方表之外补充食材（均有明确可溯源的上海/电商公开价格）
EXTRA_FOODS = [
    # name, price/kg, source, china_id, usda_id, cap_g
    ("北豆腐(老豆腐/卤水)", 4.2 / 0.35, "京东自营 艺杏苏北老豆腐350g ¥4.2（上海嘉定产，2026参考价）", 334, 172448, 600),
    ("内酯豆腐", 0.79 / 0.35, "超盒算NB（盒马硬折扣）内酯豆腐350g ¥0.79（腾讯新闻2026-09-22）", 336, 172461, 1000),
    ("黄豆(干)", 9.9, "京东自营 吾谷为伴东北黄豆2斤 ¥9.9（2026参考价）；上海农产品中心批发市场7.60元/kg(2026-12-15)", 326, 174270, 250),
    ("猪肝", 17.9, "京东 农家冷冻猪肝2斤 ¥17.9（2026参考价）；全国主要批发市场猪肝8.5~9元/kg(2026-12-16)", 797, 167862, 60),
    ("加碘食用盐", 11.5 / 2.8, "京东自营 雪涛加碘精制盐400g×7 ¥11.5；碘含量按GB 26878-2011 25mg/kg、烹调保留80%", None, 173468, 5),
    ("酿造生抽酱油", 11.9 / (1.9 * 1.15), "京东 海天生抽酱油1.9L ¥11.9（2026参考价，密度1.15kg/L）", 1518, 174277, 30),
    ("纯燕麦片", 13.6, "京东自营 桂格即食燕麦片1000g ¥13.6（2026参考价）", 1286, 169705, 300),
    ("荞麦(干)", 4.4875 * 2, "静安区发改委《2026年12月粮食商品月监测均值表》8监测点均值4.4875元/500g", 309, 170685, 300),
    ("小米(干)", 5.7575 * 2, "静安区发改委《2026年12月粮食商品月监测均值表》8监测点均值5.7575元/500g", 301, 169702, 300),
    ("花生仁(生)", 6.90 * 2, "静安区发改委《2026年10月粮食商品月监测均值表》月均6.90元/500g", 763, 172430, 100),
    ("番薯(红薯)", 3.34 * 2, "静安区发改委《2026年10月粮食商品月监测均值表》月均3.34元/500g", 316, 168482, 700),
    ("玉米(鲜)", 4.16 * 2, "静安区发改委《2026年10月粮食商品月监测均值表》月均4.16元/500g", 292, None, 500),
    ("菜籽油", 59.9 / 5 / 0.92, "静安区发改委《电商平台民生商品(食用油)价格监测表(2026-11-10)》盒马压榨菜籽油5L ¥59.9", 1495, 172336, 50),
    ("亚麻籽油(冷榨)", 12.2 / 0.5 / 0.93, "京东自营 京觅冷榨亚麻籽油500ml ¥12.2（α-亚麻酸52%-70%）", None, 167702, 30),
    ("纯牛奶(光明)", 2.00 / 0.24, "奉贤区发改委《2026年12月24日主副食品价格监测表》光明纯牛奶利乐枕240ml 2.00元/袋", 917, 172217, 1000),
    ("芝麻酱", 11.44 / 0.42, "京东自营 王致和纯芝麻酱420g ¥11.44（2026参考价）", 1534, 168604, 60),
    ("干海带", 8.73 / 0.5, "京东 霞浦特厚海带干货500g ¥8.73（2026参考价）", 606, 168457, 30),
    ("紫菜(干)", 23.31 / 0.1, "京东自营 云山半霞浦头水紫菜100g ¥23.31（2026参考价）", 611, 168458, 15),
    ("酵母(干)", 18.5 / 0.5, "京东 安琪高活性即发干酵母500g ¥18.5（2026参考价）", 1569, 175043, 30),
]

# ---------- 3. 合并食物营养 ----------
NUTRIENTS = [
    "energy_kcal", "protein", "fat", "carb", "carb_avail", "fiber", "la", "ala", "epa", "dha",
    "retinol", "vit_a_rae", "vit_d", "vit_e", "vit_k", "b1", "b2", "niacin", "b6",
    "folate_dfe", "b12", "pantothenic", "biotin", "choline", "vit_c",
    "ca", "p", "k", "na", "mg", "fe", "i", "zn", "se", "cu", "mn",
    "his", "ile", "leu", "lys", "met_cys", "phe_tyr", "thr", "trp", "val",
    "cholesterol", "sfa", "trans", "added_sugars", "alcohol",
]
CAP_DEFAULT = {
    "粳米": 700, "面粉(富强粉)": 600, "切面(湿面条)": 700, "燕麦片": 300,
    "大豆油": 50, "花生油": 50, "菜籽油": 50, "亚麻籽油(冷榨)": 30,
    "鸡蛋": 200, "猪肉(瘦)": 300, "牛肉(瘦)": 250, "羊肉(瘦)": 250, "鸡肉(均值)": 300,
    "猪肝": 60,
    "青菜(小白菜)": 800, "鸡毛菜(小白菜苗)": 800, "杭白菜(小白菜)": 800,
    "大白菜": 1000, "卷心菜(甘蓝)": 800, "白萝卜": 800, "土豆(马铃薯)": 700, "胡萝卜(红)": 500,
    "番薯(红薯)": 700, "南瓜(倭瓜)": 700,
    "带鱼": 250, "草鱼": 300, "鳙鱼(花鲢)": 300, "鲫鱼": 300,
    "橙子": 500, "苹果": 500, "香蕉": 500, "梨": 500, "西瓜": 1000, "葡萄": 400,
    "纯牛奶(光明)": 1000,
}
VEG_KEYWORDS = ["白菜", "菜", "萝卜", "土豆", "冬瓜", "黄瓜", "西红柿", "茄子", "豆", "莴苣", "茭白",
                "香菇", "蘑菇", "蒜", "姜", "洋葱", "西葫芦", "椒", "番薯", "南瓜", "玉米(鲜)"]

# 仅用于补齐「中国食物成分表缺项 + 无直接 USDA 匹配」食物的代表性 USDA 食物。
# 中国食物成分表已有值始终优先；这些 proxy 只填 fiber/EAA/脂肪酸/微量营养素等空缺，
# 不覆盖中国的能量、蛋白、脂肪、碳水及矿物质。proxy 食物按食材类别与加工程度选择。
USDA_PROXY = {
    "切面(湿面条)": (168927, "Pasta, dry, unenriched"),
    "牛肉(瘦)": (174758, "Beef, composite of trimmed retail cuts, separable lean only, trimmed to 1/8\" fat, all grades, raw"),
    "羊肉(瘦)": (174313, "Lamb, leg, whole (shank and sirloin), separable lean only, trimmed to 1/4\" fat, choice, raw"),
    "带鱼": (175142, "Fish, sea bass, mixed species, raw"),
    "鳙鱼(花鲢)": (171952, "Fish, carp, raw"),
    "鲫鱼": (171952, "Fish, carp, raw"),
    "芹菜": (169988, "Celery, raw"),
    "生菜": (169249, "Lettuce, green leaf, raw"),
    "韭菜": (169994, "Chives, raw"),
    "苋菜": (168385, "Amaranth leaves, raw"),
    "蕹菜(空心菜)": (169301, "Water convolvulus,raw"),
    "草头(苜蓿)": (168384, "Alfalfa seeds, sprouted, raw"),
    "黄瓜": (168409, "Cucumber, with peel, raw"),
    "刀豆(四季豆)": (169961, "Beans, snap, green, raw"),
    "冬瓜": (170069, "Waxgourd, (chinese preserving melon), raw"),
    "尖椒(青辣椒)": (170497, "Peppers, hot chili, green, raw"),
    "莴苣(莴笋)": (169990, "Celtuce, raw"),
    "豇豆": (169222, "Yardlong bean, raw"),
    "茭白": (169210, "Bamboo shoots, raw"),
    "鲜香菇": (169242, "Mushrooms, shiitake, raw"),
    "鲜蘑菇": (169251, "Mushrooms, white, raw"),
    "蒜苔": (169246, "Leeks, (bulb and lower leaf-portion), raw"),
    "生姜": (169231, "Ginger root, raw"),
    "大蒜头": (169230, "Garlic, raw"),
    "洋葱": (170000, "Onions, raw"),
    "西葫芦": (169291, "Squash, summer, zucchini, includes skin, raw"),
    "葡萄": (174683, "Grapes, red or green (European type, such as Thompson seedless), raw"),
    "玉米(鲜)": (169998, "Corn, sweet, yellow, raw"),
}

# 对「有直接 USDA 条目的食物」，若该条目在某些必需营养素上缺项，用同/近类食物
# 仅补齐缺项（不覆盖中国表、也不覆盖直接 USDA 项已有值），并逐食物审计记录。
# 例：土豆皮肤条目缺维E/K/胆碱 → 用带皮土豆肉条目；猪肝缺胆碱/维E/K → 用牛肝条目。
USDA_FALLBACK = {
    "切面(湿面条)": (169736, "Pasta, dry, enriched"),
    "羊肉(瘦)": (174758, "Beef, composite of trimmed retail cuts, separable lean only, trimmed to 1/8\" fat, all grades, raw"),
    "苋菜": (168462, "Spinach, raw"),
    "蕹菜(空心菜)": (168462, "Spinach, raw"),
    "土豆(马铃薯)": (170026, "Potatoes, flesh and skin, raw"),
    "冬瓜": (169291, "Squash, summer, zucchini, includes skin, raw"),
    "莴苣(莴笋)": (169249, "Lettuce, green leaf, raw"),
    "豇豆": (168405, "Cowpeas, young pods with seeds, raw"),
    "鲜香菇": (169251, "Mushrooms, white, raw"),
    "猪肝": (169451, "Beef, variety meats and by-products, liver, raw"),
    "内酯豆腐": (172449, "Tofu, soft, prepared with calcium sulfate and magnesium chloride (nigari)"),
    "纯燕麦片": (173904, "Cereals, oats, regular and quick, not fortified, dry"),
    "荞麦(干)": (170687, "Buckwheat flour, whole-groat"),
    "小米(干)": (167724, "Millet, puffed"),
    "芝麻酱": (170189, "Seeds, sesame butter, tahini, from roasted and toasted kernels (most common type)"),
}

# 明确列出动物性食物，避免用名称子串导致「鸡毛菜」被误判为动物性食物。
ANIMAL_FOODS = {
    "猪肉(瘦)", "牛肉(瘦)", "羊肉(瘦)", "鸡肉(均值)", "鸡蛋",
    "带鱼", "草鱼", "鳙鱼(花鲢)", "鲫鱼", "猪肝", "纯牛奶(光明)",
}


def cap_for(name, default=600):
    if name in CAP_DEFAULT:
        return CAP_DEFAULT[name]
    if any(k in name for k in VEG_KEYWORDS):
        return 600
    return default


foods = []
for official_name, (name, cid, uid) in OFFICIAL_MAP.items():
    if official_name == "粳米":
        price = min(official["粳米"], official["粳米(10千克袋装)"])
        src = SH_FGW + "（散装与10kg袋装取低）"
    else:
        price = official[official_name]
        src = SH_FGW + f"（{official_name} {OFFICIAL_VARIANT.get(official_name, '')}）"
    foods.append({"name": name, "group": "official", "price_kg": price,
                  "source": src, "china_id": cid, "usda_id": uid, "cap_g": cap_for(name)})

for name, price, src, cid, uid, cap in EXTRA_FOODS:
    foods.append({"name": name, "group": "extra", "price_kg": round(price, 4),
                  "source": src, "china_id": cid, "usda_id": uid, "cap_g": cap})

gi_foods = GI_DATA["foods"]
food_names = {f["name"] for f in foods}
if food_names - set(gi_foods):
    raise ValueError(f"以下食物缺少 GI/tags 数据，请先在 data/glycemic_index.json 补充：{sorted(food_names - set(gi_foods))}")
for f in foods:
    f["gi"] = gi_foods[f["name"]]["gi"]
    f["tags"] = list(gi_foods[f["name"]]["tags"])

usda_desc = dict(zip(usda_food["fdc_id"], usda_food["description"]))

for f in foods:
    cn = china_profile(f["china_id"])
    us = usda_profile(f["usda_id"])
    # 无直接 USDA 匹配时，用代表性 USDA proxy 只补空缺
    proxy = {}
    if f["usda_id"] is None and f["name"] in USDA_PROXY:
        pid, pdesc = USDA_PROXY[f["name"]]
        if usda_desc.get(pid) != pdesc:
            raise ValueError(f"USDA proxy 校验失败: {f['name']} {pid} {pdesc!r} != {usda_desc.get(pid)!r}")
        proxy = usda_profile(pid)
        f["usda_proxy_id"] = pid
        f["usda_proxy_desc"] = pdesc
    fallback = {}
    if f["name"] in USDA_FALLBACK:
        fid, fdesc = USDA_FALLBACK[f["name"]]
        if usda_desc.get(fid) != fdesc:
            raise ValueError(f"USDA fallback 校验失败: {f['name']} {fid} {fdesc!r} != {usda_desc.get(fid)!r}")
        fallback = usda_profile(fid)
        f["usda_fallback_id"] = fid
        f["usda_fallback_desc"] = fdesc
    prof = {k: 0.0 for k in NUTRIENTS}
    sources = {}
    for k in NUTRIENTS:
        # 优先级：中国食物成分表 -> 直接 USDA 匹配 -> USDA proxy -> 同类 fallback -> 缺失记 0
        if k in cn:
            prof[k], sources[k] = cn[k], "china"
        elif k in us:
            prof[k], sources[k] = us[k], "usda"
        elif k in proxy:
            prof[k], sources[k] = proxy[k], "usda_proxy"
        elif k in fallback:
            prof[k], sources[k] = fallback[k], "usda_fallback"
        else:
            sources[k] = "missing_zero"
    # 维生素A RAE：中国表与 USDA 取较高值；动物性食物视黄醇计入 UL 约束
    if f["usda_id"] is not None and "vit_a_rae" in us and us["vit_a_rae"] > 0:
        prof["vit_a_rae"] = max(cn.get("vit_a_rae", 0.0), us["vit_a_rae"])
    # 仅明确列出的动物性食物可含预成形视黄醇和胆固醇；植物性食物即使 USDA proxy
    # 有微量数值，也按植物性食物语义归零（避免 β-胡萝卜素折算/蛋面 proxy 污染）。
    f["is_animal"] = f["name"] in ANIMAL_FOODS
    if f["is_animal"]:
        if cn.get("vit_a_rae", 0.0) > 0:
            prof["retinol"] = max(prof["retinol"], cn["vit_a_rae"])
    else:
        prof["retinol"] = 0.0
        prof["cholesterol"] = 0.0
        sources["retinol"] = "plant_zero"
        sources["cholesterol"] = "plant_zero"
    # 本目录均为未添加糖/未含酒精的原始食材与调味品，按结构性 0 处理（避免审计误报缺项）
    prof["added_sugars"] = 0.0
    prof["alcohol"] = 0.0
    sources["added_sugars"] = "structural_zero"
    sources["alcohol"] = "structural_zero"
    # 可利用碳水 = 总碳水 - 膳食纤维（总碳水按差减法包含纤维；供能比按 4 kcal/g 计）
    prof["carb_avail"] = max(prof.get("carb", 0.0) - prof.get("fiber", 0.0), 0.0)
    sources["carb_avail"] = "derived"
    # 碘盐专项：按国标 25 mg/kg × 80% 烹调保留率
    if f["name"] == "加碘食用盐":
        prof.update({"na": 38800.0, "i": 2000.0, "energy_kcal": 0.0})
        sources.update({"na": "derived_iodized_salt", "i": "derived_iodized_salt",
                        "energy_kcal": "derived_iodized_salt"})
    # 亚麻籽油：商品标称 α-亚麻酸 54 g/100g（USDA 冷榨亚麻籽油约 53.4）
    if f["name"] == "亚麻籽油(冷榨)" and prof["ala"] < 54.0:
        prof["ala"] = 54.0
        sources["ala"] = "derived_label"
    # 内酯豆腐钙含量以中国食物成分表 336 为准（17mg/100g），USDA firm tofu 不套用
    # 鱼类维生素D：USDA 鲤鱼 24.7µg/100g（中国成分表未列）对本地淡水鱼偏高，
    # 对所有鱼类（包括使用鲤鱼 proxy 的花鲢/鲫鱼）统一保守封顶 5.0µg/100g。
    if f["name"] in {"草鱼", "带鱼", "鳙鱼(花鲢)", "鲫鱼"}:
        prof["vit_d"] = min(prof["vit_d"], 5.0)
        sources["vit_d"] = "capped_conservative"
    # 审计标记放在所有特殊覆盖之后，避免把已补齐/推导的字段误报为缺失
    f["proxy_filled_nutrients"] = sorted(k for k, s in sources.items() if s == "usda_proxy")
    f["fallback_filled_nutrients"] = sorted(k for k, s in sources.items() if s == "usda_fallback")
    f["missing_nutrients_zero"] = sorted(k for k, s in sources.items() if s == "missing_zero")
    # 价格折算为「可食部」单价：蛋壳、鱼骨、菜帮等不可食部分需剔除
    edible = 100.0
    if f["china_id"] is not None:
        e = num(CHINA[str(f["china_id"])].get("edible"))
        if e is not None:
            edible = e
    f["edible_pct"] = edible
    f["price_kg_market"] = f["price_kg"]
    f["price_kg"] = round(f["price_kg"] / (edible / 100.0), 4)
    f["nutrients"] = {k: round(v, 4) for k, v in prof.items()}

# 必需氨基酸残留缺失的保守补全：用已有数据食物的中位「mg AA / g 蛋白」比例 × 该食物蛋白。
# 仅对蛋白含量≥1g/100g 且某 EAA 仍缺值的食物填补；避开油脂/盐等蛋白为 0 的结构性零。
EAA_KEYS = ["his", "ile", "leu", "lys", "met_cys", "phe_tyr", "thr", "trp", "val"]
median_aa_per_protein = {}
for aa in EAA_KEYS:
    ratios = [f["nutrients"][aa] / f["nutrients"]["protein"]
              for f in foods
              if f["nutrients"]["protein"] >= 2.0 and f["nutrients"][aa] > 0]
    median_aa_per_protein[aa] = float(pd.Series(ratios).median())
for f in foods:
    prot = f["nutrients"]["protein"]
    if prot < 1.0:
        continue
    imputed = []
    for aa in EAA_KEYS:
        if f["nutrients"][aa] <= 0:
            f["nutrients"][aa] = round(prot * median_aa_per_protein[aa], 4)
            imputed.append(aa)
            if aa in f["missing_nutrients_zero"]:
                f["missing_nutrients_zero"].remove(aa)
    if imputed:
        f["eaa_median_ratio_imputed"] = imputed

# ---------- 4. DRIs(2023) 30-49岁成人需求 ----------
REQUIREMENTS = {
    "male_30_49": {
        "energy_kcal": 2050, "protein": 65, "fiber": 25,
        "la": 9.11, "ala": 1.37, "epa_dha": 0.25,
        "vit_a_rae": 770, "vit_d": 10, "vit_e": 14, "vit_k": 80,
        "b1": 1.4, "b2": 1.4, "niacin": 15, "b6": 1.4,
        "folate_dfe": 400, "b12": 2.4, "pantothenic": 5.0,
        "biotin": 40, "choline": 450, "vit_c": 100,
        "ca": 800, "p": 710, "k": 2000, "na": 1500, "mg": 320,
        "fe": 12, "i": 120, "zn": 12, "se": 60, "cu": 0.8, "mn": 4.5, "mo": 25,
    },
    "female_30_49": {
        "energy_kcal": 1700, "protein": 55, "fiber": 25,
        "la": 7.56, "ala": 1.13, "epa_dha": 0.25,
        "vit_a_rae": 660, "vit_d": 10, "vit_e": 14, "vit_k": 80,
        "b1": 1.2, "b2": 1.2, "niacin": 12, "b6": 1.4,
        "folate_dfe": 400, "b12": 2.4, "pantothenic": 5.0,
        "biotin": 40, "choline": 380, "vit_c": 100,
        "ca": 800, "p": 710, "k": 2000, "na": 1500, "mg": 320,
        "fe": 18, "i": 120, "zn": 8.5, "se": 60, "cu": 0.8, "mn": 4.0, "mo": 25,
    },
    # 50–64 岁女性（DRIs 2023）：低强度身体活动 EER 1600 kcal/d；绝经后无月经铁 RNI 12 mg/d；
    # 2023 版 50 岁以上钙 RNI 维持 800 mg/d，其余与 30–49 岁女性相同。
    "female_50_64": {
        "energy_kcal": 1600, "protein": 55, "fiber": 25,
        "la": 7.56, "ala": 1.13, "epa_dha": 0.25,
        "vit_a_rae": 660, "vit_d": 10, "vit_e": 14, "vit_k": 80,
        "b1": 1.2, "b2": 1.2, "niacin": 12, "b6": 1.4,
        "folate_dfe": 400, "b12": 2.4, "pantothenic": 5.0,
        "biotin": 40, "choline": 380, "vit_c": 100,
        "ca": 800, "p": 710, "k": 2000, "na": 1500, "mg": 320,
        "fe": 12, "i": 120, "zn": 8.5, "se": 60, "cu": 0.8, "mn": 4.0, "mo": 25,
    },
}
UL = {
    "retinol": 3000, "vit_d": 50, "vit_e": 700,
    "vit_c": 2000, "ca": 2000, "p": 3500, "fe": 42, "i": 600, "zn": 40,
    "se": 400, "cu": 8, "mn": 11, "choline": 3000, "na": 2000,
}
# WHO/FAO 2007 成人必需氨基酸模式 (mg/g 蛋白质)
EAA_PATTERN = {"his": 15, "ile": 30, "leu": 59, "lys": 45, "met_cys": 22,
               "phe_tyr": 38, "thr": 23, "trp": 6, "val": 39}

RISK_LIMITS = {
    # 仅作为高心血管风险情景的参考阈值；DRIs 2023 对一般成人未设膳食胆固醇 UL，
    # 膳食指南(2022) 也未对健康成人设 300mg 硬上限，因此模型默认不启用该约束。
    "cholesterol_mg_day": 300,
    "protein_pct_energy_min": 10.0, "protein_pct_energy_max": 20.0,
    "carb_pct_energy_min": 50.0, "carb_pct_energy_max": 65.0,
    "fat_pct_energy": 30.0, "fat_pct_energy_min": 20.0,
    "sfa_pct_energy": 10.0,
    "trans_pct_energy": 1.0,
    "n6_pct_energy": 9.0, "n6_pct_energy_min": 2.5,
    "n3_pct_energy": 2.0, "n3_pct_energy_min": 0.5,
    "epa_dha_g_day_max": 2.0,
    "b6_ul_mg": 60.0,
    "added_sugars_g_day": 25.0,
    "max_food_g_day": 2000,
    "note": "能量固定为 EER（男性 2050 / 女性 1700 kcal/d），不再允许以 2500 kcal 上限超能量进食；"
            "蛋白质 10~20%E、碳水化合物 50~65%E（可利用碳水 = 总碳水-纤维，4 kcal/g）、脂肪 20~30%E、"
            "饱和脂肪<10%E、n-6 PUFA 2.5~9%E、n-3 PUFA(ALA+EPA+DHA) 0.5~2%E、EPA+DHA 250~2000mg/d "
            "取自 DRIs 2023 表7-0-1 成人 AMDR；反式脂肪<1%E、维B6 UL 60mg/d、添加糖<25g/d 取自 DRIs 2023/膳食指南。"
            "胆固醇 300mg/d 不再是默认硬约束：DRIs 2023 一般成人未设 UL，膳食指南(2022) 未设 300mg 上限，"
            "仅用于高血脂/心血管高风险情景（见 scenarios.py）。"
            "食物总重≤2000g/日可食部（补剂不计入），依据膳食指南平衡膳食宝塔各类上限之和约2020g。",
}

# 数据质量审计：哪些营养素仍存在缺失记 0 的食物、哪些食物使用了 proxy
missing_zero_by_nutrient = {
    k: [f["name"] for f in foods if k in f["missing_nutrients_zero"]]
    for k in NUTRIENTS
}
data_quality = {
    "n_foods": len(foods),
    "proxy_food_count": sum(1 for f in foods if "usda_proxy_id" in f),
    "fallback_food_count": sum(1 for f in foods if "usda_fallback_id" in f),
    "missing_zero_food_count_by_nutrient": {
        k: len(v) for k, v in missing_zero_by_nutrient.items()
    },
    "missing_zero_foods_by_nutrient": missing_zero_by_nutrient,
    "policy": "中国食物成分表 -> 直接 USDA SR Legacy 匹配 -> 同类 USDA proxy 补缺 -> "
              "同类 USDA fallback 补缺 -> EAA 按已有食物中位 AA/蛋白比补全 -> 仍缺失记 0；"
              "植物性食物视黄醇/胆固醇与未添加糖/酒精按结构性 0 处理。"
              "proxy、fallback、EAA 比例补全与残留缺失逐食物记录在 proxy_filled_nutrients / "
              "fallback_filled_nutrients / eaa_median_ratio_imputed / missing_nutrients_zero。",
    "eaa_median_mg_per_g_protein": {k: round(v * 1000, 2) for k, v in median_aa_per_protein.items()},
}

out = {"foods": foods, "requirements": REQUIREMENTS, "ul": UL, "eaa_pattern": EAA_PATTERN,
       "risk_limits": RISK_LIMITS, "glycemic_limits": GI_DATA["limits"],
       "data_quality": data_quality,
       "notes": {"oil_density_kg_per_l": 0.92, "soysauce_density_kg_per_l": 1.15,
                 "iodized_salt_mg_kg": 25, "cooking_retention_iodine": 0.8,
                 "carotene_to_rae_divisor": 12}}
(ROOT / "data/dataset.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"built {len(foods)} foods -> data/dataset.json")
missing = []
for f in foods:
    n = f["nutrients"]
    if n["energy_kcal"] == 0 or n["protein"] == 0:
        missing.append(f["name"])
print("missing macro (oils/salt expected):", missing)
print(f"USDA proxy foods: {data_quality['proxy_food_count']}; "
      f"fallback foods: {data_quality['fallback_food_count']}; "
      f"fiber nonzero: {sum(1 for f in foods if f['nutrients']['fiber'] > 0)}/{len(foods)}, "
      f"EAA(his) nonzero: {sum(1 for f in foods if f['nutrients']['his'] > 0)}/{len(foods)}")
remaining = {k: v for k, v in data_quality["missing_zero_food_count_by_nutrient"].items()
             if v and k not in ("biotin",)}
print("remaining missing-zero (excluding biotin):", remaining)
