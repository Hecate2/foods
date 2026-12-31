"""声明式人群/疾病 profile 与自定义食物数据集的加载、构建与优化运行。

用法示例：
  python scripts/profile.py --list
  python scripts/profile.py --profile healthy_male
  python scripts/profile.py --profile diabetes --profile gout --supplements
  python scripts/profile.py --profile diabetes --profile gout --profile ckd_uremia   # 默认多进程并行
  python scripts/profile.py --profile diabetes_male --no-min-k                       # 快速只算最低成本
  python scripts/profile.py --profile profiles/ckd_uremia.json --frontier             # 显式开品种数前沿
  python scripts/profile.py --profile gout --food-csv my_foods.csv
  python scripts/profile.py --profile healthy_female --food-patch my_patch.json

性能说明：多个 --profile 默认用 ProcessPoolExecutor 并行（--jobs/-j 控制进程数，1 为串行）；
单 profile 内部默认跑 LP + 最低成本 MILP + 最小品种 MILP（minimize_count 定位最小 K 后 exact_k 细化成本），
可用 --no-min-k 跳过最小品种、--time-limit 限制单次 MILP 秒数（默认 60s）。

profile JSON 字段（均可选，除 name/description 外省略即用默认值）：
  base                   继承的需求档案名（"male_30_49" / "female_30_49" / "female_50_64"），默认 male_30_49
  use_supplements        是否默认使用「食物+补剂」模型（默认 false；CLI --supplements 可覆盖）
  cooking_buffer         是否对食物侧维C/B1/叶酸计烹调损失（默认纯食物 false，补剂模型默认 true，profile 显式指定则优先）
  requirement_overrides  覆盖 RNI/AI 需求下界（如 protein、fiber；energy_kcal 同时作为默认能量目标，联动 EAA 下限）
  nutrient_bounds        覆盖任意营养约束行的 lb/ub，如 {"protein": {"ub": 45}, "p": {"ub": 900}, "k": {"ub": 2500}}
  ul_overrides           覆盖 dataset UL 字典（如 {"ca": 2000}）
  risk_limits_overrides  覆盖 dataset risk_limits 字段（如 added_sugars_g_day、max_food_g_day）
  amdr_overrides         覆盖供能比上下界，如 {"carb_pct_e": [45, 60], "protein_pct_e": [15, 20]}（null 保持原界）
  cholesterol_limit_mg   膳食胆固醇硬上限（默认 null 不设）
  glycemic               升糖护栏 {"enabled": true, "gl_max": 150, "avg_gi_max": 55, "refined_carb_pct_e_max": 15}
  absorption             吸收率（相对正常 DRIs 基线）：{"vit_d": 0.5, "food": {"b12": 0.4}, "supplement": {"b12": 0.8}}
                         仅折减需求/EAA 下限行中的有效摄入；UL、钠上限等安全约束仍按实际摄入量计算，绝不因吸收差而放宽。
  exclude_names          排除的食物名称列表（精确匹配）
  exclude_tags           排除含任一指定标签的食物列表（tags 来自 data/glycemic_index.json 或 CSV tags 列）
  group_limits           食物分组克/日限制列表：[{"name": "group:meat", "tags": [...], "names": [...], "min_g": ..., "max_g": ...}]
                         tags 为“含任一标签”匹配，与 names 取并集；补剂不计入。
  extra_constraints      额外线性约束列表：[{"name": "...", "terms": {"p": 1.0, "protein": -5.0}, "min": ..., "max": ..., "food_only": false}]
                         terms 支持所有营养键与复合键（epa_dha、carb_avail、glycemic_load 等）及 "__weight_g__"。
  require_epa_dha / require_eaa / iodine_baseline_ug / min_energy / max_energy
  food_patch             内置食物补丁路径（相对仓库根目录，格式同 --food-patch），在 CLI 补丁之前应用
  weight_exempt_tags     不计入食物总重上限（max_food_g_day）的食物标签列表，如 ["dairy"] 让牛奶不占食物克重
  weight_exempt_names    不计入食物总重上限的食物名称列表；豁免食物仍计入所有营养与分组克数限制
  supplement_ids         仅开放指定补剂 id 列表（null 为全部非 opt_in 补剂；opt_in 补剂如 algae_oil_vegan/vit_b12_25 须显式列出）
  disabled_supplements   禁用指定补剂 id 列表（如慢性肾病禁用含钾 300mg/片的 iodine_k）
  price_variant          补剂价格档（默认 baseline）
  milp_max_k             最小品种搜索的可选品种数上限（默认不设上限；最小品种搜索用 minimize_count MILP 精确求解）
  notes                  医学依据、适用分期与使用警示（纯说明文本，不参与计算）

自定义食物数据：
  --food-csv PATH   CSV 中的食物构成完整候选食物表（同名食物自动继承原营养并覆盖非空单元格；未出现的原名食物即被移除；
                    新增食物可用 copy_from 列复制相近食物的营养数值，gi/tags 需显式给出；price_kg 单位为元/kg 可食部）。
  --food-patch PATH JSON 补丁：{"remove_foods": [...], "food_updates": {名: {price_kg/cap_g/gi/tags/nutrients}},
                    "add_foods": [...], "price_tag_multipliers": {tag: 倍数}}。
"""
import argparse
import copy
import csv
import io
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from optimize import DietModel, DATA, ROOT
from optimize_with_supplements import SupplementDietModel

PROFILES_DIR = ROOT / "profiles"


def load_profile(ref):
    """ref 可为 profiles/ 下的名字（如 'gout'）或任意 JSON 文件路径。"""
    p = Path(ref)
    if p.exists() and p.is_file():
        path = p
    else:
        path = PROFILES_DIR / f"{ref}.json"
        if not path.exists():
            raise FileNotFoundError(f"找不到 profile '{ref}'（已查找 {path}；可用 --list 查看内置示例）")
    data = json.loads(path.read_text(encoding="utf-8"))
    data.setdefault("_source", str(path))
    return data


def list_profiles():
    out = []
    for p in sorted(PROFILES_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out.append((p.stem, d.get("description", "")))
    return out


def apply_food_patch(data, patch):
    foods = data["foods"]
    remove = set(patch.get("remove_foods") or [])
    updates = patch.get("food_updates") or {}
    for name, u in updates.items():
        matched = [f for f in foods if f["name"] == name]
        if not matched:
            raise ValueError(f"food_updates 未找到食物 '{name}'")
        for f in matched:
            for k in ("price_kg", "cap_g", "gi"):
                if k in u and u[k] is not None:
                    f[k] = float(u[k])
            if "tags" in u and u["tags"] is not None:
                f["tags"] = list(u["tags"])
            if "nutrients" in u and u["nutrients"]:
                f["nutrients"].update({k: float(v) for k, v in u["nutrients"].items()})
    tag_mult = patch.get("price_tag_multipliers") or {}
    if tag_mult:
        for f in foods:
            mult = 1.0
            for t, m in tag_mult.items():
                if t in f.get("tags", []):
                    mult *= float(m)
            if mult != 1.0:
                f["price_kg"] = round(f["price_kg"] * mult, 4)
    template_nut = {k: 0.0 for k in foods[0]["nutrients"]}
    base_map = {f["name"]: f for f in foods}
    for nf in patch.get("add_foods") or []:
        if "name" not in nf or "price_kg" not in nf:
            raise ValueError(f"add_foods 每项至少需要 name 与 price_kg：{nf}")
        row = copy.deepcopy(nf)
        nutr = dict(template_nut)
        if nf.get("copy_from"):
            src = base_map.get(nf["copy_from"])
            if src is None:
                raise ValueError(f"add_foods copy_from 未找到 '{nf['copy_from']}'")
            nutr.update(src["nutrients"])
        nutr.update({k: float(v) for k, v in (nf.get("nutrients") or {}).items()})
        row["nutrients"] = nutr
        row.setdefault("cap_g", 300.0)
        row.setdefault("tags", [])
        row.setdefault("gi", None)
        row.setdefault("group", "user_patch")
        row.setdefault("source", "user_patch")
        row["price_kg"] = float(row["price_kg"])
        row["nutrients"]["carb_avail"] = max(row["nutrients"].get("carb", 0.0) - row["nutrients"].get("fiber", 0.0), 0.0)
        foods.append(row)
    if remove:
        data["foods"] = [f for f in foods if f["name"] not in remove]


def apply_food_csv(data, csv_path):
    """从 CSV 读取食物表。CSV 中的行构成完整候选表；同名食物继承原营养后覆盖非空列。"""
    rows = list(csv.DictReader(Path(csv_path).open(encoding="utf-8-sig")))
    if not rows:
        raise ValueError(f"{csv_path} 为空或缺少表头")
    base_map = {f["name"]: copy.deepcopy(f) for f in data["foods"]}
    nut_keys = list(data["foods"][0]["nutrients"].keys())
    meta_keys = {"name", "group", "gi", "tags", "price_kg_market", "edible_pct", "price_kg",
                 "cap_g", "copy_from", "china_id", "usda_id", "usda_proxy_id", "usda_fallback_id",
                 "proxy_filled_nutrients", "fallback_filled_nutrients",
                 "eaa_median_ratio_imputed", "missing_nutrients_zero", "source"}
    extra_cols = set(rows[0].keys()) - meta_keys - set(nut_keys)
    if extra_cols:
        print(f"WARN: CSV 存在未识别列（已忽略）：{sorted(extra_cols)}")

    new_foods, warnings = [], []
    seen_names = set()
    for line_no, r in enumerate(rows, start=2):
        name = (r.get("name") or "").strip()
        if not name:
            continue
        if name in seen_names:
            raise ValueError(f"CSV 第 {line_no} 行食物重名：{name}")
        seen_names.add(name)
        copy_from = (r.get("copy_from") or "").strip()
        if name in base_map:
            f = copy.deepcopy(base_map[name])
        elif copy_from and copy_from in base_map:
            f = copy.deepcopy(base_map[copy_from])
            f["name"] = name
            f["gi"] = None    # 新食物 GI 默认走保守兜底（default_missing_gi），建议显式填写
            f["tags"] = []    # 不继承模板 tags（如 refined_grain），除非 CSV 显式给出 tags
            warnings.append(f"新增食物 '{name}' 从 '{copy_from}' 复制营养模板（第 {line_no} 行）；未显式给出 gi/tags 时 gi 用保守默认、tags=[]，请核对")
        else:
            f = {"name": name, "group": "user_csv", "cap_g": 300.0, "gi": None, "tags": [],
                 "source": "user_csv",
                 "nutrients": {k: 0.0 for k in nut_keys}}
            filled = [c for c in nut_keys if (r.get(c) or "").strip() != ""]
            warnings.append(f"新增食物 '{name}'（第 {line_no} 行）无 copy_from，未填写的 {len(nut_keys) - len(filled)} 项营养按 0 处理")
        if (r.get("cap_g") or "").strip():
            f["cap_g"] = float(r["cap_g"])
        if (r.get("price_kg") or "").strip():
            f["price_kg"] = float(r["price_kg"])
        elif (r.get("price_kg_market") or "").strip():
            ed = float(r["edible_pct"]) if (r.get("edible_pct") or "").strip() else 100.0
            f["price_kg"] = round(float(r["price_kg_market"]) / (ed / 100.0), 4)
        if name not in base_map and "price_kg" not in f:
            raise ValueError(f"CSV 第 {line_no} 行新食物 '{name}' 缺少 price_kg（元/kg 可食部）")
        if (r.get("gi") or "").strip():
            f["gi"] = float(r["gi"])
        if (r.get("tags") or "").strip():
            f["tags"] = [t.strip() for t in str(r["tags"]).replace("，", ";").replace(",", ";").split(";") if t.strip()]
        for k in nut_keys:
            if k == "carb_avail":
                continue
            if (r.get(k) or "").strip() != "":
                f["nutrients"][k] = float(r[k])
        # 若改过 carb 或 fiber 且未显式填 carb_avail，则重算可利用碳水
        ca_given = (r.get("carb_avail") or "").strip() != ""
        if ca_given:
            f["nutrients"]["carb_avail"] = float(r["carb_avail"])
        elif (r.get("carb") or "").strip() != "" or (r.get("fiber") or "").strip() != "":
            f["nutrients"]["carb_avail"] = max(f["nutrients"].get("carb", 0.0) - f["nutrients"].get("fiber", 0.0), 0.0)
        f["source"] = f.get("source", "") or "user_csv"
        new_foods.append(f)

    if not new_foods:
        raise ValueError(f"{csv_path} 中没有任何有效食物行")
    data["foods"] = new_foods
    for w in warnings:
        print("WARN:", w)


def build_model(profile, use_supplements=None, food_csv=None, food_patch=None,
                base_dataset=None):
    """根据 profile dict 构建 DietModel 或 SupplementDietModel（不污染全局 DATA）。"""
    data = copy.deepcopy(base_dataset) if base_dataset is not None else copy.deepcopy(DATA)
    if food_csv:
        apply_food_csv(data, food_csv)
    if profile.get("food_patch"):
        refs = profile["food_patch"] if isinstance(profile["food_patch"], list) else [profile["food_patch"]]
        for ref in refs:
            p = Path(ref)
            patch = json.loads((p if p.is_absolute() else ROOT / p).read_text(encoding="utf-8"))
            apply_food_patch(data, patch)
    if food_patch:
        patch = json.loads(Path(food_patch).read_text(encoding="utf-8")) if isinstance(food_patch, (str, Path)) else food_patch
        apply_food_patch(data, patch)

    # 每个模型独立的 risk_limits / ul / requirements 副本（覆盖后不写回全局）
    data["risk_limits"] = {**data["risk_limits"], **(profile.get("risk_limits_overrides") or {})}
    data["ul"] = {**data["ul"], **(profile.get("ul_overrides") or {})}

    base_name = profile.get("base", "male_30_49")
    gly = profile.get("glycemic") or {}
    sup_mode = bool(profile.get("use_supplements", False)) if use_supplements is None else bool(use_supplements)
    # cooking_buffer 默认值：纯食物默认 False（更快更便宜的模型下界），补剂模型默认 True；profile 指定则优先
    cb = profile.get("cooking_buffer")
    if cb is None:
        cb = True if sup_mode else False

    kw = dict(
        profile=base_name,
        require_epa_dha=profile.get("require_epa_dha", True),
        require_eaa=profile.get("require_eaa", True),
        min_energy=profile.get("min_energy"),
        max_energy=profile.get("max_energy"),
        cholesterol_limit_mg=profile.get("cholesterol_limit_mg"),
        iodine_baseline_ug=profile.get("iodine_baseline_ug", 30.0),
        cooking_buffer=bool(cb),
        glycemic_guardrails=bool(gly.get("enabled", True)),
        gl_max=gly.get("gl_max"),
        avg_gi_max=gly.get("avg_gi_max"),
        refined_carb_pct_e_max=gly.get("refined_carb_pct_e_max"),
        amdr_overrides=profile.get("amdr_overrides"),
        dataset=data,
        requirement_overrides=profile.get("requirement_overrides"),
        nutrient_bounds=profile.get("nutrient_bounds"),
        absorption=profile.get("absorption"),
        group_limits=profile.get("group_limits"),
        extra_constraints=profile.get("extra_constraints"),
        exclude_names=profile.get("exclude_names"),
        exclude_tags=profile.get("exclude_tags"),
        weight_exempt_tags=profile.get("weight_exempt_tags"),
        weight_exempt_names=profile.get("weight_exempt_names"),
    )
    if sup_mode:
        m = SupplementDietModel(
            supplement_ids=profile.get("supplement_ids"),
            price_variant=profile.get("price_variant", "baseline"),
            supplement_exclusions=profile.get("disabled_supplements"),
            **kw)
    else:
        m = DietModel(**kw)
    m.profile_info = profile
    m.sup_mode = sup_mode
    return m


def verify_solution(m, x, label="", milp=False, tol=1e-4):
    """独立复核所有行约束与变量边界；milp=True 时额外复核最低购买量 min_q 与补剂周期有理数剂量。

    注意：min_q 是“一旦选用不得低于该量”的整数门槛，只对 MILP 成立；LP 松弛允许任意小量。
    """
    A, lb, ub = m.matrix_full() if hasattr(m, "matrix_full") else m.matrix()
    y = A @ x
    lo_bad = np.isfinite(lb) & (y < lb - tol)
    hi_bad = np.isfinite(ub) & (y > ub + tol)
    if np.any(lo_bad) or np.any(hi_bad):
        bad = [m.rows[i][0] for i in np.where(lo_bad | hi_bad)[0]]
        raise RuntimeError(f"{label} 约束校验失败: {bad}")
    if np.any(x < -1e-6):
        raise RuntimeError(f"{label} 存在负剂量")
    for i in range(m.n):
        if x[i] > m.cap[i] + 1e-4:
            raise RuntimeError(f"{label} 食物 {m.foods[i]['name']} 超过上限 cap")
        if milp and x[i] > 1e-4 and x[i] < m.min_q[i] - 1e-4:
            raise RuntimeError(f"{label} 食物 {m.foods[i]['name']} 用量 {x[i]:.3f} 低于最低实用量 {m.min_q[i]}")
    if milp and hasattr(m, "sups"):
        for j in range(m.m):
            s = x[m.n + j]
            if s > m.max_doses[j] + 1e-4:
                raise RuntimeError(f"{label} 补剂 {m.sups[j]['name']} 超过 max_doses")
            if s > 1e-7:
                eff_k = min(7, int(m.max_interval_days[j]))
                ok = any(1 <= round(s * k) <= np.floor(m.max_doses[j] * k)
                         and abs(s - round(s * k) / k) < 1e-5
                         for k in range(1, eff_k + 1))
                if not ok:
                    raise RuntimeError(f"{label} 补剂 {m.sups[j]['name']} 日均剂量 {s} 不满足周期约束")
    return True


def run_one(profile, args, save=True):
    name = profile.get("name") or Path(profile.get("_source", "profile")).stem
    m = build_model(profile, use_supplements=args.sup_mode,
                    food_csv=args.food_csv, food_patch=args.food_patch,
                    base_dataset=getattr(args, "_base_dataset", None))
    tl = float(profile.get("milp_time_limit", getattr(args, "time_limit", None) or 60.0))
    print(f"\n{'='*78}\nProfile: {name} — {profile.get('description', '')} "
          f"({'食物+补剂' if m.sup_mode else '纯食物'}模型，{m.n} 食物"
          + (f" + {m.m} 补剂" if m.sup_mode else "") + ")")
    if profile.get("notes"):
        print(f"医学说明: {profile['notes']}")
    if m.abs_food or m.abs_sup:
        print(f"吸收率系数: 食物 {m.abs_food or '默认1.0'}；补剂 {m.abs_sup or '默认1.0'}（仅作用于需求行）")

    out = {"profile": name, "description": profile.get("description", ""),
           "sup_mode": m.sup_mode, "n_foods_available": m.n}

    lp = m.solve_lp()
    if lp is None:
        print("结果：LP 不可行！请检查需求上下界/分组限制是否互相冲突。")
        out["lp_infeasible"] = True
        if save:
            save_out(args, name, out, multi=len(args.profiles or []) > 1)
        return out
    verify_solution(m, lp[0], "LP", milp=False)
    out["lp"] = m.report(lp[0], f"{name} LP 理论下界", verbose=True)

    # MILP 最低成本（品种数不限，最低购买量与补剂周期约束生效）
    sol_min_cost = m.solve_milp(time_limit=tl)
    if sol_min_cost is not None:
        verify_solution(m, sol_min_cost[0], "MILP 最低成本", milp=True)
        info_mc = dict(m.last_solve_info)
        out["milp_min_cost"] = m.report(sol_min_cost[0], f"{name} MILP 最低成本", verbose=True)
        out["milp_min_cost_solve"] = {k: info_mc.get(k) for k in ("proven_optimal", "mip_gap", "status")}
    else:
        print("MILP 最低成本求解无可行解。")

    max_k = profile.get("milp_max_k")
    if getattr(args, "min_k", True):
        # 先用 minimize_count=True 直接求全局最小 K（避免逐个证明 K-1, K-2... 不可行），
        # 再固定 exact_k=K_min 求「最小品种下的最低成本」；milp_max_k 仅作可选安全上限提示。
        k_min = None
        sol_min_k_count = m.solve_milp(minimize_count=True, time_limit=tl)
        info_mc_k = dict(m.last_solve_info)
        if sol_min_k_count is not None:
            k_min = int(m.last_solve_info.get("k_bought", 0)) or None
        if k_min is None:
            print(f"最小品种数 MILP 未在 {tl:.0f}s 内找到可行解（可调大 --time-limit 或用 --no-min-k 跳过）。")
        elif max_k is not None and k_min > int(max_k):
            print(f"最小品种 K={k_min} 超过 profile 设置的 milp_max_k={max_k}，已略过 exact_k 成本细化。")
        else:
            out["min_k"] = k_min
            out["min_varieties_solve"] = {k: info_mc_k.get(k) for k in ("proven_optimal", "mip_gap", "status")}
            sol_k = m.solve_milp(exact_k=k_min, time_limit=tl)
            if sol_k is not None:
                verify_solution(m, sol_k[0], f"MILP K={k_min}", milp=True)
                info_k = dict(m.last_solve_info)
                rep_k = m.report(sol_k[0], f"{name} 最小品种 K={k_min}", verbose=False)
                if m.sup_mode:
                    print(f"\n最小总品种 K={k_min}（食物 {rep_k['k_food']} + 补剂 {rep_k['k_sup']}），日成本 {rep_k['cost_day']:.3f} 元")
                    for f in rep_k["foods"]:
                        print(f"  {f['name']:<24}{f['g']:>8.1f} g")
                    for s in rep_k["supplements"]:
                        print(f"  {s['name']:<24}{s['schedule']}")
                else:
                    print(f"\n最小品种 K={k_min} 最低成本 {rep_k['cost_day']:.3f} 元/日："
                          + "、".join(f"{it['name']}{it['g']:.0f}g" for it in rep_k["items"]))
                out["min_varieties_milp"] = rep_k
                out["min_k_min_cost_solve"] = {k: info_k.get(k) for k in ("proven_optimal", "mip_gap", "status")}

    # 成本容差内的最少品种（利用最小化品种数 MILP）
    if args.tolerance is not None:
        sol_t = m.solve_milp(cost_ub=lp[1] * (1 + args.tolerance), minimize_count=True, time_limit=tl)
        if sol_t is not None:
            verify_solution(m, sol_t[0], "容差最少品种", milp=True)
            info = m.last_solve_info
            k_bought = info.get("k_bought", int(sum(v > 1e-4 for v in sol_t[0])))
            print(f"\n成本 ≤ LP×(1+{args.tolerance:.0%}) 内的最少品种 K={k_bought}，实际日成本 {sol_t[1]:.4f} 元")
            out["cost_tolerance_min_varieties"] = {"tolerance": args.tolerance, "k": k_bought, "cost_day": round(sol_t[1], 4)}

    if args.frontier:
        frontier = []
        lo_k = max(1, out.get("min_k", 1))
        hi_k = min(int(max_k), lo_k + 8) if max_k is not None else lo_k + 8
        print(f"\n品种数 K -> 最低成本（K={lo_k}..{hi_k}）：")
        for k in range(lo_k, hi_k + 1):
            sk = m.solve_milp(exact_k=k, time_limit=tl)
            if sk is None:
                print(f"  K={k:>2}: 不可行/限时内未解出")
                continue
            verify_solution(m, sk[0], f"frontier K={k}", milp=True)
            frontier.append({"k": k, "cost_day": round(sk[1], 4)})
            print(f"  K={k:>2}: {sk[1]:.3f} 元/日")
        out["frontier"] = frontier

    if save:
        save_out(args, name, out, multi=len(args.profiles or []) > 1)
    return out


def save_out(args, name, out, multi=False):
    if args.out and not multi:
        path = ROOT / args.out if not Path(args.out).is_absolute() else Path(args.out)
    else:
        path = ROOT / f"results_profile_{name}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"结果 JSON 已保存: {path.name}")


def _worker_run(ref, args):
    """子进程包装：捕获 stdout/stderr 并计时，不在子进程写文件（由父进程统一落盘）。"""
    buf, err = io.StringIO(), io.StringIO()
    t0 = time.time()
    try:
        with redirect_stdout(buf), redirect_stderr(err):
            prof = load_profile(ref)
            out = run_one(prof, args, save=False)
        return ref, out, buf.getvalue(), err.getvalue(), None, round(time.time() - t0, 2)
    except Exception:
        return ref, None, buf.getvalue(), err.getvalue(), traceback.format_exc(), round(time.time() - t0, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", dest="profiles", action="append",
                    help="profile 名称（profiles/ 下）或 JSON 路径，可多次指定")
    ap.add_argument("--list", action="store_true", help="列出内置示例 profiles")
    ap.add_argument("--supplements", dest="sup_mode", action="store_true", help="强制使用食物+补剂模型")
    ap.add_argument("--no-supplements", dest="sup_mode", action="store_false", help="强制使用纯食物模型")
    ap.set_defaults(sup_mode=None, min_k=True)
    ap.add_argument("--food-csv", help="自定义食物 CSV（列格式同 data/food_catalog.csv）")
    ap.add_argument("--food-patch", help="自定义食物 JSON 补丁文件")
    ap.add_argument("--tolerance", type=float, default=None,
                    help="额外计算：日成本不超过 LP×(1+tolerance) 时的最少品种数（如 0.05）")
    ap.add_argument("--frontier", action="store_true", help="计算最小 K 附近 +0..8 的品种数-成本前沿（计算量较大）")
    ap.add_argument("--no-min-k", dest="min_k", action="store_false",
                    help="跳过最小品种数 MILP，只算 LP 与最低成本 MILP（最快模式）")
    ap.add_argument("--time-limit", type=float, default=60.0,
                    help="单次 MILP 求解的时间上限（秒，默认 60；超时但有可行解时仍输出并标注）")
    ap.add_argument("--jobs", "-j", type=int, default=None,
                    help="并行进程数（默认 min(profile数, CPU核数)；设为 1 关闭并行）")
    ap.add_argument("--out", help="单 profile 运行时的输出 JSON 文件名（默认 results_profile_<name>.json）")
    args = ap.parse_args()

    if args.list:
        print("内置示例 profiles（位于 profiles/ 目录）：")
        for name, desc in list_profiles():
            print(f"  {name:<20}{desc}")
        return
    if not args.profiles:
        ap.error("请指定 --profile <名称或JSON路径>（或用 --list 查看示例）")

    # 子进程直接使用各自模块内加载的 DATA 深拷贝，不随 args 序列化整个数据集
    args._base_dataset = None
    n_prof = len(args.profiles)
    jobs = max(1, min(int(args.jobs) if args.jobs else (os.cpu_count() or 1), n_prof))
    t_all = time.time()

    if jobs == 1:
        for ref in args.profiles:
            t0 = time.time()
            run_one(load_profile(ref), args, save=True)
            print(f"\n本 profile 耗时 {time.time() - t0:.2f}s")
    else:
        print(f"多进程并行求解：{n_prof} 个 profile，jobs={jobs}（总耗时取决于最慢的一个 profile）")
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(_worker_run, args.profiles, [args] * n_prof))
        failed = 0
        for ref, out, text, err_text, tb, elapsed in results:
            print(text)
            if err_text:
                print(err_text, file=sys.stderr)
            if tb is not None:
                failed += 1
                print(f"\n[失败] {ref}（耗时 {elapsed:.1f}s）：\n{tb}", file=sys.stderr)
                continue
            save_out(args, out["profile"], out, multi=n_prof > 1)
            print(f"完成 {ref}（耗时 {elapsed:.2f}s）")
        if failed:
            raise SystemExit(f"共 {failed}/{n_prof} 个 profile 运行失败，详见上方错误信息")
    print(f"\n全部 {n_prof} 个 profile 完成，总墙钟耗时 {time.time() - t_all:.2f}s")


if __name__ == "__main__":
    main()
