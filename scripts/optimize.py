"""最低成本 + 最少品种的长期营养膳食优化（线性规划 / 混合整数规划）。

约束依据：中国营养学会《中国居民膳食营养素参考摄入量(2023版)》30-49岁成人
（男性为默认，可选女性）；必需氨基酸按 WHO/FAO(2007) 成人模式。
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, vstack as sp_vstack

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/dataset.json"
if not DATA_PATH.exists():
    raise FileNotFoundError(f"缺少 {DATA_PATH}，请先运行 `python scripts/build_dataset.py` 生成数据集。")
DATA = json.loads(DATA_PATH.read_text(encoding="utf-8"))
# 烹饪损失缓冲：仅作用于食物来源；补剂不经过烹调（在 SupplementDietModel 中单独处理）。
COOKING_FACTORS = {"vit_c": 1.5, "b1": 1.3, "folate_dfe": 1.3}

# 供能比约束：(营养键, 产能系数 kcal/g, 下限%E, 上限%E)，依据 DRIs 2023 表7-0-1
# 蛋白质/碳水 AMDR 与脂肪/脂肪酸一起完整纳入；碳水按可利用碳水（总碳水-纤维）计 4 kcal/g。
RISK_PCT_ROWS = {
    "protein_pct_e": ("protein", 4.0, 10.0, 20.0),
    "carb_pct_e": ("carb_avail", 4.0, 50.0, 65.0),
    "fat_pct_e": ("fat", 9.0, 20.0, 30.0),
    "sfa_pct_e": ("sfa", 9.0, None, 10.0),
    "trans_pct_e": ("trans", 9.0, None, 1.0),
    "la_pct_e": ("la", 9.0, 2.5, 9.0),
    "n3_pufa_pct_e": ("n3_pufa", 9.0, 0.5, 2.0),
}
# RISK_PCT_ROWS 各上下界对应的 DATA["risk_limits"] 键（使 dataset.json 中的配置真实生效）
RISK_PCT_LIMIT_KEYS = {
    "protein_pct_e": ("protein_pct_energy_min", "protein_pct_energy_max"),
    "carb_pct_e": ("carb_pct_energy_min", "carb_pct_energy_max"),
    "fat_pct_e": ("fat_pct_energy_min", "fat_pct_energy"),
    "sfa_pct_e": (None, "sfa_pct_energy"),
    "trans_pct_e": (None, "trans_pct_energy"),
    "la_pct_e": ("n6_pct_energy_min", "n6_pct_energy"),
    "n3_pufa_pct_e": ("n3_pct_energy_min", "n3_pct_energy"),
}


def check_milp_solution(res, A2, lb2, ub2, integrality, bounds):
    """校验 MILP 返回解的可行性；超时但有可行 incumbent(status=1) 时也可接受并标注未证明最优。"""
    info = {"status": int(getattr(res, "status", -1)),
            "proven_optimal": bool(getattr(res, "success", False)),
            "mip_gap": float(getattr(res, "mip_gap", 0.0) or 0.0),
            "message": str(getattr(res, "message", ""))}
    if res.x is None or res.status not in (0, 1):
        return False, info
    x = np.asarray(res.x, dtype=float)
    if not np.all(np.isfinite(x)):
        return False, info
    act = A2 @ x
    tol = 1e-5
    fin_l, fin_u = np.isfinite(lb2), np.isfinite(ub2)
    lo_v = (float(np.min((act[fin_l] - lb2[fin_l]) / np.maximum(1.0, np.abs(lb2[fin_l]))))
            if np.any(fin_l) else 0.0)
    hi_v = (float(np.min((ub2[fin_u] - act[fin_u]) / np.maximum(1.0, np.abs(ub2[fin_u]))))
            if np.any(fin_u) else 0.0)
    int_v = (float(np.max(np.abs(x - np.round(x))[integrality == 1]))
             if np.any(integrality == 1) else 0.0)
    bnd_v = max(float(np.max(bounds.lb - x)), float(np.max(x - bounds.ub)))
    ok = bool(lo_v >= -tol and hi_v >= -tol and int_v <= 1e-4 and bnd_v <= 1e-5)
    return ok, info


class DietModel:
    def __init__(self, profile="male_30_49", require_epa_dha=True, require_eaa=True,
                 min_energy=None, max_energy=None, food_filter=None,
                 cholesterol_limit_mg=None, iodine_baseline_ug=30.0,
                 cooking_buffer=False, glycemic_guardrails=True,
                 gl_max=None, avg_gi_max=None, refined_carb_pct_e_max=None,
                 amdr_overrides=None, dataset=None, requirement_overrides=None,
                 nutrient_bounds=None, absorption=None, group_limits=None,
                 extra_constraints=None, exclude_names=None, exclude_tags=None,
                 weight_exempt_tags=None, weight_exempt_names=None):
        self.data = dataset if dataset is not None else DATA
        exclude_names = set(exclude_names or [])
        exclude_tags = set(exclude_tags or [])

        def _keep(f):
            if food_filter is not None and not food_filter(f):
                return False
            if f["name"] in exclude_names:
                return False
            if exclude_tags and exclude_tags.intersection(f.get("tags", [])):
                return False
            return True

        self.foods = [f for f in self.data["foods"] if _keep(f)]
        self.n = len(self.foods)
        # 食物总重约束的计重系数：weight_exempt_tags/names 指定的食物（如牛奶）豁免计重，
        # 但仍计入所有营养约束与分组克数限制。
        self.weight_exempt_tags = set(weight_exempt_tags or [])
        self.weight_exempt_names = set(weight_exempt_names or [])
        self.weight_counted = np.array([
            0.0 if (f["name"] in self.weight_exempt_names
                    or self.weight_exempt_tags.intersection(f.get("tags", []))) else 1.0
            for f in self.foods], dtype=float)
        self.req = dict(self.data["requirements"][profile]) if isinstance(profile, str) else dict(profile)
        if requirement_overrides:
            self.req.update(requirement_overrides)
        # 能量不再允许向上浮动到 2500 kcal：默认把下限和上限都固定在 EER 目标值。
        # 如需情景分析，可显式传入 min_energy / max_energy。
        target_energy = float(self.req["energy_kcal"])
        self.min_energy = target_energy if min_energy is None else float(min_energy)
        self.max_energy = target_energy if max_energy is None else float(max_energy)
        if self.min_energy > self.max_energy:
            raise ValueError("min_energy > max_energy")
        self.req["energy_kcal"] = self.min_energy
        self.cholesterol_limit_mg = cholesterol_limit_mg
        self.iodine_baseline_ug = float(iodine_baseline_ug)
        # True 时对食物侧维C/B1/叶酸按烹调保留率折减系数（等价于有效摄入量），
        # 需求与 UL 仍保持原始单位；补剂侧不折减（SupplementDietModel 叠加补剂列）。
        self.cooking_buffer = bool(cooking_buffer)
        self.require_epa_dha = require_epa_dha
        self.require_eaa = require_eaa
        self.cost_g = np.array([f["price_kg"] / 1000.0 for f in self.foods])
        self.cap = np.array([f["cap_g"] for f in self.foods], dtype=float)
        # 品种一旦入选，每日最低实用量（避免 1~2 克/日这类难以执行的退化解）
        self.min_q = np.array([
            1.0 if "盐" in f["name"] else
            15.0 if "肝" in f["name"] else
            5.0 if "油" in f["name"] or "酱油" in f["name"] else 10.0
            for f in self.foods], dtype=float)
        keys = list(self.data["foods"][0]["nutrients"].keys()) if self.data["foods"] else []
        self.nut = {k: np.array([f["nutrients"].get(k, 0.0) / 100.0 for f in self.foods])
                    for k in keys}
        # 吸收率系数（相对正常成人 DRIs 吸收基线）：α=0.5 表示吸收能力为正常的一半，
        # 仅在需求(RNI/AI/EER)行的下限约束中折减有效摄入，UL 与风险上限仍按实际摄入量从严计算。
        abs_cfg = absorption or {}
        common_abs = {k: float(v) for k, v in abs_cfg.items() if isinstance(v, (int, float))}
        self.abs_food = {**common_abs, **{k: float(v) for k, v in abs_cfg.get("food", {}).items()}}
        self.abs_sup = {**common_abs, **{k: float(v) for k, v in abs_cfg.get("supplement", {}).items()}}
        for label, d in (("food", self.abs_food), ("supplement", self.abs_sup)):
            for k, v in d.items():
                if not (0 < v <= 10.0):
                    raise ValueError(f"吸收率 {label}.{k}={v} 应在 (0, 10] 内")
        self.nutrient_bounds = nutrient_bounds or {}
        self.group_limits = list(group_limits or [])
        self.extra_constraints = list(extra_constraints or [])
        # 升糖压力护栏参数（依据 data/glycemic_index.json limits）
        gly_lim = self.data.get("glycemic_limits", {})
        self.glycemic_guardrails = bool(glycemic_guardrails)
        self.gl_max = float(gly_lim.get("gl_max_day", 150.0) if gl_max is None else gl_max)
        self.avg_gi_max = float(gly_lim.get("avg_gi_max", 55.0) if avg_gi_max is None else avg_gi_max)
        self.refined_carb_pct_e_max = float(
            gly_lim.get("refined_carb_pct_e_max", 15.0)
            if refined_carb_pct_e_max is None else refined_carb_pct_e_max)
        missing_gi_default = float(gly_lim.get("default_missing_gi", 100.0))
        carb_vec = self.nut.get("carb_avail", self._row("carb") - self._row("fiber"))
        self.gi = np.array([
            float(f["gi"]) if f.get("gi") is not None
            else (missing_gi_default if carb_vec[i] > 0 else 0.0)
            for i, f in enumerate(self.foods)], dtype=float)
        self.refined_mask = np.array(
            [1.0 if "refined_grain" in f.get("tags", []) else 0.0 for f in self.foods])
        # 供能比规格（实例级）：优先取 risk_limits，再叠加 amdr_overrides 情景覆盖
        rl = self.data.get("risk_limits", {})
        self.risk_pct_spec = {}
        for name, (key, kcal_per_g, lo, hi) in RISK_PCT_ROWS.items():
            lo_key, hi_key = RISK_PCT_LIMIT_KEYS[name]
            if lo_key and lo_key in rl:
                lo = rl[lo_key]
            if hi_key and hi_key in rl:
                hi = rl[hi_key]
            self.risk_pct_spec[name] = (key, kcal_per_g, lo, hi)
        for name, (lo, hi) in (amdr_overrides or {}).items():
            key, kcal_per_g, cur_lo, cur_hi = self.risk_pct_spec[name]
            self.risk_pct_spec[name] = (key, kcal_per_g,
                                        cur_lo if lo is None else lo,
                                        cur_hi if hi is None else hi)
        self._row_formulas = {}     # name -> fn(V)，V(key, absorb=False) 返回每克食物/每份补剂向量
        self._row_food_only = set()  # 仅作用于食物列（补剂列恒为 0）的行名
        self.last_solve_info = {}
        self._build_rows()

    def _row(self, key):
        return self.nut.get(key, np.zeros(self.n))

    def _food_compound_vec(self, key, absorb=False):
        """食物侧复合营养向量（每克食物）；absorb=True 时乘食物吸收率系数。"""
        if key == "n3_pufa":
            vec = self._row("ala") + self._row("epa") + self._row("dha")
        elif key == "epa_dha":
            vec = self._row("epa") + self._row("dha")
        elif key == "carb_avail" and "carb_avail" not in self.nut:
            vec = np.maximum(self._row("carb") - self._row("fiber"), 0.0)
        elif key == "glycemic_load":
            vec = (self.gi / 100.0) * self._food_compound_vec("carb_avail")
        elif key == "refined_carb_avail":
            vec = self.refined_mask * self._food_compound_vec("carb_avail")
        elif key == "__weight_g__":
            vec = np.ones(self.n)
        else:
            vec = self._row(key)
        if absorb and key in self.abs_food:
            return vec * self.abs_food[key]
        return vec

    def _compound_vec(self, key):
        return self._food_compound_vec(key)

    def _add_row(self, name, fn, lb, ub, food_only=False):
        self._row_formulas[name] = fn
        if food_only:
            self._row_food_only.add(name)
        self.rows.append((name, fn(self._food_compound_vec), lb, ub))

    def _build_rows(self):
        self.rows = []  # (name, vec, lb, ub)；公式另存于 _row_formulas 供补剂列复用
        self._row_formulas = {}
        self._row_food_only = set()
        r = self.req
        ul = self.data["ul"]
        for key, lb in r.items():
            if key in ("mo", "biotin"):  # 无系统食物成分数据；生物素亦可由肠道菌群合成
                continue
            if key == "epa_dha" and not self.require_epa_dha:
                continue
            ub = ul.get(key, np.inf)
            if key == "energy_kcal":
                ub = self.max_energy
            if key == "na":
                ub = ul["na"]  # PI-NCD ≤2000mg
            elif key == "i":
                # 上海疾控：日常饮食（未逐一建模食物+饮水）约提供25~50µg碘，保守取30µg
                lb = max(0.0, lb - self.iodine_baseline_ug)
            # 需求行按吸收率折算有效摄入（补剂列由子类用 abs_sup 同样处理）
            self._add_row(key, lambda V, k=key: V(k, True), lb, ub)
        # UL 单独约束（视黄醇等）：按实际摄入，不随吸收率放宽
        for key, ub in ul.items():
            if key in self.req or key == "na":
                continue
            vec = self._row(key)
            if np.any(vec > 0) or key in self.abs_food:
                self._add_row("UL:" + key, lambda V, k=key: V(k), -np.inf, ub)
        # 必需氨基酸 (mg/g 蛋白 × RNI蛋白 → g/day)
        if self.require_eaa:
            for aa, mg_per_g in self.data["eaa_pattern"].items():
                self._add_row("EAA:" + aa, lambda V, k=aa: V(k, True),
                              mg_per_g * r["protein"] / 1000.0, np.inf)
        # 分组上限（tags 或 names 匹配食物，限克/日；补剂不计入）
        oil_idx = [i for i, f in enumerate(self.foods)
                   if "油" in f["name"] and "油菜" not in f["name"]]
        veg_idx = [i for i, f in enumerate(self.foods)
                   if any(k in f["name"] for k in ["白菜", "萝卜", "土豆", "冬瓜", "黄瓜", "西红柿",
                                                   "茄子", "豇豆", "刀豆", "莴苣", "茭白", "香菇",
                                                   "蘑菇", "蒜苔", "生姜", "大蒜", "洋葱", "西葫芦",
                                                   "椒", "番薯", "苜蓿", "菠菜", "芹菜", "生菜",
                                                   "韭菜", "苋菜", "蕹菜", "花菜", "西兰花"])]
        liver_idx = [i for i, f in enumerate(self.foods) if "肝" in f["name"]]
        for label, idx, ub in [("group:oils", oil_idx, 50.0),
                               ("group:vegetables", veg_idx, 1000.0),
                               ("group:liver", liver_idx, 60.0)]:
            if idx:
                vec = np.zeros(self.n)
                vec[idx] = 1.0
                self._add_row(label, lambda V, v=vec: v, -np.inf, ub, food_only=True)
        if "max_food_g_day" in self.data.get("risk_limits", {}):
            self._add_row("group:total_food_weight",
                          lambda V, v=self.weight_counted: v, -np.inf,
                          float(self.data["risk_limits"]["max_food_g_day"]), food_only=True)
        # 自定义分组克数限制：{"name","tags","names","min_g","max_g"}（补剂不计入）
        for g in self.group_limits:
            tags = set(g.get("tags") or [])
            names = set(g.get("names") or [])
            vec = np.array([
                1.0 if (f["name"] in names or (tags and tags.intersection(f.get("tags", [])))) else 0.0
                for f in self.foods])
            if not np.any(vec > 0):
                raise ValueError(f"group_limits 项 {g.get('name')} 未匹配到任何食物，请检查 tags/names")
            self._add_row(g.get("name", "group:custom"), lambda V, v=vec: v,
                          float(g.get("min_g", -np.inf)) if g.get("min_g") is not None else -np.inf,
                          float(g.get("max_g", np.inf)) if g.get("max_g") is not None else np.inf,
                          food_only=True)
        # 常见有害/限制成分上限（DRIs 2023 AMDR、膳食指南；见 dataset risk_limits）
        rl = self.data.get("risk_limits", {})
        if rl:
            for name, (key, kcal_per_g, lo, hi) in self.risk_pct_spec.items():
                if hi is not None:
                    self._add_row(
                        f"risk:{name}",
                        lambda V, k=key, kc=kcal_per_g, p=hi: kc * V(k) - (p / 100.0) * V("energy_kcal"),
                        -np.inf, 0.0)
                if lo is not None:
                    self._add_row(
                        f"risk:{name}_min",
                        lambda V, k=key, kc=kcal_per_g, p=lo: kc * V(k) - (p / 100.0) * V("energy_kcal"),
                        0.0, np.inf)
            # 膳食胆固醇：DRIs 2023 对一般成人未设 UL；默认不设硬上限，
            # 仅当显式传入 cholesterol_limit_mg（如高心血管风险情景 300mg）时启用。
            if self.cholesterol_limit_mg is not None and "cholesterol" in self.nut:
                self._add_row("risk:cholesterol", lambda V: V("cholesterol"),
                              -np.inf, float(self.cholesterol_limit_mg))
            self._add_row("risk:epa_dha_max", lambda V: V("epa_dha"),
                          -np.inf, rl["epa_dha_g_day_max"])
            self._add_row("risk:b6_ul", lambda V: V("b6"), -np.inf, rl["b6_ul_mg"])
            if "added_sugars" in self.nut:
                self._add_row("risk:added_sugars", lambda V: V("added_sugars"),
                              -np.inf, rl["added_sugars_g_day"])
        # 升糖压力护栏（预防糖尿病；GL 与平均 GI 对食物和含碳水补剂均线性，精制谷物项仅食物）
        if self.glycemic_guardrails:
            self._add_row("risk:gl_max", lambda V: V("glycemic_load"), -np.inf, self.gl_max)
            self._add_row("risk:avg_gi_max",
                          lambda V: V("glycemic_load") - (self.avg_gi_max / 100.0) * V("carb_avail"),
                          -np.inf, 0.0)
            self._add_row("risk:refined_carb_pct_e",
                          lambda V: 4.0 * V("refined_carb_avail")
                          - (self.refined_carb_pct_e_max / 100.0) * V("energy_kcal"),
                          -np.inf, 0.0)
        # 额外通用线性约束：{"name","terms":{key:coef},"min","max","food_only"}；
        # terms 中 key 支持所有营养素与复合键（epa_dha/n3_pufa/carb_avail/glycemic_load 等）及 "__weight_g__"。
        for c in self.extra_constraints:
            terms = c.get("terms") or {}
            if not terms:
                raise ValueError(f"extra_constraints {c.get('name')} 缺少 terms")
            fn = lambda V, t=terms: sum(w * V(k) for k, w in t.items())
            lb = float(c["min"]) if c.get("min") is not None else -np.inf
            ub = float(c["max"]) if c.get("max") is not None else np.inf
            self._add_row(c.get("name", "custom"), fn, lb, ub, food_only=bool(c.get("food_only", False)))
        # 营养上下界覆盖（按行名覆盖 lb/ub，支持 protein/p/k/na 等任何营养行）
        if self.nutrient_bounds:
            bmap = self.nutrient_bounds
            seen = set()
            for idx, (name, vec, lb, ub) in enumerate(self.rows):
                if name in bmap:
                    seen.add(name)
                    b = bmap[name]
                    nlb = float(b["lb"]) if b.get("lb") is not None else lb
                    nub = float(b["ub"]) if b.get("ub") is not None else ub
                    self.rows[idx] = (name, vec, nlb, nub)
            for key, b in bmap.items():
                if key not in seen:
                    lb = float(b["lb"]) if b.get("lb") is not None else -np.inf
                    ub = float(b["ub"]) if b.get("ub") is not None else np.inf
                    self._add_row(key, lambda V, k=key: V(k), lb, ub)
        # 烹饪损失缓冲只折减食物列（self.rows 中的 vec）：需求/UL 不放大；
        # _row_formulas 保持未折减公式，供 SupplementDietModel 计算不折减的补剂列。
        if getattr(self, "cooking_buffer", False):
            for idx, (name, vec, lb, ub) in enumerate(self.rows):
                if name in COOKING_FACTORS:
                    self.rows[idx] = (name, vec / COOKING_FACTORS[name], lb, ub)

    def matrix(self):
        A = np.vstack([row[1] for row in self.rows])
        lb = np.array([row[2] for row in self.rows])
        ub = np.array([row[3] for row in self.rows])
        return A, lb, ub

    def solve_lp(self):
        """连续优化：min cost。"""
        A, lb, ub = self.matrix()
        ub_rows, lb_rows = np.isfinite(ub), np.isfinite(lb)
        A_ub = np.vstack([A[ub_rows], -A[lb_rows]])
        b_ub = np.concatenate([ub[ub_rows], -lb[lb_rows]])
        res = linprog(self.cost_g, A_ub=A_ub, b_ub=b_ub,
                      bounds=list(zip(np.zeros(self.n), self.cap)),
                      method="highs")
        if not res.success:
            return None
        return res.x, float(res.fun)

    def solve_milp(self, max_k=None, exact_k=None, cost_ub=None, min_cost_weight=0.0,
                   minimize_count=False, time_limit=120):
        """混合整数优化：x_i <= cap_i*y_i, min_q_i*y_i <= x_i, sum(y) <= max_k。

        - minimize_count=True：目标改为最小化品种数 sum(y)（常配合 cost_ub 使用）。
        - 返回值均为 (食物克数向量, 实际日食物成本)，不混入 min_cost_weight 惩罚项。
        - 结果记录在 self.last_solve_info（含 proven_optimal / mip_gap / k_bought）。
        """
        A, lb, ub = self.matrix()
        # 2n 变量: [x, y]
        A2 = lil_matrix((len(self.rows) + 2 * self.n + 1, 2 * self.n))
        lb2 = np.concatenate([lb, np.full(self.n, -np.inf), np.zeros(self.n), np.array([-np.inf])])
        ub2 = np.concatenate([ub, np.zeros(self.n), np.full(self.n, np.inf),
                              np.array([np.inf if max_k is None else max_k])])
        for r_i in range(len(self.rows)):
            A2[r_i, :self.n] = A[r_i]
        for i in range(self.n):
            A2[len(self.rows) + i, i] = 1.0
            A2[len(self.rows) + i, self.n + i] = -self.cap[i]
            A2[len(self.rows) + self.n + i, i] = 1.0
            A2[len(self.rows) + self.n + i, self.n + i] = -self.min_q[i]
        A2[len(self.rows) + 2 * self.n, self.n:] = 1.0
        if exact_k is not None:
            lb2[-1] = ub2[-1] = exact_k
        if cost_ub is not None:
            row = lil_matrix((1, 2 * self.n))
            row[0, :self.n] = self.cost_g
            A2 = sp_vstack([A2, row]).tolil()
            lb2 = np.append(lb2, -np.inf)
            ub2 = np.append(ub2, cost_ub)
        if minimize_count:
            tie_w = min_cost_weight if min_cost_weight > 0 else 1e-4
            c = np.concatenate([self.cost_g * tie_w, np.ones(self.n)])
        else:
            c = np.concatenate([self.cost_g, np.full(self.n, min_cost_weight)])
        integrality = np.concatenate([np.zeros(self.n), np.ones(self.n)])
        bounds = Bounds(np.zeros(2 * self.n), np.concatenate([self.cap, np.ones(self.n)]))
        res = milp(c=c, integrality=integrality, bounds=bounds,
                   constraints=LinearConstraint(A2.tocsr(), lb2, ub2),
                   options={"time_limit": time_limit})
        ok, info = check_milp_solution(res, A2.tocsr(), lb2, ub2, integrality, bounds)
        self.last_solve_info = info
        if not ok:
            return None
        if not info["proven_optimal"]:
            print(f"WARN: MILP 未证明全局最优（mip_gap={info['mip_gap']:.4f}）：{info['message']}",
                  file=sys.stderr)
        x = res.x[:self.n]
        info["k_bought"] = int(np.sum(np.round(res.x[self.n:])))
        return x, float(np.dot(self.cost_g, x))

    def risk_status(self, x):
        """核查供能比、升糖指标与有害/限制成分实际摄入量（兼容子类 n+m 列向量）。"""
        e = float(np.dot(self._compound_vec("energy_kcal"), x))
        out = {}
        for name, (key, kcal_per_g, _, _) in self.risk_pct_spec.items():
            v = float(np.dot(self._compound_vec(key), x))
            out[key] = round(v, 3)
            out[name] = round(v * kcal_per_g / e * 100, 2) if e > 0 else 0.0
        gl = float(np.dot(self._compound_vec("glycemic_load"), x))
        ca = float(np.dot(self._compound_vec("carb_avail"), x))
        ref_carb = float(np.dot(self._compound_vec("refined_carb_avail"), x))
        out["gl"] = round(gl, 2)
        out["avg_gi"] = round(100.0 * gl / ca, 2) if ca > 0 else 0.0
        out["refined_carb_pct_e"] = round(4.0 * ref_carb / e * 100, 2) if e > 0 else 0.0
        out["epa_dha"] = round(float(np.dot(self._compound_vec("epa_dha"), x)), 3)
        for k in ("cholesterol", "added_sugars", "alcohol", "b6", "retinol"):
            out[k] = round(float(np.dot(self._compound_vec(k), x)), 3)
        return out

    def report(self, x, title="", verbose=True):
        intakes = {k: float(np.dot(vec, x)) for k, vec, _, _ in self.rows
                   if not k.startswith(("UL:", "group:", "EAA:", "risk:"))}
        eaa = {aa: float(np.dot(self._row(aa), x)) * 1000 for aa in self.data["eaa_pattern"]}
        total = float(np.dot(self.cost_g, x))
        risk = self.risk_status(x)
        chosen = [(self.foods[i]["name"], x[i], self.cost_g[i] * x[i])
                  for i in range(self.n) if x[i] > 0.05]
        total_g = float(np.sum(x))
        counted_g = self._counted_food_g(x)
        if verbose:
            self._print_report_body(title, total, chosen, intakes, eaa, risk, total_g, counted_g)
        return {"cost_day": total, "n_foods": len(chosen), "total_food_g": round(total_g, 2),
                "counted_food_g": round(counted_g, 2),
                "items": [{"name": n, "g": round(g, 2), "cost": round(c, 4)} for n, g, c in chosen],
                "intakes": {k: round(v, 3) for k, v in intakes.items()},
                "eaa": {k: round(v, 1) for k, v in eaa.items()},
                "risk": risk}

    def _counted_food_g(self, x):
        """计入 max_food_g_day 约束的食物重量（豁免食物如牛奶不计入）。"""
        return float(np.dot(self.weight_counted, x[:self.n]))

    def _print_report_body(self, title, total, chosen, intakes, eaa, risk, total_g, counted_g):
        print(f"\n=== {title} | 日成本 {total:.3f} 元 | 月成本 {total*30:.2f} 元 | 品种 {len(chosen)} ===")
        print(f"{'食物':<24}{'克/日':>9}{'元/日':>9}{'元/kg可食部':>13}")
        for name, g, cost in sorted(chosen, key=lambda t: -t[2]):
            f = next(f for f in self.foods if f["name"] == name)
            print(f"{name:<24}{g:>9.1f}{cost:>9.3f}{f['price_kg']:>13.2f}")
        print("\n关键营养素达成率（需求/上限，%）：")
        show = ["energy_kcal", "protein", "fiber", "la", "ala", "epa_dha", "vit_a_rae",
                "vit_d", "vit_e", "vit_k", "b1", "b2", "niacin", "b6",
                "folate_dfe", "b12", "choline", "vit_c", "ca", "p", "k", "na", "mg",
                "fe", "i", "zn", "se", "cu", "mn"]
        for k in show:
            if k not in intakes:
                continue
            row = next((r for r in self.rows if r[0] == k), None)
            req = row[2] if row else 0
            ul = row[3] if row and np.isfinite(row[3]) else None
            pct = intakes[k] / req * 100 if req > 0 else 0
            extra = f" / 上限 {ul:.0f}" if ul is not None else ""
            print(f"  {k:<14}{intakes[k]:>9.2f}  需求 {req:>7.2f} ({pct:>5.1f}%){extra}")
        print("必需氨基酸(mg/日，需求)：")
        for aa, val in eaa.items():
            need = self.data["eaa_pattern"][aa] * self.req["protein"]
            print(f"  {aa:<9}{val:>8.0f} / {need:>7.0f}  ({val/need*100:>5.1f}%)")
        self._print_risk_summary(risk, total_g, counted_g)

    def _print_risk_summary(self, risk, food_total_g, counted_food_g=None):
        print("风险成分、供能比与升糖压力核查：")
        chol_extra = (f"≤{self.cholesterol_limit_mg:.0f} mg" if self.cholesterol_limit_mg is not None
                      else "未设硬上限（DRIs 2023 一般成人无 UL；高血脂情景可设 300mg）")
        print(f"  胆固醇 {risk['cholesterol']:.1f} mg / {chol_extra}, "
              f"预成形视黄醇 {risk['retinol']:.1f} µg / ≤{self.data['ul']['retinol']:.0f} µg")
        sp = self.risk_pct_spec
        lo_hi = lambda n: f"{sp[n][2]:g}~{sp[n][3]:g}%E"
        print(f"  蛋白质 {risk['protein_pct_e']:.1f}%E / {lo_hi('protein_pct_e')}, "
              f"碳水 {risk['carb_pct_e']:.1f}%E / {lo_hi('carb_pct_e')}, "
              f"总脂肪 {risk['fat']:.1f} g ({risk['fat_pct_e']:.1f}%E) / {lo_hi('fat_pct_e')}")
        print(f"  饱和脂肪 {risk['sfa']:.1f} g ({risk['sfa_pct_e']:.1f}%E) / <{sp['sfa_pct_e'][3]:g}%E")
        print(f"  反式脂肪 {risk['trans']:.2f} g ({risk['trans_pct_e']:.2f}%E) / <{sp['trans_pct_e'][3]:g}%E")
        print(f"  n-6(亚油酸) {risk['la_pct_e']:.2f}%E / {lo_hi('la_pct_e')}, "
              f"n-3(ALA+EPA+DHA) {risk['n3_pufa_pct_e']:.2f}%E / {lo_hi('n3_pufa_pct_e')}")
        g_note = (f"GL≤{self.gl_max:.0f}, 平均GI≤{self.avg_gi_max:.0f}, 精制碳水≤{self.refined_carb_pct_e_max:.0f}%E"
                  if self.glycemic_guardrails else "未启用升糖护栏（仅监测）")
        print(f"  升糖压力：日 GL {risk['gl']:.1f}，平均 GI {risk['avg_gi']:.1f}，"
              f"精制谷物碳水 {risk['refined_carb_pct_e']:.1f}%E [{g_note}]")
        rl = self.data.get("risk_limits", {})
        print(f"  EPA+DHA {risk['epa_dha']:.2f} g / ≤{rl.get('epa_dha_g_day_max', 2.0):.0f}, "
              f"B6 {risk['b6']:.1f} mg / ≤{rl.get('b6_ul_mg', 60.0):.0f}, "
              f"添加糖 {risk['added_sugars']:.1f} g / ≤{rl.get('added_sugars_g_day', 25.0):.0f}, 酒精 {risk['alcohol']:.1f} g")
        limit_g = rl.get('max_food_g_day', 2000)
        if counted_food_g is not None and abs(food_total_g - counted_food_g) > 0.05:
            ex = []
            if self.weight_exempt_tags:
                ex.append("标签:" + ",".join(sorted(self.weight_exempt_tags)))
            if self.weight_exempt_names:
                ex.append("名称:" + ",".join(sorted(self.weight_exempt_names)))
            print(f"  食物总重 {counted_food_g:.1f} g / ≤{limit_g:.0f} g（补剂不计入；"
                  f"豁免 {'；'.join(ex)} 共{food_total_g - counted_food_g:.1f} g，含豁免合计 {food_total_g:.1f} g）")
        else:
            print(f"  食物总重 {food_total_g:.1f} g / ≤{limit_g:.0f} g（补剂不计入）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="male_30_49")
    ap.add_argument("--no-epa", action="store_true")
    ap.add_argument("--no-eaa", action="store_true")
    ap.add_argument("--out", default="results_male.json")
    args = ap.parse_args()
    m = DietModel(profile=args.profile, require_epa_dha=not args.no_epa,
                  require_eaa=not args.no_eaa)
    print(f"模型食物数 {m.n}, 约束数 {len(m.rows)}")

    lp = m.solve_lp()
    if lp is None:
        print("LP 不可行！")
        return
    c_min = lp[1]
    res_all = m.report(lp[0], f"全局最低成本 [{args.profile}]")
    print(f"\n全局最低成本 = {c_min:.4f} 元/日, LP 选用 {sum(1 for v in lp[0] if v>0.05)} 种")

    # 帕累托前沿：限定品种数 K，求最低成本
    frontier = []
    print("\n=== 品种数 K -> 最低日成本（帕累托前沿）===")
    for k in range(1, 15):
        sol = m.solve_milp(exact_k=k) if k <= m.n else None
        if sol is None:
            continue
        xk, ck = sol
        frontier.append({"k": k, "cost_day": round(ck, 4)})
        print(f"  K={k:>2}: {ck:.4f} 元/日 ({ck/c_min*100:6.2f}% of min), 月 {ck*30:.2f} 元")
        if k == 5 or k == 7 or k == 9:
            m.report(xk, f"K={k} 最低成本方案")

    # 在最低成本给定容差内的最少品种（显式最小化 sum(y)，而非默认成本目标）
    cost_tolerance_min_k = []
    for tol in (0.02, 0.05, 0.10):
        sol = m.solve_milp(cost_ub=c_min * (1 + tol), minimize_count=True)
        if sol:
            x, c = sol
            k = m.last_solve_info["k_bought"]
            cost_tolerance_min_k.append({"tolerance": tol, "k": k, "cost_day": round(c, 4)})
            print(f"\n成本 <= min*(1+{tol:.0%}) 时的最少品种 K={k}, 成本 {c:.4f} 元/日")
            m.report(x, f"成本+{tol:.0%}容差内最少品种方案")

    out = {"profile": args.profile, "n_foods_catalog": m.n,
           "cost_min_day": round(c_min, 4), "lp_optimum": res_all,
           "frontier": frontier, "cost_tolerance_min_k": cost_tolerance_min_k}
    (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
