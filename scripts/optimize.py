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
                 amdr_overrides=None):
        self.foods = [f for f in DATA["foods"] if (food_filter is None or food_filter(f))]
        self.n = len(self.foods)
        self.req = dict(DATA["requirements"][profile])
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
        keys = DATA["foods"][0]["nutrients"].keys() if DATA["foods"] else []
        self.nut = {k: np.array([f["nutrients"].get(k, 0.0) / 100.0 for f in self.foods])
                    for k in keys}
        # 升糖压力护栏参数（依据 data/glycemic_index.json limits，见 GLYCEMIC 说明）
        gly_lim = DATA.get("glycemic_limits", {})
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
        rl = DATA.get("risk_limits", {})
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
        self._row_formulas = {}  # name -> fn(V)，V(key) 返回每克食物或每份补剂的复合营养向量
        self.last_solve_info = {}
        self._build_rows()

    def _row(self, key):
        return self.nut.get(key, np.zeros(self.n))

    def _food_compound_vec(self, key):
        """食物侧复合营养向量（每克食物），供约束公式与补剂模型复用。"""
        if key == "n3_pufa":
            return self._row("ala") + self._row("epa") + self._row("dha")
        if key == "epa_dha":
            return self._row("epa") + self._row("dha")
        if key == "carb_avail" and "carb_avail" not in self.nut:
            return np.maximum(self._row("carb") - self._row("fiber"), 0.0)
        if key == "glycemic_load":
            return (self.gi / 100.0) * self._food_compound_vec("carb_avail")
        if key == "refined_carb_avail":
            return self.refined_mask * self._food_compound_vec("carb_avail")
        return self._row(key)

    _compound_vec = _food_compound_vec

    def _add_row(self, name, fn, lb, ub):
        self._row_formulas[name] = fn
        self.rows.append((name, fn(self._food_compound_vec), lb, ub))

    def _build_rows(self):
        self.rows = []  # (name, vec, lb, ub)；公式另存于 _row_formulas 供补剂列复用
        self._row_formulas = {}
        r = self.req
        ul = DATA["ul"]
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
            self._add_row(key, lambda V, k=key: V(k), lb, ub)
        # UL 单独约束（视黄醇、维生素D/E/C等）
        for key, ub in ul.items():
            if key in self.req or key == "na":
                continue
            vec = self._row(key)
            if np.any(vec > 0):
                self._add_row("UL:" + key, lambda V, k=key: V(k), -np.inf, ub)
        # 必需氨基酸 (mg/g 蛋白 × RNI蛋白 → g/day)
        if self.require_eaa:
            for aa, mg_per_g in DATA["eaa_pattern"].items():
                self._add_row("EAA:" + aa, lambda V, k=aa: V(k),
                              mg_per_g * r["protein"] / 1000.0, np.inf)
        # 分组上限（补剂列在这些行上恒为 0，故 fn 传 None 走兜底）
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
                self.rows.append((label, vec, -np.inf, ub))
        # 食物总重量上限（可食部，补剂不计入；膳食指南宝塔各类上限合计约 2.02 kg）
        if "max_food_g_day" in DATA.get("risk_limits", {}):
            self.rows.append(("group:total_food_weight", np.ones(self.n),
                              -np.inf, float(DATA["risk_limits"]["max_food_g_day"])))
        # 常见有害/限制成分上限（DRIs 2023 AMDR、膳食指南；见 data/dataset.json risk_limits）
        rl = DATA.get("risk_limits", {})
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
        # 升糖压力护栏（预防糖尿病；对食物克数均为线性，补剂无可利用碳水故只贡献分母能量项）
        if self.glycemic_guardrails:
            self._add_row("risk:gl_max", lambda V: V("glycemic_load"), -np.inf, self.gl_max)
            self._add_row("risk:avg_gi_max",
                          lambda V: V("glycemic_load") - (self.avg_gi_max / 100.0) * V("carb_avail"),
                          -np.inf, 0.0)
            self._add_row("risk:refined_carb_pct_e",
                          lambda V: 4.0 * V("refined_carb_avail")
                          - (self.refined_carb_pct_e_max / 100.0) * V("energy_kcal"),
                          -np.inf, 0.0)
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
            c = np.concatenate([np.zeros(self.n), np.ones(self.n)])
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

    def report(self, x, title=""):
        intakes = {k: float(np.dot(vec, x)) for k, vec, _, _ in self.rows
                   if not k.startswith(("UL:", "group:", "EAA:", "risk:"))}
        eaa = {aa: float(np.dot(self._row(aa), x)) * 1000 for aa in DATA["eaa_pattern"]}
        total = float(np.dot(self.cost_g, x))
        risk = self.risk_status(x)
        chosen = [(self.foods[i]["name"], x[i], self.cost_g[i] * x[i])
                  for i in range(self.n) if x[i] > 0.05]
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
            if k == "energy_kcal":
                extra = f" / 上限 {ul:.0f}" if ul is not None else ""
            else:
                extra = f" / UL {ul:.0f}" if ul is not None else ""
            print(f"  {k:<14}{intakes[k]:>9.2f}  需求 {req:>7.2f} ({pct:>5.1f}%){extra}")
        print("必需氨基酸(mg/日，需求)：")
        for aa, val in eaa.items():
            need = DATA["eaa_pattern"][aa] * self.req["protein"]
            print(f"  {aa:<9}{val:>8.0f} / {need:>7.0f}  ({val/need*100:>5.1f}%)")
        total_g = float(np.sum(x))
        self._print_risk_summary(risk, total_g)
        return {"cost_day": total, "n_foods": len(chosen), "total_food_g": round(total_g, 2),
                "items": [{"name": n, "g": round(g, 2), "cost": round(c, 4)} for n, g, c in chosen],
                "intakes": {k: round(v, 3) for k, v in intakes.items()},
                "eaa": {k: round(v, 1) for k, v in eaa.items()},
                "risk": risk}

    def _print_risk_summary(self, risk, food_total_g):
        print("风险成分、供能比与升糖压力核查：")
        chol_extra = (f"≤{self.cholesterol_limit_mg:.0f} mg" if self.cholesterol_limit_mg is not None
                      else "未设硬上限（DRIs 2023 一般成人无 UL；高血脂情景可设 300mg）")
        print(f"  胆固醇 {risk['cholesterol']:.1f} mg / {chol_extra}, "
              f"预成形视黄醇 {risk['retinol']:.1f} µg / ≤{DATA['ul']['retinol']:.0f} µg")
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
        print(f"  EPA+DHA {risk['epa_dha']:.2f} g / ≤{DATA['risk_limits']['epa_dha_g_day_max']:.0f}, "
              f"B6 {risk['b6']:.1f} mg / ≤{DATA['risk_limits']['b6_ul_mg']:.0f}, "
              f"添加糖 {risk['added_sugars']:.1f} g / ≤{DATA['risk_limits']['added_sugars_g_day']:.0f}, 酒精 {risk['alcohol']:.1f} g")
        print(f"  食物总重 {food_total_g:.1f} g / ≤{DATA['risk_limits']['max_food_g_day']:.0f} g（补剂不计入）")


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
