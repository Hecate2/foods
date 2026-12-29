"""最低成本 + 最少品种的长期营养膳食优化（线性规划 / 混合整数规划）。

约束依据：中国营养学会《中国居民膳食营养素参考摄入量(2023版)》30-49岁成人
（男性为默认，可选女性）；必需氨基酸按 WHO/FAO(2007) 成人模式。
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "data/dataset.json").read_text(encoding="utf-8"))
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


class DietModel:
    def __init__(self, profile="male_30_49", require_epa_dha=True, require_eaa=True,
                 min_energy=None, max_energy=None, food_filter=None,
                 cholesterol_limit_mg=None, iodine_baseline_ug=30.0,
                 cooking_buffer=False):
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
        self._build_rows()

    def _row(self, key, coef=None):
        return self.nut.get(key, np.zeros(self.n)) if coef is None else coef

    def _food_compound_vec(self, key):
        """供能比约束中的食物侧复合营养向量（n-3 PUFA = ALA + EPA + DHA）。"""
        if key == "n3_pufa":
            return self._row("ala") + self._row("epa") + self._row("dha")
        if key == "carb_avail" and "carb_avail" not in self.nut:
            return self._row("carb") - self._row("fiber")
        return self._row(key)

    _compound_vec = _food_compound_vec

    def _build_rows(self):
        self.rows = []  # (name, vec, lb, ub)
        r = self.req
        ul = DATA["ul"]
        for key, lb in r.items():
            if key in ("mo", "biotin"):  # 无系统食物成分数据；生物素亦可由肠道菌群合成
                continue
            if key == "epa_dha":
                if not self.require_epa_dha:
                    continue
                vec = self._row("epa") + self._row("dha")
            elif key == "i":
                vec = self._row("i")
                # 上海疾控：日常饮食（未逐一建模食物+饮水）约提供25~50µg碘，保守取30µg
                lb = max(0.0, lb - self.iodine_baseline_ug)
            else:
                vec = self._row(key)
            ub = ul.get(key, np.inf)
            if key == "energy_kcal":
                ub = self.max_energy
            if key == "na":
                ub = ul["na"]  # PI-NCD ≤2000mg
            self.rows.append((key, vec, lb, ub))
        # UL 单独约束（视黄醇、维生素D/E/C等）
        for key, ub in ul.items():
            if key in self.req or key == "na":
                continue
            vec = self._row(key)
            if np.any(vec > 0):
                self.rows.append(("UL:" + key, vec, -np.inf, ub))
        # 必需氨基酸 (mg/g 蛋白 × RNI蛋白 → g/day)
        if self.require_eaa:
            for aa, mg_per_g in DATA["eaa_pattern"].items():
                self.rows.append(("EAA:" + aa, self._row(aa),
                                  mg_per_g * r["protein"] / 1000.0, np.inf))
        # 分组上限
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
            for name, (key, kcal_per_g, lo, hi) in RISK_PCT_ROWS.items():
                base = kcal_per_g * self._food_compound_vec(key)
                if hi is not None:
                    self.rows.append((f"risk:{name}",
                                      base - (hi / 100.0) * self._row("energy_kcal"),
                                      -np.inf, 0.0))
                if lo is not None:
                    self.rows.append((f"risk:{name}_min",
                                      base - (lo / 100.0) * self._row("energy_kcal"),
                                      0.0, np.inf))
            # 膳食胆固醇：DRIs 2023 对一般成人未设 UL；默认不设硬上限，
            # 仅当显式传入 cholesterol_limit_mg（如高心血管风险情景 300mg）时启用。
            if self.cholesterol_limit_mg is not None and "cholesterol" in self.nut:
                self.rows.append(("risk:cholesterol", self._row("cholesterol"),
                                  -np.inf, float(self.cholesterol_limit_mg)))
            self.rows.append(("risk:epa_dha_max", self._row("epa") + self._row("dha"),
                              -np.inf, rl["epa_dha_g_day_max"]))
            self.rows.append(("risk:b6_ul", self._row("b6"), -np.inf, rl["b6_ul_mg"]))
            if "added_sugars" in self.nut:
                self.rows.append(("risk:added_sugars", self._row("added_sugars"),
                                  -np.inf, rl["added_sugars_g_day"]))
        # 烹饪损失缓冲只折减食物列：食物有效摄入 = 食物营养 / f，
        # 需求/UL 不放大，从而同一行可同时兼容补剂列（补剂不折减）。
        if getattr(self, "cooking_buffer", False):
            for idx, (name, vec, lb, ub) in enumerate(self.rows):
                if name in COOKING_FACTORS:
                    self.rows[idx] = (name, vec / COOKING_FACTORS[name], lb, ub)

    def matrix(self):
        A = np.vstack([row[1] for row in self.rows])
        lb = np.array([row[2] for row in self.rows])
        ub = np.array([row[3] for row in self.rows])
        return A, lb, ub

    def solve_lp(self, cost_multiplier=None, fixed_k=None):
        """连续优化：min cost。可附加成本上限或品种数限制（后者用 MILP）。"""
        A, lb, ub = self.matrix()
        if fixed_k is None:
            ub_rows, lb_rows = np.isfinite(ub), np.isfinite(lb)
            A_ub = np.vstack([A[ub_rows], -A[lb_rows]])
            b_ub = np.concatenate([ub[ub_rows], -lb[lb_rows]])
            res = linprog(self.cost_g, A_ub=A_ub, b_ub=b_ub,
                          bounds=list(zip(np.zeros(self.n), self.cap)),
                          method="highs")
            if not res.success:
                return None
            return res.x, res.fun
        else:
            return self.solve_milp(max_k=fixed_k)

    def solve_milp(self, max_k=None, exact_k=None, cost_ub=None, min_cost_weight=0.0):
        """混合整数优化：x_i <= cap_i * y_i, sum(y_i) <= max_k, min (cost + w * sum y)."""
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
            A2 = __import__("scipy").sparse.vstack([A2, row]).tolil()
            lb2 = np.append(lb2, -np.inf)
            ub2 = np.append(ub2, cost_ub)
        c = np.concatenate([self.cost_g, np.full(self.n, min_cost_weight)])
        integrality = np.concatenate([np.zeros(self.n), np.ones(self.n)])
        bounds = Bounds(np.zeros(2 * self.n), np.concatenate([self.cap, np.ones(self.n)]))
        res = milp(c=c, integrality=integrality, bounds=bounds,
                   constraints=LinearConstraint(A2.tocsr(), lb2, ub2),
                   options={"time_limit": 120})
        if not res.success:
            return None
        return res.x[:self.n], res.fun

    def risk_status(self, x):
        """核查供能比、有害/限制成分实际摄入量。"""
        e = float(np.dot(self._row("energy_kcal"), x))
        out = {}
        for name, (key, kcal_per_g, _, _) in RISK_PCT_ROWS.items():
            v = float(np.dot(self._compound_vec(key), x))
            out[key] = round(v, 3)
            out[name] = round(v * kcal_per_g / e * 100, 2) if e > 0 else 0.0
        out["epa_dha"] = round(float(np.dot(self._row("epa") + self._row("dha"), x)), 3)
        for k in ("cholesterol", "added_sugars", "alcohol", "b6"):
            out[k] = round(float(np.dot(self._row(k), x)), 3)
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
                "retinol", "vit_d", "vit_e", "vit_k", "b1", "b2", "niacin", "b6",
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
        print("风险成分与供能比核查：")
        if self.cholesterol_limit_mg is not None:
            chol_extra = f"≤{self.cholesterol_limit_mg:.0f} mg"
        else:
            chol_extra = "未设硬上限（DRIs 2023 一般成人无 UL；高血脂情景可设 300mg）"
        print(f"  胆固醇 {risk['cholesterol']:.1f} mg / {chol_extra}")
        print(f"  蛋白质 {risk['protein_pct_e']:.1f}%E / 10~20%E, "
              f"碳水 {risk['carb_pct_e']:.1f}%E / 50~65%E, "
              f"总脂肪 {risk['fat']:.1f} g ({risk['fat_pct_e']:.1f}%E) / 20~{DATA['risk_limits']['fat_pct_energy']:.0f}%E")
        print(f"  饱和脂肪 {risk['sfa']:.1f} g ({risk['sfa_pct_e']:.1f}%E) / <{DATA['risk_limits']['sfa_pct_energy']:.0f}%E")
        print(f"  反式脂肪 {risk['trans']:.2f} g ({risk['trans_pct_e']:.2f}%E) / <{DATA['risk_limits']['trans_pct_energy']:.0f}%E")
        print(f"  n-6(亚油酸) {risk['la_pct_e']:.2f}%E / 2.5~{DATA['risk_limits']['n6_pct_energy']:.0f}%E, "
              f"n-3(ALA+EPA+DHA) {risk['n3_pufa_pct_e']:.2f}%E / 0.5~{DATA['risk_limits']['n3_pct_energy']:.0f}%E")
        print(f"  EPA+DHA {risk['epa_dha']:.2f} g / ≤{DATA['risk_limits']['epa_dha_g_day_max']:.0f}, "
              f"B6 {risk['b6']:.1f} mg / ≤{DATA['risk_limits']['b6_ul_mg']:.0f}, "
              f"添加糖 {risk['added_sugars']:.1f} g / ≤{DATA['risk_limits']['added_sugars_g_day']:.0f}, 酒精 {risk['alcohol']:.1f} g")
        total_g = float(np.sum(x))
        print(f"  食物总重 {total_g:.1f} g / ≤{DATA['risk_limits']['max_food_g_day']:.0f} g（补剂不计入）")
        return {"cost_day": total, "n_foods": len(chosen), "total_food_g": round(total_g, 2),
                "items": [{"name": n, "g": round(g, 2), "cost": round(c, 4)} for n, g, c in chosen],
                "intakes": {k: round(v, 3) for k, v in intakes.items()},
                "eaa": {k: round(v, 1) for k, v in eaa.items()},
                "risk": risk}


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

    # 在最低成本 5% 容差内的最少品种
    for tol in (0.02, 0.05, 0.10):
        sol = m.solve_milp(cost_ub=c_min * (1 + tol))
        if sol:
            x, c = sol
            k = sum(1 for v in x if v > 0.05)
            print(f"\n成本 <= min*(1+{tol:.0%}) 时的最少品种 K={k}, 成本 {c:.4f} 元/日")
            m.report(x, f"成本+{tol:.0%}容差内最少品种方案")

    out = {"profile": args.profile, "n_foods_catalog": m.n,
           "cost_min_day": round(c_min, 4), "lp_optimum": res_all,
           "frontier": frontier}
    (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
