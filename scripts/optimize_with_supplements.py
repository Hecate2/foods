"""把营养补剂作为可优化变量纳入「食物 + 补剂」最低成本 / 最少品种模型。

- LP：x_i∈[0,cap_i] 为食物克/日，s_j∈[0,max_doses_j] 为补剂日均剂数（连续下界）。
- MILP：y_i, z_j 为二元「是否购买」，x_i∈[min_q_i y_i, cap_i y_i]，总品种 K = Σy + Σz。
  补剂按「周期 k 天、每周期 p 份」建模（k=1..max_interval_days，p 为正整数）：
    * 二元 w_{j,k} 选择周期（Σ_k w_{j,k}=z_j，周期不超过 7 天）；
    * 整数 p_{j,k}∈[w_{j,k}, floor(max_doses_j·k)·w_{j,k}] 为该周期内份数；
    * 日均剂量 s_j = Σ_k p_{j,k}/k。
  即允许的日均剂量为任意有理数 p/k（1≤k≤7，p≥1，p/k≤max_doses_j），
  如 7 天 1 份、7 天 2 份、5 天 2 份、4 天 3 份、每天 1~max_doses_j 份。
- 营养、UL / PI-NCD 与风险成分上限均按长期日均口径同时作用于食物与补剂之和。
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, vstack as sp_vstack

sys.path.insert(0, str(Path(__file__).resolve().parent))
from optimize import DietModel, DATA, ROOT, check_milp_solution

SUPS = json.loads((ROOT / "data/supplements.json").read_text(encoding="utf-8"))
MAX_INTERVAL_DAYS = 7  # 最稀疏：每 7 天才吃 1 份补剂


class SupplementDietModel(DietModel):
    # 烹饪损失缓冲由 DietModel 只折减食物列；补剂列保持实际含量，
    # 即「食物/f + 补剂 ≥ 需求」；UL 同一行也按有效摄入口径计算。
    def __init__(self, profile="male_30_49", require_epa_dha=True, require_eaa=True,
                 cooking_buffer=True, supplement_ids=None, price_variant="baseline",
                 cholesterol_limit_mg=None, iodine_baseline_ug=30.0,
                 supplement_exclusions=None, dataset=None, **diet_kwargs):
        all_sups = SUPS["supplements"]
        excl = set(supplement_exclusions or [])
        if supplement_ids is None:
            self.sups = [s for s in all_sups if s["id"] not in excl]
        else:
            self.sups = [s for s in all_sups if s["id"] in supplement_ids and s["id"] not in excl]
        self.m = len(self.sups)
        self.dose_cost = np.array([
            s["price_variants"].get(price_variant, s["cost_per_dose"]) if price_variant != "baseline"
            else s["cost_per_dose"]
            for s in self.sups], dtype=float)
        self.max_doses = np.array([s["max_doses"] for s in self.sups], dtype=float)
        self.max_interval_days = np.array(
            [int(s.get("max_interval_days", MAX_INTERVAL_DAYS)) for s in self.sups], dtype=int)
        data = dataset if dataset is not None else DATA
        nut_keys = list(data["foods"][0]["nutrients"].keys()) if data["foods"] else []
        for s in self.sups:
            for k in s["nutrients_per_dose"]:
                if k not in nut_keys:
                    nut_keys.append(k)
        self.sup_nut = {k: np.array([s["nutrients_per_dose"].get(k, 0.0) for s in self.sups])
                        for k in nut_keys}
        super().__init__(profile=profile, require_epa_dha=require_epa_dha,
                         require_eaa=require_eaa, cholesterol_limit_mg=cholesterol_limit_mg,
                         iodine_baseline_ug=iodine_baseline_ug, dataset=dataset,
                         cooking_buffer=cooking_buffer, **diet_kwargs)

    def _sup_compound(self, key, absorb=False):
        """补剂侧复合营养向量（每剂），与 DietModel._food_compound_vec 键一一对应。"""
        z = np.zeros(self.m)
        if key == "n3_pufa":
            vec = self._sup_compound("ala") + self._sup_compound("epa") + self._sup_compound("dha")
        elif key == "epa_dha":
            vec = self.sup_nut.get("epa", z) + self.sup_nut.get("dha", z)
        elif key == "carb_avail":
            vec = np.maximum(self.sup_nut.get("carb", z) - self.sup_nut.get("fiber", z), 0.0)
        elif key in ("glycemic_load", "refined_carb_avail", "__weight_g__"):
            vec = z  # 现有补剂不含可利用碳水，且不计入食物重量
        else:
            vec = self.sup_nut.get(key, z)
        if absorb and key in self.abs_sup:
            return vec * self.abs_sup[key]
        return vec

    def _compound_vec(self, key):
        return np.concatenate([self._food_compound_vec(key), self._sup_compound(key)])

    def matrix_full(self):
        """补上补剂列后的营养/上限约束矩阵，列顺序 [x(食物克), s(补剂剂数)]。"""
        A, lb, ub = self.matrix()
        S = np.zeros((len(self.rows), self.m))
        for r_i, (name, *_) in enumerate(self.rows):
            if name in self._row_food_only:
                continue
            S[r_i] = self._row_formulas[name](self._sup_compound)
        A_full = np.hstack([A, S])
        return A_full, lb, ub

    def solve_lp(self):
        """连续优化：min cost（食物克数与补剂日均份数连续）。"""
        A, lb, ub = self.matrix_full()
        ub_rows, lb_rows = np.isfinite(ub), np.isfinite(lb)
        A_ub = np.vstack([A[ub_rows], -A[lb_rows]])
        b_ub = np.concatenate([ub[ub_rows], -lb[lb_rows]])
        c = np.concatenate([self.cost_g, self.dose_cost])
        bounds = list(zip(np.zeros(self.n + self.m), np.concatenate([self.cap, self.max_doses])))
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            return None
        return res.x, float(res.fun)

    def solve_milp(self, max_k=None, exact_k=None, cost_ub=None, min_cost_weight=0.0,
                   max_interval_days=MAX_INTERVAL_DAYS, minimize_count=False, time_limit=180):
        """混合整数优化：食物最低实用量 + 补剂有理数剂量（周期 k≤max_interval_days）。

        返回 (食物克+补剂日均份向量, 实际日总成本)；minimize_count=True 时最小化总品种数。
        """
        A, lb, ub = self.matrix_full()
        n, m = self.n, self.m
        N = n + m                 # 连续变量 [x(食物克), s(补剂日均份)]
        Y0, Z0 = N, N + n         # y, z 二值
        K = max_interval_days     # 周期上限（天）
        W0 = Z0 + m               # w_{j,k} 二值：是否选周期 k
        P0 = W0 + m * K           # p_{j,k} 整数：周期 k 内吃几份
        NV = P0 + m * K
        R_NUT = len(self.rows)
        R_XCAP, R_XMIN = R_NUT, R_NUT + N
        R_SDEF = R_XMIN + n
        R_WZ = R_SDEF + m
        R_PHI = R_WZ + m
        R_PLO = R_PHI + m * K
        R_KSUM = R_PLO + m * K
        n_rows = R_KSUM + 1

        A2 = lil_matrix((n_rows, NV))
        lb2 = np.full(n_rows, -np.inf)
        ub2 = np.full(n_rows, np.inf)
        for r_i in range(R_NUT):
            A2[r_i, :N] = A[r_i]
        lb2[:R_NUT], ub2[:R_NUT] = lb, ub

        cap_all = np.concatenate([self.cap, self.max_doses])
        for i in range(N):
            A2[R_XCAP + i, i] = 1.0
            A2[R_XCAP + i, Y0 + i if i < n else Z0 + i - n] = -cap_all[i]
            ub2[R_XCAP + i] = 0.0
        for i in range(n):
            A2[R_XMIN + i, i] = 1.0
            A2[R_XMIN + i, Y0 + i] = -self.min_q[i]
            lb2[R_XMIN + i] = 0.0

        w_idx = lambda j, k: W0 + j * K + (k - 1)
        p_idx = lambda j, k: P0 + j * K + (k - 1)
        # 每种补剂允许的最大服用周期：水溶性 B1/维C 限制为每日（k=1），
        # 脂溶性/组织储存型可放宽到每周（见 supplements.json max_interval_days）。
        M = np.zeros((m, K), dtype=float)
        w_ub = np.zeros((m, K), dtype=float)
        for j in range(m):
            eff_k = min(K, int(self.max_interval_days[j]))
            for k in range(1, K + 1):
                if k <= eff_k:
                    M[j, k - 1] = np.floor(self.max_doses[j] * k)
                    w_ub[j, k - 1] = 1.0
        for j in range(m):
            for k in range(1, K + 1):
                A2[R_SDEF + j, p_idx(j, k)] = 1.0 / k
                A2[R_WZ + j, w_idx(j, k)] = 1.0
                row = j * K + (k - 1)
                A2[R_PHI + row, p_idx(j, k)] = 1.0
                A2[R_PHI + row, w_idx(j, k)] = -M[j, k - 1]
                ub2[R_PHI + row] = 0.0      # p_{j,k} ≤ M_{j,k}·w_{j,k}
                A2[R_PLO + row, p_idx(j, k)] = 1.0
                A2[R_PLO + row, w_idx(j, k)] = -1.0
                lb2[R_PLO + row] = 0.0      # p_{j,k} ≥ w_{j,k}（选中则至少 1 份）
            A2[R_SDEF + j, n + j] = -1.0
            lb2[R_SDEF + j] = ub2[R_SDEF + j] = 0.0  # s_j = Σ_k p_{j,k}/k
            A2[R_WZ + j, Z0 + j] = -1.0
            lb2[R_WZ + j] = ub2[R_WZ + j] = 0.0      # Σ_k w_{j,k} = z_j

        A2[R_KSUM, Y0:Y0 + n] = 1.0
        A2[R_KSUM, Z0:Z0 + m] = 1.0
        ub2[R_KSUM] = np.inf if max_k is None else max_k
        if exact_k is not None:
            lb2[R_KSUM] = ub2[R_KSUM] = exact_k
        if cost_ub is not None:
            row = lil_matrix((1, NV))
            row[0, :N] = np.concatenate([self.cost_g, self.dose_cost])
            A2 = sp_vstack([A2, row]).tolil()
            lb2 = np.append(lb2, -np.inf)
            ub2 = np.append(ub2, cost_ub)

        if minimize_count:
            c = np.concatenate([np.zeros(N), np.ones(n + m), np.zeros(2 * m * K)])
        else:
            c = np.concatenate([self.cost_g, self.dose_cost,
                                np.full(n + m, min_cost_weight), np.zeros(2 * m * K)])
        integrality = np.concatenate([np.zeros(N), np.ones(NV - N)])
        ub_all = np.concatenate([cap_all, np.ones(n + m),
                                 w_ub.reshape(-1), M.reshape(-1)])
        bounds = Bounds(np.zeros(NV), ub_all)
        res = milp(c=c, integrality=integrality, bounds=bounds,
                   constraints=LinearConstraint(A2.tocsr(), lb2, ub2),
                   options={"time_limit": time_limit})
        A2_csr = A2.tocsr()
        ok, info = check_milp_solution(res, A2_csr, lb2, ub2, integrality, bounds)
        self.last_solve_info = info
        self._last_milp = (A2_csr, lb2, ub2, bounds, res, {"N": N, "Y0": Y0, "Z0": Z0,
                                                           "W0": W0, "P0": P0, "K": K,
                                                           "R_SDEF": R_SDEF, "R_WZ": R_WZ})
        if not ok:
            return None
        if not info["proven_optimal"]:
            print(f"WARN: MILP 未证明全局最优（mip_gap={info['mip_gap']:.4f}）：{info['message']}",
                  file=sys.stderr)
        x = res.x[:N]
        info["k_bought"] = int(np.sum(np.round(res.x[Y0:Z0 + m])))
        return x, float(np.dot(np.concatenate([self.cost_g, self.dose_cost]), x))

    @classmethod
    def dose_schedule(cls, d, max_doses=None, max_interval_days=MAX_INTERVAL_DAYS):
        """把日均剂量反解为「每 k 天 p 份」(1≤k≤max_interval_days)，优先最简分数。"""
        if d <= 1e-8:
            return "0"
        limit = max_doses if max_doses is not None else (max_interval_days * 10)
        best = None
        for k in range(1, int(max_interval_days) + 1):
            p = round(d * k)
            if p < 1 or p > np.floor(limit * k):
                continue
            err = abs(d - p / k)
            if err > 1e-4:
                continue
            score = (err, k, p)
            if best is None or score < best[0]:
                best = (score, k, p)
        if best is None:
            return f"日均{d:.3f}份"
        _, k, p = best
        if k == 1:
            return f"每天{p}份"
        return f"每{k}天{p}份(日均{p/k:.3f})"

    def report(self, x, title="", verbose=True):
        A, lb, ub = self.matrix_full()
        intakes = {name: float(np.dot(A[i], x))
                   for i, (name, *_) in enumerate(self.rows)
                   if not name.startswith(("UL:", "group:", "EAA:", "risk:"))}
        eaa = {aa: float(np.dot(self._row(aa), x[:self.n])) * 1000 for aa in self.data["eaa_pattern"]}
        total = float(np.dot(np.concatenate([self.cost_g, self.dose_cost]), x))
        risk = self.risk_status(x)
        foods = [(self.foods[i]["name"], x[i], self.cost_g[i] * x[i])
                 for i in range(self.n) if x[i] > 0.05]
        sups = [(j, self.sups[j]["name"], x[self.n + j], self.dose_cost[j] * x[self.n + j])
                for j in range(self.m) if x[self.n + j] > 1e-6]
        info = {"title": title, "cost_day": round(total, 4), "cost_month": round(total * 30, 2),
                "k_food": len(foods), "k_sup": len(sups), "k_total": len(foods) + len(sups),
                "total_food_g": round(float(np.sum(x[:self.n])), 2),
                "foods": [{"name": n, "g": round(g, 2), "cost": round(c, 4)} for n, g, c in foods],
                "supplements": [{"name": n, "doses": round(g, 6),
                                 "schedule": self.dose_schedule(g, self.max_doses[j],
                                                                self.max_interval_days[j]),
                                 "cost": round(c, 4)} for j, n, g, c in sups],
                "intakes": {k: round(v, 3) for k, v in intakes.items()},
                "eaa": {k: round(v, 1) for k, v in eaa.items()},
                "risk": risk}
        if verbose:
            print(f"\n=== {title} | 日成本 {total:.3f} 元 | 月成本 {total*30:.2f} 元 "
                  f"| 食物 {len(foods)} + 补剂 {len(sups)} = {len(foods)+len(sups)} 种 ===")
            print(f"{'项目':<40}{'用量':>10}{'元/日':>10}")
            for item in sorted(foods + [(n, g, c) for _, n, g, c in sups], key=lambda t: -t[2]):
                name, g, cost = item
                j = next((jj for jj, s in enumerate(self.sups) if s["name"] == name), None)
                usage = (self.dose_schedule(g, self.max_doses[j], self.max_interval_days[j])
                         if j is not None else f"{g:>8.2f} g")
                print(f"{name:<40}{usage:>20}{cost:>10.3f}")
            print("关键营养素达成（需求/上限；维C/B1/叶酸的食物部分已按烹调保留率折算）：")
            for k in ["energy_kcal", "protein", "fiber", "epa_dha", "vit_a_rae", "vit_d",
                      "vit_e", "b1", "folate_dfe", "vit_c", "ca", "na", "i", "se", "fe"]:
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
            self._print_risk_summary(risk, info["total_food_g"])
        return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--price-variant", default="baseline",
                    choices=["baseline", "regular_small_pack", "promo_bulk", "baseline_bulk",
                             "regular", "alt", "jd_self_operated", "baseline_3box",
                             "single_box", "natural_single", "baseline_2pack"])
    ap.add_argument("--out", default="data/supplement_optimum.json")
    args = ap.parse_args()

    pv = args.price_variant
    m0 = SupplementDietModel(price_variant=pv, supplement_ids=[])
    base_lp = m0.solve_lp()
    base_cost = base_lp[1]
    print(f"纯食物 LP 下界（含烹饪缓冲） = {base_cost:.4f} 元/日")

    m = SupplementDietModel(price_variant=pv)
    print(f"候选：{m.n} 种食物 + {m.m} 种补剂，价格档 = {pv}")

    # 1) 连续下界：全部补剂开放
    lp = m.solve_lp()
    res_lp = m.report(lp[0], f"食物+补剂 LP 理论下界 [价格档 {pv}]")
    print(f"\n加入补剂后 LP 下界 = {lp[1]:.4f} 元/日，较纯食物省 {base_cost - lp[1]:.4f} 元/日 "
          f"({(1 - lp[1]/base_cost)*100:.1f}%)")

    # 2) 逐步引入补剂（按瓶颈优先级）
    staged = [
        ("仅 D3", ["vit_d3"]),
        ("D3 + 维C", ["vit_d3", "vit_c_100"]),
        ("D3 + 维C + 碘", ["vit_d3", "vit_c_100", "iodine_k"]),
        ("+硒 +维E +B1", ["vit_d3", "vit_c_100", "iodine_k", "selenium_50", "vit_e_100", "vit_b1_10"]),
        ("全部补剂（含鱼油）", None),
    ]
    staged_out = []
    for label, ids in staged:
        ms = SupplementDietModel(price_variant=pv, supplement_ids=ids)
        sol = ms.solve_lp()
        if sol is None:
            continue
        used_sups = [(ms.sups[j]["name"], round(sol[0][ms.n + j], 2))
                     for j in range(ms.m) if sol[0][ms.n + j] > 0.05]
        print(f"  {label:<22} LP {sol[1]:>7.3f} 元/日 | 选用补剂 {used_sups}")
        staged_out.append({"label": label, "cost_day": round(sol[1], 4),
                           "supplements_used": used_sups})

    # 3) 整数剂量的可执行方案（LP 下界 + MILP 最少总品种）
    milp_all = m.solve_milp()
    res_milp = m.report(milp_all[0], f"食物+补剂 MILP 最低成本 [价格档 {pv}]")

    frontier = []
    print("\n=== 总购买品种数 K（食物 + 补剂 SKU）-> 最低日成本 ===")
    for k in range(3, 12):
        sol = m.solve_milp(exact_k=k)
        if sol is None:
            print(f"  K={k:>2}: 不可行")
            continue
        x, c = sol
        info = m.report(x, f"K={k} 食物+补剂方案", verbose=False)
        frontier.append({"k_total": k, "cost_day": round(c, 4),
                         "k_food": info["k_food"], "k_sup": info["k_sup"],
                         "total_food_g": info["total_food_g"],
                         "foods": info["foods"], "supplements": info["supplements"]})
        print(f"  K={k:>2}: {c:.4f} 元/日 (食物{info['k_food']}+补剂{info['k_sup']})")
        if k in (6, 7, 8, 9):
            m.report(x, f"K={k} 食物+补剂方案")

    # 4) 补剂单价敏感性（只改 D3 价格档，其余按基准）
    d3_variants = ["regular_small_pack", "baseline", "promo_bulk"]
    d3_sens = []
    print("\n=== 维生素D3 单价敏感性（MILP 整数剂量，全部补剂开放）===")
    for var in d3_variants:
        mv = SupplementDietModel(price_variant=var)
        sol = mv.solve_milp()
        if sol is None:
            continue
        info = mv.report(sol[0], verbose=False)
        print(f"  D3 {var:<20} ¥{mv.dose_cost[0]:.3f}/粒 -> {sol[1]:.3f} 元/日, "
              f"K={info['k_total']}, 补剂 {[s['name'][:8] for s in info['supplements']]}")
        d3_sens.append({"variant": var, "d3_cost_per_dose": round(float(mv.dose_cost[0]), 4),
                        "cost_day": round(sol[1], 4), "k_total": info["k_total"],
                        "supplements": info["supplements"]})

    # 5) 单项补剂消融：去掉某一种补剂后的 MILP 成本变化
    ablation = []
    print("\n=== 单项补剂消融（MILP 成本增量）===")
    for s in m.sups:
        ids = [t["id"] for t in m.sups if t["id"] != s["id"]]
        ms = SupplementDietModel(price_variant=pv, supplement_ids=ids)
        sol = ms.solve_milp()
        if sol is None:
            continue
        delta = sol[1] - res_milp["cost_day"]
        print(f"  去掉 {s['name']:<38} {delta:+.3f} 元/日")
        ablation.append({"supplement_id": s["id"], "name": s["name"],
                         "cost_without": round(sol[1], 4), "delta_yuan_day": round(delta, 4)})

    # 6) 现实性检验：去掉 B1 片 / 去掉碘钾片 / 禁止加碘盐（强制用碘片补碘）
    checks = []
    for label, ids in [("去掉维生素B1片", [s["id"] for s in m.sups if s["id"] != "vit_b1_10"]),
                       ("去掉碘钾片", [s["id"] for s in m.sups if s["id"] != "iodine_k"])]:
        ms = SupplementDietModel(price_variant=pv, supplement_ids=ids)
        sol = ms.solve_milp()
        if sol:
            info = ms.report(sol[0], verbose=False)
            checks.append({"scenario": label, "cost_day": round(sol[1], 4),
                           "delta_yuan_day": round(sol[1] - res_milp["cost_day"], 4),
                           "supplements": info["supplements"]})
            print(f"  {label}: {sol[1]:.3f} 元/日 (Δ {sol[1]-res_milp['cost_day']:+.3f})")

    m_no_salt = SupplementDietModel(price_variant=pv,
                                    food_filter=lambda f: "盐" not in f["name"])
    sol = m_no_salt.solve_milp()
    if sol:
        info = m_no_salt.report(sol[0], verbose=False)
        checks.append({"scenario": "禁止加碘盐（强制碘钾片补碘）",
                       "cost_day": round(sol[1], 4),
                       "delta_yuan_day": round(sol[1] - res_milp["cost_day"], 4),
                       "supplements": info["supplements"]})
        print(f"  禁止加碘盐（强制碘片）: {sol[1]:.3f} 元/日 "
              f"(Δ {sol[1]-res_milp['cost_day']:+.3f}), 补剂 {[s['name'] for s in info['supplements']]}")

    # 碘基线=0：纯食物不可行，但允许补剂时可由碘钾片补足
    m_ib0 = SupplementDietModel(price_variant=pv, iodine_baseline_ug=0.0)
    sol = m_ib0.solve_milp()
    if sol:
        info = m_ib0.report(sol[0], verbose=False)
        checks.append({"scenario": "碘基线=0（补剂可用碘钾片）",
                       "cost_day": round(sol[1], 4),
                       "delta_yuan_day": round(sol[1] - res_milp["cost_day"], 4),
                       "supplements": info["supplements"]})
        print(f"  碘基线=0（补剂补碘）: {sol[1]:.3f} 元/日 "
              f"(Δ {sol[1]-res_milp['cost_day']:+.3f}), 补剂 {[s['name'] for s in info['supplements']]}")

    out = {"price_variant": pv, "food_only_lp_cost_day": round(base_cost, 4),
           "lp_all_supplements": res_lp, "stage_by_stage_lp": staged_out,
           "milp_all_supplements": res_milp, "frontier": frontier,
           "d3_price_sensitivity": d3_sens, "ablation": ablation, "robustness_checks": checks}
    (ROOT / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
