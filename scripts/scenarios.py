"""敏感性分析与情景对比，输出结果摘要。

修订后的默认前提：
- 能量固定在 EER（男性 2050 / 女性 1700 kcal/d），不再允许吃到 2500 kcal 上限；
- 完整执行 DRIs 2023 AMDR：蛋白质 10~20%E、碳水 50~65%E、脂肪 20~30%E 及脂肪酸比例；
- 一般成人不设膳食胆固醇 300 mg 硬上限（DRIs 2023 无 UL；膳食指南 2022 未设该上限），
  高心血管风险情景单列；
- 默认开启升糖预防护栏（GL≤150、平均 GI≤55、精制碳水≤15%E）；
- 补剂不套用食物烹饪损失缓冲；B1/维C 须每日服用，脂溶性/储存型允许最长 7 天周期。
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from optimize import DietModel, ROOT

IODINE_ZERO_REASON = (
    "现有数据中非盐食物碘几乎全缺测；加碘盐 20 µg/g 且盐上限 5 g 最多 100 µg，"
    "同时钠 2000 mg 上限进一步限制盐约 4.5 g，无法达到 120 µg；"
    "放开补剂后可用碘钾片满足（见 supplement_optimum.json 的稳健性检验）。")

# (标签, DietModel 参数, req 覆盖字典)
SCENARIOS = [
    ("男性30-49 基准(含升糖护栏+EER+全AMDR)", dict(profile="male_30_49"), None),
    ("女性30-49 基准(含升糖护栏+EER+全AMDR)", dict(profile="female_30_49"), None),
    ("男性：关闭升糖护栏(旧基准对照)", dict(profile="male_30_49", glycemic_guardrails=False), None),
    ("男性：糖尿病严格控糖情景(GL≤100,GI≤55,精制≤5%E,碳水45-60%,胆固醇≤300)",
     dict(profile="male_30_49", gl_max=100.0, avg_gi_max=55.0, refined_carb_pct_e_max=5.0,
          amdr_overrides={"carb_pct_e": (45.0, 60.0)}, cholesterol_limit_mg=300), None),
    ("男性：旧设定能量上限2500(其余已修订)", dict(profile="male_30_49", max_energy=2500), None),
    ("男性：高心血管风险情景 胆固醇≤300mg", dict(profile="male_30_49", cholesterol_limit_mg=300), None),
    ("男性：不强制 EPA+DHA(AMDR为范围)", dict(profile="male_30_49", require_epa_dha=False), None),
    ("男性：不强制EPA+DHA 且 D=5µg(有日照)", dict(profile="male_30_49", require_epa_dha=False),
     {"vit_d": 5.0}),
    ("男性：碘基线=0µg(更保守)", dict(profile="male_30_49", iodine_baseline_ug=0.0), None),
]


def summarize(m, x, include_intakes=False):
    energy = float(np.dot(m._compound_vec("energy_kcal"), x))
    risk = m.risk_status(x)
    items = [(m.foods[i]["name"], round(float(x[i]), 1))
             for i in range(m.n) if x[i] > 0.05]
    out = {
        "cost_day": round(float(np.dot(m.cost_g, x[:m.n])), 4),
        "items": items,
        "energy_kcal": round(energy, 1),
        "protein_pct_e": risk.get("protein_pct_e"),
        "carb_pct_e": risk.get("carb_pct_e"),
        "fat_pct_e": risk.get("fat_pct_e"),
        "cholesterol_mg": risk.get("cholesterol"),
        "gl": risk.get("gl"),
        "avg_gi": risk.get("avg_gi"),
        "refined_carb_pct_e": risk.get("refined_carb_pct_e"),
    }
    if include_intakes:
        A, _, _ = m.matrix()
        out["intakes"] = {k: round(float(np.dot(A[i], x[:m.n])), 3)
                          for i, (k, *_) in enumerate(m.rows)
                          if not k.startswith(("UL:", "group:", "EAA:", "risk:"))}
        out["risk"] = risk
    return out


def main():
    results = {}
    for label, kw, req_over in SCENARIOS:
        m = DietModel(**kw)
        if req_over:
            m.req.update(req_over)
            m._build_rows()
        lp = m.solve_lp()
        if lp is None:
            reason = IODINE_ZERO_REASON if kw.get("iodine_baseline_ug") == 0.0 else None
            print(label, "-> 不可行" + (f"（{reason}）" if reason else ""))
            results[label] = {"infeasible": True, "reason": reason}
            continue
        x, c = lp
        info = summarize(m, x)
        print(f"{label[:40]:<40} {c:>7.3f} 元/日  E={info['energy_kcal']:>6.1f}  "
              f"P/C/F={info['protein_pct_e']:.1f}/{info['carb_pct_e']:.1f}/{info['fat_pct_e']:.1f}%E  "
              f"chol={info['cholesterol_mg']:.0f}mg  GL={info['gl']:.0f} GI={info['avg_gi']:.1f}  {len(info['items']):>2}种")
        results[label] = info

    # 烹饪损失缓冲（仅食物；补剂场景另见 optimize_with_supplements.py）
    m_buf = DietModel(cooking_buffer=True)
    lp = m_buf.solve_lp()
    if lp:
        x, c = lp
        info = summarize(m_buf, x)
        print(f"{'烹饪损失缓冲(C×1.5,B1/叶酸×1.3，仅食物)':<46} {c:>7.3f} 元/日  "
              f"{len(info['items']):>2}种  {info['items']}")
        results["烹饪损失缓冲"] = info

    # 鱼价 +50% 敏感性（独立模型实例，按可食部价格乘 1.5，不改动其他模型）
    m_fish = DietModel()
    for i, f in enumerate(m_fish.foods):
        if "鱼" in f["name"]:
            m_fish.cost_g[i] *= 1.5
    lp = m_fish.solve_lp()
    if lp:
        x, shock_cost = lp
        info = summarize(m_fish, x)
        info["cost_day"] = round(shock_cost, 4)
        info["nominal_cost_day"] = round(float(sum(
            x[i] * f["price_kg"] / 1000.0 for i, f in enumerate(m_fish.foods))), 4)
        print(f"{'鱼类价格+50%':<46} 涨价后成本 {shock_cost:.3f} 元/日(原价计 {info['nominal_cost_day']:.3f})  {len(info['items']):>2}种")
        results["鱼类价格+50%"] = info

    # 帕累托 K 明细（默认前提下 K<7 可能不可行）
    print("\n帕累托 K -> 最低成本（纯食物，无烹饪缓冲，默认前提）：")
    m = DietModel()
    for k in range(6, 13):
        sol = m.solve_milp(exact_k=k)
        if sol is None:
            print(f"K={k:>2}: 不可行")
            results[f"K={k}"] = {"infeasible": True}
            continue
        x, c = sol
        info = summarize(m, x)
        print(f"K={k:>2} 最低成本 {c:.3f} 元/日: {info['items']}")
        results[f"K={k}"] = info

    (ROOT / "scenarios.json").write_text(json.dumps(results, ensure_ascii=False, indent=1),
                                         encoding="utf-8")

    # 推荐方案留档：最小可行纯食物品种数（烹饪损失缓冲 + 默认约束）
    m_rec = DietModel(cooking_buffer=True)
    for k in range(1, 16):
        sol = m_rec.solve_milp(exact_k=k)
        if sol is not None:
            rec = m_rec.report(sol[0], f"推荐最小品种纯食物方案 K={k}（含风险约束与升糖护栏，默认前提）")
            rec["k_foods"] = k
            (ROOT / "data/recommended_min.json").write_text(
                json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"\n推荐最小可行纯食物品种数 K={k}，已写入 data/recommended_min.json")
            break

    # 维生素D由日照/外部提供（食物维D需求置0）
    m_vd = DietModel(cooking_buffer=True)
    m_vd.req["vit_d"] = 0.0
    m_vd._build_rows()
    vd_out = {}
    for k in range(1, 16):
        sol = m_vd.solve_milp(exact_k=k)
        if sol is not None:
            vd_out[f"K={k}"] = m_vd.report(
                sol[0], f"维生素D外部满足 K={k}（含风险成分上限，默认前提）")
            break
    (ROOT / "data/vitd_external.json").write_text(
        json.dumps(vd_out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
