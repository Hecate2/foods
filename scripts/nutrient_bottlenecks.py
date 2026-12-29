"""找出「最贵的营养素」：局部影子价格 + 单侧约束放松的稳健成本贡献。

使用与推荐方案一致的模型（男性 30-49、烹饪损失缓冲 C×1.5 / B1×1.3 / 叶酸×1.3）。
对每条约束分别测试「只放松下界(RNI/AI)」与「只放松上界(UL/PI-NCD)」，避免把
钠的 AI 下限与其 PI-NCD 上限混为一谈。
"""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, str(Path(__file__).resolve().parent))
from optimize import DietModel, ROOT

UNITS = {
    "energy_kcal": "kcal", "protein": "g", "fiber": "g", "la": "g", "ala": "g",
    "epa_dha": "g", "vit_a_rae": "µgRAE", "vit_d": "µg", "vit_e": "mg",
    "vit_k": "µg", "b1": "mg", "b2": "mg", "niacin": "mg", "b6": "mg",
    "folate_dfe": "µgDFE", "b12": "µg", "pantothenic": "mg", "choline": "mg",
    "vit_c": "mg", "ca": "mg", "p": "mg", "k": "mg", "na": "mg", "mg": "mg",
    "fe": "mg", "i": "µg", "zn": "mg", "se": "µg", "cu": "mg", "mn": "mg",
}
LABEL = {
    "risk:cholesterol": "胆固醇(上限)", "risk:fat_pct_e": "总脂肪≤30%E",
    "risk:fat_pct_e_min": "总脂肪≥20%E", "risk:sfa_pct_e": "饱和脂肪<10%E",
    "risk:trans_pct_e": "反式脂肪<1%E", "risk:la_pct_e": "n-6≤9%E",
    "risk:la_pct_e_min": "n-6≥2.5%E", "risk:n3_pufa_pct_e": "n-3≤2%E",
    "risk:n3_pufa_pct_e_min": "n-3≥0.5%E",
    "risk:protein_pct_e": "蛋白质≤20%E", "risk:protein_pct_e_min": "蛋白质≥10%E",
    "risk:carb_pct_e": "碳水≤65%E", "risk:carb_pct_e_min": "碳水≥50%E",
    "risk:epa_dha_max": "EPA+DHA≤2g",
    "risk:b6_ul": "B6≤60mg", "risk:added_sugars": "添加糖(上限)",
    "risk:gl_max": "日升糖负荷GL(上限)", "risk:avg_gi_max": "平均膳食GI(上限)",
    "risk:refined_carb_pct_e": "精制碳水供能比(上限)",
    "energy_kcal": "能量", "protein": "蛋白质", "fiber": "膳食纤维",
    "la": "亚油酸", "ala": "α-亚麻酸", "epa_dha": "EPA+DHA",
    "vit_a_rae": "维生素A", "vit_d": "维生素D", "vit_e": "维生素E",
    "vit_k": "维生素K", "b1": "维生素B1", "b2": "维生素B2", "niacin": "烟酸",
    "b6": "维生素B6", "folate_dfe": "叶酸", "b12": "维生素B12",
    "pantothenic": "泛酸", "choline": "胆碱", "vit_c": "维生素C",
    "ca": "钙", "p": "磷", "k": "钾", "na": "钠", "mg": "镁",
    "fe": "铁", "i": "碘", "zn": "锌", "se": "硒", "cu": "铜", "mn": "锰",
    "retinol": "视黄醇",
}
GROUP_LABEL = {
    "group:oils": "烹调油总量(上限)", "group:vegetables": "蔬菜组重量(上限)",
    "group:liver": "肝脏重量(上限)", "group:total_food_weight": "食物总重量(上限)",
}


def build_buffered_model():
    return DietModel(cooking_buffer=True)


def solve_lp_with_bounds(m, A, lb, ub):
    ub_rows, lb_rows = np.isfinite(ub), np.isfinite(lb)
    A_ub = np.vstack([A[ub_rows], -A[lb_rows]])
    b_ub = np.concatenate([ub[ub_rows], -lb[lb_rows]])
    return linprog(m.cost_g, A_ub=A_ub, b_ub=b_ub,
                   bounds=list(zip(np.zeros(m.n), m.cap)), method="highs")


def row_display(m, name, l, u):
    """把模型内部归一化行（如 %E/碳水 行 ub=0）还原为可读的需求/上限值与单位。"""
    if name.startswith("risk:"):
        body = name[5:]
        is_min = body.endswith("_min")
        base = body[:-4] if is_min else body
        if base in m.risk_pct_spec:
            _, _, lo, hi = m.risk_pct_spec[base]
            return ((lo if is_min else None), (hi if not is_min else None), "%E")
        if name == "risk:gl_max":
            return None, m.gl_max, "GL"
        if name == "risk:avg_gi_max":
            return None, m.avg_gi_max, "GI"
        if name == "risk:refined_carb_pct_e":
            return None, m.refined_carb_pct_e_max, "%E"
    if name.startswith("UL:"):
        key = name[3:]
        return None, (u if np.isfinite(u) else None), UNITS.get(key, "")
    if name.startswith("EAA:"):
        return (l if np.isfinite(l) else None), None, "g"
    if name.startswith("group:"):
        return (l if np.isfinite(l) else None), (u if np.isfinite(u) else None), "g"
    unit = UNITS.get(name, "")
    return (l if np.isfinite(l) else None), (u if np.isfinite(u) else None), unit


def row_label(name):
    if name in LABEL:
        return LABEL[name]
    if name in GROUP_LABEL:
        return GROUP_LABEL[name]
    if name.startswith("UL:"):
        return LABEL.get(name[3:], name[3:]) + "(UL)"
    if name.startswith("EAA:"):
        return f"必需氨基酸:{name[4:]}"
    return name


def main():
    m = build_buffered_model()
    A, lb0, ub0 = m.matrix()
    res = solve_lp_with_bounds(m, A, lb0, ub0)
    assert res.success
    base = res.fun

    # 影子价格：marginals 顺序与 [A[ub_rows], -A[lb_rows]] 一致
    ub_rows, lb_rows = np.isfinite(ub0), np.isfinite(lb0)
    marg = res.ineqlin.marginals
    ub_pos, lb_pos = np.where(ub_rows)[0], np.where(lb_rows)[0]
    n_ub = len(ub_pos)
    # min 问题下 A_ub x <= b_ub 的 marginal <= 0；放松上下界带来的成本下降均为 -marginal
    shadow_lb = {int(row_idx): float(-marg[n_ub + j])
                 for j, row_idx in enumerate(lb_pos)
                 if not np.isnan(marg[n_ub + j])}
    shadow_ub = {int(row_idx): float(-marg[j])
                 for j, row_idx in enumerate(ub_pos)
                 if not np.isnan(marg[j])}

    out = []
    for idx, (name, _, l, u) in enumerate(m.rows):
        req_disp, ub_disp, unit = row_display(m, name, l, u)
        save_lb = None
        if np.isfinite(l):
            lb = lb0.copy(); lb[idx] = -np.inf
            r = solve_lp_with_bounds(m, A, lb, ub0)
            save_lb = base - r.fun if r.success else None
        save_ub = None
        if np.isfinite(u):
            ub = ub0.copy(); ub[idx] = np.inf
            r = solve_lp_with_bounds(m, A, lb0, ub)
            save_ub = base - r.fun if r.success else None
        out.append({
            "key": name, "label": row_label(name), "unit": unit,
            "requirement": round(float(req_disp), 3) if req_disp is not None else None,
            "upper_bound": round(float(ub_disp), 3) if ub_disp is not None else None,
            "shadow_lb_yuan_per_unit": round(shadow_lb.get(idx, 0.0), 4),
            "shadow_ub_yuan_per_unit": round(shadow_ub.get(idx, 0.0), 5),
            "relax_lb_save_yuan_day": round(save_lb, 4) if save_lb is not None else None,
            "relax_ub_save_yuan_day": round(save_ub, 4) if save_ub is not None else None,
        })
    out.sort(key=lambda d: -max(d["relax_lb_save_yuan_day"] or 0.0,
                                d["relax_ub_save_yuan_day"] or 0.0))

    print(f"基准 LP 成本 = {base:.4f} 元/日（男性 30-49，能量固定 2050 kcal，全 AMDR，无胆固醇硬上限，烹饪缓冲仅食物）\n")
    print(f"{'营养素':<12}{'下界':>9}{'上界':>9} {'单位':<8}{'下界放松省':>11}{'上界放松省':>11}")
    for d in out:
        s1 = d["relax_lb_save_yuan_day"] or 0.0
        s2 = d["relax_ub_save_yuan_day"] or 0.0
        if max(s1, s2) < 0.001:
            continue
        l = f"{d['requirement']:.1f}" if d["requirement"] is not None else "-"
        u = f"{d['upper_bound']:.0f}" if d["upper_bound"] is not None else "-"
        print(f"{d['label']:<12}{l:>9}{u:>9} {d['unit']:<8}{s1:>9.3f}元{s2:>9.3f}元")

    data = {"base_cost_day": round(base, 4),
            "model": "male_30_49, energy=EER 2050, full AMDR, no default cholesterol cap, cooking buffer food-only (vit_c×1.5, b1×1.3, folate_dfe×1.3)",
            "note": "shadow_*_yuan_per_unit 为局部边际；relax_*_save_yuan_day 为单侧完全放松后的成本降幅（更稳健的瓶颈排序依据）。碘下界已扣 30µg 未建模饮食基线。",
            "bottlenecks": out}
    (ROOT / "data/nutrient_bottlenecks.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
