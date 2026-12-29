"""从中国疾控中心营养与健康所「食物营养成分查询平台」抓取食物成分数据。

数据接口: https://nlc.chinanutri.cn/fq/FoodInfoQueryAction!queryFoodInfoList.do
来源说明: 中国食物成分表(中国疾病预防控制中心营养与健康所), 每100克可食部。
仅用于个人非商业营养计算。
"""
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

API = "https://nlc.chinanutri.cn/fq/FoodInfoQueryAction!queryFoodInfoList.do"
FIELDS = [
    "id", "image", "name", "f4", "f5", "edible", "water", "energy_kj",
    "protein", "fat", "cholesterol", "ash", "carb", "fiber", "carotene", "vit_a",
    "alpha_te", "b1", "b2", "niacin", "vit_c", "ca", "p", "k", "na", "mg",
    "fe", "zn", "se", "cu", "mn", "iodine", "sfa_pct", "mufa_pct",
    "pufa_pct", "fatty_total_pct",
]
# 常用搜索词（尽量精确匹配目标食材）
SEARCH_TERMS = [
    "稻米", "粳米", "大米", "小麦粉", "面粉", "挂面", "面条", "切面", "猪肉", "牛肉", "羊肉", "鸡肉", "鸡", "鲫鱼", "玉米",
    "豆油", "大豆油", "花生油", "菜籽油", "亚麻籽油",
    "猪肉(瘦)", "猪肉(后腿)", "猪肉(肥瘦)", "猪肝", "猪血", "鸡(均值)", "鸡肝", "鸡蛋",
    "带鱼", "草鱼", "鲢鱼", "鳙鱼", "鲫鱼", "虾皮",
    "小白菜", "大白菜", "甘蓝", "菠菜", "芹菜", "生菜", "韭菜", "苋菜", "蕹菜",
    "土豆", "马铃薯", "萝卜", "胡萝卜", "黄瓜", "番茄", "茄子", "冬瓜", "南瓜",
    "青椒", "甜椒", "辣椒", "花椰菜", "西兰花", "莴苣", "豇豆", "四季豆", "刀豆",
    "茭白", "香菇", "蘑菇", "蒜苔", "姜", "蒜", "洋葱", "西葫芦", "番薯", "甘薯",
    "橙", "苹果", "香蕉", "梨", "西瓜", "葡萄",
    "黄豆", "大豆", "豆腐", "豆腐干", "豆腐皮", "千张", "豆浆", "腐竹", "苜蓿",
    "燕麦片", "燕麦", "荞麦", "小米", "玉米", "花生", "芝麻酱", "黑芝麻",
    "牛乳", "牛奶", "全脂奶粉", "紫菜", "海带", "盐", "酱油", "酵母",
]


def query(term, page=1):
    data = urllib.parse.urlencode({
        "categoryOne": "0", "categoryTwo": "0", "foodName": term,
        "pageNum": str(page), "field": "0", "flag": "0",
    }).encode("utf-8")
    req = urllib.request.Request(API, data=data, headers={
        "User-Agent": "Mozilla/5.0", "Referer": "https://nlc.chinanutri.cn/fq/",
    })
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_all(term):
    out = []
    try:
        first = query(term, 1)
        out.extend(first.get("list") or [])
        for p in range(2, min(int(first.get("totalPages") or 1), 4) + 1):
            out.extend(query(term, p).get("list") or [])
    except Exception as e:
        print(f"WARN {term}: {e}")
    return term, out


def main():
    raw = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(fetch_all, t) for t in SEARCH_TERMS]
        for fut in as_completed(futs):
            term, rows = fut.result()
            for r in rows:
                if not r or len(r) < 10:
                    continue
                rec = {FIELDS[i]: r[i] for i in range(min(len(FIELDS), len(r)))}
                rec["source"] = "中国食物成分表(nlc.chinanutri.cn)"
                raw[str(rec["id"])] = rec
    out = Path(__file__).resolve().parents[1] / "data" / "china_food_raw.json"
    out.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {len(raw)} foods to {out}")


if __name__ == "__main__":
    main()
