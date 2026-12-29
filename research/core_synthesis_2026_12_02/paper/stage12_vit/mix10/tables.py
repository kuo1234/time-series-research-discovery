"""Generate the anonymous proxy tables from committed machine-readable records."""
import argparse
import csv
import json
from pathlib import Path
from geometry import require

ROOT = Path(__file__).resolve().parent


def table(title, rows):
    cols = title.split()
    text = ["|"+"|".join(cols)+"|", "|---|"+"---:|"*(len(cols)-1)]
    for row in rows:
        require(len(row) == len(cols), title)
        text.append("|"+"|".join(map(str, row))+"|")
    return "\n".join(text)


def render(out):
    def read(name):
        with (out/(name+".csv")).open() as f:
            return list(csv.DictReader(f))

    def keyed(name):
        return {(r["condition"], r["arm"]): r for r in read(name)}

    def get(r, fields):
        return [r[k] for k in fields.split()]

    def sums(rows, fields):
        return [sum(int(r[k]) for r in rows) for k in fields.split()]

    cfg = json.loads((ROOT/"config.json").read_bytes())
    s = keyed("summary")
    post = keyed("posthoc_summary")
    f = {(r["case"], r["arm"]): r for r in read("by_file") if r["condition"] == "base"}
    lines = ["# MIX10 固定種子代理數表",
             "由 [tables.py](tables.py) 生成，對照[審查附記](README.md)。所有數字只來自十條人工題。"
             "加窗組外均為每檔固定 K、全組 147 點。全體舊長 50 件，各表舊長損失均為零。"]
    a = read("capacity")
    fields = "K old_four mixed_four mixed_far4 mixed_far max_mixed strong_four old_clean mixed_clean strong_clean two_per_cell"
    lines += ["## 1　幾何與事件上限",
              "「只舊、補洞、遠移、強峰」均為每檔最多四換的可用數。遠移要求新中心到每個 D 點至少 61 點。"
              "「遠移∞、換位∞」移除四換限制但仍同 K。後四欄為真值輔助，可保全部舊短長且每檔正常點不增加時的最大短件增量，"
              "依序限舊錨、全池、強峰、全池每格至多兩個新點。強峰為次高秩至少 0.99。",
              table("題型 K 只舊 補洞 遠移 遠移∞ 換位∞ 強峰 舊增 全增 強增 雙格額增",
                    [[r["case"], *get(r, fields)] for r in a]+[["合計", *sums(a, fields)]])]
    lines += ["## 2　封存固定 K",
              "檔勝平負以短事件淨增計。單點欄為新增 / 失去。密集雙中按正常間隔 1–239 的相鄰短件對計算。"
              "「上升檔」為正常中心增加的題數。「補洞檔」為抽掉新點後保護才失效的題數。"]
    rows = []
    for arm in cfg["fixed"]:
        r = s["base", arm]
        rows.append([arm, *get(r, "kept moved patch_needed short new_s lost_s net long"),
                     r["new_one"]+"/"+r["lost_one"], *get(r, "dense_both normal up_normal dup"),
                     "/".join(get(r, "wins ties losses"))])
    lines.append(table("臂 留舊 換 補洞檔 短 得 失 淨 長 單點 密集雙中 正常 上升檔 重複 勝平負", rows))
    rows = []
    for case in cfg["cases"]:
        gains = []
        for method in ("GAIN", "TWO", "COVER", "NO_PATCH", "ONE"):
            r = f[case, method]
            gains.append("/".join(get(r, "new_s lost_s new_l delta_normal")))
        rows.append([case, "/".join(get(f[case, "D"], "short long")), *gains])
    lines += ["## 3　逐題得失", "D 欄為短 / 長命中，其餘為短得 / 短失 / 長得 / 正常差。"
              "檔內事件編號見 [events.csv](results/events.csv)，每個方案 1 表示該件有精確命中。",
              table("題型 D GAIN TWO COVER NO_PATCH ONE", rows)]

    rows = []
    for r in read("comparisons"):
        if r["condition"] != "base":
            continue
        raw = s["base", "MATCH_"+r["arm"]]
        rows.append([*get(r, "arm actual raw"), *get(raw, "lost_s normal"), r["avg"],
                     f'{float(r["q025"]):.3g}～{float(r["q975"]):.3g}',
                     *get(r, "at_least no_loss avg_normal")])
    lines += ["## 4　固定移出點後的選入比較",
              "短淨增逐題加總。隨機條件於最終安全，每臂 200 回。分位是跨回合 2.5% 至 97.5% 經驗範圍。"
              "「追平以上」是隨機淨增至少等於該臂的回數。「零損」是隨機保留全部舊命中的回數。",
              table("臂 實得 原分 原分失短 原分正常 隨機均值 分位 追平以上 零損 隨機正常", rows)]
    rows = []
    for arm in ("RAW", "GAIN", "TWO", "COVER", "ONE", "NO_PATCH"):
        donor = [r for r in read("donors") if r["condition"] == "base" and r["arm"] == arm]
        fields = ("removed_normal removed_shared removed_only_s removed_only_l lost "
                  "impossible_fixed_drop min_loss_fixed_in no_clean_option incoming_normal incoming_duplicate")
        rows.append([arm, *sums(donor, fields)])
    lines += ["## 5　開標後固定其中一側",
              "前四欄按移出槽計算。共享指同一舊件在 D 有其他命中，唯一依 D 原狀判斷。"
              "「框外無法救」指已失短件在整個框外候選池均無點。固定選入、窮舉合法移出後，"
              "列最少短損與無法兼顧零損及正常不增的題數。末兩欄指實際選入位置。",
              table("臂 刪正常 刪共享 刪唯一短 刪唯一長 失短 框外無法救 最少短損 無解檔 入正常 入重複", rows)]

    def sensitivity(r):
        return "/".join(get(r, "net lost_s up_normal"))
    rows = [[name]+[sensitivity(s[c, name]) for c in cfg["stress"]] for name in cfg["fixed"]]
    lines += ["## 6　同題壓力測試", "每格為短淨增 / 失舊短 / 正常增加檔數。共用原事件，不能擴大分母。",
              table("封存臂 原題 視角位移 四格平均 單層錯配", rows)]
    rows = []
    for (cond, arm), r in post.items():
        if cond == "base":
            rows.append([arm, *get(r, "moved paired_raw random_net")]+
                        [sensitivity(post[c, arm]) for c in cfg["stress"]])
    lines += ["## 7　開標後補查",
              "ONE 的選點早已封存，本表新增同移出點對照。其餘為事後分析。前三欄為原題換位數、固定移出點的原分短淨增、"
              "配平隨機短淨增平均。之後各格同表 6。",
              table("方案 換 原分 隨機 原題 視角位移 四格平均 單層錯配", rows)]
    rows = []
    for name in cfg["plus"]:
        r = s["base", "PLUS_"+name]
        rows.append([name, *get(r, "K new_s new_l new_one normal dup window_new_s empty5 normal5")])
    lines += ["## 8　加窗另列",
              "每檔另加四個不相交五點窗。窗碰新短只算原 D 未中的相異短件，不限制一窗一件。空窗與窗內正常點只算新增窗，正常中心與重複中心為全體。",
              table("排序 K 新短 新長 新單點 正常中心 重複中心 窗碰新短 空窗 窗內正常點", rows)]
    return "\n\n".join(lines)+"\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--out", type=Path, default=ROOT/"results")
    args = cli.parse_args()
    s = render(args.out)
    path = ROOT/"TABLES.md"
    if args.check:
        require(path.read_text() == s, "table drift")
    else:
        path.write_text(s)
