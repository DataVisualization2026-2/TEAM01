"""
그래프 4·5·6 (생존 · 시차)
  4번  검색량 vs 매장 수 시차   → images/g04_lag_{tanghulu, malatang, yoajung}.png
  5번  아이템별 폐업률          → images/g05_closerate.png
  6번  생존 일수 분포           → images/g06_survival_box.png
  (모찌 4번은 graphs_mochi_extra.py)
입력: raw/search_trend_all.json, data/stores_clean.csv
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "images"
IMG.mkdir(exist_ok=True)

# ── 한글 폰트 ──
fonts = {f.name for f in font_manager.fontManager.ttflist}
for name in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"]:
    if name in fonts:
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font=plt.rcParams["font.family"],
              rc={"axes.unicode_minus": False})

ITEMS = ["탕후루", "마라탕", "요아정"]          # 모찌는 매장이 14곳뿐이라 제외
COLORS = {"탕후루": "#e4572e", "마라탕": "#f3a712", "요아정": "#e88eb4", "모찌": "#5aa469"}
KEY = {"탕후루": "tanghulu", "마라탕": "malatang", "요아정": "yoajung"}
LAST = pd.Period("2026-10", freq="M")             # 분석 기준 월


def save(name):
    plt.savefig(IMG / name, dpi=150, bbox_inches="tight")
    plt.close("all")
    print("저장:", name)


# ── 데이터 ──
stores = pd.read_csv(ROOT / "data" / "stores_clean.csv", encoding="utf-8-sig",
                     parse_dates=["open", "close"])
search = pd.DataFrame(json.loads((ROOT / "raw" / "search_trend_all.json")
                                 .read_text(encoding="utf-8"))["data"])
search["period"] = pd.PeriodIndex(search["month"], freq="M")


def operating_by_month(g, months):
    """매달 말 기준 영업 중인 카피캣 매장 수 (개업 ≤ 그 달 < 폐업)"""
    o = g["open"].dt.to_period("M")
    c = g["close"].dt.to_period("M")
    return pd.Series([((o <= m) & (c.isna() | (c > m))).sum() for m in months], index=months)


# ───────── 4. 검색량 vs 매장 수 시차 ─────────
# 단위가 다른 두 값을 각자 최고점 = 100%로 바꿔 한 축에 그림 (이중 축의 높이 비교 오해 방지)
FROM = {"탕후루": "2022-02", "마라탕": "2018-06", "요아정": "2023-01"}
for item in ITEMS:
    months = pd.period_range(FROM[item], LAST, freq="M")
    s = search.set_index("period").loc[months, item]
    g = operating_by_month(stores[stores["item"] == item], months)
    s_pct, g_pct = s / s.max() * 100, g / g.max() * 100
    x = months.to_timestamp()

    peak_s = s_pct.idxmax().to_timestamp()
    peak_g = g_pct.idxmax().to_timestamp()
    lag = (g_pct.idxmax() - s_pct.idxmax()).n

    plt.figure(figsize=(10, 5.5))
    ax = plt.gca()
    ax.plot(x, s_pct.values, color="#808080", lw=2.2, label="검색량")
    ax.plot(x, g_pct.values, color=sns.desaturate(COLORS[item], 0.75), lw=2.2, label="영업 매장 수")
    ax.axvline(peak_s, color="#808080", ls="--", lw=1)
    ax.axvline(peak_g, color=sns.desaturate(COLORS[item], 0.75), ls="--", lw=1)
    # 두 정점을 화살표로 잇고 몇 개월 차이인지 표시
    ax.annotate("", xy=(peak_g, 100), xytext=(peak_s, 100),
                arrowprops=dict(arrowstyle="->", color="black", lw=1))
    ax.text(peak_s + (peak_g - peak_s) / 2, 103, f"{lag}개월", ha="center", va="bottom", fontsize=11)
    ax.set(title=f"{item} 검색량 vs 영업 매장 수 시차", xlabel="월", ylabel="최고점 대비 (%)",
           ylim=(0, 112))
    ax.legend(loc="upper left" if item == "요아정" else "upper right")
    sns.despine()
    save(f"g04_lag_{KEY[item]}.png")
    print(f"  {item}: 검색 정점 {s_pct.idxmax()} → 매장 정점 {g_pct.idxmax()} ({lag}개월)")

# ───────── 5. 아이템별 폐업률 ─────────
rate = (stores[stores["item"].isin(ITEMS)]
        .groupby("item")["closed"].mean().reindex(ITEMS).reset_index(name="rate"))

plt.figure(figsize=(8, 5))
ax = sns.barplot(data=rate, x="item", y="rate", hue="item",
                 order=ITEMS, hue_order=ITEMS, palette=COLORS, legend=False)
for c in ax.containers:
    ax.bar_label(c, labels=[f"{v:.0%}" for v in c.datavalues], padding=3, fontsize=11)
ax.set(title="아이템별 폐업률", xlabel="아이템", ylabel="폐업률", ylim=(0, 1))   # 막대는 0부터
ax.yaxis.set_major_formatter(PercentFormatter(1))
sns.despine()
save("g05_closerate.png")
print(rate.assign(rate=lambda d: (d["rate"] * 100).round(1)).to_string(index=False))

# ───────── 6. 생존 일수 분포 ─────────
# 영업 중인 가게는 2026-10-31까지 계산 (survival_days, clean_stores.py에서 계산)
surv = stores[stores["item"].isin(ITEMS)]

plt.figure(figsize=(8, 5))
ax = sns.boxplot(data=surv, x="item", y="survival_days", hue="item",
                 order=ITEMS, hue_order=ITEMS, palette=COLORS, legend=False)
ax.axhline(365, color="gray", ls="--", lw=1, label="1년")
ax.set(title="아이템별 생존 일수 분포", xlabel="아이템", ylabel="생존 일수 (일)")
ax.legend(loc="upper right")
sns.despine()
save("g06_survival_box.png")
print(surv.groupby("item")["survival_days"].describe()[["25%", "50%", "75%"]].reindex(ITEMS))
