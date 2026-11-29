# -*- coding: utf-8 -*-
"""텍스트 분류기 학습 -> 평가셋 점수 저장 -> 전달 정책 비교 -> 정확도 증가 조건 계산 -> 그래프.

사전 고정 사항
- 주 분석: 전달 비율 20%, 보조: 0/10/30/100%
- 전달 비율은 목표 비율이며 건수는 반올림 (평가 288건의 20% = 57.6 -> 58건, 실제 20.14%). 규칙은 selection.py
- 전달 순위: 1위 점수 오름차순. 점수가 정확히 같으면 고정 시드 + listing_id의 SHA-256 해시 순,
  해시까지 같으면 listing_id 순 (처음에는 listing_id 순이었고 결과 확인 후 바꿨다. 평가셋에 동점이 없어 결과는 같다)
- 모델 설정은 개발셋 정확도로만 결정하고, 평가셋은 확정된 설정으로 한 번만 예측
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from selection import COUNT_CAP, COUNT_RULE, n_to_send, rank_for_sending

BASE = Path(__file__).parent
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)
SEED = 0
RATES = [0.0, 0.10, 0.20, 0.30, 1.0]
MAIN_RATE = 0.20
HARM_RATES = [0.01, 0.03, 0.05]

pd.set_option("display.width", 220, "display.max_colwidth", 70, "display.unicode.east_asian_width", True)

df = pd.read_csv(BASE / "data" / "listings.csv")
df["text_full"] = df.title + " [SEP] " + df.detail_text
df["text_title"] = df.title
train, dev, test = (df[df.split == s].reset_index(drop=True) for s in ("train", "dev", "test"))


def build(ngram, C):
    return make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=ngram, sublinear_tf=True),
        LogisticRegression(C=C, max_iter=2000, random_state=SEED))


# ---------- 1) 개발셋으로 설정 확정 ----------
print("== 개발셋 설정 비교 (입력: 상품명+상세) ==")
grid = [((1, 3), 1), ((1, 3), 10), ((2, 4), 1), ((2, 4), 10), ((2, 5), 10), ((2, 5), 30)]
dev_rows = []
for ngram, C in grid:
    m = build(ngram, C).fit(train.text_full, train.true_leaf)
    dev_rows.append(dict(ngram=str(ngram), C=C, dev_accuracy=m.score(dev.text_full, dev.true_leaf)))
dev_tab = pd.DataFrame(dev_rows)
print(dev_tab.to_string(index=False))
best = dev_tab.dev_accuracy.idxmax()  # 동률이면 목록에서 먼저 나온 설정
NGRAM, C_BEST = grid[best]
print(f"-> 확정 설정: char n-gram {NGRAM}, C={C_BEST}")
dev_tab.to_csv(OUT / "dev_settings.csv", index=False, encoding="utf-8-sig")


# ---------- 2) 평가셋 예측과 점수 ----------
def predict(text_col):
    m = build(NGRAM, C_BEST).fit(train[text_col], train.true_leaf)
    proba = m.predict_proba(test[text_col])
    order = np.argsort(-proba, axis=1)
    cls = m.classes_
    r = test[["listing_id", "product_group_id", "parent_category", "true_leaf", "title",
              "detail_text", "expression_type", "evidence_level", "template_family"]].copy()
    r["pred_leaf"] = cls[order[:, 0]]
    r["top1_score"] = proba[np.arange(len(r)), order[:, 0]]
    r["top2_leaf"] = cls[order[:, 1]]
    r["top2_score"] = proba[np.arange(len(r)), order[:, 1]]
    r["margin"] = r.top1_score - r.top2_score
    r["correct"] = r.pred_leaf == r.true_leaf
    # 전달 순위: 1위 점수 낮은 순, 동점은 해시 순 (selection.py)
    r = rank_for_sending(r)
    r["referral_rank"] = np.arange(1, len(r) + 1)
    return r


pred = predict("text_full")
N, E = len(pred), int((~pred.correct).sum())
print(f"\n전달 건수 규칙: {COUNT_RULE}, 건수 한도: {COUNT_CAP}")
print(f"\n== 평가셋 == N={N}, 텍스트 오답 E={E}, 정확도 {(N - E) / N:.1%}")


def policy_table(r):
    n, e = len(r), int((~r.correct).sum())
    wrong = (~r.correct).to_numpy()
    rows = []
    for rate in RATES:
        M = n_to_send(rate, n)  # 전역 N이 아니라 받은 표의 행 수로 계산
        W = int(wrong[:M].sum())
        rows.append({
            "목표 전달 비율": f"{rate:.0%}", "전달 건수 M": M, "실제 전달 비율": M / n,
            "포착 오답 W": W, "무작위 기대 포착률": M / n,
            "낮은 점수 포착률": W / e if e else np.nan,
            "전달 상품 중 오답 비율": W / M if M else np.nan,
            "남은 오답 수": e - W,
            "넘기지 않은 상품 정확도": 1 - (e - W) / (n - M) if n > M else np.nan,
        })
    return pd.DataFrame(rows)


# ---------- 3) 전달 정책 비교 ----------
pol = policy_table(pred)
print("\n== 전달 정책 비교 ==")
print(pol.to_string(index=False, float_format=lambda x: f"{x:.1%}"))
pol.to_csv(OUT / "policy_comparison.csv", index=False, encoding="utf-8-sig")

# 무작위 전달의 변동 폭 (기댓값은 M/N, 여기서는 2,000회 추출의 분포만 확인)
rng = np.random.default_rng(SEED)
wrong = (~pred.correct).to_numpy()
M_main = n_to_send(MAIN_RATE, N)
sims = np.array([wrong[rng.choice(N, M_main, replace=False)].sum() for _ in range(2000)])
print(f"\n무작위 {M_main}건 전달 2,000회: 포착 오답 평균 {sims.mean():.1f}건, "
      f"5~95% 범위 {np.percentile(sims, 5):.0f}~{np.percentile(sims, 95):.0f}건, 최대 {sims.max()}건")

print("\n== 전달 비율을 늘릴 때 추가로 얻는 것 ==")
inc = []
for a, b in [(0.10, 0.20), (0.20, 0.30)]:
    Ma, Mb = n_to_send(a, N), n_to_send(b, N)
    inc.append({"구간": f"{a:.0%} -> {b:.0%}", "추가 전달 건수": Mb - Ma,
                "추가 포착 오답": int(wrong[Ma:Mb].sum()),
                "추가분 중 오답 비율": wrong[Ma:Mb].mean()})
inc = pd.DataFrame(inc)
print(inc.to_string(index=False, float_format=lambda x: f"{x:.1%}"))
inc.to_csv(OUT / "incremental.csv", index=False, encoding="utf-8-sig")

# ---------- 4) 이미지 단계 손익분기 ----------
# 이미지 처리 비용은 식에 없다. 경계 복구율 r* = (M-W)*h / W 에서 기대 순개선이 0이고,
# r이 r*를 초과해야 기대 정확도가 올라간다.
print("\n== 이미지 단계에서 전체 정확도가 증가하는 조건: 기대 순개선 = W*r - (M-W)*h ==")
be = []
for rate in [0.10, 0.20, 0.30]:
    M = n_to_send(rate, N)
    W = int(wrong[:M].sum())
    row = {"전달 비율": f"{rate:.0%}", "전달 M": M, "오답 W": W, "정답 M-W": M - W}
    for h in HARM_RATES:
        row[f"h={h:.0%}일 때 경계 복구율(초과해야 증가)"] = (M - W) * h / W if W else np.nan
        row[f"h={h:.0%}일 때 기대 훼손 건수"] = (M - W) * h
    be.append(row)
be = pd.DataFrame(be)
print(be.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
be.to_csv(OUT / "accuracy_gain_condition.csv", index=False, encoding="utf-8-sig")

# ---------- 5) 오류 분석 ----------
M = M_main
pred["referred_at_20"] = pred.referral_rank <= M
pred.to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")


def breakdown(col):
    g = pred.groupby(col).agg(건수=("correct", "size"), 오답=("correct", lambda s: int((~s).sum())),
                              정확도=("correct", "mean"), 평균점수=("top1_score", "mean"),
                              전달20=("referred_at_20", "sum"))
    return g.sort_values("정확도")


for col in ["expression_type", "evidence_level", "template_family", "true_leaf"]:
    print(f"\n== {col}별 ==")
    print(breakdown(col).to_string(float_format=lambda x: f"{x:.3f}"))
    breakdown(col).to_csv(OUT / f"by_{col}.csv", encoding="utf-8-sig")

err = pred[~pred.correct]
print("\n== 오답 Leaf 쌍 (정답 -> 예측) 상위 ==")
pairs = err.groupby(["true_leaf", "pred_leaf"]).size().sort_values(ascending=False)
print(pairs.head(12).to_string())
print("상위 분류까지 틀린 오답:",
      int((err.pred_leaf.map(df.drop_duplicates("true_leaf").set_index("true_leaf").parent_category)
           != err.parent_category).sum()), "/", len(err))

cols = ["listing_id", "title", "detail_text", "true_leaf", "pred_leaf", "top1_score",
        "expression_type", "evidence_level", "template_family", "referral_rank"]
missed = err[~err.referred_at_20].sort_values("top1_score", ascending=False)
caught = err[err.referred_at_20].sort_values("top1_score")
print(f"\n== 20% 전달로 놓친 오답 {len(missed)}건 (점수 높은 순) ==")
print(missed[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print(f"\n== 20% 전달로 포착한 오답 {len(caught)}건 (점수 낮은 순, 앞 10건) ==")
print(caught[cols].head(10).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
print("\n== 오답 유형별 20% 전달 포착 ==")
has_clue = np.where(err.evidence_level == "단서 없음", "식별 단서 없음", "식별 단서 있음")
by_clue = err.groupby(has_clue).agg(전체오답=("correct", "size"), 포착=("referred_at_20", "sum"))
by_clue.loc["전체"] = by_clue.sum()
by_clue["놓침"] = by_clue.전체오답 - by_clue.포착
by_clue["유형 내 포착률"] = by_clue.포착 / by_clue.전체오답
print(by_clue.to_string(float_format=lambda x: f"{x:.1%}"))
by_clue.to_csv(OUT / "errors_by_clue.csv", encoding="utf-8-sig")
pd.concat([caught.assign(구분="포착한 오답"), missed.assign(구분="놓친 오답")])[["구분"] + cols] \
    .to_csv(OUT / "error_cases.csv", index=False, encoding="utf-8-sig")

# ---------- 6) 보조 실험: 상품명만 vs 상품명+상세 ----------
pred_t = predict("text_title")
pol_t = policy_table(pred_t)
cmp_ = pd.DataFrame({
    "입력": ["상품명만", "상품명+상세"],
    "정확도": [pred_t.correct.mean(), pred.correct.mean()],
    "오답 수": [int((~pred_t.correct).sum()), E],
    "20% 전달 포착 오답": [pol_t.loc[2, "포착 오답 W"], pol.loc[2, "포착 오답 W"]],
    "20% 전달 포착률": [pol_t.loc[2, "낮은 점수 포착률"], pol.loc[2, "낮은 점수 포착률"]],
})
print("\n== 보조 실험: 입력 비교 (같은 설정, 같은 평가 상품) ==")
print(cmp_.to_string(index=False, float_format=lambda x: f"{x:.1%}"))
by_t = pred_t.groupby("expression_type").correct.mean().rename("상품명만")
by_f = pred.groupby("expression_type").correct.mean().rename("상품명+상세")
by_n = pred.groupby("expression_type").size().rename("건수")
cmp_type = pd.concat([by_n, by_t, by_f], axis=1)
print(cmp_type.to_string(float_format=lambda x: f"{x:.1%}"))
cmp_.to_csv(OUT / "input_comparison.csv", index=False, encoding="utf-8-sig")
cmp_type.to_csv(OUT / "input_comparison_by_type.csv", encoding="utf-8-sig")

# ---------- 7) 그래프 1장 ----------
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
INK, INK2, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
x = np.arange(N + 1) / N * 100
y = np.concatenate([[0], np.cumsum(wrong)]) / E * 100
fig, ax = plt.subplots(figsize=(8, 5.4), dpi=200)
ax.plot([0, 100], [0, 100], color="#9c9c9c", lw=1.5, ls=(0, (4, 3)), label="무작위 전달 (기댓값)")
ax.plot(x, y, color=BLUE, lw=2, label="낮은 점수 우선 전달")
for rate in [0.10, 0.20, 0.30]:
    Mr = n_to_send(rate, N)
    Wr = int(wrong[:Mr].sum())
    ax.plot(Mr / N * 100, Wr / E * 100, "o", ms=8, color=BLUE, mec="white", mew=2, zorder=3)
    if rate != MAIN_RATE:
        ax.annotate(f"{Wr / E:.0%}", (Mr / N * 100, Wr / E * 100), xytext=(9, -11),
                    textcoords="offset points", ha="left", color=INK2, fontsize=9)
W = int(wrong[:M].sum())
ax.plot([M / N * 100] * 2, [M / N * 100, W / E * 100], color=INK2, lw=1, ls=":")
ax.annotate(f"전달 비율 20%: 상품 {M}건 전달\n전체 오답 {E}건 중 {W}건 포착 ({W / E:.0%})\n무작위 기대 {M / N * E:.1f}건 ({M / N:.0%})",
            (M / N * 100, W / E * 100), xytext=(37, 81),
            textcoords="data", color=INK, fontsize=10, va="center",
            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xlim(0, 100); ax.set_ylim(0, 103)
ax.set_xticks(range(0, 101, 10)); ax.set_yticks(range(0, 101, 20))
ax.set_xlabel("전달 비율: 평가 상품 중 다음 단계로 보낸 비율 (%)", color=INK2)
ax.set_ylabel("오답 포착률: 전체 텍스트 오답 중 전달된 비율 (%)", color=INK2)
ax.set_title(f"낮은 점수 우선 전달과 무작위 전달의 오답 포착률\n합성 평가 상품 {N}건, 텍스트 정확도 {(N - E) / N:.1%}",
             loc="left", color=INK, fontsize=12)
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#cccccc")
ax.tick_params(colors=INK2, length=0)
ax.legend(loc="lower right", frameon=False, labelcolor=INK2)
fig.tight_layout()
fig.savefig(OUT / "capture_curve.png")
print("\n그래프 저장:", OUT / "capture_curve.png")
