# -*- coding: utf-8 -*-
"""전달 대상 선택 과정 검증. 하나라도 어기면 종료 코드 1로 중단한다.

03_train_evaluate.py가 저장한 outputs/test_predictions.csv를 03의 코드와 독립된 경로로 다시 계산해 대조한다.
"""
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from selection import COUNT_CAP, COUNT_RULE, TIE_SEED, n_to_send, rank_for_sending, select_to_send, tie_key

BASE = Path(__file__).parent
saved = pd.read_csv(BASE / "outputs" / "test_predictions.csv")
listings = pd.read_csv(BASE / "data" / "listings.csv")
settings = pd.read_csv(BASE / "outputs" / "dev_settings.csv")
RATES = [0.10, 0.20, 0.30]
N = len(saved)
failures = []


def check(name, ok, detail=""):
    print(f"  [{'통과' if ok else '실패'}] {name}" + (f" ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


M = n_to_send(0.20, N)


def _expected_order(t, seed=TIE_SEED):
    """명시한 규칙을 selection.py와 따로 구현한 것: 점수, SHA-256(시드:ID), ID 순."""
    rows = [(float(sc), hashlib.sha256(f"{seed}:{i}".encode("utf-8")).hexdigest(), i)
            for i, sc in zip(t.listing_id, t.top1_score)]
    return [i for _, _, i in sorted(rows)]


def _raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False

# ---------- 1) 선택에 정답 정보가 쓰이지 않는가 ----------
print("== 1) 전달 대상 선택에 쓰이는 정보 ==")
# listing_id와 top1_score 두 열만 가지고 순위를 다시 만든다. 정답 관련 열은 읽지 않는다.
two = saved[["listing_id", "top1_score"]].sample(frac=1, random_state=7)  # 행 순서도 섞는다
rerank = _expected_order(two)
saved_order = saved.sort_values("referral_rank").listing_id.to_list()
check("점수와 ID 두 열만으로 같은 전달 순위가 재현됨", rerank == saved_order)
check("전달 순위가 1부터 N까지 빠짐없이 한 번씩", sorted(saved.referral_rank) == list(range(1, N + 1)))
check("순위가 높아질수록 점수가 내려가지 않음",
      bool(saved.sort_values("referral_rank").top1_score.is_monotonic_increasing))
check(f"20% 전달 표시가 순위 {M}위 이내와 일치",
      bool((saved.referred_at_20 == (saved.referral_rank <= M)).all()), f"{int(saved.referred_at_20.sum())}건")
# 정답 라벨을 무작위로 섞어도 선택이 그대로인지: 섞은 라벨로 정오를 다시 매겨도 선택 집합은 위 재현 결과와 같다.
rng = np.random.default_rng(0)
shuffled = saved.assign(true_leaf=rng.permutation(saved.true_leaf.to_numpy()))
shuffled["correct"] = shuffled.pred_leaf == shuffled.true_leaf
sel_shuffled = set(_expected_order(shuffled)[:M])
check(f"정답 라벨을 섞어도 선택되는 {M}건이 같음", sel_shuffled == set(saved_order[:M]))

# ---------- 2) 순위와 정답 여부의 행 정렬 ----------
print("\n== 2) 순위와 정답 여부가 같은 상품을 가리키는가 ==")
# 모델을 다시 학습해 평가 상품을 원래 파일 순서로 예측하고, listing_id로 맞춰 저장본과 대조한다.
best = settings.loc[settings.dev_accuracy.idxmax()]
ngram = tuple(int(x) for x in best.ngram.strip("()").split(","))
tr, te = listings[listings.split == "train"], listings[listings.split == "test"]
model = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=ngram, sublinear_tf=True),
                      LogisticRegression(C=float(best.C), max_iter=2000, random_state=0))
model.fit(tr.title + " [SEP] " + tr.detail_text, tr.true_leaf)
proba = model.predict_proba(te.title + " [SEP] " + te.detail_text)
fresh = pd.DataFrame({"listing_id": te.listing_id.to_numpy(),
                      "true_leaf_src": te.true_leaf.to_numpy(),
                      "title_src": te.title.to_numpy(),
                      "pred_fresh": model.classes_[proba.argmax(axis=1)],
                      "score_fresh": proba.max(axis=1)})
m = saved.merge(fresh, on="listing_id", how="outer", validate="one_to_one", indicator=True)
check("저장본의 상품이 평가셋과 일대일 대응", bool((m._merge == "both").all()) and len(m) == len(te), f"{len(m)}건")
check("정답 Leaf가 원본 데이터와 일치", bool((m.true_leaf == m.true_leaf_src).all()))
check("제목이 원본 데이터와 일치", bool((m.title == m.title_src).all()))
check("예측 Leaf가 다시 계산한 값과 일치", bool((m.pred_leaf == m.pred_fresh).all()))
check("1위 점수가 다시 계산한 값과 일치", bool(np.allclose(m.top1_score, m.score_fresh, atol=1e-9)))
check("정오 표시가 예측과 정답의 비교 결과와 일치",
      bool((m.correct == (m.pred_fresh == m.true_leaf_src)).all()))
E = int((m.pred_fresh != m.true_leaf_src).sum())
W = int(((m.pred_fresh != m.true_leaf_src) & (m.referral_rank <= M)).sum())
policy = pd.read_csv(BASE / "outputs" / "policy_comparison.csv")
row20 = policy[policy["목표 전달 비율"] == "20%"].iloc[0]
check("다시 센 오답 수와 포착 수가 정책 비교표와 일치",
      E == row20["포착 오답 W"] + row20["남은 오답 수"] and W == row20["포착 오답 W"] and M == row20["전달 건수 M"],
      f"전체 오답 {E}, 20% 전달 포착 {W}, 전달 {M}건")

# ---------- 3) 무작위 선택 ----------
print("\n== 3) 무작위 전달이 같은 건수를 중복 없이 뽑는가 ==")
wrong = (~saved.sort_values("referral_rank").correct).to_numpy()
rng = np.random.default_rng(0)  # 03과 같은 시드, 같은 호출
draws = [rng.choice(N, M, replace=False) for _ in range(2000)]
check(f"2,000회 모두 정확히 {M}건", all(len(d) == M for d in draws))
check("2,000회 모두 한 회 안에 중복 없음", all(len(np.unique(d)) == M for d in draws))
check("뽑힌 위치가 모두 0 이상 N 미만", all(d.min() >= 0 and d.max() < N for d in draws))
caught = np.array([wrong[d].sum() for d in draws])
exact_mean = E * M / N
se = caught.std(ddof=1) / math.sqrt(len(caught))
check("시뮬레이션 평균이 이론 기댓값 E×M/N과 일치(표준오차 3배 이내)",
      abs(caught.mean() - exact_mean) < 3 * se, f"평균 {caught.mean():.2f}건, 이론값 {exact_mean:.3f}건")
freq = np.bincount(np.concatenate(draws), minlength=N) / len(draws)
print(f"  [참고] 상품별로 뽑힌 비율: 최소 {freq.min():.3f}, 최대 {freq.max():.3f}, 기대 {M / N:.3f}")

# ---------- 4) 동점 처리 ----------
print("\n== 4) 실제 평가 결과에서 동점 처리가 선택을 바꾸는가 ==")
s = saved.sort_values("referral_rank").reset_index(drop=True)
n_tied = int(s.top1_score.duplicated(keep=False).sum())
min_gap = float(np.diff(s.top1_score).min())
print(f"  [참고] 점수가 같은 상품: {n_tied}건, 인접 순위 간 최소 점수 차: {min_gap:.2e}")
for rate in RATES:
    k = n_to_send(rate, N)
    gap = s.top1_score[k] - s.top1_score[k - 1]
    check(f"{rate:.0%} 경계({k}위와 {k + 1}위)에 동점 없음", gap > 0, f"점수 차 {gap:.5f}")
    by_id = set(saved.sort_values(["top1_score", "listing_id"]).listing_id.head(k))
    by_id_desc = set(saved.sort_values(["top1_score", "listing_id"], ascending=[True, False]).listing_id.head(k))
    check(f"{rate:.0%}: 동점을 ID 순이나 ID 역순으로 풀어도 같은 상품이 선택됨",
          by_id == by_id_desc == set(s.listing_id[:k]))
print("  [참고] 동점이 없으므로 이전 규칙(ID 순)으로 계산한 결과와 현재 규칙(해시 순)의 결과가 같다.")

# ---------- 5) 전달 건수 규칙 ----------
print("\n== 5) 전달 건수 계산 규칙 ==")
print(f"  [참고] 현재 규칙: {COUNT_RULE}, 건수 한도: {COUNT_CAP}")
check("반올림 규칙: 288건의 20%는 58건", n_to_send(0.20, 288, "round", None) == 58)
check("상한 규칙: 288건의 20%는 57건 (20%를 넘지 않음)", n_to_send(0.20, 288, "floor", None) == 57)
check("상한 규칙은 어떤 크기에서도 비율을 넘지 않음",
      all(n_to_send(r, n, "floor", None) <= r * n + 1e-9 for n in range(0, 600) for r in (0.1, 0.2, 0.3)))
check("상한 규칙: 비율이 정확히 떨어지면 그 건수 그대로 (290건의 20%는 58건)",
      n_to_send(0.20, 290, "floor", None) == 58)
check("건수 한도가 있으면 비율 계산 결과와 한도 중 작은 값", n_to_send(0.20, 288, "round", 50) == 50
      and n_to_send(0.20, 288, "round", 100) == 58)
check("0%는 0건, 100%는 전체", n_to_send(0, 288, "round", None) == 0 and n_to_send(1, 288, "round", None) == 288)
check("전달 건수는 받은 표의 크기로 계산 (96건의 20%는 19건, 10건의 20%는 2건)",
      n_to_send(0.20, 96, "round", None) == 19 and n_to_send(0.20, 10, "round", None) == 2)
check("저장된 20% 전달 건수가 현재 규칙과 일치", int(saved.referred_at_20.sum()) == n_to_send(0.20, N))
# 규칙에 따라 주 분석 수치가 얼마나 달라지는지
for rule in ("round", "floor"):
    k = n_to_send(0.20, N, rule, None)
    w = int(wrong[:k].sum())
    print(f"  [참고] {rule}: {k}건 전달({k / N:.2%}), 오답 {E}건 중 {w}건 포착({w / E:.1%})")

# ---------- 6) 선택 규칙 단위 테스트 (작은 표) ----------
print("\n== 6) 선택 규칙 단위 테스트 ==")
LEAF_OF = {"A": "앞 번호 Leaf", "B": "뒤 번호 Leaf"}


def small(rows):
    """(id, 점수, Leaf 기호, 정오) 목록으로 작은 표를 만든다."""
    t = pd.DataFrame(rows, columns=["listing_id", "top1_score", "leaf_key", "correct"])
    t["true_leaf"] = t.leaf_key.map(LEAF_OF)
    t["pred_leaf"] = np.where(t.correct, t.true_leaf, "다른 Leaf")
    t["evidence_level"] = np.where(t.correct, "제목과 상세 모두", "단서 없음")
    return t


# (가) 점수가 뒤섞인 표: 낮은 점수부터, 정확히 M건, 중복 없이
mixed = small([("P0001", 0.91, "A", True), ("P0002", 0.15, "A", False), ("P0003", 0.62, "A", True),
               ("P0004", 0.08, "A", True), ("P0005", 0.77, "B", True), ("P0006", 0.33, "B", False),
               ("P0007", 0.99, "B", True), ("P0008", 0.21, "B", False), ("P0009", 0.54, "B", True),
               ("P0010", 0.40, "B", True)])
sel = select_to_send(mixed, 4)
check("뒤섞인 표: 점수가 가장 낮은 4건을 낮은 순서로 선택", sel == ["P0004", "P0002", "P0008", "P0006"], f"{sel}")
check("뒤섞인 표: 모든 M에서 정확히 M건, 중복 없음",
      all(len(select_to_send(mixed, k)) == k == len(set(select_to_send(mixed, k))) for k in range(len(mixed) + 1)))
check("뒤섞인 표: 선택된 상품의 최고 점수가 남은 상품의 최저 점수 이하",
      all(mixed.set_index("listing_id").top1_score[select_to_send(mixed, k)].max()
          <= mixed[~mixed.listing_id.isin(select_to_send(mixed, k))].top1_score.min() for k in range(1, len(mixed))))
check("M이 표의 행 수를 넘으면 오류", _raises(lambda: select_to_send(mixed, len(mixed) + 1)))

# (나) 정렬 후에도 각 행의 점수, 예측, 정답이 같은 상품에 붙어 있는가
ranked = rank_for_sending(mixed)
cols = ["top1_score", "pred_leaf", "true_leaf", "correct", "evidence_level"]
same = ranked.set_index("listing_id")[cols].sort_index().equals(mixed.set_index("listing_id")[cols].sort_index())
check("정렬 후에도 상품별 점수, 예측, 정답, 정오가 입력과 동일", same and len(ranked) == len(mixed))

# (다) 정답 관련 열은 선택 조건이 아니다
flipped = mixed.assign(correct=~mixed.correct, true_leaf=mixed.true_leaf[::-1].to_numpy(),
                       evidence_level=mixed.evidence_level[::-1].to_numpy())
bare = mixed[["listing_id", "top1_score"]]
check("정오, 정답 Leaf, 단서 수준을 뒤집어도 선택이 같음", select_to_send(flipped, 4) == sel)
check("정답 관련 열이 아예 없어도 선택이 같음", select_to_send(bare, 4) == sel)

TIED_EXPECTED = ["P0001", "P0002", "P0011"]  # 시드 20261128에서 한 번 계산해 고정한 값
# (라) 경계에서 동점인 표: 0.10 한 건 뒤에 0.30이 여섯 건. 3건을 전달하면 동점 중 2건만 들어간다.
tied = small([("P0011", 0.30, "B", False), ("P0003", 0.30, "A", True), ("P0012", 0.30, "B", False),
              ("P0001", 0.10, "A", True), ("P0002", 0.30, "A", True), ("P0013", 0.30, "B", False),
              ("P0004", 0.30, "A", True), ("P0014", 0.85, "B", True)])
sel_t = select_to_send(tied, 3)
check("경계 동점: 명시한 규칙(점수, 해시, ID 순)을 따로 구현한 결과와 같음", sel_t == _expected_order(tied)[:3], f"{sel_t}")
check("경계 동점: 고정된 기대값과 같음 (실행마다 달라지지 않음)", sel_t == TIED_EXPECTED, f"기대 {TIED_EXPECTED}")
check("경계 동점: 점수가 더 낮은 상품이 항상 먼저", sel_t[0] == "P0001")
full_t = rank_for_sending(tied).listing_id.to_list()
check("경계 동점: 동점 구간 밖의 순서는 시드를 바꿔도 같음",
      all(rank_for_sending(tied, seed=sd).listing_id.to_list()[0] == full_t[0]
          and rank_for_sending(tied, seed=sd).listing_id.to_list()[-1] == full_t[-1] for sd in range(20)))
check("경계 동점: 시드를 바꾸면 동점 구간의 순서가 달라질 수 있음 (ID 순으로 고정되어 있지 않음)",
      len({tuple(rank_for_sending(tied, seed=sd).listing_id.to_list()[1:7]) for sd in range(20)}) > 1)
check("경계 동점: 정확히 3건, 중복 없음", len(sel_t) == 3 == len(set(sel_t)))
check("경계 동점: 동점 여섯 건 전체가 선택되는 구간에서는 ID와 무관하게 같은 집합",
      set(select_to_send(tied, 7)) == set(tied[tied.top1_score <= 0.30].listing_id))
picked_leaf = tied.set_index("listing_id").leaf_key[sel_t[1:]].to_list()
print(f"  [참고] 동점 여섯 건(앞 번호 Leaf 3건, 뒤 번호 Leaf 3건) 중 선택된 2건의 Leaf: {picked_leaf}. "
      "이전 규칙(ID 순)이라면 항상 앞 번호 Leaf 2건(P0002, P0003)이다.")
# 동점이 많은 표에서 해시 순이 앞 번호 Leaf로 쏠리지 않는지: 앞 Leaf 500건, 뒤 Leaf 500건이 모두 동점
big = pd.DataFrame({"listing_id": [f"P{i:04d}" for i in range(1, 1001)], "top1_score": 0.5})
front = sum(int(i[1:]) <= 500 for i in select_to_send(big, 200))
check("동점 1,000건 중 200건 선택: 앞 번호 절반에서 뽑힌 비율이 50% 근처 (40~60%)", 80 <= front <= 120,
      f"앞 번호 {front}건, 뒤 번호 {200 - front}건. ID 순이라면 앞 번호 200건")

# (마) 입력 행 순서를 바꾼 표: 같은 대상이 같은 순서로 선택되어야 한다
rng_p = np.random.default_rng(3)
perm_ok = True
for base in (mixed, tied):
    ref = rank_for_sending(base).listing_id.to_list()
    for _ in range(200):
        shuffled_rows = base.iloc[rng_p.permutation(len(base))].reset_index(drop=True)
        perm_ok &= rank_for_sending(shuffled_rows).listing_id.to_list() == ref
    perm_ok &= rank_for_sending(base.iloc[::-1]).listing_id.to_list() == ref
check("행 순서를 200번 섞고 뒤집어도 전체 순위가 같음 (동점 포함)", bool(perm_ok))

# (바) 규칙을 지킬 수 없는 입력은 거부한다
dup_id = pd.concat([mixed, mixed.iloc[[0]]], ignore_index=True)
check("ID가 중복이면 오류", _raises(lambda: rank_for_sending(dup_id)))
dup_index = mixed.copy()
dup_index.index = [0] * len(dup_index)
check("입력 표의 인덱스가 모두 같아도 행 수와 선택이 그대로",
      len(rank_for_sending(dup_index)) == len(mixed) and select_to_send(dup_index, 4) == sel)
check("점수가 비어 있으면 오류", _raises(lambda: rank_for_sending(mixed.assign(top1_score=[None] + [0.5] * 9))))
check("동점 키가 실행마다 같은 SHA-256 값 (P0001의 앞 16자리가 고정값과 일치)",
      tie_key("P0001") == hashlib.sha256(f"{TIE_SEED}:P0001".encode("utf-8")).hexdigest()
      and tie_key("P0001").startswith("9b889c4e4702ad0d"))
near = pd.DataFrame({"listing_id": ["P0002", "P0001"], "top1_score": [0.3, 0.3 + 1e-12]})
check("점수를 반올림하지 않음: 1e-12 차이도 점수 순으로 처리", select_to_send(near, 1) == ["P0002"])

# (사) 실제 평가 결과가 같은 함수로 재현되는가
check("실제 평가 결과: 저장된 순위가 선택 함수의 결과와 같음",
      rank_for_sending(saved[["listing_id", "top1_score"]].sample(frac=1, random_state=11)).listing_id.to_list() == saved_order)

if failures:
    print(f"\n검증 실패 {len(failures)}건:")
    for f in failures:
        print("  -", f)
    sys.exit(1)
print("\n모든 검증을 통과했습니다.")
