# -*- coding: utf-8 -*-
"""전달 대상 선택 규칙. 03과 04가 같은 함수를 쓴다.

- 순위: 점수가 낮은 순. 점수가 정확히 같으면 '고정 시드 + listing_id'의 SHA-256 해시 순, 해시까지 같으면 listing_id 순
- 건수: 비율과 표의 행 수로 계산 (n_to_send)
선택에는 점수와 ID 두 열만 쓴다. 정답, 정오, 단서 수준은 읽지 않는다.
"""
import hashlib
import math

# 동점 처리용 고정 시드. listing_id는 Leaf별 생성 순서를 따르므로, ID 순으로 동점을 풀면
# 경계에서 앞 번호 Leaf가 먼저 선택된다. 해시 순서는 Leaf와 무관하다.
TIE_SEED = 20261128


def tie_key(listing_id, seed=TIE_SEED):
    """동점 처리 키. 내장 hash()는 실행마다 달라질 수 있어 SHA-256을 쓴다."""
    return hashlib.sha256(f"{seed}:{listing_id}".encode("utf-8")).hexdigest()


def rank_for_sending(table, score_col="top1_score", id_col="listing_id", seed=TIE_SEED):
    """전달 순위대로 정렬한 표를 돌려준다. 행 단위로 정렬하므로 다른 열의 대응은 그대로 유지된다.

    정렬 기준: 1) score_col 오름차순, 2) 점수가 정확히 같으면 tie_key(ID) 오름차순, 3) 해시까지 같으면 ID 오름차순.
    점수는 원래 값을 그대로 비교한다. 반올림해서 동점을 만들지 않는다.
    입력 행 순서에 따라 결과가 달라지지 않도록 ID 중복과 빈 점수는 허용하지 않는다.
    """
    if table[id_col].duplicated().any():
        raise ValueError("ID가 중복되어 동점 순서를 정할 수 없습니다.")
    if table[score_col].isna().any():
        raise ValueError("점수가 비어 있는 행이 있습니다.")
    keyed = table.reset_index(drop=True)
    keyed["_tie_key"] = keyed[id_col].map(lambda i: tie_key(i, seed))
    # 위치로 재배열한다. 입력 표의 인덱스에 같은 값이 있어도 행이 늘거나 섞이지 않는다.
    position = keyed.sort_values([score_col, "_tie_key", id_col], kind="mergesort").index
    return table.iloc[position].reset_index(drop=True)


def select_to_send(table, m, score_col="top1_score", id_col="listing_id", seed=TIE_SEED):
    """전달할 m건의 ID를 순위대로 돌려준다."""
    if not 0 <= m <= len(table):
        raise ValueError(f"전달 건수가 표의 행 수를 벗어납니다: {m} / {len(table)}")
    return rank_for_sending(table, score_col, id_col, seed)[id_col].head(m).to_list()

# 사전 고정 규칙: 전달 비율은 '목표 비율'이며, 건수는 반올림한다 (288건의 20% = 57.6 -> 58건, 실제 20.14%).
# 운영에서 비율이 넘으면 안 되는 상한이라면 COUNT_RULE을 "floor"로,
# 건수 한도가 따로 있다면 COUNT_CAP에 그 건수를 넣는다.
COUNT_RULE = "round"   # "round": 목표 비율에 가장 가까운 건수 / "floor": 비율을 절대 넘지 않는 건수
COUNT_CAP = None       # 전달 건수 한도. 없으면 None


def n_to_send(rate, n, rule=COUNT_RULE, cap=COUNT_CAP):
    """상품 n건 중 비율 rate에 해당하는 전달 건수.

    n은 반드시 지금 순위를 매기는 표의 행 수여야 한다 (전체 평가셋 크기를 고정해 쓰지 않는다).
    """
    if not 0 <= rate <= 1:
        raise ValueError(f"전달 비율은 0과 1 사이여야 합니다: {rate}")
    if n < 0:
        raise ValueError(f"상품 수는 0 이상이어야 합니다: {n}")
    x = rate * n
    if rule == "round":
        m = math.floor(x + 0.5)          # 0.5는 올림 (파이썬 round의 짝수 반올림을 쓰지 않는다)
    elif rule == "floor":
        m = math.floor(x + 1e-9)         # 0.2 * 290 = 58.00000000000001 같은 부동소수 오차 보정
    else:
        raise ValueError(f"알 수 없는 규칙: {rule}")
    if cap is not None:
        m = min(m, cap)
    return int(min(m, n))
