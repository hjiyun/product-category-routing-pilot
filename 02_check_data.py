# -*- coding: utf-8 -*-
"""생성 직후 점검.

1) 필수 조건 검증: 하나라도 어기면 목록을 출력하고 종료 코드 1로 중단한다.
2) 참고 출력: 표현 유형 분포, 입력 문자열 표본, 라벨 표본 (사람이 읽고 판단).
"""
import importlib.util
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).parent
# 인자로 다른 CSV 경로를 주면 그 파일을 검증한다 (기본: data/listings.csv)
df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else BASE / "data" / "listings.csv")
pd.set_option("display.width", 200, "display.max_colwidth", 80, "display.unicode.east_asian_width", True)

spec = importlib.util.spec_from_file_location("gen", BASE / "01_generate_data.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)

N_LEAF = len(gen.LEAVES)
N_GROUP = N_LEAF * gen.GROUPS_PER_LEAF
N_LISTING = N_GROUP * 4
SPLIT_GROUPS = dict(gen.SPLIT_COUNTS)  # Leaf당 기본 상품 수

failures = []


def check(name, ok, detail=""):
    """필수 조건 하나를 확인하고 결과를 한 줄로 출력한다."""
    print(f"  [{'통과' if ok else '실패'}] {name}" + (f" ({detail})" if detail else ""))
    if not ok:
        failures.append(f"{name} ({detail})" if detail else name)


text = df.title.fillna("") + " [SEP] " + df.detail_text.fillna("")
key = df.title.fillna("") + "\t" + df.detail_text.fillna("")
per_group = df.groupby("product_group_id")
models = sorted((m for ms in gen.PARENTS.values() for m in ms), key=len, reverse=True)
df["model"] = df.title.fillna("").map(lambda t: next((m for m in models if m in t), None))

print("== 필수 조건 검증 ==")

# 규모
check("판매글 수", len(df) == N_LISTING, f"{len(df)}건, 기대 {N_LISTING}건")
check("기본 상품 수", df.product_group_id.nunique() == N_GROUP,
      f"{df.product_group_id.nunique()}개, 기대 {N_GROUP}개")
check("Leaf 수", df.true_leaf.nunique() == N_LEAF, f"{df.true_leaf.nunique()}개, 기대 {N_LEAF}개")
check("listing_id 중복 없음", df.listing_id.is_unique)
check("기본 상품마다 판매글 4개", bool((per_group.size() == 4).all()),
      f"4개가 아닌 상품군 {int((per_group.size() != 4).sum())}개")

# 빈 값
required = ["listing_id", "product_group_id", "parent_category", "true_leaf", "title",
            "detail_text", "expression_type", "evidence_level", "template_family", "split"]
n_empty = int(df[required].isna().sum().sum() + (df[required].astype(str).apply(lambda s: s.str.strip() == "")).sum().sum())
check("빈 값 없음", n_empty == 0, f"빈 칸 {n_empty}개")

# 라벨 일관성
check("알려진 Leaf만 사용", set(df.true_leaf) <= set(gen.LEAVES),
      f"정의에 없는 Leaf {sorted(set(df.true_leaf) - set(gen.LEAVES))}")
bad_parent = int((df.true_leaf.map(lambda l: gen.LEAVES.get(l, {}).get("parent")) != df.parent_category).sum())
check("Leaf와 상위 카테고리 일치", bad_parent == 0, f"불일치 {bad_parent}건")
multi_leaf = int((per_group.true_leaf.nunique() > 1).sum())
check("상품군 안에서 정답 Leaf 동일", multi_leaf == 0, f"Leaf가 둘 이상인 상품군 {multi_leaf}개")

# 분할
check("분할 값은 train/dev/test", set(df.split) == set(SPLIT_GROUPS), f"{sorted(set(df.split))}")
leak = int((per_group.split.nunique() > 1).sum())
check("상품군 누수 없음", leak == 0, f"둘 이상의 분할에 걸친 상품군 {leak}개")
groups_per = df.groupby(["true_leaf", "split"]).product_group_id.nunique().unstack(fill_value=0)
wrong_split = int(sum((groups_per.get(s, 0) != n).sum() for s, n in SPLIT_GROUPS.items()))
check("Leaf마다 분할별 기본 상품 수 일치", wrong_split == 0,
      f"기대 {SPLIT_GROUPS}, 어긋난 칸 {wrong_split}개")

# 문구 복제
dup_all = int(key.duplicated().sum())
check("제목과 상세가 모두 같은 판매글 없음", dup_all == 0, f"중복 {dup_all}건")
cross = {(a, b): len(set(key[df.split == a]) & set(key[df.split == b]))
         for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]}
check("분할 사이 제목과 상세 완전 일치 없음", sum(cross.values()) == 0,
      ", ".join(f"{a}-{b} {n}건" for (a, b), n in cross.items()))

# 쉬운 단서 편중
no_model = int(df.model.isna().sum())
check("모든 제목에 모델명 포함", no_model == 0, f"모델명 없는 판매글 {no_model}건")
leaf_per_model = df.groupby("model").true_leaf.nunique()
check("모델명 하나로 Leaf가 결정되지 않음", bool((leaf_per_model == 4).all()),
      f"모델명별 등장 Leaf 수 최소 {leaf_per_model.min()}, 최대 {leaf_per_model.max()}, 기대 4")

# 표현 유형
type_tab = pd.crosstab(df.true_leaf, df.expression_type)
expected_mix = pd.Series(gen.TYPE_MIX)
mix_ok = set(type_tab.columns) == set(expected_mix.index) and bool((type_tab[expected_mix.index] == expected_mix).all().all())
check("Leaf마다 표현 유형 구성 동일", mix_ok, f"기대 {gen.TYPE_MIX}")

# 평가 전용 문구
heldout_outside = int(((df.template_family == "평가 전용 문구") & (df.split != "test")).sum())
check("평가 전용 문구는 평가셋에만", heldout_outside == 0, f"학습이나 개발에 들어간 건수 {heldout_outside}")
heldout_details = {v["heldout"][1] for v in gen.LEAVES.values()}
leaked_detail = int(df[df.split != "test"].detail_text.isin(heldout_details).sum())
check("평가 전용 상세 문장이 학습과 개발에 없음", leaked_detail == 0, f"{leaked_detail}건")

# 입력 누수
leak_pat = r"P\d{4}|G\d{3}|\b(?:train|dev|test)\b"
n_meta = int(text.str.contains(leak_pat, regex=True).sum())
check("입력에 ID나 분할 표기 없음", n_meta == 0, f"{n_meta}건")

if failures:
    print(f"\n검증 실패 {len(failures)}건. 이 데이터로 학습을 진행하면 안 됩니다.")
    for f in failures:
        print("  -", f)
    sys.exit(1)
print("\n필수 조건을 모두 통과했습니다.")

# ---------- 참고 출력 (사람이 읽고 판단) ----------
print("\n== 규모 ==")
print(df.groupby("split").agg(판매글=("listing_id", "size"), 기본상품=("product_group_id", "nunique")))

tr_d, te_d = set(df.detail_text[df.split == "train"]), df.detail_text[df.split == "test"]
print(f"\n평가 상세 중 학습에 같은 문장이 있는 비율: {te_d.isin(tr_d).mean():.1%} (문구 사전을 공유하므로 예상된 값)")

print("\n== 분할 × 표현 유형 ==")
print(pd.crosstab(df.split, df.expression_type))
print("\n== 평가셋 문구 계열 ==")
print(df[df.split == "test"].template_family.value_counts())

print("\n== 모델에 실제로 전달되는 문자열 표본 ==")
for s in text.sample(6, random_state=0):
    print("  ", s)

print("\n== 라벨 표본 (Leaf별 3건, 판매 대상과 정답이 맞는지 직접 읽고 확인) ==")
for leaf, g in df.groupby("true_leaf", sort=False):
    print(f"[{leaf}]")
    for _, r in g.sample(3, random_state=1).iterrows():
        print(f"   ({r.expression_type}) {r.title} | {r.detail_text}")
