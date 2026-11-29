# -*- coding: utf-8 -*-
"""생성 직후 점검: 상품군 누수, 문구 복제, 쉬운 단서 편중, 입력 누수, 라벨 표본."""
from pathlib import Path
import pandas as pd

BASE = Path(__file__).parent
df = pd.read_csv(BASE / "data" / "listings.csv")
pd.set_option("display.width", 200, "display.max_colwidth", 80, "display.unicode.east_asian_width", True)

print("== 규모 ==")
print("판매글", len(df), "| 기본 상품", df.product_group_id.nunique(), "| Leaf", df.true_leaf.nunique())
print(df.groupby("split").agg(판매글=("listing_id", "size"), 기본상품=("product_group_id", "nunique")))

print("\n== 상품군 누수 ==")
leak = (df.groupby("product_group_id").split.nunique() > 1).sum()
print("둘 이상의 분할에 걸친 product_group_id:", leak)

print("\n== 문구 복제 ==")
key = df.title + "\t" + df.detail_text
print("전체에서 제목·상세가 모두 같은 행:", int(key.duplicated().sum()))
tr, te = set(key[df.split == "train"]), set(key[df.split == "test"])
print("학습-평가 사이 제목·상세 완전 일치:", len(tr & te))
tr_d, te_d = set(df.detail_text[df.split == "train"]), df.detail_text[df.split == "test"]
print(f"평가 상세 중 학습에 같은 문장이 있는 비율: {te_d.isin(tr_d).mean():.1%} (문구 사전을 공유하므로 예상된 값)")

print("\n== 쉬운 단서 편중: 모델명 하나로 Leaf가 결정되는가 ==")
import importlib.util
spec = importlib.util.spec_from_file_location("gen", BASE / "01_generate_data.py")
gen = importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)
models = [m for ms in gen.PARENTS.values() for m in ms]
df["model"] = df.title.map(lambda t: next((m for m in sorted(models, key=len, reverse=True) if m in t), None))
per_model = df.groupby("model").true_leaf.nunique()
print("모델명이 제목에 없는 판매글:", int(df.model.isna().sum()))
print("모델명별 등장 Leaf 수 (최소/최대):", per_model.min(), "/", per_model.max(), "-> 모든 모델명이 상위 분류 내 4개 Leaf에 걸쳐야 함")

print("\n== Leaf × 표현 유형 (판매글 수) ==")
print(pd.crosstab(df.true_leaf, df.expression_type))
print("\n== 분할 × 표현 유형 ==")
print(pd.crosstab(df.split, df.expression_type))
print("\n== 평가셋 문구 계열 ==")
print(df[df.split == "test"].template_family.value_counts())

print("\n== 입력 누수: 모델에 실제로 전달되는 문자열 표본 ==")
text = df.title + " [SEP] " + df.detail_text
for s in text.sample(6, random_state=0):
    print("  ", s)
bad = text.str.contains(r"P\d{4}|G\d{3}|train|dev|test", regex=True).sum()
print("ID·분할 표기가 포함된 입력:", int(bad))

print("\n== 라벨 표본 (Leaf별 3건) ==")
for leaf, g in df.groupby("true_leaf", sort=False):
    print(f"[{leaf}]")
    for _, r in g.sample(3, random_state=1).iterrows():
        print(f"   ({r.expression_type}) {r.title} | {r.detail_text}")
