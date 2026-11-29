# -*- coding: utf-8 -*-
"""합성 상품 1,200건 생성.

순서: 12개 Leaf 정의 -> 기본 상품 300개 설계 -> 상품군 단위 분할 -> 판매글 4개씩 생성.
정답 Leaf는 기본 상품을 설계할 때 먼저 정해지고, 문구는 그 뒤에 만들어진다.
"""
import csv
import random
from pathlib import Path

SEED = 20261128
OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

COLORS = ["블랙", "화이트", "네이비", "민트", "핑크", "그레이", "베이지", "라벤더"]

PARENTS = {
    "태블릿 관련 상품": ["라온패드 11", "라온패드 13", "누리탭 S9", "누리탭 A8",
                   "한빛패드 10", "가온탭 12", "다온패드 미니", "새별탭 프로"],
    "텀블러 관련 상품": ["모아컵 600", "모아컵 900", "온담 500", "하루보틀 750",
                   "솔잎컵 350", "든든보틀 1L", "바람컵 470", "이슬보틀 650"],
    "무선 이어폰 관련 상품": ["누리버즈 2", "누리버즈 프로", "라온팟 3", "소리담 X",
                      "한울버즈 라이트", "고요팟 프로", "울림버즈 S", "새소리팟 미니"],
}

# 판매 대상을 알 수 없는 제목 (모든 Leaf 공용)
AMBIGUOUS_TITLES = [
    "{model} 정품 리뉴얼", "{model} {color} 신형 입고", "{model} 2026 신상 {color}",
    "{model} 공식 판매점 특가", "{model} 인기 상품 {color}", "{model} 재입고 {color}",
]
# 판매 대상을 알 수 없는 상세 (모든 Leaf 공용)
GENERIC_DETAILS = [
    "색상과 수량은 옵션에서 선택해 주세요.",
    "주문 후 1~2일 안에 출고됩니다.",
    "단순 변심 반품은 수령 후 7일 이내 가능합니다.",
    "정품 인증 판매점입니다. 문의는 채팅으로 남겨 주세요.",
    "재고 소진 시 조기 품절될 수 있습니다.",
    "상세 규격은 이미지를 참고해 주세요.",
]
PREFIXES = ["", "", "", "[무료배송] ", "[당일출고] ", "(정품) ", "★특가★ "]

# Leaf별 생성 재료.
#  direct  : 품목을 직접 적는 제목
#  compat  : 호환 대상(또는 모델명)을 앞세우고 품목 표현이 약한 제목
#  bundle  : 구성품·증정품을 강조하는 제목 / bundle_d : 그 상세
#  clue    : 판매 대상을 식별할 수 있는 상세 문구
#  heldout : 개발 전에 따로 써 둔 평가 전용 (제목, 상세)
LEAVES = {
    "태블릿 본체": dict(
        parent="태블릿 관련 상품",
        variants=["64GB 와이파이", "128GB 와이파이", "256GB 와이파이", "128GB 셀룰러", "256GB 셀룰러"],
        direct=["{model} {variant} 태블릿", "{model} 태블릿 PC {variant}",
                "{model} {variant} 본체 미개봉", "태블릿 {model} {variant} 새제품"],
        compat=["{model} {variant} 자급제 정품", "{model} {color} {variant} 미개봉"],
        bundle=["{model} 케이스 포함 패키지", "{model} {variant} + 케이스 필름 세트",
                "{model} 풀패키지 (케이스·필름·거치대 증정)"],
        bundle_d=["태블릿 본체와 접이식 덮개를 함께 배송합니다.",
                  "기기 본품에 보호필름과 케이스를 사은품으로 넣어 드립니다.",
                  "본체 구매 시 거치대와 필름을 함께 드리는 구성입니다."],
        clue=["태블릿 본체와 충전기, 케이블이 들어 있습니다.",
              "화면을 켜고 바로 쓸 수 있는 새 기기입니다. 초기 설정만 하면 됩니다.",
              "기기 본품 미개봉 새상품이며 제조사 보증 1년이 적용됩니다.",
              "저장 용량과 통신 방식은 옵션에서 고르세요. 기기 본체를 발송합니다."],
        heldout=("{model} {variant} 새상품 풀박스",
                 "박스를 뜯지 않은 기기이며 전원 어댑터가 같이 들어 있습니다."),
    ),
    "태블릿 케이스": dict(
        parent="태블릿 관련 상품",
        variants=["폴리오", "북커버", "범퍼", "투명 젤리", "키보드 수납형"],
        direct=["{model} {variant} 케이스", "{model} 케이스 {variant} {color}",
                "태블릿 케이스 {model} {variant}"],
        compat=["{model} 전용 {variant}", "{model} 호환 {variant} {color}"],
        bundle=["{model} {variant} 케이스 + 필름 증정", "{model} 케이스 구매 시 강화유리 포함",
                "{model} {variant} 케이스 필름 세트"],
        bundle_d=["케이스 본품에 액정 필름 한 장을 사은품으로 동봉합니다. 기기 별매.",
                  "덮개형 케이스가 본품이고 강화유리는 증정품입니다."],
        clue=["기기는 별매이며 후면 덮개 한 개가 들어 있습니다.",
              "태블릿 뒷면과 모서리를 감싸 충격을 줄여 줍니다.",
              "덮개를 접으면 화면이 꺼지고 열면 켜집니다. 기기 미포함.",
              "본체에 끼워 쓰는 보호 덮개이며 펜 수납 홈이 있습니다."],
        heldout=("{model} 스마트 커버 {color}",
                 "앞뒤를 덮는 형태이고 세워서 영상을 볼 수 있습니다. 태블릿은 들어 있지 않습니다."),
    ),
    "태블릿 보호필름": dict(
        parent="태블릿 관련 상품",
        variants=["강화유리", "종이질감", "저반사", "사생활 보호", "블루라이트 차단"],
        direct=["{model} {variant} 필름", "{model} 액정 보호필름 {variant}",
                "태블릿 보호필름 {model} {variant} 2매"],
        compat=["{model} 전용 {variant} 2매", "{model} 호환 {variant} 풀커버"],
        bundle=["{model} {variant} 필름 + 부착 키트 포함", "{model} 필름 2매 부착틀 클리너 증정"],
        bundle_d=["필름 2매가 본품이며 부착 키트와 클리너는 함께 드립니다.",
                  "화면에 붙이는 시트가 본품이고, 케이스는 포함되지 않습니다."],
        clue=["액정에 부착해 화면 흠집을 막아 줍니다.",
              "전면 유리에 붙이는 제품이며 먼지 제거 스티커가 들어 있습니다.",
              "화면 위에 붙여 쓰며 펜 필기감이 달라집니다. 기기 미포함.",
              "기포 없이 부착되도록 가이드 틀을 함께 드립니다."],
        heldout=("{model} 화면 보호 시트 {variant}",
                 "디스플레이에 밀착시켜 붙이고 지문이 덜 묻습니다."),
    ),
    "태블릿 거치대": dict(
        parent="태블릿 관련 상품",
        variants=["접이식", "자바라", "알루미늄", "침대용 긴 암", "차량용"],
        direct=["{model} {variant} 거치대", "태블릿 거치대 {variant} {model} 호환",
                "{model} 스탠드 {variant} 거치대"],
        compat=["{model} 호환 {variant} 스탠드", "{model} 전용 {variant} 홀더"],
        bundle=["{model} {variant} 거치대 + 미끄럼 방지 패드", "{model} 거치대 케이스 장착 사용 가능 패드 증정"],
        bundle_d=["받침대 본품에 미끄럼 방지 패드를 함께 드립니다.",
                  "케이스를 끼운 상태로도 올려 둘 수 있는 받침대입니다. 케이스 미포함."],
        clue=["책상 위에 세워 사용하며 각도 조절이 됩니다.",
              "기기를 올려 두고 높이와 각도를 맞출 수 있습니다. 태블릿 별매.",
              "집게로 고정한 뒤 원하는 방향으로 돌려 쓰세요.",
              "접어서 가방에 넣을 수 있고 받침에 고무 패드가 붙어 있습니다."],
        heldout=("{model} 받침대 {variant}",
                 "눈높이에 맞춰 기기를 띄워 놓을 수 있습니다."),
    ),
    "텀블러 본체": dict(
        parent="텀블러 관련 상품",
        variants=["스테인리스", "진공 단열", "손잡이형", "빨대형", "대용량"],
        direct=["{model} {variant} 텀블러", "텀블러 {model} {variant} {color}",
                "{model} 보온 보냉 텀블러 {variant}"],
        compat=["{model} {variant} {color} 정품", "{model} {color} 신상 {variant}"],
        bundle=["{model} 텀블러 뚜껑 빨대 포함 세트", "{model} {variant} 텀블러 + 세척솔 증정",
                "{model} 풀세트 (빨대·세척솔 포함)"],
        bundle_d=["컵 본품에 빨대와 세척솔을 사은품으로 넣어 드립니다.",
                  "몸통, 뚜껑, 빨대가 모두 들어 있는 기본 구성입니다."],
        clue=["음료를 담아 마시는 컵 본품이며 보온 보냉이 됩니다.",
              "이중 진공 구조라 얼음이 오래 갑니다. 컵과 뚜껑이 한 세트입니다.",
              "차량 컵홀더에 들어가는 크기의 컵입니다.",
              "용량은 제품명 숫자를 참고하세요. 몸통과 기본 뚜껑이 들어 있습니다."],
        heldout=("{model} 보냉컵 {variant}",
                 "아침에 넣은 얼음이 저녁까지 남는 컵입니다."),
    ),
    "텀블러 교체 뚜껑": dict(
        parent="텀블러 관련 상품",
        variants=["슬라이드", "플립", "빨대 구멍형", "손잡이 일체형", "밀폐형"],
        direct=["{model} 교체 뚜껑 {variant}", "{model} {variant} 뚜껑 단품",
                "텀블러 뚜껑 {model} 호환 {variant}"],
        compat=["{model} 전용 {variant} 리드", "{model} 호환 {variant} 캡 {color}"],
        bundle=["{model} 교체 뚜껑 + 실리콘 패킹 포함", "{model} {variant} 뚜껑 빨대 1개 증정"],
        bundle_d=["뚜껑 본품에 여분 패킹을 함께 드립니다. 컵 별매.",
                  "뚜껑이 본품이고 빨대 한 개는 사은품입니다."],
        clue=["컵 입구에 돌려 끼우는 부품이며 컵은 포함되지 않습니다.",
              "기존 뚜껑을 잃어버렸거나 패킹이 헐거울 때 바꿔 끼우세요.",
              "입구 지름이 맞는 모델에만 닫힙니다. 몸통 별매.",
              "마시는 구멍을 밀어서 여닫는 방식입니다. 컵 본체는 들어 있지 않습니다."],
        heldout=("{model} 뚜껑만 {variant}",
                 "컵 없이 윗부분 마개만 보내 드립니다."),
    ),
    "텀블러 빨대": dict(
        parent="텀블러 관련 상품",
        variants=["스테인리스", "실리콘", "유리", "굽은형", "접이식"],
        direct=["{model} 호환 {variant} 빨대", "텀블러 빨대 {variant} {model} 길이 맞춤",
                "{model} {variant} 빨대 4개입"],
        compat=["{model} 전용 {variant} 스트로우", "{model} 호환 {variant} 4개입 리필"],
        bundle=["{model} {variant} 빨대 4개 + 세척솔 증정", "{model} 빨대 세트 전용솔 포함"],
        bundle_d=["빨대 4개가 본품이고 가느다란 솔 하나를 함께 드립니다.",
                  "빨대가 본품이며 안쪽을 닦는 솔은 사은품입니다. 컵 별매."],
        clue=["뚜껑 구멍에 꽂아 음료를 빨아 마시는 용도입니다.",
              "길이는 컵 높이에 맞춰 재단되어 있습니다. 컵과 뚜껑은 별매.",
              "입에 닿는 끝부분이 둥글게 마감되어 있습니다.",
              "뚜껑 구멍 지름에 맞는 굵기로 여러 개가 들어 있습니다."],
        heldout=("{model} 스트로우 {variant} 리필",
                 "구멍에 끼워 쓰는 대롱이며 여분으로 여러 개 들어 있습니다."),
    ),
    "텀블러 세척솔": dict(
        parent="텀블러 관련 상품",
        variants=["긴 손잡이", "스펀지", "실리콘", "빨대용 가는", "3종 세트"],
        direct=["{model} 세척솔 {variant}", "텀블러 세척솔 {variant} {model} 깊이 맞춤",
                "{model} 전용 {variant} 솔"],
        compat=["{model} 호환 {variant} 브러시", "{model} 전용 {variant} 클리너"],
        bundle=["{model} 세척솔 3종 (빨대솔·뚜껑솔 포함)", "{model} {variant} 세척솔 + 걸이 증정"],
        bundle_d=["큰 솔이 본품이고 빨대와 뚜껑 틈을 닦는 작은 솔을 함께 드립니다.",
                  "솔 본품에 벽걸이 고리를 함께 드립니다. 컵 별매."],
        clue=["컵 바닥까지 닿아 안쪽 물때를 닦아 냅니다.",
              "뚜껑 틈과 빨대 안쪽을 문질러 씻는 도구입니다.",
              "설거지할 때 손이 들어가지 않는 깊은 컵에 쓰세요.",
              "사용 후 걸어서 말릴 수 있고 솔 부분은 교체할 수 있습니다."],
        heldout=("{model} 청소 브러시 {variant}",
                 "좁은 입구로 넣어 안쪽 벽을 문지르는 도구입니다."),
    ),
    "무선 이어폰 본체": dict(
        parent="무선 이어폰 관련 상품",
        variants=["노이즈 캔슬링", "오픈형", "커널형", "스포츠", "게이밍 저지연"],
        direct=["{model} {variant} 무선 이어폰", "무선 이어폰 {model} {variant} {color}",
                "{model} 블루투스 이어폰 {variant}"],
        compat=["{model} {variant} {color} 정품", "{model} {color} 미개봉 {variant}"],
        bundle=["{model} 충전 케이스 포함 풀구성", "{model} 무선 이어폰 + 보호 커버 증정",
                "{model} 이어팁 3쌍 케이스 커버 포함 세트"],
        bundle_d=["이어버드 본품에 실리콘 커버를 사은품으로 드립니다.",
                  "좌우 유닛, 충전함, 여분 팁이 모두 든 기본 구성입니다."],
        clue=["좌우 이어버드와 충전 케이스, 케이블이 들어 있습니다.",
              "귀에 꽂고 휴대폰과 블루투스로 연결해 음악을 듣습니다.",
              "한 번 충전으로 6시간 재생되며 통화 마이크가 내장되어 있습니다.",
              "양쪽 유닛 본품 미개봉 새상품입니다."],
        heldout=("{model} 완전 무선 {variant}",
                 "양쪽 귀에 착용하는 유닛과 보관 충전함이 한 박스에 있습니다."),
    ),
    "이어폰 충전 케이스": dict(
        parent="무선 이어폰 관련 상품",
        variants=["무선 충전", "유선 충전", "C타입", "정품 교체용", "호환 교체용"],
        direct=["{model} 충전 케이스 단품", "{model} 충전 케이스 {variant}",
                "이어폰 충전 케이스 {model} {variant}"],
        compat=["{model} 전용 {variant} 충전독", "{model} 호환 {variant} 충전함"],
        bundle=["{model} 충전 케이스 단품 + 케이블 포함", "{model} 충전 케이스 {variant} 커버 증정"],
        bundle_d=["충전함 본품에 케이블을 함께 드립니다. 이어버드 별매.",
                  "배터리 내장 충전함이 본품이고 겉에 씌우는 커버는 사은품입니다."],
        clue=["이어버드를 넣어 충전하는 교체용 제품입니다.",
              "배터리가 내장되어 유닛을 넣으면 충전됩니다. 이어버드는 포함되지 않습니다.",
              "기존 충전함을 분실했을 때 이것만 구매해 페어링하세요.",
              "뚜껑을 열면 잔량 표시등이 켜집니다. 좌우 유닛 별매."],
        heldout=("{model} 충전 크래들 단품",
                 "유닛 없이 배터리가 든 보관함만 판매합니다."),
    ),
    "충전 케이스용 보호 커버": dict(
        parent="무선 이어폰 관련 상품",
        variants=["실리콘", "가죽", "투명 하드", "캐릭터", "카라비너형"],
        direct=["{model} 충전 케이스 커버 {variant}", "{model} 케이스 커버 {variant} {color}",
                "이어폰 케이스 보호 커버 {model} {variant}"],
        compat=["{model} 충전 케이스 {variant}", "{model} 전용 {variant} 케이스 {color}"],
        bundle=["{model} {variant} 커버 + 카라비너 증정", "{model} 케이스 커버 고리 스트랩 포함"],
        bundle_d=["겉에 씌우는 커버가 본품이고 고리를 함께 드립니다.",
                  "커버 본품에 스트랩을 사은품으로 드립니다. 충전함 별매."],
        clue=["기존 충전함 바깥에 씌워 흠집을 방지합니다.",
              "충전함 겉면을 감싸는 껍데기이며 충전 기능은 없습니다.",
              "씌운 채로 뚜껑을 여닫을 수 있고 충전 단자 구멍이 뚫려 있습니다.",
              "충전함과 이어버드는 포함되지 않습니다. 겉에 끼우는 제품입니다."],
        heldout=("{model} 충전 케이스 스킨 {variant}",
                 "보관함 표면에 덧씌우는 용도이고 전기는 통하지 않습니다."),
    ),
    "교체용 이어팁": dict(
        parent="무선 이어폰 관련 상품",
        variants=["실리콘", "메모리폼", "S 사이즈", "M 사이즈", "L 사이즈"],
        direct=["{model} 교체용 이어팁 {variant}", "{model} 이어팁 {variant} 3쌍",
                "이어폰 이어팁 {model} 호환 {variant}"],
        compat=["{model} 전용 {variant} 팁 3쌍", "{model} 호환 {variant} 캡 리필"],
        bundle=["{model} 이어팁 3쌍 + 보관 케이스", "{model} {variant} 이어팁 세트 케이스 포함"],
        bundle_d=["팁 3쌍이 본품이고 작은 보관함을 함께 드립니다.",
                  "이어팁이 본품이며 담아 두는 케이스는 사은품입니다. 이어버드 별매."],
        clue=["유닛 끝에 끼워 귀에 닿는 부분을 교체합니다.",
              "귓구멍 크기에 맞춰 골라 끼우는 고무 캡입니다.",
              "오래 써서 늘어난 팁을 새것으로 바꿔 보세요. 이어버드 별매.",
              "노즐에 눌러 끼우면 고정됩니다. 끼운 채로 충전함에 들어갑니다."],
        heldout=("{model} 귀마개 팁 {variant}",
                 "귀에 들어가는 말랑한 부분만 여러 쌍 들어 있습니다."),
    ),
}

GROUPS_PER_LEAF = 25
SPLIT_COUNTS = [("train", 15), ("dev", 4), ("test", 6)]
# Leaf당 판매글 100건의 표현 유형 구성 (모든 Leaf 동일)
TYPE_MIX = {"품목 직접 표기": 28, "호환 대상 강조": 24, "구성품 강조": 20,
            "상세에서만 드러남": 18, "입력 부족": 10}
HELDOUT_RATE = 0.30  # 평가 판매글 중 평가 전용 문구를 쓰는 비율(입력 부족 유형 제외)
MAX_RETRIES = 50     # 제목과 상세가 겹칠 때 다시 생성하는 횟수 상한


def make_listing(rng, leaf, spec, model, variant, color, etype, split):
    """표현 유형에 맞는 (제목, 상세, 단서 수준, 문구 계열)을 만든다."""
    f = dict(model=model, variant=variant, color=color)
    generic = rng.choice(GENERIC_DETAILS)
    if etype == "입력 부족":
        title = rng.choice(AMBIGUOUS_TITLES).format(**f)
        return title, generic, "단서 없음", "모호한 제목+일반 안내"
    if split == "test" and rng.random() < HELDOUT_RATE:
        t, d = spec["heldout"]
        return t.format(**f), d, "제목과 상세 모두", "평가 전용 문구"
    if etype == "품목 직접 표기":
        title = rng.choice(spec["direct"]).format(**f)
        if rng.random() < 0.6:
            return title, rng.choice(spec["clue"]), "제목과 상세 모두", "품목명 직접형"
        return title, generic, "제목에만", "품목명 직접형"
    if etype == "호환 대상 강조":
        title = rng.choice(spec["compat"]).format(**f)
        return title, rng.choice(spec["clue"]), "제목과 상세 모두", "호환 모델 선행형"
    if etype == "구성품 강조":
        title = rng.choice(spec["bundle"]).format(**f)
        return title, rng.choice(spec["bundle_d"]), "제목과 상세 모두", "구성품 나열형"
    # 상세에서만 드러남
    title = rng.choice(AMBIGUOUS_TITLES).format(**f)
    detail = rng.choice(spec["clue"])
    if rng.random() < 0.4:
        detail = detail + " " + generic
    return title, detail, "상세에만", "모호한 제목+식별 상세"


def main():
    rng = random.Random(SEED)
    rows, seen = [], set()
    gid = lid = 0
    for leaf, spec in LEAVES.items():
        models = PARENTS[spec["parent"]]
        # 1) 기본 상품 25개: (모델, 세부 형태) 조합이 서로 다르게
        combos = [(m, v) for m in models for v in spec["variants"]]
        rng.shuffle(combos)
        bases = [(m, v, rng.choice(COLORS)) for m, v in combos[:GROUPS_PER_LEAF]]
        # 2) 상품군 단위 분할 (판매글 생성 전에 확정)
        splits = [s for s, n in SPLIT_COUNTS for _ in range(n)]
        rng.shuffle(splits)
        # 3) 표현 유형 배정
        types = [t for t, n in TYPE_MIX.items() for _ in range(n)]
        rng.shuffle(types)
        for g, (model, variant, color) in enumerate(bases):
            gid += 1
            for k in range(4):
                etype = types[g * 4 + k]
                # 제목과 상세가 모두 같은 판매글은 허용하지 않는다. 다시 생성해도 겹치면 중단한다.
                for _ in range(MAX_RETRIES):
                    title, detail, ev, fam = make_listing(
                        rng, leaf, spec, model, variant, color, etype, splits[g])
                    title = rng.choice(PREFIXES) + title
                    if (title, detail) not in seen:
                        break
                else:
                    raise RuntimeError(
                        f"{MAX_RETRIES}회 다시 생성해도 제목과 상세가 겹칩니다: "
                        f"Leaf={leaf}, 모델={model}, 형태={variant}, 유형={etype}. "
                        "문구 사전을 늘리거나 판매글 수를 줄여야 합니다.")
                seen.add((title, detail))
                lid += 1
                rows.append(dict(
                    listing_id=f"P{lid:04d}", product_group_id=f"G{gid:03d}",
                    parent_category=spec["parent"], true_leaf=leaf,
                    title=title, detail_text=detail, expression_type=etype,
                    evidence_level=ev, template_family=fam, split=splits[g]))
    with open(OUT / "listings.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"기본 상품 {gid}개, 판매글 {len(rows)}건 -> {OUT / 'listings.csv'}")


if __name__ == "__main__":
    main()
