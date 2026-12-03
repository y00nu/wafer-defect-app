"""
wafer_knowledge.py — 논문의 공정 기인 분석 결과를 앱과 PDF가 함께 쓰는 지식 모듈

출처: 7조, "클래스 불균형을 고려한 CNN 기반 웨이퍼 맵 불량 패턴 분류 및
      공정 기인 관점의 성능 해석" (2026) — 4장 결과, 5장 고찰

공정 기인 계열은 패턴의 공간적 특성을 설명하는 참고 분류이며,
현재 테스트 지표만으로 공정 원인 또는 성능 차이의 인과관계를 확정하지 않는다.

"""

# ------------------------------------------------------------------
# 모델 전체 성능 (테스트 4,578장)
# ------------------------------------------------------------------
MODEL_ACC = 0.9495412844036697
MODEL_MACRO_F1 = 0.9329343369316226
TEST_TOTAL = 4578

## 최종 E 모델 학습 조건 (E_Result.zip / experiment_info.json)
MODEL_INFO = {'experiment': 'E_final', 'size': 64, 'seed': 2026, 'none_selected': 5000, 'defect_count': 25519, 'total_selected': 30519, 'train_count': 21363, 'val_count': 4578, 'test_count': 4578, 'train_class_counts': {'Center': 3006, 'Donut': 389, 'Edge-Loc': 3632, 'Edge-Ring': 6776, 'Loc': 2515, 'Random': 606, 'Scratch': 835, 'Near-full': 104, 'none': 3500}, 'epochs_max': 50, 'patience': 10, 'best_epoch': 50, 'best_val_macro_f1': 0.9379068826386043, 'test_accuracy': 0.9495412844036697, 'test_macro_f1': 0.9329343369316226}

# ------------------------------------------------------------------
# 공정 기인 4계열
# ------------------------------------------------------------------
FAMILIES = {
    "I": {
        "code": "I",
        "name": "회전 대칭 기인",
        "color": "#22B59B",
        "determinism": "높음",
        "principle": (
            "웨이퍼가 자신의 축을 중심으로 회전하는 공정과 관련될 수 있다. "
            "회전하는 좌표계의 공정 편차는 각방향으로 평균되어 반경만의 함수로 남으므로, "
            "일부 결함은 반경 방향의 분포를 보일 수 있다."
        ),
        "note": (
            "Center·Edge-Ring·Donut은 서로 다른 패턴이 아니라 "
            "같은 반경 방향 함수의 극값 위치가 다를 뿐이다."
        ),
    },
    "II": {
        "code": "II",
        "name": "전역 기인",
        "color": "#3ACCAD",
        "determinism": "높음",
        "principle": (
            "웨이퍼 전면에 동시에 작용하는 원인에서 발생한다. "
            "국소 기하를 따지지 않아도 되므로 공간적 특징이 비교적 뚜렷할 수 있다."
        ),
        "note": "Near-full은 전역성이 뚜렷해 현재 테스트 표본에서 F1 0.979가 관찰되었다. (테스트 23장)",
    },
    "III": {
        "code": "III",
        "name": "기계적 접촉 기인",
        "color": "#F16951",
        "determinism": "낮음",
        "principle": (
            "치구나 로봇의 접촉은 가능한 원인 중 하나이다. "
            "진입 각도·상대 속도·압력이 사건마다 달라 진행 방향과 곡률이 고정되지 않는다."
        ),
        "note": "선폭이 가늘어 64×64 축소 과정에서 일부가 끊기는 것도 성능을 낮춘다.",
    },
    "IV": {
        "code": "IV",
        "name": "국소·확률적 기인",
        "color": "#EF8A5B",
        "determinism": "낮음",
        "principle": (
            "파티클 낙하 등 국소적인 사건과 관련될 수 있다. "
            "어떤 반경·각도에 생길지 원인이 지정하지 않는다."
        ),
        "note": (
            "문헌상에서도 Loc에 대해서만은 단일 공정 기인이 제시되지 않으며, "
            "다른 계열에 들지 않는 국소 결함의 잔여 범주로 기능한다."
        ),
    },
}

FAMILY_ORDER = ["II", "I", "IV", "III"]  # E 모델 계열 평균 F1 내림차순

# ------------------------------------------------------------------
# 클래스별 지식
#   최종 E 모델의 테스트 지표 및 실제 학습 표본 수. 가중치는 1/sqrt(train_n)을 평균 1로 정규화.
#   precision, recall : E_Result.zip/classification_report.txt
#   zone : 불량이 몰리는 영역. 영역으로 설명되지 않는 패턴은 None
# ------------------------------------------------------------------
PATTERNS = {
    "Edge-Ring": {
        "family": "I",
        "f1": 0.992, "rank": 1, "test_n": 1452, "train_n": 6776, "weight": 0.3551971123,
        "precision": 0.992, "recall": 0.993,
        "zone": "가장자리",
        "shape": "가장자리 둘레 전체를 따라 띠 모양으로 분포",
        "steps": ["식각 (에지 배제 영역)", "증착", "세정", "포토 (에지 비드)"],
        "causes": [
            "에지 배제(edge exclusion) 영역의 공정 편차",
            "클램프·척이 가장자리에 닿는 구간의 접촉 영향",
            "플라즈마 시스(sheath) 왜곡으로 인한 끝단 식각률 차이",
            "스핀 코팅의 에지 비드(edge bead)",
            "반경 방향 열 구배의 끝단",
        ],
        "check": "에지 배제 폭 설정, 척·클램프 접촉면 상태, 챔버 끝단 플라즈마 균일도",
    },
    "Center": {
        "family": "I",
        "f1": 0.971, "rank": 3, "test_n": 644, "train_n": 3006, "weight": 0.5332877858,
        "precision": 0.969, "recall": 0.974,
        "zone": "중심부",
        "shape": "웨이퍼 중심에 덩어리 모양으로 집중",
        "steps": ["CMP", "식각 (매엽식)", "증착", "포토 (스핀 코팅)"],
        "causes": [
            "CMP 중심부 압력 분포와 슬러리 체류 시간 편차",
            "매엽식 식각 챔버의 중심 가스 유동 정체",
            "스핀 코팅 중심부의 도포 두께 편차",
            "반경 방향 열 구배의 중심 극값",
        ],
        "check": "CMP 캐리어 압력 존 설정, 식각 챔버 가스 분사판 중심부, 핫플레이트 온도 프로파일",
    },
    "Near-full": {
        "family": "II",
        "f1": 0.979, "rank": 2, "test_n": 23, "train_n": 104, "weight": 2.8670776507,
        "precision": 0.958, "recall": 1.000,
        "zone": "전역",
        "shape": "웨이퍼 거의 전면이 불량",
        "steps": ["전 공정 (레시피·장비)"],
        "causes": [
            "레시피 설정 오류",
            "노광·현상 전역 실패",
            "장비 치명 고장 또는 가스·약액 공급 중단",
        ],
        "check": "해당 로트의 장비 알람 이력, 레시피 변경 이력, 약액·가스 공급 로그",
    },
    "none": {
        "family": "II",
        "f1": 0.941, "rank": 4, "test_n": 750, "train_n": 3500, "weight": 0.4942220330,
        "precision": 0.930, "recall": 0.952,
        "zone": None,
        "shape": "특이한 공간 패턴 없음",
        "steps": [],
        "causes": ["특정 패턴으로 분류되는 공정 이상이 관찰되지 않음"],
        "check": "산발 불량이 많다면 파티클 모니터링 추이만 확인",
    },
    "Random": {
        "family": "IV",
        "f1": 0.935, "rank": 5, "test_n": 130, "train_n": 606, "weight": 1.1877357071,
        "precision": 0.925, "recall": 0.946,
        "zone": None,
        "shape": "위치 규칙 없이 웨이퍼 전반에 흩어짐",
        "steps": ["전 공정 (환경·파티클)"],
        "causes": [
            "클린룸 환경이나 장비 내부에서 발생한 산발 파티클",
            "약액·가스 오염",
            "특정 위치와 무관하게 작용하는 복합 원인",
        ],
        "check": "파티클 카운트 추이, 약액 필터 교체 이력, 장비 내부 오염도",
    },
    "Edge-Loc": {
        "family": "IV",
        "f1": 0.934, "rank": 6, "test_n": 778, "train_n": 3632, "weight": 0.4851580090,
        "precision": 0.951, "recall": 0.918,
        "zone": "가장자리",
        "shape": "가장자리 중 일부 구간에만 국소적으로 집중",
        "steps": ["핸들링", "세정", "식각 (가장자리)"],
        "causes": [
            "가장자리 일부 구간의 국부적 핸들링 접촉",
            "가장자리 식각·세정의 국소 편차",
            "에지 + 국소의 혼성 성격이라 Edge-Ring·Loc 양쪽과 혼동될 수 있음",
        ],
        "check": "로봇 블레이드 접촉 위치, 세정 노즐 분사 균일도, 노치 방향 정렬",
    },
    "Donut": {
        "family": "I",
        "f1": 0.883, "rank": 8, "test_n": 83, "train_n": 389, "weight": 1.4824543349,
        "precision": 0.900, "recall": 0.867,
        "zone": "중간부",
        "shape": "중심을 비우고 중간 반경대에 고리 모양으로 분포",
        "steps": ["CMP", "식각 (균일도)", "증착"],
        "causes": [
            "회전 중 특정 중간 반경대의 체류 시간·압력 극값",
            "CMP 패드 마모 프로파일에 따른 중간 반경 제거율 편차",
            "식각 균일도 링(uniformity ring) 형성",
        ],
        "check": "CMP 패드 컨디셔닝 프로파일, 식각 균일도 튜닝 파라미터",
    },
    "Scratch": {
        "family": "III",
        "f1": 0.884, "rank": 7, "test_n": 179, "train_n": 835, "weight": 1.0118424308,
        "precision": 0.897, "recall": 0.872,
        "zone": None,
        "shape": "가늘고 긴 선 형태. 방향과 곡률은 사건마다 다름",
        "steps": ["핸들링 (이송)", "CMP", "카세트 적재"],
        "causes": [
            "핸들링 로봇 블레이드와의 접촉",
            "척·카세트 슬롯과의 마찰",
            "CMP 패드에 끼인 이물에 의한 기계적 손상",
        ],
        "check": "로봇 티칭 좌표, 블레이드 패드 마모, CMP 슬러리 필터, 카세트 슬롯 상태",
    },
    "Loc": {
        "family": "IV",
        "f1": 0.877, "rank": 9, "test_n": 539, "train_n": 2515, "weight": 0.5830249365,
        "precision": 0.870, "recall": 0.883,
        "zone": None,
        "shape": "한 곳에 뭉친 국소 덩어리. 위치와 크기가 제각각",
        "steps": ["전 공정 (국소 이상)"],
        "causes": [
            "파티클 낙하에 의한 국소 오염",
            "레지스트 핀홀",
            "국소 디포커스",
            "문헌상 단일 공정 기인이 특정되지 않는 잔여 범주",
        ],
        "check": "해당 좌표의 결함 리뷰(SEM) 우선 실시 — 이미지만으로 공정 단계 특정 불가",
    },
}

CLASS_ORDER_BY_F1 = ['Edge-Ring', 'Near-full', 'Center', 'none', 'Random', 'Edge-Loc', 'Scratch', 'Donut', 'Loc']

# 영역 해석에 쓰는 순서
ZONE_ORDER = ["중심부", "중간부", "가장자리"]


# ------------------------------------------------------------------
# 파생 계산
# ------------------------------------------------------------------
def family_of(pattern: str) -> dict:
    """패턴이 속한 계열 정보."""
    return FAMILIES[PATTERNS[pattern]["family"]]


def family_mean_f1(fam_key: str) -> float:
    """계열 평균 F1."""
    vals = [p["f1"] for p in PATTERNS.values() if p["family"] == fam_key]
    return sum(vals) / len(vals)


def family_members(fam_key: str) -> list:
    """계열에 속한 패턴을 F1 내림차순으로."""
    return [c for c in CLASS_ORDER_BY_F1 if PATTERNS[c]["family"] == fam_key]


def family_table() -> list:
    """계열별 요약 (평균 F1 내림차순). PDF와 화면이 같이 쓴다."""
    rows = []
    for key in FAMILY_ORDER:
        fam = FAMILIES[key]
        members = family_members(key)
        rows.append({
            "key": key,
            "계열": f"{fam['code']} {fam['name']}",
            "패턴": " · ".join(members),
            "평균 F1": family_mean_f1(key),
            "기하 결정성": fam["determinism"],
            "color": fam["color"],
        })
    return rows


def reliability_note(pattern: str) -> str:
    """이 패턴의 예측을 얼마나 믿어도 되는지 한 문장."""
    p = PATTERNS[pattern]
    fam = family_of(pattern)
    fmean = family_mean_f1(p["family"])
    diff = p["f1"] - MODEL_MACRO_F1
    if diff >= 0.03:
        stance = f"전체 평균(macro F1 {MODEL_MACRO_F1:.4f})보다 {diff:+.3f} 높은 테스트 성능을 보였습니다"
    elif diff >= -0.01:
        stance = f"전체 평균(macro F1 {MODEL_MACRO_F1:.4f})과 비슷한 수준입니다"
    else:
        stance = (f"전체 평균(macro F1 {MODEL_MACRO_F1:.4f})보다 {diff:+.3f} 낮아 "
                  "다른 패턴보다 신중하게 볼 필요가 있습니다")
    return (f"{pattern}의 테스트 F1은 {p['f1']:.3f}로 9개 패턴 중 {p['rank']}위이고, {stance}. "
            f"소속 계열 {fam['code']} {fam['name']}의 평균 F1은 {fmean:.3f}입니다.")


def sample_size_note(pattern: str) -> str:
    p = PATTERNS[pattern]
    msg = f"테스트 표본은 {p['test_n']:,}장입니다. 테스트 표본 수는 학습 데이터 수와 다릅니다."
    if p["test_n"] <= 100:
        msg += " 표본이 적어 지표의 불확실성이 클 수 있습니다."
    return msg


def improvement_advice(pattern: str) -> str:
    return ("추가 데이터 확보, 해상도 개선 및 공정 이력 결합은 후속 검증 후보입니다. "
            "현재 결과만으로 각 방법의 효과나 성능 상한을 판단할 수 없습니다.")

def expected_zone(pattern: str):
    """이 패턴이 불량을 몰고 다니는 영역 (없으면 None)."""
    z = PATTERNS[pattern]["zone"]
    return z if z in ZONE_ORDER else None


def cam_zone_verdict(pattern: str, hot_zone: str):
    """Grad-CAM이 주목한 영역과 패턴의 기대 영역을 비교한다.
    반환: (판정, 설명) — 판정은 'match' / 'mismatch' / 'n/a'
    """
    exp = expected_zone(pattern)
    if exp is None:
        z = PATTERNS[pattern]["zone"]
        if z == "전역":
            return "n/a", (f"{pattern}은 웨이퍼 전면에 작용하는 패턴이라 "
                           "주목 영역을 중심·중간·가장자리로 나눠 해석하기 어렵습니다.")
        return "n/a", (f"{pattern}은 중심·중간·가장자리 구분으로 설명되지 않는 형태라, "
                       "주목 영역의 위치보다 모양이 불량 die와 겹치는지를 보세요.")
    if hot_zone == exp:
        return "match", (f"모델이 가장 주목한 영역은 {hot_zone}이고, "
                         f"{pattern}이 원래 불량을 몰고 다니는 영역({exp})과 일치합니다. "
                         "공간적 일치이며 예측의 정확성이나 원인 검증을 의미하지는 않습니다.")
    return "mismatch", (f"모델이 가장 주목한 영역은 {hot_zone}인데, "
                        f"{pattern}은 보통 {exp}에 불량이 몰리는 형태입니다. "
                        "위치가 다르다는 사실만으로 오분류 여부를 판단할 수 없으므로 전처리 맵을 함께 확인하세요.")
