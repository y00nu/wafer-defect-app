"""
wafer_report.py — 분석 결과를 PDF 보고서로 만든다.

웨이퍼 검사 결과와 문헌 기반 공정 후보를 두 페이지에 정리한다.
기존 웹 앱과 호환되는 함수 인터페이스를 유지한다.
"""
import os
from datetime import datetime, timezone, timedelta
from io import BytesIO
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image

import wafer_knowledge as K
from wafer_model import CLASSES, display_image, gradcam_focus, gradcam_overlay

TEAM = "7조"
ACCENT, MINT_BG, CORAL, LIGHT = "#22B59B", "#E2F6F2", "#F16951", "#DCE3E8"
YIELD_GOOD, YIELD_WARN = 95.0, 85.0


def yield_grade(y: float) -> str:
    return "양호" if y >= YIELD_GOOD else "주의" if y >= YIELD_WARN else "불량"


def confidence_label(p: float) -> str:
    return "높음" if p >= 0.8 else "보통" if p >= 0.5 else "낮음"


def fmt_p(p: float) -> str:
    """확률 표기: 100.0%/0.0% 같은 극단값은 '99.9% 이상', '0.1% 미만'으로."""
    if p >= 0.9995:
        return "99.9% 이상"
    if p < 0.0005:
        return "0.1% 미만"
    return f"{p * 100:.1f}%"


# ------------------------------------------------------------------
# 한글 폰트
# ------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_FONT_CACHE = None


def _register_korean_font():
    """PDF에 쓸 한글 폰트를 등록하고 (본문, 볼드) 폰트 이름을 돌려준다.

    fonts/ 폴더에 NanumGothic을 동봉해 두었으므로 어느 환경에서도 한글이 깨지지 않는다.
    시스템에 설치된 폰트가 있으면 그쪽을 먼저 쓴다.
    """
    global _FONT_CACHE
    if _FONT_CACHE:
        return _FONT_CACHE

    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.pdfbase.ttfonts import TTFont

    # (본문, 볼드) 후보 — 앞에서부터 쓸 수 있는 것을 고른다
    pairs = [
        (os.path.join(_HERE, "NanumGothic.ttf"), os.path.join(_HERE, "NanumGothic-Bold.ttf")),
        ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf",      # packages.txt: fonts-nanum
         "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"),
        (os.path.join(_HERE, "fonts", "NanumGothic.ttf"),        # 앱에 동봉한 폰트
         os.path.join(_HERE, "fonts", "NanumGothic-Bold.ttf")),
        ("C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf"),   # Windows
        ("/Library/Fonts/AppleGothic.ttf", None),                           # macOS
    ]
    for regular, bold in pairs:
        if not (regular and os.path.exists(regular)):
            continue
        try:
            pdfmetrics.registerFont(TTFont("KR", regular))
        except Exception:
            continue
        name_b = "KR"
        if bold and os.path.exists(bold):
            try:
                pdfmetrics.registerFont(TTFont("KR-Bold", bold))
                name_b = "KR-Bold"
            except Exception:
                pass
        # <b> 태그가 볼드 폰트를 쓰도록 연결
        pdfmetrics.registerFontFamily("KR", normal="KR", bold=name_b,
                                      italic="KR", boldItalic=name_b)
        _FONT_CACHE = ("KR", name_b)
        return _FONT_CACHE

    # 마지막 수단: 내장 CID 폰트 (일부 뷰어에서 글자가 안 보일 수 있다)
    pdfmetrics.registerFont(UnicodeCIDFont("HYSMyeongJo-Medium"))
    _FONT_CACHE = ("HYSMyeongJo-Medium", "HYSMyeongJo-Medium")
    return _FONT_CACHE


# ------------------------------------------------------------------
# 해석 문장 (화면과 PDF가 같이 쓴다)
# ------------------------------------------------------------------
def build_summary(yield_pct, defect, zones, pred) -> list:
    """수율 분석 요약 문장."""
    valid = [z for z in zones if z["수율(%)"] is not None]
    if not valid:
        return []
    worst = min(valid, key=lambda z: z["수율(%)"])
    lines = [
        f"64×64 기준 추정 수율은 {yield_pct:.1f}%({yield_grade(yield_pct)})이며, "
        f"불량 die {defect}개로 인한 수율 손실은 {100 - yield_pct:.1f}%p입니다.",
        f"수율이 가장 낮은 영역은 {worst['영역']}({worst['수율(%)']:.1f}%)이고, "
        f"전체 불량 die의 {worst['전체 불량 중 비중(%)']:.1f}%가 이 영역에 있습니다. "
        "(영역마다 die 수가 달라 수율로 비교했습니다.)",
    ]
    if defect == 0:
        return [f"64×64 입력에서 불량 셀이 검출되지 않았습니다. 추정 수율은 {yield_pct:.1f}%입니다."]
    exp = K.expected_zone(pred)
    if exp:
        if exp == worst["영역"]:
            lines.append(f"예측 패턴({pred})은 {exp}에 불량이 몰리는 형태로, "
                         "영역별 수율 분포와 일치합니다.")
        else:
            lines.append(f"예측 패턴({pred})은 {exp}에 불량이 몰리는 형태인데 "
                         f"수율이 가장 낮은 영역은 {worst['영역']}입니다. "
                         "영역이 다르다는 사실만으로 오분류를 판단할 수 없으므로 전처리 맵을 함께 확인하세요.")
    elif pred == "none":
        lines.append("특이한 불량 패턴이 없다고 예측했습니다.")
    else:
        lines.append(f"예측 패턴({pred})은 중심·중간·가장자리 구분으로 설명되지 않는 "
                     "형태라, 영역별 수율은 참고용으로 보세요.")
    return lines


def build_evidence_msg(pred: str, ev: dict, has_total: bool) -> str:
    """상대 중요도와 불량 영역 중첩을 기술하며 정답 여부를 판정하지 않는다."""
    if not has_total:
        return "웨이퍼 내부 셀이 없어 해석할 수 없습니다."
    if ev["hot_px"] == 0:
        return "웨이퍼 내부에서 설정한 기준 이상의 양의 Grad-CAM 반응이 없습니다."
    head = (f"상대 중요도 {ev.get('level', 0.5):.2f} 이상 영역은 웨이퍼 내부의 {ev['hot_share']:.0f}%입니다. "
            f"이 영역의 불량 셀 비율은 {ev['hot_defect_rate']:.0f}%이고, 전체 불량 비율은 {ev['base_defect_rate']:.0f}%입니다. ")
    if ev.get("defect_count", ev["base_defect_rate"] > 0):
        head += f"전체 불량 셀의 {ev['coverage']:.0f}%가 이 영역에 포함됩니다(밀도비 {ev['lift']:.1f}배). "
    else:
        head += "입력에 불량 셀이 없어 불량 포함률과 밀도비는 해석할 수 없습니다. "
    if ev.get("hot_zone"):
        head += f"평균 중요도가 가장 높은 영역은 {ev['hot_zone']}입니다. "
    return head + "8×8 특징 맵을 확대하고 웨이퍼 내부에서 정규화한 참고 지표이며, 예측의 정확성이나 공정 원인을 증명하지 않습니다."

def build_process_lines(pred: str, ev: dict | None) -> list:
    """공정 기인 해석 문장."""
    p = K.PATTERNS[pred]
    fam = K.family_of(pred)
    lines = []
    if pred == "none":
        lines.append("특이한 공간 패턴이 관찰되지 않아 특정 공정 단계를 지목하지 않습니다.")
    else:
        lines.append(f"{pred}은 {p['shape']} 형태이며, 공정 기인으로는 "
                     f"{fam['code']} {fam['name']} 계열에 속합니다.")
        lines.append(fam["principle"])
        if p["steps"]:
            lines.append("관련 공정 단계: " + " · ".join(p["steps"]))
    lines.append(K.reliability_note(pred))
    lines.append(K.sample_size_note(pred))
    if ev and ev.get("hot_zone"):
        verdict, msg = K.cam_zone_verdict(pred, ev["hot_zone"])
        lines.append(msg)
    lines.append(K.improvement_advice(pred))
    return lines


# ------------------------------------------------------------------
# PDF
# ------------------------------------------------------------------
# Web UI와 동일한 공정별 항목 매핑 (기존 지식 데이터의 문구를 유지).
PROCESS_ITEM_LABELS = {'Edge-Ring': {'causes': {'에지 배제(edge exclusion) 영역의 공정 편차': '에지 배제 영역 (공통)',
                          '클램프·척이 가장자리에 닿는 구간의 접촉 영향': '장비 접촉 (공통)',
                          '플라즈마 시스(sheath) 왜곡으로 인한 끝단 식각률 차이': '식각 (에지 배제 영역)',
                          '스핀 코팅의 에지 비드(edge bead)': '포토 (에지 비드)',
                          '반경 방향 열 구배의 끝단': '열 공정 (공통)'},
               'checks': {'에지 배제 폭 설정': '에지 배제 영역 (공통)',
                          '척·클램프 접촉면 상태': '장비 접촉 (공통)',
                          '챔버 끝단 플라즈마 균일도': '식각 (에지 배제 영역)'}},
 'Center': {'causes': {'CMP 중심부 압력 분포와 슬러리 체류 시간 편차': 'CMP',
                       '매엽식 식각 챔버의 중심 가스 유동 정체': '식각 (매엽식)',
                       '스핀 코팅 중심부의 도포 두께 편차': '포토 (스핀 코팅)',
                       '반경 방향 열 구배의 중심 극값': '열 공정 (공통)'},
            'checks': {'CMP 캐리어 압력 존 설정': 'CMP',
                       '식각 챔버 가스 분사판 중심부': '식각 (매엽식)',
                       '핫플레이트 온도 프로파일': '열 공정 (공통)'}},
 'Near-full': {'causes': {'레시피 설정 오류': '전 공정 (레시피·장비)',
                          '노광·현상 전역 실패': '포토 (노광·현상)',
                          '장비 치명 고장 또는 가스·약액 공급 중단': '전 공정 (장비·공급)'},
               'checks': {'해당 로트의 장비 알람 이력': '전 공정 (장비)',
                          '레시피 변경 이력': '전 공정 (레시피)',
                          '약액·가스 공급 로그': '전 공정 (공급)'}},
 'none': {'causes': {'특정 패턴으로 분류되는 공정 이상이 관찰되지 않음': None},
          'checks': {'산발 불량이 많다면 파티클 모니터링 추이만 확인': '공정 미특정'}},
 'Random': {'causes': {'클린룸 환경이나 장비 내부에서 발생한 산발 파티클': '전 공정 (환경·파티클)',
                       '약액·가스 오염': '전 공정 (약액·가스)',
                       '특정 위치와 무관하게 작용하는 복합 원인': '공정 미특정'},
            'checks': {'파티클 카운트 추이': '전 공정 (환경·파티클)', '약액 필터 교체 이력': '전 공정 (약액)', '장비 내부 오염도': '전 공정 (장비)'}},
 'Edge-Loc': {'causes': {'가장자리 일부 구간의 국부적 핸들링 접촉': '핸들링',
                         '가장자리 식각·세정의 국소 편차': '식각 · 세정',
                         '에지 + 국소의 혼성 성격이라 Edge-Ring·Loc 양쪽과 혼동될 수 있음': None},
              'checks': {'로봇 블레이드 접촉 위치': '핸들링', '세정 노즐 분사 균일도': '세정', '노치 방향 정렬': '방향 정렬 (공통)'}},
 'Donut': {'causes': {'회전 중 특정 중간 반경대의 체류 시간·압력 극값': '회전 공정 (공통)',
                      'CMP 패드 마모 프로파일에 따른 중간 반경 제거율 편차': 'CMP',
                      '식각 균일도 링(uniformity ring) 형성': '식각 (균일도)'},
           'checks': {'CMP 패드 컨디셔닝 프로파일': 'CMP', '식각 균일도 튜닝 파라미터': '식각 (균일도)'}},
 'Scratch': {'causes': {'핸들링 로봇 블레이드와의 접촉': '핸들링 (이송)',
                        '척·카세트 슬롯과의 마찰': '핸들링 · 카세트 적재',
                        'CMP 패드에 끼인 이물에 의한 기계적 손상': 'CMP'},
             'checks': {'로봇 티칭 좌표': '핸들링 (이송)',
                        '블레이드 패드 마모': '핸들링 (이송)',
                        'CMP 슬러리 필터': 'CMP',
                        '카세트 슬롯 상태': '카세트 적재'}},
 'Loc': {'causes': {'파티클 낙하에 의한 국소 오염': '전 공정 (국소 이상)',
                    '레지스트 핀홀': '포토 (레지스트)',
                    '국소 디포커스': '포토 (초점)',
                    '문헌상 단일 공정 기인이 특정되지 않는 잔여 범주': None},
         'checks': {'해당 좌표의 결함 리뷰(SEM) 우선 실시 — 이미지만으로 공정 단계 특정 불가': '공정 미특정'}}}

def build_pdf(orig, arr, probs, top, normal, defect, total,
              zones, summary, cam=None, evidence=None) -> bytes:
    """Two-page inspection report. Signature retained for existing app.py."""
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.colors import HexColor
    from reportlab.lib.utils import ImageReader
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.pdfbase.pdfmetrics import stringWidth
    from reportlab.platypus import Paragraph
    from wafer_model import cam_evidence, _jet

    font, bold = _register_korean_font()
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=A4, pageCompression=1)
    c.setTitle('Wafer Inspection Report')
    c.setAuthor(TEAM)
    PW, PH = A4
    L = 42
    W = PW - 2*L
    ink, body, muted = '#2B2F33', '#555555', '#65747F'
    teal, pale, track, line = '#15897A', MINT_BG, '#EEF2F5', '#DCE3E8'
    pred = CLASSES[int(top)]
    p = K.PATTERNS[pred]
    probs = np.asarray(probs, dtype=float)
    yield_pct = normal / total * 100 if total else None
    defect_pct = defect / total * 100 if total else None
    stamp = datetime.now(timezone(timedelta(hours=9))).strftime('%Y.%m.%d  %H:%M KST')
    ev = (evidence if evidence is not None else cam_evidence(arr, cam)) if cam is not None else None

    def pct(v):
        return f'{v:.2f}%' if v is not None else '—'

    def rect(x, y, w, h, fill, radius=0):
        c.setFillColor(HexColor(fill))
        if radius:
            c.roundRect(x, PH-y-h, w, h, radius, fill=1, stroke=0)
        else:
            c.rect(x, PH-y-h, w, h, fill=1, stroke=0)

    def rule(x1, x2, y, color=line):
        c.setStrokeColor(HexColor(color)); c.setLineWidth(.6)
        c.line(x1, PH-y, x2, PH-y)

    def vertical(x, y, h):
        c.setStrokeColor(HexColor('#C8E7DF')); c.setLineWidth(.6)
        c.line(x, PH-y, x, PH-y-h)

    def text(s, x, y, size=10, color=body, strong=False, align='left'):
        c.setFont(bold if strong else font, size)
        c.setFillColor(HexColor(color))
        f = {'left':c.drawString, 'center':c.drawCentredString, 'right':c.drawRightString}[align]
        f(x, PH-y-size, str(s))

    def paragraph(s, w, size=10, color=body, strong=False, center=False):
        q = Paragraph(escape(str(s)).replace('\n', '<br/>'), ParagraphStyle('p', fontName=bold if strong else font,
                        fontSize=size, leading=size*1.45, textColor=HexColor(color),
                        wordWrap='CJK', alignment=TA_CENTER if center else TA_LEFT))
        _, h = q.wrap(w, PH)
        return q,h

    def put(s, x, y, w, size=10, color=body, strong=False, center=False):
        q,h = paragraph(s,w,size,color,strong,center)
        q.drawOn(c,x,PH-y-h)
        return h

    def title(s, x, y, width=W):
        text(s,x+width/2,y,13,ink,True,'center')

    def img(im, x, y, side):
        c.drawImage(ImageReader(im.convert('RGB')), x, PH-y-side, side, side, mask='auto')

    def bar(label, value, value_text, x, y, width, color=ACCENT, label_w=74, value_w=55, strong=False):
        text(label,x+label_w/2,y+1,9,body,strong,'center')
        bx = x+label_w; bw = width-label_w-value_w-8
        rect(bx,y+3,bw,9,track,3)
        if value is not None and value>0:
            rect(bx,y+3,bw*min(1,max(0,float(value))),9,color, min(3,bw*float(value)/2))
        text(value_text,x+width-value_w/2,y+1,8.7,(CORAL if color==CORAL else teal) if strong else body,strong,'center')

    def header(page):
        rect(PW/2-20,24,40,3,ACCENT,1.5)
        if page == 1:
            text('Wafer Inspection Report',PW/2,32,24,ink,True,'center')
            text('웨이퍼맵 불량 패턴 검사 보고서',PW/2,63,12,body,True,'center')
        else:
            text('Defect Cause & Yield Analysis',PW/2,32,23,ink,True,'center')
            text(f'불량 원인 및 수율 분석  ·  {pred}',PW/2,62,12,body,True,'center')
        text(f'{stamp}  ·  {TEAM}',PW/2,87,9,muted,False,'center')
        rule(L,L+W,106)

    def footer(page):
        rule(L,L+W,PH-38)
        text('Wafer Inspection Report  ·  '+TEAM,L,PH-29,8.5,muted)
        text(f'{page:02d} / 02',L+W,PH-29,8.5,muted,False,'right')
        c.showPage()

    # PAGE 1: visual inspection and classification.
    header(1)
    y=124
    rect(L,y,W,86,pale,8)
    for i,(lab,val) in enumerate([('DEFECT PATTERN',pred),('PREDICTION SCORE',fmt_p(probs[top])),('ESTIMATED YIELD',pct(yield_pct))]):
        x=L+(i+.5)*W/3
        text(lab,x,y+16,9,teal,True,'center')
        text(val,x,y+35,23 if len(val)<11 else 18,teal,True,'center')
        if i: vertical(L+i*W/3,y+15,56)
    y+=112
    title('불량 패턴 및 주목 영역',L,y)
    y+=27
    side=190; x1=L+W*.25-side/2; x2=L+W*.75-side/2
    img(display_image(arr),x1,y,side)
    if cam is not None:
        img(gradcam_overlay(arr,cam),x2,y,side)
    else:
        rect(x2,y,side,side,track,5)
        text('Grad-CAM 계산 결과 없음',x2+side/2,y+side/2-7,10,muted,False,'center')
    y+=side+10
    text('전처리된 웨이퍼맵 (64×64)',x1+side/2,y,9.2,body,True,'center')
    text('Grad-CAM · '+pred,x2+side/2,y,9.2,body,True,'center')
    y+=23
    # left legend and actual model heatmap color scale
    legend=[('외부','#EEF2F5'),('정상 Die',ACCENT),('불량 Die',CORAL)]
    widths=[13+stringWidth(label,font,8.5) for label,col in legend]
    lx=x1+(side-sum(widths)-2*12)/2
    for (label,col),width in zip(legend,widths):
        rect(lx,y+3,9,9,col,2); text(label,lx+13,y,8.5,body); lx+=width+12
    if cam is not None:
        rgb=_jet(np.linspace(0,1,100)).reshape(100,3)
        for i,v in enumerate(rgb):
            col='#'+''.join(f'{int(n*255):02x}' for n in v)
            rect(x2+i*side/100,y,side/100+.2,6,col)
        text('0 · 낮음',x2,y+8,8,muted)
        text('1 · 높음',x2+side,y+8,8,muted,False,'right')
    y+=40
    # Two charts, aligned on the same top baseline.
    gap=24; cw=(W-gap)/2; rx=L+cw+gap
    title('클래스별 예측 점수',L,y,cw)
    title('영역별 평균 중요도',rx,y,cw)
    y+=26
    order=np.argsort(-probs,kind='stable')
    for j,i in enumerate(order):
        bar(CLASSES[int(i)],probs[i],fmt_p(probs[i]),L,y+22*j,cw,
            ACCENT if i==top else '#A5DCD1',label_w=64,value_w=66,strong=i==top)
    if ev:
        profile=ev['zone_profile']
        peak=max((r['평균 중요도'] for r in profile if r['영역 die 수']),default=0)
        for j,r in enumerate(profile):
            v=r['평균 중요도'] if r['영역 die 수'] else None
            bar(r['영역'],v,f'{v:.3f}' if v is not None else '—',rx,y+26*j,cw,
                ACCENT if v is not None and v==peak and peak>0 else '#A5DCD1',label_w=58,value_w=40)
        yy=y+88
        rect(rx,yy,cw,100,pale,8)
        text('주목 영역 분석',rx+cw/2,yy+12,10,teal,True,'center')
        metrics=[('주목 영역 비율',f"{ev['hot_share']:.0f}%"),
                 ('주목 영역 내 불량 비율',f"{ev['hot_defect_rate']:.0f}%" if ev['hot_px'] else '—'),
                 ('불량 영역 포함률',f"{ev['coverage']:.0f}%" if defect else '—')]
        for j,(lab,val) in enumerate(metrics):
            text(lab,rx+cw*.37,yy+34+j*18,8.4,body,False,'center')
            text(val,rx+cw*.82,yy+34+j*18,8.7,teal,True,'center')
    else:
        put('Grad-CAM 결과가 없어 영역별 중요도를 표시하지 않습니다.',rx,y,cw,10,muted,center=True)
    y+=9*22+8
    if ev:
        y+=put(f"Grad-CAM: 8×8 특징 맵을 확대·정규화한 상대 중요도이며, 주목 영역 기준은 {ev.get('level',0.5):.2f} 이상입니다.",L,y,W,8.2,muted,center=True)
    if y>PH-49: raise ValueError('PDF page 1 layout overflow')
    footer(1)

    # PAGE 2: use the available page height, rather than compressing every class
    # into a fixed-height layout. Measure all wrapped text before allocating space.
    header(2)
    principle=K.family_of(pred)['principle'] if pred!='none' else '특이한 공간 패턴이 확인되지 않아 특정 공정 원인을 지목하기 어렵습니다. none은 불량이 없음을 뜻하지 않습니다.'
    steps='  ·  '.join(p['steps']) if p['steps'] else '특정 공정 후보 없음'
    process_note='문헌 기반 원인 후보입니다. 실제 공정 원인은 로트 이력, 장비 데이터 및 결함 리뷰로 확인해야 합니다.'
    end_note='수율은 64×64 전처리 맵 기준 추정값입니다. 예측 점수는 보정된 정답 확률이 아니며, Grad-CAM은 정확성이나 공정 원인을 증명하지 않습니다.'

    def groups(kind, items):
        lookup=PROCESS_ITEM_LABELS.get(pred,{}).get(kind,{})
        out=[]
        for item in items:
            s=str(item).strip()
            if not s: continue
            lab=lookup.get(s,'공정 공통 · 미특정')
            if lab is None:
                if pred=='none': out.append(('공정 미특정',s))
                continue
            if kind=='checks' and pred=='Loc' and lab=='공정 미특정':
                s='이미지만으로 공정 단계 특정 불가\n→ 해당 좌표 SEM 리뷰 우선 실시'
            if kind=='checks' and out and out[-1][0]==lab:
                out[-1]=(lab,out[-1][1]+' · '+s)
            else: out.append((lab,s))
        return out or [('공정 미특정','특정 원인 후보를 제시하기 어렵습니다.')]

    left=groups('causes',p['causes']); right=groups('checks',p['check'].split(', '))
    gap=12; cw=(W-gap)/2; tw=W/2-34
    body_size=9; label_size=8.8; panel_pad=15
    row_pad=5 if max(len(left),len(right))>=5 else 8
    _,h1=paragraph(p['shape'],tw,body_size,center=True)
    _,h2=paragraph(principle,tw,body_size,center=True)
    left_h=43+h1; right_h=20+h2
    hh=max(left_h,right_h)+22
    steps_h=paragraph(steps,W-20,9.6,teal,True,True)[1]
    pn_h=paragraph(process_note,W,8.2,muted,center=True)[1]
    en_h=paragraph(end_note,W,8.2,muted,center=True)[1]

    def panel_metrics(items):
        return [paragraph(lab,cw-2*panel_pad,label_size,body,True,True)[1]+3+
                paragraph(s,cw-2*panel_pad,body_size,body,False,True)[1]+row_pad for lab,s in items]
    heights=[panel_metrics(left),panel_metrics(right)]
    panel_head=36; panel_bottom=8
    panel_h=panel_head+max(map(sum,heights))+panel_bottom
    # Minimum geometry fits even the longest cause list. Distribute spare height
    # between internal padding, section gaps and the region diagram.
    y=120
    gaps=[11,10,7,13,13,8]  # after pattern, steps, panels, process note, yield, regions
    yield_h=77; zone_h=91
    min_end=(y+23+hh+gaps[0]+19+steps_h+gaps[1]+panel_h+gaps[2]+pn_h+
             gaps[3]+23+yield_h+gaps[4]+22+zone_h+gaps[5]+en_h)
    target=PH-55
    spare=target-min_end
    if spare < -0.1:
        raise ValueError(f'PDF page 2 minimum layout overflow: {pred}, {min_end:.1f}')
    spare=max(0,spare)
    hh+=spare*.12
    panel_h+=spare*.37
    yield_h+=spare*.13
    zone_h+=spare*.14
    for i,f in enumerate([.035,.035,.025,.065,.065,.015]): gaps[i]+=spare*f

    title('예상 불량 원인',L,y); y+=23
    split=L+W/2
    rect(L,y,W,hh,pale,8)
    ly=y+(hh-left_h)/2; ry=y+(hh-right_h)/2
    text('DEFECT PATTERN',L+W/4,ly,9,teal,True,'center')
    text(pred,L+W/4,ly+14,21,teal,True,'center')
    put(p['shape'],L+17,ly+43,tw,body_size,center=True)
    vertical(split,y+12,hh-24)
    text('발생 원리',L+W*3/4,ry,11,teal,True,'center')
    put(principle,split+17,ry+20,tw,body_size,center=True)
    y+=hh+gaps[0]
    text('관련 공정 후보',PW/2,y,11,ink,True,'center'); y+=19
    y+=put(steps,L+10,y,W-20,9.6,teal,True,True)+gaps[1]

    for j,(items,label) in enumerate([(left,'가능한 발생 원인'),(right,'우선 점검 사항')]):
        x=L+j*(cw+gap)
        rect(x,y,cw,panel_h,pale,8)
        text(label,x+cw/2,y+12,12,teal,True,'center')
        rule(x+panel_pad,x+cw-panel_pad,y+panel_head-2,'#C8E7DF')
        yy=y+panel_head
        extra=(panel_h-panel_head-panel_bottom-sum(heights[j]))/len(items)
        for k,(lab,s) in enumerate(items):
            rh=heights[j][k]+extra
            ly=yy+(rh-heights[j][k])/2+row_pad/2
            lh=put(lab,x+panel_pad,ly,cw-2*panel_pad,label_size,body,True,True)
            put(s,x+panel_pad,ly+lh+3,cw-2*panel_pad,body_size,body,False,True)
            yy+=rh
            if k<len(items)-1: rule(x+panel_pad,x+cw-panel_pad,yy,'#C8E7DF')
    y+=panel_h+gaps[2]
    y+=put(process_note,L,y,W,8.2,muted,center=True)+gaps[3]

    title('불량 분포 · 수율',L,y); y+=23
    rect(L,y,W,yield_h,pale,8)
    for i,(lab,val,col) in enumerate([('전체 Die',f'{total:,}',teal),('정상 Die',f'{normal:,}',teal),('불량 Die',f'{defect:,}',CORAL)]):
        xx=L+(i+.5)*W/3
        text(lab,xx,y+10,8.5,body,False,'center'); text(val,xx,y+25,19,col,True,'center')
    bx=L+17; bw=W-34; by=y+yield_h-28
    rect(bx,by,bw,9,track,3)
    if total:
        rect(bx,by,bw*normal/total,9,ACCENT)
        rect(bx+bw*normal/total,by,bw*defect/total,9,CORAL)
    text('정상 '+pct(yield_pct),L+W/4,by+12,8.5,teal,True,'center')
    text('불량 '+pct(defect_pct),L+W*3/4,by+12,8.5,CORAL,True,'center')
    y+=yield_h+gaps[4]
    title('영역별 수율',L,y); y+=22
    valid=[z for z in zones if z['수율(%)'] is not None]
    worst=min(valid,key=lambda z:z['수율(%)'])['영역'] if valid and defect else None
    # Keep the diagram and all three bars vertically centered on the same axis.
    radius=min(43,(zone_h-16)/2)
    cx=L+74; cy=y+(zone_h-14)/2
    for name,r,col in [('가장자리',radius,'#BFE8DF'),('중간부',radius*2/3,'#8DD5C5'),('중심부',radius/3,ACCENT)]:
        c.setFillColor(HexColor(CORAL if name==worst else col)); c.setStrokeColor(HexColor('#FFFFFF')); c.setLineWidth(.9)
        c.circle(cx,PH-cy,r,fill=1,stroke=1)
    text('반경 3등분 모식도',cx,cy+radius+4,8,muted,False,'center')
    rx=L+155
    for j,z in enumerate(zones):
        v=z['수율(%)']; is_worst=z['영역']==worst
        bar(z['영역'],v/100 if v is not None else None,pct(v),rx,cy-6+(j-1)*25,W-155,
            CORAL if is_worst else ACCENT,label_w=58,value_w=57,strong=is_worst)
    y+=zone_h+gaps[5]
    y+=put(end_note,L,y,W,8.2,muted,center=True)
    if y>PH-49: raise ValueError(f'PDF page 2 layout overflow: {pred}, {y:.1f}')
    footer(2)
    c.save()
    return buf.getvalue()
