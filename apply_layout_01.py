"""Sidebar layout patch for the E-updated Wafer Map Streamlit app."""
from pathlib import Path
from datetime import datetime
import ast
import shutil

root = Path.cwd()
p = root / 'app.py'
if not p.is_file():
    raise SystemExit('app.py가 있는 wafer-main 폴더에서 실행하세요.')
s = p.read_text(encoding='utf-8-sig')
if '# SIDEBAR_MODEL_INFO_V1' in s:
    raise SystemExit('이미 레이아웃 01이 적용되어 있습니다.')
if 'info = K.MODEL_INFO' not in s or not (root/'wafer_knowledge.py').is_file() or 'MODEL_INFO =' not in (root/'wafer_knowledge.py').read_text(encoding='utf-8-sig'):
    raise SystemExit('먼저 최종 E 모델 업데이트를 적용하세요.')
old = '''st.sidebar.markdown("---")
st.sidebar.markdown("**분류 대상 패턴**")
st.sidebar.caption(" · ".join(M.CLASSES))
st.sidebar.markdown("**최종 E 모델 성능 (테스트 4,578장)**")
st.sidebar.caption(f"정확도 {K.MODEL_ACC*100:.2f}% · macro F1 {K.MODEL_MACRO_F1:.4f}")'''
new = '''# SIDEBAR_MODEL_INFO_V1
st.sidebar.markdown("---")
with st.sidebar.expander("모델 정보", expanded=False):
    st.markdown("**최종 E 모델 · Test Set**")
    st.markdown(f"**Accuracy {K.MODEL_ACC*100:.2f}%**  \\n**Macro F1 {K.MODEL_MACRO_F1:.4f}**")
    st.caption(f"테스트 {K.TEST_TOTAL:,}장 · 분류 대상 {len(M.CLASSES)}종")
    info = K.MODEL_INFO
    st.markdown("**학습 조건**")
    st.markdown(f"- 전체: {info['total_selected']:,}장  \\n- 학습: {info['train_count']:,}장  \\n- 검증: {info['val_count']:,}장  \\n- 테스트: {info['test_count']:,}장  \\n- 해상도: {info['size']}×{info['size']}  \\n- 최대 / 최적 Epoch: {info['epochs_max']} / {info['best_epoch']}  \\n- 최고 검증 Macro F1: {info['best_val_macro_f1']:.4f}")
    st.caption("불량 전량 + none 5,000장. A~D 비교 실험과 평가셋이 다릅니다.")
    st.markdown("**클래스별 테스트 F1**")
    st.dataframe(pd.DataFrame({
        "패턴": K.CLASS_ORDER_BY_F1,
        "F1": [f"{K.PATTERNS[c]['f1']:.3f}" for c in K.CLASS_ORDER_BY_F1],
        "표본": [K.PATTERNS[c]['test_n'] for c in K.CLASS_ORDER_BY_F1],
        "계열": [K.family_of(c)['code'] for c in K.CLASS_ORDER_BY_F1],
    }), hide_index=True)
    if st.checkbox("모델 구조 및 학습 그래프 보기", key="sidebar_model_details"):
        st.markdown("**CNN 구조**")
        st.markdown("- 입력: One-hot 3채널 (64×64)\\n- Block 1: 32채널 · 32×32\\n- Block 2: 64채널 · 16×16\\n- Block 3: 128채널 · 8×8\\n- Block 4: 128채널 · 8×8 (Grad-CAM)\\n- GAP → Dropout 0.3 → FC 9클래스")
        st.caption("각 블록은 Conv2d(3×3) → BatchNorm → ReLU 두 번으로 구성됩니다.")
        for name, title in [("confusion_matrix.png", "혼동 행렬"), ("training_curves.png", "학습 곡선")]:
            graph_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
            if os.path.isfile(graph_path):
                st.image(graph_path, caption=title)
        if st.checkbox("CNN 코드 보기", key="sidebar_model_source"):
            st.code(inspect.getsource(M.WaferCNN), language="python")'''
old_color = '''    st.sidebar.markdown("**입력 이미지 색상 기준**")
    st.sidebar.caption("보라·청록·노랑 또는 앱의 회색·민트·코랄 색상 지원 (원본 웨이퍼맵 권장)")'''
new_color = '''    with st.sidebar.expander("지원 이미지 형식 안내", expanded=False):
        st.caption("웨이퍼맵 원본 PNG/JPG를 권장합니다. 아래 두 색상 체계를 지원합니다.")
        for palette, label in [(M.REF_COLORS, "WM-811K 표시 색상"), (M.DISPLAY_COLORS, "웹사이트 표시 색상")]:
            st.caption(label)
            for c, name in zip(palette, ["웨이퍼 외부", "정상 die", "불량 die"]):
                rgb = ",".join(str(int(v)) for v in c)
                st.markdown(f'<div style="display:flex;align-items:center;gap:8px;font-size:.82rem;color:#2B2F33"><span style="display:inline-block;width:15px;height:15px;border-radius:3px;border:1px solid #DCE3E8;background:rgb({rgb})"></span>{name}</div>', unsafe_allow_html=True)
        st.caption("다른 팔레트나 사진은 정확히 인식하지 못할 수 있습니다.")'''
old_tabs = 'tabs = st.tabs(["분류 결과", "판단 근거", "공정 기인", "불량 분포 · 수율", "모델 정보"])'
new_tabs = 'tabs = st.tabs(["분류 결과", "판단 근거", "공정 기인", "불량 분포 · 수율"])'
for label, block in [('사이드바',old),('색상 안내',old_color),('탭',old_tabs)]:
    if s.count(block) != 1:
        raise SystemExit(f'{label} 코드가 예상과 달라 안전을 위해 수정하지 않았습니다. 현재 app.py를 보내주세요.')
tree=ast.parse(s)
blocks=[n for n in tree.body if isinstance(n,ast.With) and ast.unparse(n.items[0].context_expr)=='tabs[4]']
if len(blocks)!=1:
    raise SystemExit('모델 정보 탭 위치를 확인하지 못했습니다. 수정하지 않았습니다.')
n=blocks[0]
lines=s.splitlines(keepends=True)
start=n.lineno-1
if start>=3 and lines[start-2].strip()=='# 탭 5: 모델 정보':
    start-=3
s=''.join(lines[:start]+lines[n.end_lineno:])
s=s.replace(old,new,1).replace(old_color,new_color,1).replace(old_tabs,new_tabs,1)
compile(s,str(p),'exec')
backup=root/('backup_before_layout01_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
backup.mkdir()
shutil.copy2(p,backup/'app.py')
p.write_text(s,encoding='utf-8')
print('레이아웃 01 적용 완료. 기존 CSS, E 모델, 분석 로직 유지.')
print('백업:',backup)
