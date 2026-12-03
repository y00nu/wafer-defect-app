"""Layout 02: main input + explicit analysis, preserve CSS and model code."""
from pathlib import Path
from datetime import datetime
import ast
import shutil

root = Path.cwd()
p = root / 'app.py'
if not p.is_file():
    raise SystemExit('app.py가 있는 wafer-main 폴더에서 실행하세요.')
s = p.read_text(encoding='utf-8-sig')
if '# MAIN_INPUT_ANALYSIS_V2' in s:
    raise SystemExit('레이아웃 02가 이미 적용되어 있습니다.')
if '# SIDEBAR_MODEL_INFO_V1' not in s:
    raise SystemExit('먼저 apply_layout_01.py를 실행하세요.')

def replace_once(old, new):
    global s
    if s.count(old) != 1:
        raise SystemExit('app.py 구조가 예상과 다릅니다. 안전을 위해 수정하지 않았습니다. 현재 app.py를 보내주세요.')
    s = s.replace(old, new, 1)

replace_once('st.sidebar.markdown("### 입력 방법")\nmode = st.sidebar.radio("입력 방법", ["이미지 업로드", "직접 그리기"],\n                        label_visibility="collapsed")', '''# MAIN_INPUT_ANALYSIS_V2
section("00", "입력 방법")
mode = st.radio("입력 방법", ["이미지 업로드", "직접 그리기"],
                horizontal=True, label_visibility="collapsed", key="main_input_mode")''')
replace_once('file = st.sidebar.file_uploader(', 'file = st.file_uploader(')
replace_once('st.sidebar.error(f"이미지 입력 오류: {e}")','st.error(f"이미지 입력 오류: {e}")')
replace_once('with st.sidebar.expander("지원 이미지 형식 안내", expanded=False):','with st.expander("지원 이미지 형식 안내", expanded=False):')
replace_once('''else:
    st.sidebar.caption("오른쪽 캔버스에 직접 칠하세요. 64 × 64로 고정되어 있어 "
                       "학습할 때와 같은 크기로 바로 분류됩니다.")''','''else:
    st.caption("캔버스에 직접 그리거나 예시 패턴을 선택하세요. 입력 해상도는 64 × 64입니다.")''')
replace_once('section("00", "웨이퍼에 직접 그리기 · 64 × 64 고정")','st.markdown("**웨이퍼에 직접 그리기 · 64 × 64 고정**")')
replace_once('st.info("캔버스에 불량 die를 칠하거나 예시 패턴 버튼을 누르면 바로 분석됩니다.")','st.info("캔버스에 불량 die를 칠하거나 예시 패턴을 선택한 후 분석을 시작하세요.")')
replace_once('''ready = arr is not None and arr.size > 0 and bool((arr > 0).any())
if arr is not None and not ready:
    st.warning("웨이퍼 내부 셀을 인식하지 못했습니다. 분류를 수행하지 않습니다.")''','''# 입력을 수정하거나 모드를 변경하면 이전 결과를 무효화한다.
import hashlib
input_valid = arr is not None and arr.size > 0 and bool((arr > 0).any())
if arr is not None and not input_valid:
    st.warning("웨이퍼 내부 셀을 인식하지 못했습니다. 분류를 수행하지 않습니다.")
input_key = None
if input_valid:
    input_key = (mode, hashlib.sha256(arr.tobytes()).hexdigest(),
                 hashlib.sha256(png_bytes(orig_img)).hexdigest())
if st.session_state.get("layout02_input_key") != input_key:
    st.session_state["layout02_input_key"] = input_key
    st.session_state.pop("layout02_submitted_key", None)
    st.session_state.pop("report_key", None)
    st.session_state.pop("report_bytes", None)
if mode == "이미지 업로드" and input_valid:
    preview, details = st.columns([1, 2], gap="medium")
    with preview:
        st.image(M.display_image(arr), width=180, caption="전처리된 입력 (64×64)")
    with details:
        st.markdown("**입력 준비 완료**")
        legend_row()
        st.caption("분류 및 분석 시작 버튼을 누르면 분석 결과를 확인할 수 있습니다.")
if st.button("분류 및 분석 시작", type="primary", disabled=not input_valid,
             key="layout02_analyze") and input_valid:
    st.session_state["layout02_submitted_key"] = input_key
ready = bool(input_valid and st.session_state.get("layout02_submitted_key") == input_key)
if not ready:
    if input_valid:
        st.caption("현재 입력의 분석을 시작하면 아래에 결과 메뉴가 표시됩니다.")
    st.stop()''')
replace_once('if mode == "직접 그리기" and ready:', 'if ready:')
replace_once('st.info("왼쪽 사이드바에서 웨이퍼맵 이미지를 업로드하세요.")','st.info("위에서 웨이퍼맵 이미지를 업로드하세요.")')
replace_once('tabs = st.tabs(["분류 결과", "판단 근거", "공정 기인", "불량 분포 · 수율"])','''section("", "분석 결과")
tabs = st.tabs(["분류 결과", "판단 근거 (Grad-CAM)", "공정 기인", "불량 분포 · 수율"])'''.replace('section("", "분석 결과")','st.markdown("### 분석 결과")'))
# Ensure no accidental modification to CSS block; fail before writing on syntax errors.
ast.parse(s)
compile(s, str(p), 'exec')
backup = root / ('backup_before_layout02_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
backup.mkdir()
shutil.copy2(p, backup/'app.py')
p.write_text(s, encoding='utf-8')
print('레이아웃 02 적용 완료: 본문 입력 → 분석 시작 → 결과 탭 표시. 기존 CSS 및 E 모델 유지.')
print('백업:', backup)
