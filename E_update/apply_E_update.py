"""Apply the final E model without replacing app.py or its CSS."""
from pathlib import Path
from datetime import datetime
import shutil
import re

src = Path(__file__).resolve().parent
root = Path.cwd()
if not (root / 'app.py').is_file():
    raise SystemExit('app.py가 있는 wafer-main 폴더에서 실행하세요.')
for name in ('app.py','wafer_model.py','wafer_report.py','wafer_knowledge.py','best_model.pt'):
    if not (root/name).is_file():
        raise SystemExit(f'파일 없음: {name}')
# Require prior logic patch rather than silently installing on an older version.
if 'def validate_wafer_array(' not in (root/'wafer_model.py').read_text(encoding='utf-8-sig'):
    raise SystemExit('먼저 wafer_logic_patch.zip의 로직 수정본을 적용하세요.')
app = (root/'app.py').read_text(encoding='utf-8-sig')
report = (root/'wafer_report.py').read_text(encoding='utf-8-sig')
for label,s in [('app.py',app),('wafer_report.py',report)]:
    if '1위 Edge-Ring 0.983' not in s and 'K.PATTERNS[K.CLASS_ORDER_BY_F1[0]]' not in s:
        raise SystemExit(f'{label}의 기존 순위 표시가 달라 자동 수정하지 않았습니다.')
ref = '''f"1위 {K.CLASS_ORDER_BY_F1[0]} {K.PATTERNS[K.CLASS_ORDER_BY_F1[0]]['f1']:.3f}"'''
def update_rank(s):
    return s.replace('"1위 Edge-Ring 0.983"', ref).replace("p['f1']-0.983", "p['f1']-K.PATTERNS[K.CLASS_ORDER_BY_F1[0]]['f1']").replace("p['f1'] - 0.983", "p['f1'] - K.PATTERNS[K.CLASS_ORDER_BY_F1[0]]['f1']")
app=update_rank(app); report=update_rank(report)
# Replace obsolete ablation table only. No changes to CSS, header, layout or inference.
block='''        info = K.MODEL_INFO
        st.markdown("**최종 E 모델 학습 조건**")
        html_table(pd.DataFrame([
            ("데이터 구성", "불량 전량 + none 5,000장"),
            ("전체 데이터", f"{info['total_selected']:,}장"),
            ("학습 / 검증 / 테스트", f"{info['train_count']:,} / {info['val_count']:,} / {info['test_count']:,}"),
            ("입력 해상도", f"{info['size']}×{info['size']}"),
            ("최대 / 최적 Epoch", f"{info['epochs_max']} / {info['best_epoch']}"),
            ("최고 검증 Macro F1", f"{info['best_val_macro_f1']:.4f}"),
        ], columns=["항목", "값"]), left_cols=("항목",))
        cap("표 6. 최종 E 모델 학습 조건")
        check_list(["최종 모델은 A~D 비교 실험과 데이터 구성 및 평가셋이 다릅니다."])
'''
if 'ab = K.ABLATION' in app:
    start=app.index('        ab = K.ABLATION')
    end=app.index('    st.markdown("---")',start)
    app=app[:start]+block+'\n'+app[end:]
elif 'info = K.MODEL_INFO' not in app:
    raise SystemExit('app.py 모델 정보 블록이 달라 자동 수정하지 않았습니다.')
app=app.replace('**모델 성능 (테스트 4,578장)**','**최종 E 모델 성능 (테스트 4,578장)**').replace('section("07", "모델 성능 (테스트 4,578장)")','section("07", "최종 E 모델 성능 (테스트 4,578장)")')
files=['best_model.pt','wafer_knowledge.py','confusion_matrix.png','training_curves.png']
for name in files:
    if not (src/name).is_file(): raise SystemExit(f'업데이트 파일 누락: {name}')
compile(app,'app.py','exec'); compile(report,'wafer_report.py','exec'); compile((src/'wafer_knowledge.py').read_text(encoding='utf-8'),'wafer_knowledge.py','exec')
backup=root/('backup_before_E_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')); backup.mkdir()
for name in ['app.py','wafer_report.py',*files]:
    if (root/name).exists(): shutil.copy2(root/name,backup/name)
(root/'app.py').write_text(app,encoding='utf-8'); (root/'wafer_report.py').write_text(report,encoding='utf-8')
for name in files: shutil.copy2(src/name,root/name)
print('최종 E 모델 적용 완료. 기존 CSS 유지.')
print('백업:',backup)
print('python -m streamlit run app.py')
