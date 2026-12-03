최종 E 모델 적용 (이전 wafer_logic_patch 적용 후 사용)
1. 이 ZIP을 풀면 E_update 폴더가 생깁니다. 폴더째 app.py가 있는 wafer-main 폴더에 넣으세요.
2. Streamlit을 Ctrl+C로 종료합니다. VSCode PowerShell의 현재 경로가 app.py가 있는 폴더인지 확인합니다.
3. python .\E_update\apply_E_update.py
4. python -m streamlit run app.py
기존 app.py 및 wafer_report.py의 지정된 성능 표시 블록만 수정하며 CSS는 그대로 유지합니다.
기존 파일은 backup_before_E_... 폴더에 자동 백업됩니다. wafer_knowledge.py는 이전 로직 패치 기반의 E 모델 데이터로 교체합니다.
E_Result.zip의 best_model.pt, confusion_matrix.png, training_curves.png를 사용합니다.
기존 증강/클래스 가중치 절제 실험 표는 E 모델의 학습 조건 표로 대체합니다. 이전 수치를 E 모델 성능으로 혼용하지 않습니다.
검증: 이전 로직 수정본에 적용, CSS 문자열 동일성, Python 문법, E 가중치 추론 및 Grad-CAM, 성능/표본/가중치 검산. Streamlit 브라우저 통합 테스트는 미실행.
