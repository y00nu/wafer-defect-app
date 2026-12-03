Wafer Map Classifier - logic patch

원본 wafer-main.zip 기준 수정본 (Python 파일 4개).
1. 기존 wafer-main 폴더를 백업합니다.
2. 이 ZIP에서 app.py, wafer_model.py, wafer_report.py, wafer_knowledge.py를 추출하여 기존 파일을 덮어씁니다.
3. 실행 중인 Streamlit을 Ctrl+C로 종료하고 python -m streamlit run app.py 로 재시작합니다.

기존 모델 가중치, 성능 수치, CSS, painter/index.html, requirements.txt, 폰트는 변경하지 않았습니다.
수정: 2종 RGB 팔레트 지원, 색상 허용 기준 및 빈 배열 검사, Grad-CAM 공유 hook 제거 및 상대 중요도 설명, 공정 해석 보수화, 수율 표현, PDF 요청 시 생성 및 Grad-CAM 재사용.
주의: 입력 색상 검사(유클리드 RGB 거리 55 초과 픽셀 5% 기준)는 경험적 기준이며 임의 이미지의 웨이퍼 여부를 검증하지 않습니다. 원본 또는 앱 색상 이미지 권장.
현재 모델/성능 정보는 이전 버전 그대로이며 E 모델 교체는 별도 작업입니다.
검증: Python 문법 검사, 2개 팔레트 복원, 빈 배열/비지원 이미지 차단, CAM 수식 검산, 수율 합계, 일반/불량 없는 입력의 PDF 생성. Streamlit 브라우저 통합 실행은 미검증.
