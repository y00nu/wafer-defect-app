Wafer Map Classifier - ZIP 일괄 분석 추가

기존 wafer_theme_fixed.zip 기반입니다. 기존 프로젝트 전체를 교체하는 것이 아니라 아래 파일을 기존 폴더에 추가/덮어쓰세요.
- app.py (교체)
- wafer_batch.py (추가)
- .streamlit/config.toml (기존 테마 유지)

PowerShell (기존 프로젝트 폴더):
python -m pip install xlsxwriter
python -m streamlit run app.py
실행 중이면 Ctrl+C로 종료 후 재실행하세요.
GitHub/Streamlit Cloud 배포 시 기존 requirements.txt 마지막 줄에 xlsxwriter를 추가하세요.
기존 best_model.pt, wafer_model.py, wafer_knowledge.py, wafer_report.py, wafer_painter 폴더 등은 유지하세요.

사용법: 입력 방법 > ZIP 일괄 분석 > ZIP 업로드 > 일괄 분류 및 분석 시작 > 엑셀 다운로드.
ZIP 내부 하위 폴더도 탐색합니다. PNG/JPG/JPEG만 처리하며 그 외 파일은 제외합니다.
파일 한도: 5,000장, 대상 파일의 압축 해제 크기 합계 1 GiB, 이미지 개별 20 MiB 및 1,600만 픽셀.
Streamlit 업로드 크기 제한(현재 기본 200MB)은 별도입니다. 큰 ZIP은 여러 파일로 나누세요.

기존 단일 분석 판정 기준 재사용: 불량 0개=클린, 1~13개=보류,
CNN 최고 점수 50% 이상 및 1·2순위 차이 20%p 이상일 때 분류 완료.
유효한 64×64 입력 셀 기준의 추정 수율이며 실제 제조 수율은 아닙니다.
공정 기인 분석은 문헌 기반 원인 후보이며 실제 원인을 단정하지 않습니다.
일괄 분석에서는 Grad-CAM/PDF를 생성하지 않습니다.

Excel: 종합 분석, 분류 결과, 공정 기인, 불량 분포 및 수율, 행열별 불량 분포, 예외 처리.
검증: E 모델 및 기존 테스트 이미지 22장 + 손상 PNG 2장 (24장), 65장 반복 입력,
잘못된 ZIP/이미지 없는 ZIP/전부 오류인 ZIP, Excel OOXML 검사 통과.
Streamlit 전체 UI 실행은 이 환경에서 검증하지 못했습니다.
