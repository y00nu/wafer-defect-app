"""
app.py — 웨이퍼맵 불량 패턴 분류 (Streamlit)

실행:  streamlit run app.py      (best_model.pt 와 같은 폴더에서)
설치:  pip install -r requirements.txt

구성
  wafer_model.py      모델 · 전처리 · Grad-CAM · 영역 분석
  wafer_knowledge.py  논문의 공정 기인 분석 결과
  wafer_report.py     PDF 보고서
  wafer_painter/      64×64 웨이퍼 그리기 컴포넌트
"""
import os
from html import escape as esc

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import wafer_knowledge as K
import wafer_model as M
import wafer_report as R

# ------------------------------------------------------------------
# 디자인 토큰 (발표 PPT와 같은 팔레트)
# ------------------------------------------------------------------
ACCENT, ACCENT_SOFT = "#22B59B", "#3ACCAD"
MINT_BG, CORAL, LIGHT = "#E2F6F2", "#F16951", "#DCE3E8"
TEAM = "7조"
TAGLINE = "AI 기반 Wafer Map 불량 패턴 자동 분류"

st.set_page_config(page_title="웨이퍼맵 불량 패턴 분류", page_icon="🔬", layout="wide",
                   initial_sidebar_state="expanded")

CSS = """
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.css');
@import url('https://fonts.googleapis.com/css2?family=Geologica:wght@400;600&display=swap');

.stApp { background:#ffffff; color:#2B2F33; }
.stApp, .stMarkdown, [data-testid="stSidebar"] { font-family:'Pretendard','Noto Sans KR',sans-serif; }
.stApp p, .stApp label, .stApp li { color:#2B2F33; }
.block-container {
    max-width:1180px;
    padding-top:4.5rem;
}
[data-testid="stSidebar"] { background:#F5F8FA; border-right:1px solid #DCE3E8 !important; box-shadow:none !important; }
[data-testid="stSidebarContent"] { border-right:none !important; box-shadow:none !important; }
/* Keep the resize handle transparent; the sidebar owns the subtle divider. */
[data-testid="stSidebarResizeHandle"] { background:transparent !important; border:none !important; box-shadow:none !important; }
#MainMenu, footer { visibility:hidden; }
[data-testid="stHeader"] {
    background-color: #ffffff !important;
    box-shadow: none !important;
    border: none !important;
}
.page-head { display:flex; gap:18px; align-items:stretch; margin-bottom:22px; }
.accent-bar { width:7px; border-radius:4px; background:#3ACCAD; flex:none; }
.ph-title { font-family:'Geologica','Pretendard',sans-serif; font-size:2.25rem; font-weight:400;
            line-height:1.15; color:#2B2F33 !important; }
.ph-sub { font-size:1.2rem; font-weight:500; margin-top:4px; color:#2B2F33 !important; }
.ph-desc { font-size:.9rem; margin-top:8px; color:#555 !important; }
.pill { display:inline-block; background:#E2F6F2; color:#22B59B !important; border-radius:999px;
        padding:3px 14px; font-size:.8rem; font-weight:500; margin:12px 8px 0 0; }

.sec-title { font-size:1.08rem; font-weight:600; margin:4px 0 14px 0; display:flex;
             align-items:center; gap:10px; color:#2B2F33 !important; }
.sec-no { display:inline-flex; align-items:center; justify-content:center; min-width:34px; height:24px;
          padding:0 10px; border-radius:999px; background:#22B59B; color:#fff !important;
          font-family:'Geologica',sans-serif; font-size:.8rem; }

.mint-card { background:#E2F6F2; border-radius:18px; padding:20px 24px; margin-bottom:14px; }
.mc-label { font-size:.75rem; letter-spacing:.14em; text-transform:uppercase; color:#22B59B !important; }
.mc-value { font-family:'Geologica','Pretendard',sans-serif; font-size:2.4rem; font-weight:600;
            color:#22B59B !important; line-height:1.2; margin:2px 0; }
.mc-sub { font-size:.88rem; color:#555 !important; }
.stat-row { display:flex; gap:30px; flex-wrap:wrap; margin-top:14px; }
.stat-num { font-family:'Geologica','Pretendard',sans-serif; font-size:1.95rem; font-weight:400;
            color:#22B59B !important; line-height:1.2; }
.stat-num.bad { color:#F16951 !important; }
.stat-label { font-size:.82rem; color:#555 !important; }

.note-card { background:#FDEDEA; border-radius:14px; padding:12px 16px; font-size:.88rem;
             color:#2B2F33 !important; margin-bottom:14px; }
.ok-card { background:#E2F6F2; border-radius:14px; padding:12px 16px; font-size:.88rem;
           color:#2B2F33 !important; margin-bottom:14px; }
.cap { font-size:.78rem; color:#8A96A3 !important; margin:2px 0 16px 0; }

.legend { font-size:.85rem; margin:2px 0 10px 0; color:#555; }
.lg { margin-right:14px; white-space:nowrap; }
.lg i { display:inline-block; width:12px; height:12px; margin-right:6px; border-radius:3px;
        vertical-align:-1px; }

.tbl { width:100%; border-collapse:separate; border-spacing:0; font-size:.88rem; margin-bottom:4px; }
.tbl th { background:#22B59B; color:#fff !important; font-weight:500; padding:9px 12px; text-align:center; }
.tbl th:first-child { border-top-left-radius:10px; }
.tbl th:last-child { border-top-right-radius:10px; }
.tbl td { padding:8px 12px; text-align:center; border-bottom:1px solid #DCE3E8; color:#2B2F33 !important; }
.tbl tbody tr:nth-child(even) td { background:#F5F8FA; }
.tbl tr.hl td { background:#FDEDEA !important; color:#F16951 !important; font-weight:600; }
.tbl tr.hlm td { background:#E2F6F2 !important; color:#15897a !important; font-weight:600; }
.tbl td.l, .tbl th.l { text-align:left; }

.chk { display:flex; gap:12px; margin:10px 0; align-items:flex-start; font-size:.93rem;
       color:#2B2F33; line-height:1.55; }
.chk-dot { flex:none; width:22px; height:22px; border-radius:50%; background:#3ACCAD;
           color:#fff; text-align:center; font-size:.78rem; line-height:22px; margin-top:2px; }

.kv { display:grid; grid-template-columns:118px 1fr; gap:0; border-radius:14px; overflow:hidden;
      border:1px solid #DCE3E8; margin-bottom:14px; font-size:.9rem; }
.kv dt { background:#E2F6F2; color:#22B59B; font-weight:600; padding:10px 14px;
         border-bottom:1px solid #fff; }
.kv dd { margin:0; padding:10px 14px; border-bottom:1px solid #DCE3E8; color:#2B2F33; }
.kv dt:last-of-type, .kv dd:last-of-type { border-bottom:none; }

.fam { display:inline-block; border-radius:999px; padding:4px 14px; font-size:.82rem;
       font-weight:600; color:#fff; }

.fbars { margin:2px 0 10px; }
.fbar { display:grid; grid-template-columns:76px 1fr 46px 26px; align-items:center;
        gap:10px; font-size:.86rem; padding:4px 0; color:#2B2F33; }
.fb-name { white-space:nowrap; }
.fb-track { background:#F0F3F6; border-radius:5px; height:14px; overflow:hidden; }
.fb-track i { display:block; height:100%; border-radius:5px; }
.fb-val { text-align:right; font-variant-numeric:tabular-nums; color:#4a5560; }
.fb-fam { text-align:right; font-size:.76rem; font-weight:600; }
.fb-legend { display:flex; gap:14px; flex-wrap:wrap; font-size:.78rem; color:#555;
             margin-top:6px; }
.fb-legend i { display:inline-block; width:10px; height:10px; border-radius:3px;
               margin-right:5px; vertical-align:-1px; }

.verdict { background:#E2F6F2; border-radius:18px; padding:16px 22px; display:flex;
           align-items:center; gap:26px; flex-wrap:wrap; }
.v-main { display:flex; align-items:baseline; gap:10px; }
.v-lab { font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:#22B59B; }
.v-name { font-family:'Geologica','Pretendard',sans-serif; font-size:1.7rem; font-weight:600;
          color:#22B59B; line-height:1.1; }
.v-prob { font-size:1.05rem; font-weight:600; color:#15897a; }
.v-rest { display:flex; align-items:center; gap:14px; flex-wrap:wrap; }
.v-meta { font-size:.85rem; color:#4a5560; }

.steps { display:flex; gap:8px; flex-wrap:wrap; margin:4px 0 12px; }
.step { background:#F5F8FA; border:1px solid #DCE3E8; border-radius:10px; padding:7px 13px;
        font-size:.85rem; color:#2B2F33; }

[data-baseweb="tab-highlight"] { background-color:#22B59B !important; }
[data-baseweb="tab-list"] button p { font-size:.98rem; font-weight:500; }
[data-baseweb="tab-list"] button[aria-selected="true"] p { color:#22B59B !important; }
.stDownloadButton button { background:#22B59B; border:none; border-radius:999px; }
.stDownloadButton button p { color:#fff !important; }
[data-testid="stAlert"] { background:#E2F6F2; border-radius:14px; }

/* Layout polish: original mint / coral / neutral palette */
.stApp { color-scheme:light; --primary-color:#22B59B; }
.stApp, .stApp p, .stApp label, .stApp li, .stApp button,
.stApp input, .stApp textarea, .stApp h1, .stApp h2, .stApp h3,
[data-testid="stSidebar"] { font-family:'Pretendard','Noto Sans KR',sans-serif; letter-spacing:-.015em; }
.stApp p, .stApp li, .stApp label { line-height:1.55; word-break:keep-all; overflow-wrap:anywhere; }
.stApp h1, .stApp h2, .stApp h3 { color:#2B2F33; line-height:1.3; font-weight:600; }
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background:#fff; }
.block-container { max-width:1180px; padding-top:4.5rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:#F5F8FA; color:#2B2F33; }
[data-testid="stSidebarContent"] { background:#F5F8FA; }
[data-testid="stSidebarUserContent"] { padding-top:1.25rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap:.8rem; }
[data-testid="stSidebar"] hr { margin:.4rem 0; border-color:#DCE3E8; }
.page-head { gap:16px; margin-bottom:12px; }
.ph-title { font-size:clamp(1.65rem, 3vw, 2.25rem); line-height:1.2; letter-spacing:-.035em; }
.ph-sub { font-size:1.12rem; margin-top:7px; line-height:1.45; }
.ph-desc { margin-top:6px; line-height:1.6; word-break:keep-all; overflow-wrap:anywhere; max-width:76ch; }
.pill { margin:10px 6px 0 0; padding:4px 11px; line-height:1.4; color:#15897a !important; }
.sec-title { font-size:1.08rem; line-height:1.4; margin:5px 0 5px; gap:9px; }
.sec-no { flex:none; min-width:32px; padding:0 8px; }
.cap { margin:3px 0 7px; color:#65747f !important; font-size:.8rem; line-height:1.5; word-break:keep-all; overflow-wrap:anywhere; }
.mc-label, .v-lab { letter-spacing:.045em; color:#15897a !important; line-height:1.5; }
.mint-card { padding:17px 19px; margin-bottom:5px; border-radius:14px; }
.mc-value { font-size:clamp(1.7rem, 2.8vw, 2.35rem); overflow-wrap:anywhere; letter-spacing:-.035em; }
.mc-sub { line-height:1.5; word-break:keep-all; overflow-wrap:anywhere; }
.stat-row { gap:12px 22px; margin-top:11px; align-items:flex-start; }
.stat-row > div { flex:1 1 105px; min-width:0; }
.stat-num { font-size:clamp(1.25rem, 2.1vw, 1.8rem); letter-spacing:-.03em; overflow-wrap:anywhere; font-variant-numeric:tabular-nums; }
.stat-label { margin-top:3px; line-height:1.45; word-break:keep-all; overflow-wrap:anywhere; }
.note-card, .ok-card { margin-bottom:5px; line-height:1.6; padding:12px 15px; word-break:keep-all; overflow-wrap:anywhere; }
.legend { display:flex; flex-wrap:wrap; gap:5px 12px; margin:2px 0 4px; line-height:1.5; }
.lg { margin-right:0; }
.tbl { font-size:.82rem; line-height:1.45; table-layout:auto; }
.tbl th, .tbl td { padding:7px 8px; vertical-align:middle; word-break:keep-all; overflow-wrap:anywhere; }
.tbl td { font-variant-numeric:tabular-nums; }
.kv { grid-template-columns:minmax(88px, 108px) minmax(0, 1fr); font-size:.86rem; line-height:1.55; }
.kv dt, .kv dd { padding:9px 11px; word-break:keep-all; overflow-wrap:anywhere; }
.chk { margin:7px 0; gap:9px; line-height:1.6; font-size:.89rem; }
.chk > span:last-child { min-width:0; word-break:keep-all; overflow-wrap:anywhere; }
.fbar { grid-template-columns:76px minmax(0,1fr) 43px 24px; gap:6px; font-size:.82rem; }
.verdict { padding:14px 18px; gap:10px 20px; margin-top:6px; border-radius:14px; }
.v-main, .v-rest { flex-wrap:wrap; gap:7px 12px; }
.v-name { letter-spacing:-.025em; }
.v-meta { line-height:1.45; }
.steps { gap:6px; }
.step { padding:6px 10px; }
[data-testid="stImage"] img { max-width:100%; height:auto; border-radius:5px; }
[data-testid="stImageCaption"] { font-size:.8rem; color:#65747f; line-height:1.45; }
[data-testid="stCaptionContainer"] p { color:#65747f !important; font-size:.81rem; }
[data-testid="stHeader"] { background:#fff !important; }
[data-testid="stHeader"] button, [data-testid="stSidebar"] button { color:#2B2F33; }
[data-testid="stHeader"] svg, [data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarCollapsedControl"] svg { fill:currentColor; color:#2B2F33; }
[data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid #DCE3E8; }
[data-baseweb="tab-list"] button { padding:10px 8px; color:#4a5560; }
[data-baseweb="tab-list"] button p { font-size:.93rem; font-weight:500; letter-spacing:-.015em; }
[data-baseweb="tab-list"] button[aria-selected="true"] p { color:#15897a !important; font-weight:600; }
[data-baseweb="tab-highlight"] { background:#22B59B !important; }
/* Input mode: keep native radio geometry. The project's Streamlit light
   theme supplies the indicator colors without extra synthetic circles. */
[data-testid="stRadio"] [role="radiogroup"] { gap:10px 16px; flex-wrap:wrap; }
[data-testid="stRadio"] [role="radiogroup"] label p { color:#2B2F33 !important; }
[data-testid="stRadio"] [role="radiogroup"] :is(label:has(input[type="radio"]:checked),label[data-selected]:not([data-selected="false"])) p { color:#15897A !important; font-weight:600; }
[data-testid="stCheckbox"] label:has(input:checked) > div:first-child { background:#22B59B !important; border-color:#22B59B !important; }
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button,
[data-testid="stFileUploader"] button { border-radius:9px; border:1px solid #DCE3E8; background:#fff; color:#2B2F33; font-weight:600; }
[data-testid="stButton"] button:hover, [data-testid="stFileUploader"] button:hover { border-color:#22B59B; color:#15897a; }
[data-testid="stButton"] button[kind="primary"], [data-testid="stBaseButton-primary"],
[data-testid="stDownloadButton"] button { background:#22B59B !important; border-color:#22B59B !important; color:#fff !important; }
[data-testid="stButton"] button[kind="primary"] p, [data-testid="stBaseButton-primary"] p,
[data-testid="stDownloadButton"] button p { color:#fff !important; }
[data-testid="stButton"] button[kind="primary"]:hover:not(:disabled),
[data-testid="stBaseButton-primary"]:hover:not(:disabled),
[data-testid="stDownloadButton"] button:hover:not(:disabled) { background:#15897a !important; border-color:#15897a !important; }
[data-testid="stButton"] button:disabled { opacity:.55; cursor:not-allowed; }
[data-testid="stFileUploaderDropzone"] { background:#F5F8FA; border:1px dashed #DCE3E8; border-radius:12px; }
[data-testid="stFileUploaderDropzone"] small { color:#65747f; }
[data-baseweb="select"] > div { background:#fff; border-color:#DCE3E8; color:#2B2F33; }
/* Expanded/collapsed guide remains light even when browser prefers dark. */
[data-testid="stExpander"] details { border:1px solid #DCE3E8 !important; border-radius:10px; background:#FFFFFF !important; color:#2B2F33 !important; overflow:hidden; }
[data-testid="stExpander"] details > summary { background:#FFFFFF !important; color:#2B2F33 !important; }
[data-testid="stExpander"] details[open] > summary { background:#E2F6F2 !important; border-bottom:1px solid #DCE3E8 !important; }
[data-testid="stExpander"] details > summary:hover, [data-testid="stExpander"] details > summary:active { background:#E2F6F2 !important; color:#15897A !important; }
[data-testid="stExpander"] summary :is(p,span,div,svg) { color:inherit !important; }
[data-testid="stExpander"] summary:focus-visible { outline:2px solid #22B59B; outline-offset:-2px; }
[data-testid="stExpander"] [data-testid="stExpanderDetails"] { background:#FFFFFF !important; color:#2B2F33 !important; }
[data-testid="stExpander"] [data-testid="stCaptionContainer"] p { color:#555555 !important; opacity:1 !important; }

[data-testid="stAlert"] { line-height:1.55; }
/* Sidebar model information: always visible, no outer expander. */
.sb-model { color:#2B2F33; line-height:1.45; letter-spacing:-.015em; }
.sb-heading { text-align:center; font-size:1.13rem; font-weight:700; line-height:1.3; margin:0 0 10px; }
.sb-kicker { text-align:center; font-size:.78rem; font-weight:600; color:#15897a; margin-bottom:7px; }
.sb-metrics { background:#E2F6F2; border:1px solid #ccece5; border-radius:12px; padding:12px 10px; display:grid; grid-template-columns:1fr 1fr; gap:8px; }
.sb-metric { min-width:0; text-align:center; }
.sb-metric + .sb-metric { border-left:1px solid #c8e7df; padding-left:9px; }
.sb-metric-name { font-size:.72rem; color:#4a6762; font-weight:500; white-space:nowrap; }
.sb-metric-value { font-family:'Geologica','Pretendard',sans-serif; font-size:1.15rem; font-weight:600; letter-spacing:-.045em; color:#15897a; font-variant-numeric:tabular-nums; white-space:nowrap; margin-top:4px; }
.sb-small { text-align:center; color:#65747f; font-size:.75rem; line-height:1.5; margin:7px 0 0; word-break:keep-all; overflow-wrap:anywhere; }
.sb-section { font-size:.91rem; font-weight:700; margin:17px 0 6px; padding-top:11px; border-top:1px solid #DCE3E8; }
.sb-conditions { margin:0; padding:0; font-size:.79rem; }
.sb-condition { display:grid; grid-template-columns:minmax(0,1fr) max-content; align-items:center; gap:8px; padding:4px 0; border-bottom:1px solid #E7ECEF; }
.sb-condition:last-child { border-bottom:none; }
.sb-model .sb-condition dt { margin:0; padding:0; color:#55636d; font-size:.79rem !important; font-weight:400 !important; line-height:1.45 !important; white-space:nowrap; word-break:keep-all; overflow-wrap:normal; }
.sb-model .sb-condition dd { margin:0; padding:0; color:#55636d; font-size:.72rem !important; font-weight:400 !important; line-height:1.45 !important; text-align:right; white-space:nowrap; font-variant-numeric:tabular-nums; }
.sb-f1-wrap { width:100%; min-width:0; box-sizing:border-box; border:1px solid #DCE3E8; border-radius:10px; overflow-x:auto; background:#fff; }
.sb-model .sb-f1 { width:100% !important; min-width:14.5rem !important; table-layout:auto !important; display:table !important; border-collapse:collapse; border-spacing:0; font-size:.75rem; line-height:1.35; margin:0; }
.sb-model .sb-f1 th, .sb-model .sb-f1 td { box-sizing:border-box; padding:6px 6px !important; border:0; border-bottom:1px solid #E7ECEF; font-size:.75rem !important; line-height:1.35 !important; text-align:center !important; vertical-align:middle; white-space:nowrap; font-variant-numeric:tabular-nums; }
.sb-model .sb-f1 th:nth-child(1) { min-width:5.3rem; }
.sb-model .sb-f1 th:nth-child(2) { min-width:3.1rem; }
.sb-model .sb-f1 th:nth-child(3) { min-width:3.25rem; }
.sb-model .sb-f1 th:nth-child(4) { min-width:2.1rem; }
.sb-model .sb-f1 th { background:#E2F6F2; color:#15897a; font-weight:600; }
.sb-model .sb-f1 td { color:#2B2F33; }
.sb-model .sb-f1 tr:nth-child(even) td { background:#F5F8FA; }
.sb-model .sb-f1 tr:last-child td { border-bottom:0; }
@media (max-width:760px) {
    .block-container { padding-left:1rem; padding-right:1rem; }
    .page-head { gap:12px; }
    .stat-row { gap:10px 14px; }
    .tbl th, .tbl td { padding:6px 5px; }
}


/* Font consistency: keep the original Pretendard / Geologica design. */
:root {
    --wafer-body-font: 'Pretendard', 'Nanum Gothic', 'NanumGothic', 'Malgun Gothic', 'Noto Sans KR', sans-serif;
    --wafer-display-font: 'Geologica', var(--wafer-body-font);
}
.stApp, [data-testid="stSidebar"], [data-testid="stMain"],
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"],
[data-testid="stWidgetLabel"], [data-testid="stFileUploader"],
[data-baseweb="select"], [data-baseweb="popover"], [role="listbox"], [role="option"],
.stApp p, .stApp label, .stApp li, .stApp button, .stApp input,
.stApp textarea, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
[data-baseweb="tab-list"] button p {
    font-family: var(--wafer-body-font) !important;
    letter-spacing: -0.015em;
}
.ph-title, .sec-no, .mc-value, .stat-num, .v-name, .sb-metric-value {
    font-family: var(--wafer-display-font) !important;
}


/* Model sidebar: readable sizes, compact spacing, centered when it fits. */
/* Expanded desktop sidebar: keep its actual content wide enough for all four table columns.
   The collapsed sidebar and mobile overlay retain Streamlit's own sizing. */
@media (min-width:768px) {
    [data-testid="stSidebar"][aria-expanded="true"],
    [data-testid="stSidebar"]:not([aria-expanded="false"]):has([data-testid="stSidebarUserContent"]) { min-width:21rem !important; }
    [data-testid="stSidebar"][aria-expanded="false"] { min-width:0 !important; }
}
[data-testid="stSidebar"] .sb-model { width:100%; min-width:0; box-sizing:border-box; }
@media (max-width:767px) {
    .sb-model .sb-condition dt { white-space:normal; }
}

[data-testid="stSidebarContent"] { display:flex; flex-direction:column; overflow-y:auto; }
[data-testid="stSidebarHeader"] { flex-shrink:0; }
[data-testid="stSidebarUserContent"] {
    flex:0 0 auto; margin-block:auto; padding:0.55rem 1rem 0.8rem !important;
}
@media (max-height:760px) {
    [data-testid="stSidebarUserContent"] { margin-block:0; }
}
/* Grad-CAM: two visual references, then a full-width metric card. */
.cam-panel-title { text-align:center; font-size:.94rem; font-weight:600; color:#2B2F33; margin:0 0 8px; }
[data-testid="stColumn"]:has(.cam-panel-title) [data-testid="stImage"] {
    display:flex; justify-content:center; width:100%;
}
.cam-scale { width:300px; max-width:100%; margin:4px auto 0; }
.cam-scale-bar { height:9px; border-radius:5px; background:linear-gradient(90deg,#00007f,#0000ff,#00ffff,#ffff00,#ff0000,#7f0000); }
.cam-scale-labels { display:flex; justify-content:space-between; color:#65747f; font-size:.76rem; margin-top:4px; }
.attention-card { background:#E2F6F2; border:1px solid #ccece5; border-radius:16px; padding:20px 24px; margin:16px 0 3px; }
.attention-title { color:#15897a; font-size:1.04rem; font-weight:600; margin:0 0 13px; }
.attention-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:16px; }
.attention-cell { min-width:0; padding:3px 4px; }
.attention-cell + .attention-cell { border-left:1px solid #c8e7df; padding-left:18px; }
.attention-value { font-family:var(--wafer-display-font); color:#15897a; font-size:clamp(1.7rem,3vw,2.35rem); font-weight:600; line-height:1.2; font-variant-numeric:tabular-nums; letter-spacing:-.035em; }
.attention-label { margin-top:6px; color:#2B2F33; font-size:.93rem; font-weight:500; line-height:1.4; word-break:keep-all; }
.attention-desc { font-size:.76rem; color:#55636d; margin-top:3px; line-height:1.4; word-break:keep-all; }
@media (max-width:700px) {
    .attention-card { padding:15px; }
    .attention-grid { grid-template-columns:1fr; gap:10px; }
    .attention-cell + .attention-cell { border-left:0; border-top:1px solid #c8e7df; padding:12px 4px 3px; }
}


/* Final layout: shared chart rows, aligned CAM visuals, process and yield cards. */
.sec-title { font-size:1.15rem; margin:7px 0 9px; }
/* Additional space only at the start of a new analysis section. */
.sec-title.sec-separated { margin-top:16px; }
.analysis-subheading { margin:16px 0 5px; font-size:1rem; font-weight:700; line-height:1.5; color:#2B2F33; }
.cam-figure { width:320px; max-width:100%; margin:0 auto; }
.cam-figure img { display:block; width:100%; height:auto; image-rendering:auto; }
.cam-figure .cam-scale { width:100%; max-width:none; margin:10px 0 0; }
.cam-figure .cam-panel-title { margin:0 0 10px; }
.cam-scale-labels { gap:5px; font-size:.78rem; white-space:nowrap; }
.metric-bars { display:grid; gap:12px; padding:4px 0 8px; }
.metric-bar-row { display:grid; grid-template-columns:minmax(70px,100px) minmax(0,1fr) minmax(64px,100px); gap:12px; align-items:center; }
.metric-bar-name { font-size:.93rem; color:#2B2F33; white-space:nowrap; }
.metric-bar-track { height:20px; background:#EEF2F5; border-radius:5px; overflow:hidden; }
.metric-bar-fill { display:block; height:100%; border-radius:5px; }
.metric-bar-value { text-align:right; font-size:.86rem; color:#2B2F33; font-variant-numeric:tabular-nums; white-space:nowrap; }
/* Process origin: shared-height cards, independently equal body rows. */
.process-layout { display:grid; gap:28px; width:100%; color:#2B2F33; container-type:inline-size; }
.process-layout, .process-layout * { box-sizing:border-box; }
.process-hero { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); align-items:stretch;
    gap:0; background:#E2F6F2; border-radius:18px; padding:20px 24px; }
.process-hero-pattern { display:flex; flex-direction:column; justify-content:center; min-width:0; padding-right:20px; }
.process-hero-principle { display:flex; flex-direction:column; justify-content:center; gap:7px; min-width:0;
    border-left:1px solid #B8DCD4; padding-left:20px; }
.process-hero-principle .process-panel-title { padding:0; border:0; text-align:left; }
.process-hero .mc-sub, .process-copy { font-size:.94rem; line-height:1.65; word-break:keep-all; overflow-wrap:anywhere; }
.process-candidate-title { font-size:1.15rem; font-weight:600; line-height:1.4; color:#2B2F33 !important; margin:0 0 9px; }
.process-steps { display:flex; flex-wrap:wrap; align-items:center; gap:9px; margin:0; }
.process-chip { display:inline-flex; align-items:center; justify-content:center; min-height:42px;
    padding:9px 16px; background:#E2F6F2; color:#15897a; border:1px solid #ccece5;
    border-radius:9px; font-size:.95rem; font-weight:600; line-height:1.4;
    text-align:center; white-space:normal; word-break:keep-all; }
.process-empty { font-size:.9rem; color:#65747f; line-height:1.5; }
.process-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px; align-items:stretch; }
.process-panel { min-width:0; display:grid; grid-template-rows:auto 1fr; padding:16px 20px 8px;
    border:1px solid #C8E7DF; border-radius:12px; background:#E2F6F2; color:#2B2F33;
    line-height:1.55; word-break:keep-all; overflow-wrap:anywhere; text-align:center; }
.process-panel-title { font-size:1.05rem; font-weight:600; line-height:1.4; margin:0;
    padding:0 0 12px; border-bottom:1px solid #C8E7DF; color:#15897a; text-align:center; }
.process-list { display:grid; grid-auto-rows:minmax(min-content,1fr); min-width:0; gap:0; margin:0; padding:0; }
.process-item { display:flex; flex-direction:column; align-items:center; justify-content:center;
    min-width:0; padding:11px 4px; gap:3px; font-size:.94rem; line-height:1.55; margin:0; text-align:center; }
.process-item + .process-item { border-top:1px solid #C8E7DF; }
.process-item-name { font-weight:600; }
.process-layout :is(.process-item-name,.process-item-copy,.process-copy,.mc-sub,.process-empty) { color:#555555 !important; }
@container (max-width:540px) {
    .process-grid, .process-hero { grid-template-columns:1fr; }
    .process-hero-pattern { padding-right:0; padding-bottom:14px; }
    .process-hero-principle { border-left:0; border-top:1px solid #B8DCD4; padding:14px 0 0; }
}
.yield-track { display:flex; height:15px; border-radius:8px; overflow:hidden; background:#EEF2F5; margin:13px 0 18px; }
.yield-track span { display:block; height:100%; }
.yield-main { font-family:var(--wafer-display-font); color:#15897a; font-size:clamp(2rem,4vw,3rem); line-height:1.15; font-weight:600; margin:5px 0; }
.zone-diagram { max-width:240px; width:100%; margin:0 auto; }
.zone-diagram img { display:block; width:100%; height:auto; }
.zone-diagram-caption { text-align:center; margin-top:6px; color:#65747f; font-size:.82rem; }
@media (max-width:700px) {
    .metric-bar-row { grid-template-columns:72px minmax(0,1fr) 79px; gap:8px; }
    .metric-bar-name,.metric-bar-value { font-size:.8rem; }
    .metric-bar-track { height:17px; }
}


/* Only the uploader's light-surface text: override inherited dark-theme colors. */
[data-testid="stFileUploaderDropzone"],
[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stFileUploaderDropzone"] [data-testid="stFileUploaderDropzoneInstructions"] *,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] small *,
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] p { color:#000000 !important; }
[data-testid="stFileUploaderDropzone"] button { color:#2B2F33 !important; }
/* Yield: shared SVG/HTML canvas so chart and zone panels align independently of Streamlit theme. */
.yield-distribution { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; width:100%; container-type:inline-size; }
.yield-dist-panel { box-sizing:border-box; min-width:0; background:#FFFFFF; border:1px solid #DCE3E8;
    border-radius:12px; padding:12px 12px 8px; }
.yield-dist-title { color:#2B2F33; font-size:.95rem; font-weight:600; text-align:center; line-height:1.5; margin-bottom:8px; }
.yield-dist-panel svg { display:block; width:100%; height:auto; font-family:var(--wafer-body-font, 'Pretendard', sans-serif); }
.yield-dist-panel svg text { fill:#55636d; }
.yield-zone-wrap { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1.65fr); align-items:center; gap:24px; width:100%; }
.yield-zone-wrap > * { min-width:0; }
.yield-zone-wrap .metric-bars { padding:0; gap:16px; }
.yield-zone-wrap .zone-diagram { display:flex; flex-direction:column; justify-content:center; }
@media (max-width:700px) {
    .yield-distribution, .yield-zone-wrap { grid-template-columns:1fr; }
}

/* Only the analysis / PDF action row. Keep native Streamlit widgets and state. */
.wafer-action-marker,
:is([data-testid="stElementContainer"], [data-testid="element-container"], .element-container):has(.wafer-action-marker) {
    display:none !important;
}
[data-testid="stHorizontalBlock"]:has(> :is([data-testid="stColumn"], [data-testid="column"]) :is(.wafer-action-marker, .st-key-layout02_analyze)) {
    display:flex !important; flex-wrap:wrap !important; justify-content:flex-start !important;
    align-items:center !important; gap:8px !important;
}
[data-testid="stHorizontalBlock"]:has(> :is([data-testid="stColumn"], [data-testid="column"]) :is(.wafer-action-marker, .st-key-layout02_analyze)) > :is([data-testid="stColumn"], [data-testid="column"]) {
    flex:0 0 auto !important; width:max-content !important; min-width:0 !important; max-width:100%;
}
[data-testid="stHorizontalBlock"]:has(> :is([data-testid="stColumn"], [data-testid="column"]) :is(.wafer-action-marker, .st-key-layout02_analyze)) button {
    white-space:nowrap; min-height:2.5rem;
}
[data-testid="stHorizontalBlock"]:has(> :is([data-testid="stColumn"], [data-testid="column"]) :is(.wafer-action-marker, .st-key-layout02_analyze)) button p {
    white-space:nowrap; overflow-wrap:normal; font-size:.95rem;
}
/* Align the upload readiness details within their own preview row. */
.upload-ready { text-align:center; width:100%; color:#2B2F33; }
.upload-ready-title { font-size:1rem; font-weight:600; line-height:1.5; margin:0 0 10px; }
.upload-ready .legend { justify-content:center; margin:0 0 8px; }
.upload-ready-caption { color:#65747f; font-size:.81rem; line-height:1.5; }
[data-testid="stHorizontalBlock"]:has(.upload-ready) { align-items:center !important; }
/* Match the single-image action to the displayed 180px upload preview. */
[data-testid="stHorizontalBlock"] > :is([data-testid="stColumn"], [data-testid="column"]):has(.wafer-action-marker.wafer-preview-action) {
    flex:0 1 180px !important; width:180px !important; max-width:100% !important;
}
:is([data-testid="stColumn"], [data-testid="column"]):has(.wafer-preview-action) [data-testid="stButton"],
:is([data-testid="stColumn"], [data-testid="column"]):has(.wafer-preview-action) [data-testid="stButton"] button {
    width:100% !important; max-width:100% !important; box-sizing:border-box;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

st.markdown(f"""
<div class="page-head">
  <div class="accent-bar"></div>
  <div>
    <div class="ph-title">Wafer Map Classifier</div>
    <div class="ph-sub">웨이퍼맵 불량 패턴 자동 분류</div>
    <div class="ph-desc">WM-811K로 학습한 CNN이 불량 패턴을 분류하고,
      예측에 기여한 영역과 관련 공정 원인 후보를 함께 보여줍니다</div>
    <div><span class="pill">{esc(TAGLINE)}</span><span class="pill">{esc(TEAM)}</span></div>
  </div>
</div>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# 화면 조각
# ------------------------------------------------------------------
def section(title, *, separated=False):
    cls = "sec-title sec-separated" if separated else "sec-title"
    st.markdown(f'<div class="{cls}">{esc(title)}</div>',
                unsafe_allow_html=True)


def cap(text):
    st.markdown(f'<div class="cap">{esc(text)}</div>', unsafe_allow_html=True)


def stat_card(items, label=None):
    cells = "".join(
        f'<div><div class="stat-num{" bad" if bad else ""}">{esc(str(num))}</div>'
        f'<div class="stat-label">{esc(lab)}</div></div>' for num, lab, bad in items)
    head = f'<div class="mc-label">{esc(label)}</div>' if label else ""
    st.markdown(f'<div class="mint-card">{head}<div class="stat-row">{cells}</div></div>',
                unsafe_allow_html=True)


def html_table(df, hl=None, hl_mint=None, left_cols=()):
    head = "".join(f'<th class="l">{esc(str(c))}</th>' if c in left_cols
                   else f"<th>{esc(str(c))}</th>" for c in df.columns)
    rows = ""
    for i, row in enumerate(df.itertuples(index=False)):
        cls = ""
        if hl is not None and i == hl:
            cls = ' class="hl"'
        elif hl_mint is not None and i == hl_mint:
            cls = ' class="hlm"'
        tds = "".join(f'<td class="l">{esc(str(v))}</td>' if df.columns[j] in left_cols
                      else f"<td>{esc(str(v))}</td>" for j, v in enumerate(row))
        rows += f"<tr{cls}>{tds}</tr>"
    st.markdown(f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>',
                unsafe_allow_html=True)


def check_list(lines):
    st.markdown("".join(f'<div class="chk"><span class="chk-dot">✓</span><span>{esc(t)}</span></div>'
                        for t in lines), unsafe_allow_html=True)


def style_chart(chart):
    return (chart.configure_view(strokeWidth=0)
                 .configure_axis(labelColor="#555", titleColor="#65747f", domainColor=LIGHT,
                                 tickColor=LIGHT, gridColor="#EEF2F5", labelFont="Pretendard",
                                 titleFont="Pretendard", labelFontSize=12, titleFontSize=12)
                 .configure_text(font="Pretendard"))


def legend_row():
    items = zip(M.DISPLAY_COLORS, ["웨이퍼 바깥", "정상 die", "불량 die"])
    html = "".join(
        f'<span class="lg"><i style="background:rgb({int(c[0])},{int(c[1])},{int(c[2])})"></i>{n}</span>'
        for c, n in items)
    st.markdown(f'<div class="legend">{html}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_gradcam(arr_bytes, class_idx):
    """재실행할 때마다 Grad-CAM을 다시 계산하지 않도록 캐시한다."""
    a = np.frombuffer(arr_bytes, dtype=np.uint8).reshape(64, 64)
    return M.compute_gradcam(a, class_idx)


@st.cache_data(show_spinner=False, max_entries=6)
def cached_pdf(orig_png, arr_bytes, probs_bytes, top, normal, defect, total, cam_bytes):
    """같은 웨이퍼에 대해 PDF를 매번 새로 만들지 않도록 캐시한다."""
    from io import BytesIO
    from PIL import Image

    a = np.frombuffer(arr_bytes, dtype=np.uint8).reshape(64, 64)
    pr = np.frombuffer(probs_bytes, dtype=np.float32)
    zs = M.zone_yield(a) if total else []
    sm = R.build_summary(normal / total * 100, defect, zs, M.CLASSES[top]) if total else []
    c = np.frombuffer(cam_bytes, dtype=np.float32).reshape(64, 64) if cam_bytes is not None else None
    ev = M.cam_evidence(a, c) if c is not None else None
    orig = Image.open(BytesIO(orig_png))
    return R.build_pdf(orig, a, pr, top, normal, defect, total, zs, sm, c, ev)


def png_bytes(img):
    from io import BytesIO
    buf = BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def image_uri(img):
    from base64 import b64encode
    return "data:image/png;base64," + b64encode(png_bytes(img)).decode("ascii")


def metric_bars_html(rows, maximum=1.0):
    """Display existing numeric results without changing their values or normalization."""
    parts = []
    for name, value, label, color in rows:
        valid = value is not None and np.isfinite(value)
        width = float(np.clip(value / maximum * 100, 0, 100)) if valid else 0.0
        parts.append(f'<div class="metric-bar-row"><span class="metric-bar-name">{esc(str(name))}</span>'
                     f'<div class="metric-bar-track"><span class="metric-bar-fill" style="width:{width:.6f}%;background:{color}"></span></div>'
                     f'<span class="metric-bar-value">{esc(str(label))}</span></div>')
    return '<div class="metric-bars">' + ''.join(parts) + '</div>'


def metric_bars(rows, maximum=1.0):
    st.markdown(metric_bars_html(rows, maximum), unsafe_allow_html=True)


def cam_figure(img, title, show_scale=False):
    scale = ('<div class="cam-scale"><div class="cam-scale-bar"></div>'
             '<div class="cam-scale-labels"><span>상대 중요도 낮음</span><span>상대 중요도 높음</span></div></div>') if show_scale else ''
    st.markdown(f'<div class="cam-figure"><div class="cam-panel-title">{esc(title)}</div>'
                f'<img src="{image_uri(img)}" alt="{esc(title)}">{scale}</div>', unsafe_allow_html=True)


def zone_diagram(worst_name):
    """Schematic only: radial thirds, not a second measured yield map."""
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (360, 360), "white")
    draw = ImageDraw.Draw(image)
    colors = {"가장자리": "#BFE8DF", "중간부": "#7CCFBE", "중심부": ACCENT}
    for name, radius in [("가장자리", 168), ("중간부", 112), ("중심부", 56)]:
        draw.ellipse((180-radius, 180-radius, 180+radius, 180+radius),
                     fill=CORAL if name == worst_name else colors[name], outline="white", width=3)
    return image



# Labels refer to the existing knowledge text. No process probability is inferred.
# None marks explanatory statements which are not actual cause candidates.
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


def process_item_html(pattern, kind, items):
    lookup = PROCESS_ITEM_LABELS.get(pattern, {}).get(kind, {})
    grouped = []
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        label = lookup.get(text, "공정 공통 · 미특정")
        if label is None:
            continue
        # Group adjacent checks for the same process, retaining their exact original wording.
        if kind == "checks" and grouped and grouped[-1][0] == label:
            grouped[-1][1].append(text)
        else:
            grouped.append((label, [text]))
    if not grouped:
        return '<div class="process-item"><span class="process-item-copy">특정 원인 후보를 제시하기 어렵습니다.</span></div>'
    return ''.join(
        f'<div class="process-item"><div class="process-item-name">{esc(label)}</div>'
        f'<div class="process-item-copy">{esc(" · ".join(texts))}</div></div>'
        for label, texts in grouped)


def distribution_chart_html(counts, title, max_count):
    """Theme-independent SVG chart; both charts use identical integer axes and geometry."""
    import math
    counts = [int(v) for v in counts]
    # Shared upper bound and integer tick step; all counts remain unchanged.
    step = max(1, math.ceil(max_count / 4))
    upper = step * math.ceil(max_count / step)
    x0, y0, w, h = 48, 12, 360, 156
    dx = w / len(counts)
    ticks = []
    for tick in range(0, upper + 1, step):
        y = y0 + h - tick / upper * h
        ticks.append(f'<line x1="{x0}" x2="{x0+w}" y1="{y:.2f}" y2="{y:.2f}" stroke="#E3E9ED"/>'
                     f'<text x="{x0-7}" y="{y+4:.2f}" font-size="11" text-anchor="end">{tick}</text>')
    bars = []
    for i, count in enumerate(counts):
        height = count / upper * h
        x = x0 + i * dx + dx * .12
        y = y0 + h - height
        bars.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{dx*.76:.2f}" height="{height:.2f}" fill="{CORAL}">'
                    f'<title>셀 위치 {i+1}: 불량 셀 {count}개</title></rect>')
    xlabels = []
    for position in [1, 16, 32, 48, 64]:
        x = x0 + (position-.5)*dx
        xlabels.append(f'<text x="{x:.2f}" y="184" font-size="11" text-anchor="middle">{position}</text>')
    svg = (f'<svg viewBox="0 0 420 212" role="img" aria-label="{esc(title)}" xmlns="http://www.w3.org/2000/svg">'
           '<rect width="420" height="212" fill="#FFFFFF"/>' + ''.join(ticks) + ''.join(bars) +
           f'<path d="M{x0} {y0}V{y0+h}H{x0+w}" fill="none" stroke="#C9D3DB"/>' + ''.join(xlabels) +
           '<text x="228" y="204" font-size="11" text-anchor="middle">셀 위치</text>'
           '<text transform="translate(13 90) rotate(-90)" font-size="11" text-anchor="middle">불량 셀 수</text></svg>')
    return (f'<div class="yield-dist-panel"><div class="yield-dist-title">{esc(title)}</div>{svg}</div>')


# 입력 적합성 및 분류 보류 기준 (E 모델, 64×64)
# 14: E 학습셋의 최소 불량 셀 수. 점수 기준은 시연용 운영 규칙이며 보정된 확률이 아니다.
MIN_DEFECT_CELLS = 14
MIN_TOP_SCORE = 0.50
MIN_SCORE_MARGIN = 0.20


def input_status(a):
    if a is None or a.shape != (64, 64) or not np.isin(a, [0, 1, 2]).all() or not np.any(a > 0):
        return "invalid"
    n = int(np.count_nonzero(a == 2))
    return "clean" if n == 0 else "sparse" if n < MIN_DEFECT_CELLS else "eligible"


def score_status(scores):
    p = np.asarray(scores, dtype=float)
    if p.shape != (len(M.CLASSES),) or not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1) or not np.isclose(p.sum(), 1.0, atol=1e-5):
        return "invalid"
    values = np.sort(p)
    if values[-1] < MIN_TOP_SCORE or values[-1] - values[-2] < MIN_SCORE_MARGIN:
        return "uncertain"
    return "accepted"


def format_score(p):
    """표시 정밀도만 조정한다. 실제 Softmax 점수는 변경하지 않는다."""
    percent = float(p) * 100
    if percent >= 99.995:
        return "99.99% 초과"
    if percent < 0.0001:
        return "0.0001% 미만"
    return f"{percent:.4f}%" if percent < 0.01 else f"{percent:.2f}%"


def clear_report():
    st.session_state.pop("report_key", None)
    st.session_state.pop("report_bytes", None)


# ------------------------------------------------------------------
# 입력: 업로드 또는 직접 그리기
# ------------------------------------------------------------------
_PAINTER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wafer_painter")
# 폴더가 빠진 채 배포돼도 앱 전체가 멈추지 않게 한다 (그리기 기능만 꺼진다)
_painter = None
if os.path.isfile(os.path.join(_PAINTER_DIR, "index.html")):
    _painter = components.declare_component("wafer_painter", path=_PAINTER_DIR)

# MAIN_INPUT_ANALYSIS_V2
section("입력 방법")
mode = st.radio("입력 방법", ["이미지 업로드", "직접 그리기", "ZIP 일괄 분석"],
                horizontal=True, label_visibility="collapsed", key="main_input_mode")

arr = None
orig_img = None

if mode == "이미지 업로드":
    file = st.file_uploader("웨이퍼맵 이미지 (PNG/JPG)", type=["png", "jpg", "jpeg"])
    if file is not None:
        from PIL import Image
        try:
            orig_img = Image.open(file)
            arr = M.image_to_wafer_array(orig_img)
        except (ValueError, OSError) as e:
            st.error(f"이미지 입력 오류: {e}")
    with st.expander("지원 이미지 형식 안내", expanded=False):
        st.caption("웨이퍼맵 원본 PNG/JPG를 권장합니다. 아래 두 색상 체계를 지원합니다.")
        for palette, label in [(M.REF_COLORS, "WM-811K 표시 색상"), (M.DISPLAY_COLORS, "웹사이트 표시 색상")]:
            st.caption(label)
            for c, name in zip(palette, ["웨이퍼 외부", "정상 die", "불량 die"]):
                rgb = ",".join(str(int(v)) for v in c)
                st.markdown(f'<div style="display:flex;align-items:center;gap:8px;font-size:.82rem;color:#2B2F33"><span style="display:inline-block;width:15px;height:15px;border-radius:3px;border:1px solid #DCE3E8;background:rgb({rgb})"></span>{name}</div>', unsafe_allow_html=True)
        st.caption("다른 팔레트나 사진은 정확히 인식하지 못할 수 있습니다.")
elif mode == "직접 그리기":
    st.caption("캔버스에 직접 그리거나 예시 패턴을 선택하세요. 입력 해상도는 64 × 64입니다.")

# SIDEBAR_MODEL_INFO_V3 — 주요 모델 정보만 상시 표시
with st.sidebar:
    info = K.MODEL_INFO
    condition_items = [
        ("전체 데이터", f"{info['total_selected']:,}장"),
        ("학습 데이터", f"{info['train_count']:,}장"),
        ("검증 데이터", f"{info['val_count']:,}장"),
        ("테스트 데이터", f"{info['test_count']:,}장"),
        ("입력 해상도", f"{info['size']} × {info['size']}"),
        ("최대 / 최적 Epoch", f"{info['epochs_max']} / {info['best_epoch']}"),
        ("최고 검증 Macro F1", f"{info['best_val_macro_f1']:.4f}"),
    ]
    condition_html = "".join(
        f'<div class="sb-condition"><dt>{esc(label)}</dt><dd>{esc(value)}</dd></div>'
        for label, value in condition_items
    )
    f1_rows = "".join(
        f'<tr><td>{esc(c)}</td><td>{K.PATTERNS[c]["f1"]:.3f}</td>'
        f'<td>{K.PATTERNS[c]["test_n"]:,}</td><td>{esc(str(K.family_of(c)["code"]))}</td></tr>'
        for c in K.CLASS_ORDER_BY_F1
    )
    st.markdown(f"""
<div class="sb-model">
  <div class="sb-heading">모델 정보</div>
  <div class="sb-kicker">최종 E 모델 · Test Set</div>
  <div class="sb-metrics">
    <div class="sb-metric"><div class="sb-metric-name">Accuracy</div><div class="sb-metric-value">{K.MODEL_ACC*100:.2f}%</div></div>
    <div class="sb-metric"><div class="sb-metric-name">Macro F1</div><div class="sb-metric-value">{K.MODEL_MACRO_F1:.4f}</div></div>
  </div>
  <div class="sb-small">테스트 {K.TEST_TOTAL:,}장 · 분류 대상 {len(M.CLASSES)}종</div>
  <div class="sb-section">학습 조건</div>
  <dl class="sb-conditions">{condition_html}</dl>
  <div class="sb-section">클래스별 F1 Score</div>
  <div class="sb-f1-wrap"><table class="sb-f1"><thead><tr><th>패턴</th><th>F1</th><th>표본</th><th>계열</th></tr></thead><tbody>{f1_rows}</tbody></table></div>
</div>
""", unsafe_allow_html=True)

# ZIP 일괄 분석: 기존 단일 분석 흐름과 독립적으로 실행한다.
if mode == "ZIP 일괄 분석":
    import hashlib
    import zipfile
    import wafer_batch as B

    # 입력 모드 변경 시 기존 단일 분석 결과 및 PDF를 무효화한다.
    st.session_state.pop("layout02_input_key", None)
    st.session_state.pop("layout02_submitted_key", None)
    clear_report()
    batch_file = st.file_uploader("웨이퍼맵 압축 파일 (ZIP)", type=["zip"], key="wafer_batch_zip")
    st.caption("PNG/JPG/JPEG 이미지 일괄 분석 · 최대 5,000장 · 상세 결과는 Excel로 제공됩니다.")
    batch_blob = batch_file.getvalue() if batch_file is not None else None
    batch_key = (batch_file.name, hashlib.sha256(batch_blob).hexdigest()) if batch_blob is not None else None
    if st.session_state.get("wafer_batch_key") != batch_key:
        st.session_state["wafer_batch_key"] = batch_key
        st.session_state.pop("wafer_batch_result", None)
    batch_action, batch_download = st.columns(2, gap="small")
    with batch_action:
        st.markdown('<span class="wafer-action-marker" aria-hidden="true"></span>', unsafe_allow_html=True)
        batch_clicked = st.button("일괄 분류 및 분석 시작", type="primary", disabled=batch_blob is None,
                                  key="wafer_batch_analyze", use_container_width=False)
    with batch_download:
        batch_slot = st.empty()
    if batch_clicked and batch_blob is not None:
        st.session_state.pop("wafer_batch_result", None)
        bar = st.progress(0, text="ZIP 파일 확인 중")
        def batch_progress(done, total):
            bar.progress(done / total, text=f"일괄 분석 진행 중 · {done:,} / {total:,}장")
        try:
            rows = B.analyze_zip(batch_blob, input_status, score_status, MIN_DEFECT_CELLS,
                                 MIN_TOP_SCORE, MIN_SCORE_MARGIN, progress=batch_progress)
            bar.progress(1.0, text="엑셀 보고서 생성 중")
            excel = B.export_excel(rows, batch_file.name, PROCESS_ITEM_LABELS, MIN_DEFECT_CELLS,
                                   MIN_TOP_SCORE, MIN_SCORE_MARGIN)
            st.session_state["wafer_batch_result"] = (B.summarize(rows), excel)
        except ImportError as e:
            st.error(f"엑셀 생성 라이브러리를 확인하세요: {e}. PowerShell에서 python -m pip install xlsxwriter 실행 후 다시 시도하세요.")
        except (ValueError, OSError, zipfile.BadZipFile) as e:
            st.error(f"ZIP 일괄 분석 오류: {e}")
        except Exception as e:
            st.error(f"일괄 분석 또는 엑셀 생성 중 오류: {e}")
        finally:
            bar.empty()
    batch_result = st.session_state.get("wafer_batch_result")
    if batch_result is not None:
        batch_summary, excel = batch_result
        batch_slot.download_button("엑셀 다운로드", data=excel,
                                   file_name="wafer_batch_results.xlsx",
                                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                   key="wafer_batch_excel", use_container_width=False)
        section("일괄 분석 결과", separated=True)
        batch_items = [("전체 이미지", batch_summary["total"])] + [(name, batch_summary["counts"][name]) for name in B.STATES]
        st.markdown('<div class="mint-card"><div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(95px,1fr));gap:18px 12px;text-align:center">' + ''.join(
            f'<div><div class="stat-label" style="color:#555555">{esc(name)}</div><div class="stat-num" style="color:{"#F16951" if name in (B.BAD,B.MODEL_ERROR) else "#15897A"};margin-top:5px">{count:,}장</div></div>'
            for name,count in batch_items) + '</div></div>', unsafe_allow_html=True)
        section("클래스별 분류 현황", separated=True)
        pattern_counts = batch_summary["patterns"]
        class_counts = [(name, int(pattern_counts.get(name, 0))) for name in M.CLASSES]
        max_count = max(1, max(count for _, count in class_counts))
        metric_bars([(name, count, f"{count:,}장", "#22B59B")
                     for name, count in class_counts], maximum=max_count)
        cap("CNN 분류 완료 건수 기준 · 막대 길이는 최다 분류 클래스의 건수 대비 비율입니다.")
        cap("상세 분류 결과, 공정 원인 후보 및 64×64 입력 기준 추정 수율은 엑셀에서 확인할 수 있습니다.")
    st.stop()
else:
    st.session_state.pop("wafer_batch_key", None)
    st.session_state.pop("wafer_batch_result", None)

YIELD_GOOD, YIELD_WARN = R.YIELD_GOOD, R.YIELD_WARN

# 그리기 모드는 본문 맨 위에 캔버스를 둔다
if mode == "직접 그리기" and _painter is None:
    st.error("그리기 기능 파일(wafer_painter/index.html)을 찾지 못했습니다. "
             "GitHub 저장소에 wafer_painter 폴더가 올라가 있는지 확인하세요. "
             "그동안은 '이미지 업로드'로 사용할 수 있습니다.")
elif mode == "직접 그리기":
    st.markdown("**웨이퍼에 직접 그리기 · 64 × 64 고정**")
    # 위젯의 최신 값이 있으면 먼저 사용한다. iframe이 새로 생성될 때도
    # 이전 rerun의 저장값보다 현재 그림을 우선 복원한다.
    painter_value = st.session_state.get("painter")
    restore_grid = st.session_state.get("painter_grid")
    if isinstance(painter_value, dict) and painter_value.get("grid"):
        restore_grid = painter_value["grid"]
    drawn = _painter(key="painter", restore=restore_grid, default=None)
    if drawn and drawn.get("grid"):
        st.session_state["painter_grid"] = drawn["grid"]
    saved = st.session_state.get("painter_grid")
    if saved:
        try:
            arr = M.grid_string_to_array(saved, 64)
            orig_img = M.display_image(arr, 256)
        except ValueError as e:
            st.error(str(e))
    else:
        st.info("캔버스에 불량 die를 칠하거나 예시 패턴을 선택한 후 분석을 시작하세요.")


# ------------------------------------------------------------------
# 추론
# ------------------------------------------------------------------
# 입력을 수정하거나 모드를 변경하면 이전 결과를 무효화한다.
import hashlib
status = input_status(arr)
input_valid = status != "invalid"
if arr is not None and not input_valid:
    st.warning("유효한 64×64 웨이퍼 영역을 인식하지 못했습니다. 입력을 확인하세요.")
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
        items = zip(M.DISPLAY_COLORS, ["웨이퍼 바깥", "정상 die", "불량 die"])
        legend_html = "".join(
            f'<span class="lg"><i style="background:rgb({int(c[0])},{int(c[1])},{int(c[2])})"></i>{n}</span>'
            for c, n in items)
        st.markdown(f"""
<div class="upload-ready">
  <div class="upload-ready-title">분석 준비 완료</div>
  <div class="legend">{legend_html}</div>
  <div class="upload-ready-caption">분류 및 분석 시작 버튼을 누르면 분석 결과를 확인할 수 있습니다.</div>
</div>""", unsafe_allow_html=True)
# 분석 시작과 PDF 버튼은 한 줄에 배치한다. PDF 자리는 승인된 분석 후에만 채운다.
analyze_col, pdf_col = st.columns(2, gap="small")
with analyze_col:
    match_preview_width = mode == "이미지 업로드" and input_valid
    action_class = "wafer-action-marker wafer-preview-action" if match_preview_width else "wafer-action-marker"
    st.markdown(f'<span class="{action_class}" aria-hidden="true"></span>', unsafe_allow_html=True)
    analyze_clicked = st.button("분류 및 분석 시작", type="primary", disabled=not input_valid,
                                key="layout02_analyze", use_container_width=match_preview_width)
with pdf_col:
    pdf_button_slot = st.empty()
if analyze_clicked and input_valid:
    st.session_state["layout02_submitted_key"] = input_key
ready = bool(input_valid and st.session_state.get("layout02_submitted_key") == input_key)
if not ready:
    if input_valid:
        st.caption("분석 시작 시 입력 적합성과 모델 점수를 검사합니다. 분류가 보류되면 결과 메뉴는 표시하지 않습니다.")
    st.stop()
probs = top = second = None
normal = defect = total = 0
cam_top = None
evidence = None
zones = []
summary = []

if ready:
    normal, defect = int((arr == 1).sum()), int((arr == 2).sum())
    total = normal + defect
    ratio = defect / total * 100 if total else 0.0
    # 유효하지만 불량이 없거나 학습 범위보다 희소한 입력은 CNN에 전달하지 않는다.
    if status == "clean":
        clear_report()
        st.markdown(f"""
<div class="mint-card">
  <div class="mc-label">Input check · Clean wafer</div>
  <div class="mc-value">클린 웨이퍼</div>
  <div class="mc-sub">현재 입력에서 불량 셀이 검출되지 않았습니다.</div>
  <div class="stat-row">
    <div><div class="stat-num">100%</div><div class="stat-label">입력 기준 추정 수율</div></div>
    <div><div class="stat-num">{normal:,}</div><div class="stat-label">정상 셀</div></div>
    <div><div class="stat-num">0</div><div class="stat-label">불량 셀</div></div>
  </div>
</div>""", unsafe_allow_html=True)
        cap("64×64 입력의 셀 상태를 직접 확인한 결과입니다. CNN의 none 클래스 예측이나 실제 제조 수율 판정이 아닙니다.")
        st.stop()
    if status == "sparse":
        clear_report()
        st.markdown(f'<div class="note-card"><b>패턴 분류 보류</b><br>불량 셀이 {defect:,}개로, E 모델의 학습셋 최소 불량 셀 수({MIN_DEFECT_CELLS}개)보다 적습니다. 신뢰할 수 있는 패턴 분류 범위를 확인하지 못해 CNN 분석을 수행하지 않습니다.</div>', unsafe_allow_html=True)
        cap(f"입력 기준 추정 수율 {normal / total * 100:.2f}% · 정상 셀 {normal:,}개 · 불량 셀 {defect:,}개")
        st.stop()
    try:
        probs = M.predict(arr)
    except Exception as e:
        clear_report()
        st.error(f"모델 추론 오류: {e}")
        st.stop()
    decision = score_status(probs)
    if decision != "accepted":
        clear_report()
        if decision == "invalid":
            st.error("모델 출력이 유효하지 않아 분석을 중단했습니다.")
        else:
            sorted_scores = np.sort(probs)
            margin = float(sorted_scores[-1] - sorted_scores[-2])
            st.markdown('<div class="note-card"><b>패턴 분류 보류</b><br>모델 점수가 낮거나 상위 두 클래스의 점수 차이가 작아 대표 유형을 확정하지 않습니다.</div>', unsafe_allow_html=True)
            st.caption(f"최고 점수 {format_score(sorted_scores[-1])} · 1·2순위 차이 {margin * 100:.2f}%p. 운영 기준: 최고 점수 50% 이상 및 점수 차이 20%p 이상.")
            st.caption(f"입력 기준 추정 수율 {normal / total * 100:.2f}% · 정상 셀 {normal:,}개 · 불량 셀 {defect:,}개")
        st.stop()
    order = np.argsort(probs)[::-1]
    top, second = int(order[0]), int(order[1])
    pred = M.CLASSES[top]

    if total:
        zones = M.zone_yield(arr)
        summary = R.build_summary(normal / total * 100, defect, zones, pred)
    try:
        cam_top = cached_gradcam(arr.tobytes(), top)
        evidence = M.cam_evidence(arr, cam_top)
    except Exception as e:
        st.sidebar.warning(f"Grad-CAM 계산 중 오류가 났어요: {e}")



def need_input():
    if mode == "이미지 업로드":
        st.info("위에서 웨이퍼맵 이미지를 업로드하세요.")
    else:
        st.info("위 캔버스에 불량 die를 칠하거나 예시 패턴 버튼을 눌러 보세요.")


# 분류가 승인된 경우에만 상단 버튼 옆에 PDF 기능을 표시한다.
# 현재 입력과 예측에 대한 PDF만 유지하며, 생성 후 같은 자리를 다운로드 버튼으로 교체한다.
pdf_key = (arr.tobytes(), png_bytes(orig_img), probs.astype(np.float32).tobytes())
if st.session_state.get("report_key") != pdf_key:
    st.session_state["report_key"] = pdf_key
    st.session_state.pop("report_bytes", None)
if st.session_state.get("report_bytes") is None:
    if pdf_button_slot.button("PDF 보고서 생성", key="result_pdf_create", use_container_width=False):
        try:
            st.session_state["report_bytes"] = cached_pdf(
                pdf_key[1], pdf_key[0], pdf_key[2], top, normal, defect, total,
                cam_top.astype(np.float32).tobytes() if cam_top is not None else None)
        except Exception as e:
            st.warning(f"PDF 생성 중 오류가 났어요: {e}")
if st.session_state.get("report_bytes") is not None:
    pdf_button_slot.download_button("PDF 보고서 다운로드", data=st.session_state["report_bytes"],
                                    file_name="wafer_report.pdf", mime="application/pdf",
                                    key="result_pdf_download", use_container_width=False)

st.markdown("### 분석 결과")

tabs = st.tabs(["분류 결과", "판단 근거 (Grad-CAM)", "예상 불량 원인", "불량 분포 · 수율"])

# ------------------------------------------------------------------
# 탭 1: 분류 결과
# ------------------------------------------------------------------
with tabs[0]:
    if not ready:
        need_input()
    else:
        section("분류 결과")
        conf = R.confidence_label(probs[top])
        st.markdown(f"""
<div class="mint-card">
  <div class="mc-label">Prediction</div>
  <div class="mc-value">{esc(M.CLASSES[top])}</div>
  <div class="mc-sub">{esc(K.PATTERNS[M.CLASSES[top]]["shape"])}</div>
  <div class="stat-row">
    <div><div class="stat-num">{format_score(probs[top])}</div><div class="stat-label">Softmax 점수</div></div>
    <div><div class="stat-num{' bad' if conf == '낮음' else ''}">{esc(conf)}</div><div class="stat-label">예측 점수 구간</div></div>
    <div><div class="stat-num">{esc(M.CLASSES[second])}</div><div class="stat-label">2순위 ({format_score(probs[second])})</div></div>
  </div>
</div>""", unsafe_allow_html=True)
        st.markdown('<div class="analysis-subheading">클래스별 예측 점수</div>', unsafe_allow_html=True)
        metric_bars([(M.CLASSES[int(i)], float(probs[i]), format_score(probs[i]),
                      ACCENT if int(i) == top else LIGHT) for i in order])
        cap("Softmax 점수는 보정된 정답 확률이 아닙니다.")

# ------------------------------------------------------------------
# 탭 2: 판단 근거 (Grad-CAM)
# ------------------------------------------------------------------
with tabs[1]:
    if not ready:
        need_input()
    elif cam_top is None:
        st.warning("Grad-CAM을 계산하지 못했습니다. 사이드바의 오류 메시지를 확인해 주세요.")
    else:
        pred = M.CLASSES[top]
        section("Grad-CAM 판단 근거")

        target = st.selectbox("근거를 확인할 패턴", M.CLASSES, index=top,
                              key=f"cam_target_{top}", help="선택 클래스 점수에 대한 양의 상대 중요도를 표시합니다.")
        t_idx = M.CLASSES.index(target)
        cam = cam_top if t_idx == top else cached_gradcam(arr.tobytes(), t_idx)
        ev = evidence if t_idx == top else M.cam_evidence(arr, cam)
        if t_idx != top:
            st.markdown(f'<div class="note-card"><b>참고</b> · 모델의 예측은 {esc(pred)}이고, '
                        f'지금은 {esc(target)}({format_score(probs[t_idx])}) 기준으로 본 결과입니다.</div>',
                        unsafe_allow_html=True)

        g1, g2 = st.columns(2, gap="large")
        with g1:
            cam_figure(M.display_image(arr), "전처리된 웨이퍼맵")
        with g2:
            cam_figure(M.gradcam_overlay(arr, cam), f"Grad-CAM 히트맵 · {target}", show_scale=True)

        attention_items = [
            (f"{ev['hot_share']:.0f}%", "주목 영역 비율", "전체 웨이퍼 내부 중 주목 영역"),
            (f"{ev['hot_defect_rate']:.0f}%" if ev['hot_px'] else "—", "주목 영역 내 불량 비율", "주목 영역 중 불량 셀의 비율"),
            (f"{ev['coverage']:.0f}%" if defect else "—", "불량 영역 포함률", "전체 불량 셀 중 주목 영역에 포함된 비율"),
        ]
        attention_html = "".join(
            f'<div class="attention-cell"><div class="attention-value">{esc(value)}</div>'
            f'<div class="attention-label">{esc(label)}</div>'
            f'<div class="attention-desc">{esc(desc)}</div></div>'
            for value, label, desc in attention_items
        )
        st.markdown(f'<div class="attention-card"><div class="attention-title">Attention · 주목 영역 분석</div>'
                    f'<div class="attention-grid">{attention_html}</div></div>', unsafe_allow_html=True)
        if not ev['hot_px']:
            cap("설정된 기준을 충족한 주목 영역이 없습니다.")
        cap(f"웨이퍼 내부의 상대 중요도 {ev['level']:.2f} 이상을 주목 영역으로 집계합니다. "
            "Grad-CAM은 선택 클래스의 상대적 기여 영역이며, 예측의 정확성을 증명하지 않습니다. "
            "8×8 특징 맵을 64×64로 확대하므로 경계가 흐릿할 수 있습니다.")

        st.markdown('<div class="analysis-subheading">영역별 평균 중요도</div>', unsafe_allow_html=True)
        profile = ev["zone_profile"]
        valid_profile = [r for r in profile if r["영역 die 수"] > 0]
        peak = max((r["평균 중요도"] for r in valid_profile), default=0.0)
        metric_bars([
            (r["영역"], r["평균 중요도"] if r["영역 die 수"] else None,
             f"{r['평균 중요도']:.3f}" if r["영역 die 수"] else "—",
             ACCENT if peak > 0 and r["평균 중요도"] == peak else "#A5DCD1")
            for r in profile
        ])
        cap("0~1 사이의 영역별 평균 상대 중요도입니다. 영역별 값의 합이 1인 것은 아닙니다.")

# ------------------------------------------------------------------
# 탭 3: 공정 기인
# ------------------------------------------------------------------
with tabs[2]:
    if not ready:
        need_input()
    else:
        pred = M.CLASSES[top]
        p = K.PATTERNS[pred]
        fam = K.family_of(pred)
        section("예상 불량 원인")
        # Keep the cause principle beside the pattern rather than as a separate card.
        principle = (fam["principle"] if pred != "none" else
                     "특정 공간 패턴이 확인되지 않아 발생 원리나 공정 원인을 특정하기 어렵습니다.")
        chips = ''.join(f'<span class="process-chip">{esc(step)}</span>' for step in p["steps"])
        if not chips:
            chips = '<div class="process-empty">특정 공정 후보를 제시할 수 없습니다.</div>'
        causes = process_item_html(pred, "causes", p["causes"])
        checks = process_item_html(pred, "checks", p["check"].split(", "))
        st.markdown(
            '<div class="process-layout">'
            '<div class="process-hero"><div class="process-hero-pattern">'
            f'<div class="mc-label">Defect Pattern</div><div class="mc-value">{esc(pred)}</div>'
            f'<div class="mc-sub">{esc(p["shape"])}</div></div>'
            '<div class="process-hero-principle"><div class="process-panel-title">발생 원리</div>'
            f'<div class="process-copy">{esc(principle)}</div></div></div>'
            '<div><div class="process-candidate-title">관련 공정 후보</div>'
            f'<div class="process-steps">{chips}</div></div>'
            '<div class="process-grid">'
            '<div class="process-panel"><div class="process-panel-title">가능한 발생 원인</div>'
            f'<div class="process-list">{causes}</div></div>'
            '<div class="process-panel"><div class="process-panel-title">우선 점검 사항</div>'
            f'<div class="process-list">{checks}</div></div>'
            '</div></div>', unsafe_allow_html=True)
        cap("문헌 기반 공정 원인 후보입니다. 실제 원인은 공정 이력 및 장비 데이터와 함께 확인해야 합니다.")

# ------------------------------------------------------------------
# 탭 4: 불량 분포 · 수율
# ------------------------------------------------------------------
with tabs[3]:
    if not ready:
        need_input()
    elif total == 0:
        st.warning("웨이퍼 영역을 인식하지 못했습니다.")
    else:
        yield_pct = normal / total * 100
        defect_pct = defect / total * 100
        section("불량 분포 · 수율 분석")
        st.markdown(f"""
<div class="mint-card">
  <div class="mc-label">Wafer Yield</div>
  <div class="yield-main">{yield_pct:.2f}%</div>
  <div class="stat-label">추정 수율</div>
  <div class="yield-track" role="img" aria-label="정상 {yield_pct:.2f}%, 불량 {defect_pct:.2f}%">
    <span style="width:{yield_pct:.8f}%;background:{ACCENT}"></span><span style="width:{defect_pct:.8f}%;background:{CORAL}"></span>
  </div>
  <div class="stat-row">
    <div><div class="stat-num">{normal:,}</div><div class="stat-label">정상 Die</div></div>
    <div><div class="stat-num bad">{defect:,}</div><div class="stat-label">불량 Die</div></div>
    <div><div class="stat-num bad">{defect_pct:.2f}%</div><div class="stat-label">불량 비율</div></div>
  </div>
</div>""", unsafe_allow_html=True)
        cap("정상 셀 ÷ (정상 셀 + 불량 셀) × 100. 64×64 전처리 이미지 기준의 추정 수율입니다.")
        section("불량 분포", separated=True)
        # Actual row and column counts, drawn with the same scale and white background.
        row_counts = (arr == 2).sum(axis=1)
        col_counts = (arr == 2).sum(axis=0)
        max_count = max(1, int(max(row_counts.max(), col_counts.max())))
        st.markdown('<div class="yield-distribution">' +
                    distribution_chart_html(row_counts, "행(Row)별 불량 분포", max_count) +
                    distribution_chart_html(col_counts, "열(Column)별 불량 분포", max_count) +
                    '</div>', unsafe_allow_html=True)
        section("영역별 수율", separated=True)
        valid_zones = [z for z in zones if z["수율(%)"] is not None and np.isfinite(z["수율(%)"])]
        minimum = min((z["수율(%)"] for z in valid_zones), default=None)
        worst_name = next((z["영역"] for z in valid_zones if z["수율(%)"] == minimum), None)
        zone_bars = metric_bars_html([(z["영역"], z["수율(%)"],
                          f"{z['수율(%)']:.2f}%" if z["수율(%)"] is not None and np.isfinite(z["수율(%)"]) else "—",
                          CORAL if z["영역"] == worst_name else ACCENT) for z in zones], maximum=100.0)
        st.markdown(f'<div class="yield-zone-wrap"><div class="zone-diagram">'
                    f'<img src="{image_uri(zone_diagram(worst_name))}" alt="반지름 기준 3등분 영역 모식도">'
                    '<div class="zone-diagram-caption">중심부 · 중간부 · 가장자리 (안쪽부터)</div></div>'
                    f'{zone_bars}</div>', unsafe_allow_html=True)
        cap("반지름 기준 3등분 모식도입니다. 코랄색은 수율이 가장 낮은 영역 중 하나를 강조합니다. 셀이 없는 영역은 —로 표시합니다.")
