"""ZIP 일괄 분석 및 Excel 내보내기. 기존 E 모델과 판정 함수 재사용."""
from collections import Counter
from io import BytesIO
from pathlib import PurePosixPath
import math
import unicodedata
import zipfile

import numpy as np
from PIL import Image
import wafer_model as M
import wafer_knowledge as K

MAX_IMAGES = 5000
MAX_TOTAL_BYTES = 1024**3
MAX_IMAGE_BYTES = 20 * 1024**2
MAX_PIXELS = 16_000_000
CHUNK = 32
ACCEPTED = "분류 완료"
CLEAN = "클린 웨이퍼"
HELD = "분류 보류"
BAD = "입력 오류"
MODEL_ERROR = "모델 오류"
STATES = (ACCEPTED, CLEAN, HELD, BAD, MODEL_ERROR)


def image_members(z):
    items = []
    for m in z.infolist():
        path = PurePosixPath(m.filename.replace('\\', '/'))
        if m.is_dir() or '__MACOSX' in path.parts or path.name.startswith('._'):
            continue
        if path.suffix.lower() in ('.png', '.jpg', '.jpeg'):
            items.append(m)
    if not items:
        raise ValueError('ZIP에 PNG/JPG/JPEG 이미지가 없습니다.')
    if len(items) > MAX_IMAGES:
        raise ValueError(f'한 번에 {MAX_IMAGES:,}장까지 지원합니다. 압축 파일을 나누어 주세요.')
    if sum(m.file_size for m in items) > MAX_TOTAL_BYTES:
        raise ValueError('이미지의 압축 해제 크기 합계가 1 GiB를 초과합니다. ZIP을 나누어 주세요.')
    return items


def _decode(z, m):
    if m.flag_bits & 1:
        raise ValueError('암호화된 이미지는 지원하지 않습니다.')
    if m.file_size > MAX_IMAGE_BYTES:
        raise ValueError('이미지 파일 크기가 20 MiB를 초과합니다.')
    with z.open(m) as f:
        data = f.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError('이미지 파일 크기가 20 MiB를 초과합니다.')
    with Image.open(BytesIO(data)) as img:
        if img.format not in ('PNG', 'JPEG'):
            raise ValueError('실제 PNG/JPEG 파일만 지원합니다.')
        if img.width * img.height > MAX_PIXELS:
            raise ValueError('이미지 해상도가 1,600만 픽셀을 초과합니다.')
        return M.image_to_wafer_array(img)


def _predict_chunk(arrays):
    import torch
    model, device = M.load_model()
    x = torch.cat([M.wafer_array_to_tensor(a) for a in arrays], dim=0).to(device)
    with torch.inference_mode():
        return torch.softmax(model(x), dim=1).cpu().numpy()


def analyze_zip(blob, input_status, score_status, min_defect, min_top, min_margin, progress=None):
    """배치 추론 실패 시 개별 추론으로 재시도. 압축 해제 파일은 디스크에 쓰지 않는다."""
    rows, pending = [], []
    with zipfile.ZipFile(BytesIO(blob)) as z:
        members = image_members(z)
        n = len(members)
        done = 0

        def finished():
            nonlocal done
            done += 1
            if progress:
                progress(done, n)

        def apply_scores(row, scores):
            decision = score_status(scores)
            if decision == 'invalid':
                row.update(status=MODEL_ERROR, reason='모델 출력이 유효하지 않습니다.')
                return
            p = np.asarray(scores, dtype=float)
            order = np.argsort(p)[::-1]
            top, second = int(order[0]), int(order[1])
            row.update(scores=p.tolist(), top=M.CLASSES[top], second=M.CLASSES[second],
                       score=float(p[top]), margin=float(p[top]-p[second]))
            if decision == 'accepted':
                row.update(status=ACCEPTED, pattern=M.CLASSES[top])
            else:
                row.update(status=HELD, reason=f'최고 점수 {min_top:.0%} 또는 1·2순위 차이 {min_margin*100:.0f}%p 기준 미충족')

        def flush():
            if not pending:
                return
            try:
                predictions = _predict_chunk([a for _, a in pending])
                if predictions.shape != (len(pending), len(M.CLASSES)):
                    raise ValueError('배치 출력 크기 오류')
            except Exception:
                predictions = None
            for i, (row, a) in enumerate(pending):
                try:
                    scores = predictions[i] if predictions is not None else M.predict(a)
                    apply_scores(row, scores)
                except Exception as e:
                    row.update(status=MODEL_ERROR, reason=f'모델 추론 오류: {str(e)[:300]}')
                finished()
            pending.clear()

        if progress:
            progress(0, n)
        for i, m in enumerate(members, 1):
            row = dict(id=i, file=m.filename, status=BAD, reason='', pattern=None,
                       top=None, second=None, score=None, margin=None, scores=None,
                       normal=None, defect=None, total=None, zones=None, row_counts=None, col_counts=None)
            rows.append(row)
            try:
                a = _decode(z, m)
                state = input_status(a)
                if state == 'invalid':
                    raise ValueError('유효한 64×64 웨이퍼 영역이 없습니다.')
                normal, defect = int((a == 1).sum()), int((a == 2).sum())
                row.update(normal=normal, defect=defect, total=normal+defect,
                           zones=M.zone_yield(a), row_counts=(a == 2).sum(axis=1).tolist(),
                           col_counts=(a == 2).sum(axis=0).tolist())
                if state == 'clean':
                    row.update(status=CLEAN, reason='불량 셀 0개 · CNN 미실행')
                elif state == 'sparse':
                    row.update(status=HELD, reason=f'불량 셀 {defect}개 · 학습셋 최소 {min_defect}개 미만 · CNN 미실행')
                else:
                    pending.append((row, a))
                    if len(pending) >= CHUNK:
                        flush()
                    continue
            except Exception as e:
                row.update(status=BAD, reason=str(e)[:500])
            finished()
        flush()
    return rows


def summarize(rows):
    counts = Counter(r['status'] for r in rows)
    valid = [r for r in rows if r['total'] is not None and r['status'] != BAD]
    normal = sum(r['normal'] for r in valid)
    total = sum(r['total'] for r in valid)
    return dict(total=len(rows), counts=counts, valid=len(valid), normal=normal,
                defect=total-normal, die_total=total, yield_rate=normal/total if total else None,
                patterns=Counter(r['pattern'] for r in rows if r['status']==ACCEPTED))


def _display_width(s):
    return sum(2 if unicodedata.east_asian_width(c) in ('W','F') else 1 for c in str(s))


def export_excel(rows, source_name, labels, min_defect, min_top, min_margin):
    """로컬 앱의 Excel 생성기. xlsxwriter로 스타일 및 실제 숫자 형식을 지정."""
    import xlsxwriter
    out = BytesIO()
    with xlsxwriter.Workbook(out, {'in_memory': True, 'strings_to_formulas': False,
                                    'strings_to_urls': False, 'strings_to_numbers': False}) as wb:
        base = {'font_name':'맑은 고딕','font_size':10,'font_color':'#2B2F33','align':'center','valign':'vcenter'}
        title = wb.add_format({**base,'font_size':17,'bold':True,'font_color':'#15897A'})
        note = wb.add_format({**base,'font_color':'#555555','text_wrap':True})
        header = wb.add_format({**base,'bold':True,'bg_color':'#E2F6F2','font_color':'#15897A',
                                'align':'center','text_wrap':True,'bottom':1,'bottom_color':'#C8E7DF'})
        default_cell = wb.add_format(base)
        formats = {}
        for stripe in (0,1):
            for kind in ('text','long','int','pct','num'):
                f = {**base,'bg_color':'#FFFFFF' if stripe==0 else '#F5F8FA','bottom':1,'bottom_color':'#E5EAED',
                     'align':'center','text_wrap':kind in ('text','long')}
                if kind in ('int','pct','num'):
                    f['num_format'] = {'int':'#,##0','pct':'0.00%','num':'0.00'}[kind]
                formats[stripe,kind] = wb.add_format(f)
        def create(name, caption, columns, data, freeze=2):
            # columns = (header, width, kind); header row 4; data starts row 5.
            ws = wb.add_worksheet(name)
            ws.hide_gridlines(2)
            ws.set_zoom(100)
            ws.set_default_row(26)
            ws.set_column(0, 16383, None, default_cell)
            columns = [(h, math.ceil(w * 1.2), k) for h, w, k in columns]
            ws.set_tab_color('#22B59B')
            last = len(columns)-1
            ws.merge_range(0,0,0,last,name,title)
            ws.set_row(0,30)
            ws.merge_range(1,0,1,last,caption,note)
            ws.set_row(1, max(40, 20 * math.ceil(_display_width(caption) / max(1, sum(w for _,w,_ in columns)/1.2 - 5)) + 10))
            ws.set_row(2,8)
            ws.set_row(3,36)
            for j,(h,w,k) in enumerate(columns):
                ws.set_column(j,j,w,default_cell)
                ws.write(3,j,h,header)
            for i, vals in enumerate(data,4):
                lines = 1
                for j,(v,(_,w,k)) in enumerate(zip(vals,columns)):
                    fmt = formats[(i-4)%2,k]
                    if v is None:
                        ws.write_blank(i,j,None,fmt)
                    else:
                        ws.write(i,j,v,fmt)
                        if k in ('text','long'):
                            lines = max(lines,sum(max(1,math.ceil(_display_width(line)/max(1,w/1.2-3))) for line in str(v).split('\n')))
                ws.set_row(i,min(390,max(28,lines*20+10)))
            ws.freeze_panes(4,freeze)
            if data:
                ws.autofilter(3,0,3+len(data),last)
            return ws
        s = summarize(rows)
        summary_rows = [('입력 ZIP',source_name),('전체 이미지',s['total'])]
        summary_rows += [(k,s['counts'][k]) for k in STATES]
        summary_rows += [('유효 입력 수',s['valid']),('정상 셀 합계',s['normal']),('불량 셀 합계',s['defect']),('전체 셀 합계',s['die_total'])]
        ws = create('종합 분석','최종 E 모델 · 64×64 전처리 기준. 수율은 유효 입력의 정상 셀 합계 / 전체 셀 합계이며 실제 제조 수율이 아닙니다.',
                    [('항목',32,'text'),('결과',54,'text')],summary_rows,freeze=0)
        ri = 4+len(summary_rows)
        ws.write(ri,0,'전체 입력 기준 추정 수율',formats[0,'text'])
        if s['die_total']:
            # summary rows are fixed; normal at Excel row 13, total at 15.
            normal_row=5+next(i for i,r in enumerate(summary_rows) if r[0]=='정상 셀 합계')
            total_row=5+next(i for i,r in enumerate(summary_rows) if r[0]=='전체 셀 합계')
            ws.write_formula(ri,1,f'=B{normal_row}/B{total_row}',formats[0,'pct'],s['yield_rate'])
        else:
            ws.write_blank(ri,1,None,formats[0,'pct'])
        ri+=3
        ws.write_row(ri,0,['CNN 확정 패턴','이미지 수'],header)
        for i,c in enumerate(M.CLASSES,ri+1):
            ws.write(i,0,c,formats[i%2,'text']); ws.write(i,1,s['patterns'][c],formats[i%2,'int'])
        ri+=len(M.CLASSES)+3
        for i,line in enumerate([f'운영 기준: 불량 셀 {min_defect}개 이상, 최고 점수 {min_top:.0%} 이상, 1·2순위 차이 {min_margin*100:.0f}%p 이상.',
                                'none은 CNN의 무특정 패턴 클래스이며 클린 웨이퍼와 다릅니다.',
                                '공정 기인은 기존 프로젝트의 문헌 기반 후보입니다. 실제 원인을 확정하지 않습니다.',
                                '일괄 분석은 Grad-CAM과 개별 PDF를 생성하지 않습니다. 점수는 보정되지 않은 Softmax입니다.']):
            ws.merge_range(ri+i,0,ri+i,1,line,note); ws.set_row(ri+i,max(42,20*math.ceil(_display_width(line)/81)+10))
        common=[('ID',8,'int'),('파일명 (ZIP 내부 경로)',38,'text')]
        classification=[]; process=[]; yields=[]; exceptions=[]; distribution=[]
        def labeled(pred,kind,items):
            lookup=labels.get(pred,{}).get(kind,{})
            return '\n'.join(f'{lookup.get(t) or "공정 미특정"} : {t}' for t in items if t)
        for r in rows:
            ident=[r['id'],r['file']]
            classification.append(ident+[r['status'],r['pattern'],r['top'],r['second'],r['score'],r['margin']*100 if r['margin'] is not None else None]+(r['scores'] or [None]*len(M.CLASSES)))
            if r['status']==ACCEPTED:
                pred=r['pattern']; p=K.PATTERNS[pred]
                principle=K.family_of(pred)['principle'] if pred!='none' else '특정 공간 패턴이 확인되지 않아 공정 원인을 특정하기 어렵습니다.'
                process.append(ident+[pred,' · '.join(p['steps']) or '미특정',principle,labeled(pred,'causes',p['causes']),labeled(pred,'checks',p['check'].split(', '))])
            if r['total'] is not None and r['status']!=BAD:
                zones=[z['수율(%)']/100 if z['수율(%)'] is not None else None for z in r['zones']]
                yields.append(ident+[r['status'],r['pattern'],r['normal'],r['defect'],r['total'],r['normal']/r['total'],*zones])
                distribution.append(ident+['행(Row)']+r['row_counts'])
                distribution.append(ident+['열(Column)']+r['col_counts'])
            if r['status']!=ACCEPTED:
                exceptions.append(ident+[r['status'],r['reason'],r['top'],r['score']])
        create('분류 결과','확정 패턴은 운영 기준을 충족한 경우에만 기재합니다. 보류된 CNN 점수는 참고용입니다. 점수는 보정되지 않은 Softmax.',common+
               [('분석 상태',16,'text'),('확정 패턴',16,'text'),('CNN 1순위',16,'text'),('CNN 2순위',16,'text'),('최고 점수',15,'pct'),('점수 차이 (%p)',17,'num')]+[(c,14,'pct') for c in M.CLASSES],classification)
        create('공정 기인','CNN 분류 완료 건만 연결합니다. 프로젝트의 기존 문헌 기반 공정 후보이며 실제 공정 원인을 확정하지 않습니다.',common+
               [('확정 패턴',15,'text'),('관련 공정 후보',34,'long'),('발생 원리',48,'long'),('가능한 발생 원인',56,'long'),('우선 점검 사항',50,'long')],process)
        create('불량 분포 및 수율','64×64 전처리 셀 기준 추정 수율. 클린·보류·모델 오류라도 유효한 입력은 포함. 빈 영역은 공란.',common+
               [('분석 상태',16,'text'),('확정 패턴',16,'text'),('정상 셀',13,'int'),('불량 셀',13,'int'),('전체 셀',13,'int'),('추정 수율',15,'pct'),('중심부 수율',15,'pct'),('중간부 수율',15,'pct'),('가장자리 수율',16,'pct')],yields)
        create('행열별 불량 분포','각 행과 열의 불량 셀 수. 위치는 기존 웹사이트와 같은 1~64번. 각 행·열 합계는 해당 이미지의 불량 셀 수와 같습니다.',common+[('방향',16,'text')]+[(str(i),7,'int') for i in range(1,65)],distribution,freeze=3)
        create('예외 처리','클린 웨이퍼, 분류 보류, 입력 오류, 모델 오류의 상세 사유. 해당 사항이 없으면 헤더만 표시합니다.',common+
               [('분석 상태',16,'text'),('사유',64,'long'),('CNN 1순위',16,'text'),('최고 점수',15,'pct')],exceptions)
    return out.getvalue()
