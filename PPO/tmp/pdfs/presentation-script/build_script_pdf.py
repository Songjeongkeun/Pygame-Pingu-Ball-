from pathlib import Path
from html import escape
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether, HRFlowable,
)

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / 'PPO/output/presentation/pingu-ball-script-20min.md'
OUT = ROOT / 'PPO/output/pdf/pingu-ball-script-20min.pdf'
pdfmetrics.registerFont(TTFont('Nanum', str(ROOT / 'assets/fonts/NanumGothic-Regular.ttf')))
pdfmetrics.registerFont(TTFont('NanumBold', str(ROOT / 'assets/fonts/NanumGothic-Bold.ttf')))
pdfmetrics.registerFontFamily('Nanum', normal='Nanum', bold='NanumBold', italic='Nanum', boldItalic='NanumBold')

INK = colors.HexColor('#20313c')
BLUE = colors.HexColor('#176b87')
MUTED = colors.HexColor('#60717d')
LIGHT = colors.HexColor('#e8f1f5')
base = dict(fontName='Nanum', textColor=INK, wordWrap='CJK', alignment=TA_LEFT)
styles = {
    'title': ParagraphStyle('title', **base, fontSize=24, leading=34, spaceAfter=14),
    'h2': ParagraphStyle('h2', **{**base, 'fontName': 'NanumBold', 'textColor': BLUE}, fontSize=14, leading=21, spaceBefore=12, spaceAfter=10, keepWithNext=True),
    'slide': ParagraphStyle('slide', **{**base, 'fontName': 'NanumBold', 'textColor': BLUE}, fontSize=14, leading=21, spaceAfter=4, keepWithNext=True),
    'body': ParagraphStyle('body', **base, fontSize=11, leading=19, spaceAfter=9),
    'note': ParagraphStyle('note', **{**base, 'textColor': MUTED}, fontSize=9.5, leading=15.5, spaceAfter=8),
    'cue': ParagraphStyle('cue', **{**base, 'textColor': BLUE}, fontSize=9.5, leading=15, spaceAfter=8, leftIndent=9, borderColor=LIGHT, borderWidth=2, borderPadding=6),
    'time': ParagraphStyle('time', **{**base, 'textColor': MUTED}, fontSize=9, leading=14, spaceAfter=10),
    'cell': ParagraphStyle('cell', **base, fontSize=9.5, leading=15),
    'qa': ParagraphStyle('qa', **base, fontSize=10.2, leading=16.2, spaceAfter=6),
    'question': ParagraphStyle('question', **{**base, 'fontName': 'NanumBold'}, fontSize=10.5, leading=17, spaceBefore=7, spaceAfter=4, keepWithNext=True),
}

def markup(text):
    text = escape(text)
    return re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)

def p(text, style='body'):
    return Paragraph(markup(text), styles[style])

text = SRC.read_text()
pre, main = text.split('## 슬라이드 01', 1)
main, appendix = ('## 슬라이드 01' + main).split('## 예상 질문 답변', 1)
story = [Paragraph('PinguBall<br/>강화학습 발표 대본', styles['title']),
         p('20분 목표 · 시연 65초 포함 · 슬라이드 1~29', 'h2'),
         p('슬라이드 순서대로 바로 읽을 수 있는 발표 원고입니다. 대괄호는 읽지 않는 진행 메모입니다. 시간은 설명과 호흡을 포함한 리허설 목표입니다. 읽는 속도와 영상 길이에 맞춰 최종 조정해 주세요.', 'body')]

# Opening notes and compact timeline.
notes = pre.split('## 발표 전 확인 사항 - 읽지 않는 메모', 1)[1].split('## 시간 배분', 1)[0]
story.append(p('발표 전 확인 사항', 'h2'))
for line in notes.splitlines():
    if line.startswith('- '):
        story.append(p('• ' + line[2:], 'note'))
story.append(PageBreak())
story.append(p('20분 진행표', 'h2'))
rows = []
for line in pre.split('## 시간 배분', 1)[1].splitlines():
    if line.startswith('|') and '---' not in line:
        rows.append([p(v.strip(), 'cell') for v in line.strip('|').split('|')])
t = Table(rows, colWidths=[190, 70, 80, 65], hAlign='LEFT')
t.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), LIGHT),
    ('LINEBELOW', (0, 0), (-1, 0), 0.7, BLUE),
    ('LINEBELOW', (0, 1), (-1, -1), 0.3, colors.HexColor('#cfdae0')),
    ('TOPPADDING', (0, 0), (-1, -1), 9),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 9),
    ('VALIGN', (0, 0), (-1, -1), 'TOP'),
]))
story.extend([t, Spacer(1, 20), p('시연 진행', 'h2'),
              p('21쪽 성공 시연에는 설명 후 35초, 23쪽 일반 맵 실패 사례에는 설명 후 30초를 배정했습니다. PDF의 영상 자리 표시를 실제 영상으로 교체한 뒤 시간을 확인하세요. 영상 속 행동은 실제 화면에서 확인한 내용만 덧붙입니다.', 'body'),
              p('읽는 방법', 'h2'),
              p('수식은 기호를 하나씩 읽기보다 의미를 설명합니다. 표에서는 핵심 수치를 짚고, 그래프에서는 축과 검증 조건부터 말합니다. 본문 뒤 예상 질문은 발표 시간에 포함하지 않습니다.', 'body'),
              p('자료의 범위', 'h2'),
              p('본문은 첨부 PDF의 실험과 설정을 설명합니다. 과거 대화의 다른 실험 수치와 혼합하지 않았으며, 새 학습이나 코드 검증을 수행했다는 의미는 아닙니다. 원본 발표 자료는 변경하지 않았습니다.', 'body'),
              PageBreak()])

for section in re.split(r'(?=^## 슬라이드 )', main, flags=re.M):
    if not section.strip():
        continue
    lines = section.strip().splitlines()
    block = [p(lines[0][3:], 'slide')]
    blocks = re.split(r'\n\s*\n', '\n'.join(lines[1:]).strip())
    for paragraph in blocks:
        paragraph = paragraph.strip()
        if not paragraph or paragraph == '---':
            continue
        if paragraph.startswith('**목표'):
            block.append(p(paragraph.replace('**', ''), 'time'))
        elif paragraph.startswith('['):
            block.append(p(paragraph, 'cue'))
        else:
            block.append(p(paragraph.replace('\n', ' ')))
    block.extend([Spacer(1, 7), HRFlowable(width='100%', thickness=0.4, color=LIGHT), Spacer(1, 16)])
    story.append(KeepTogether(block))

story.append(PageBreak())
story.append(p('예상 질문 답변', 'h2'))
story.append(p('20분 본문에 포함하지 않는 보조 원고입니다.', 'note'))
qa, refs = appendix.split('## 작성 근거', 1)
qa = qa.split('\n', 1)[1]
for para in re.split(r'\n\s*\n', qa.strip()):
    para = para.strip()
    if para.startswith('**'):
        story.append(p(para, 'question'))
    elif para:
        story.append(p(para, 'qa'))
story.append(Spacer(1, 10))
story.append(p('작성 근거', 'h2'))
story.append(p('주자료: 사용자가 첨부한 「PinguBall RL」 PDF 1~29쪽. 실험 수치와 설정값은 해당 자료를 따랐습니다. 발표 원본은 변경하지 않았습니다.', 'note'))
story.append(Paragraph('이론 확인: Sutton 외, <link href="https://proceedings.neurips.cc/paper/1999/file/464d828b85b0bed98e80ade0a5c43b0f-Paper.pdf" color="#176b87">Policy Gradient Methods for Reinforcement Learning with Function Approximation</link>, NeurIPS 1999.', styles['note']))
story.append(Paragraph('PPO 용어 확인: <link href="https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html" color="#176b87">Stable-Baselines3 공식 PPO 문서</link>.', styles['note']))

def footer(canvas, doc):
    canvas.saveState()
    width, height = A4
    canvas.setStrokeColor(LIGHT)
    canvas.line(43, 39, width-43, 39)
    canvas.setFont('Nanum', 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(43, 25, 'PinguBall | 20분 발표 원고')
    canvas.drawRightString(width-43, 25, str(doc.page))
    canvas.restoreState()

OUT.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(OUT), pagesize=A4, rightMargin=43, leftMargin=43,
                        topMargin=43, bottomMargin=52,
                        title='PinguBall 강화학습 발표 대본 - 20분', author='발표 원고')
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(OUT)
