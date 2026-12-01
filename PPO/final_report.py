"""Prepare audited learning plots, then typeset the final four-page PDF."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'PPO/runs'
OUTPUT = ROOT/'PPO/output/pdf'
FINAL_RUN = RUNS/'20261031_003213_525959'
EVALUATIONS = [
    RUNS/'20261030_221228_621563/evaluations/20261030_233838_368322',
    RUNS/'20261030_234207_966760/exports/best_720000_20261031_000729_929997/evaluation_100',
    FINAL_RUN/'evaluations/20261031_010229_632538',
]


def read_rows(path):
    with Path(path).open(encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def prepare():
    import torch
    from stable_baselines3 import PPO
    from .config import TrainConfig, RewardConfig, ShapingConfig
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources = {}
    def source(path):
        path = Path(path)
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path
    config = json.loads(source(FINAL_RUN/'config.json').read_text())
    status = json.loads(source(FINAL_RUN/'status.json').read_text())
    best = json.loads(source(FINAL_RUN/'best/metrics.json').read_text())
    assert status['status'] == 'completed'
    assert config['training'] == TrainConfig().to_dict()
    assert config['rewards'] == RewardConfig().__dict__
    assert config['shaping'] == ShapingConfig().__dict__
    training = read_rows(source(FINAL_RUN/'episodes.csv'))
    frequent = read_rows(source(FINAL_RUN/'evaluations.csv'))
    health = read_rows(source(FINAL_RUN/'policy_health.csv'))
    parameters = read_rows(source(FINAL_RUN/'parameters.csv'))
    summaries, evaluation_rows = [], []
    seed_sequences = []
    for folder in EVALUATIONS:
        summary = json.loads(source(folder/'summary.json').read_text())
        rows = [r for r in read_rows(source(folder/'episodes.csv')) if r['deterministic'] == 'False']
        assert summary['status'] == 'completed' and len(rows) == 100
        assert sum(int(r['success']) for r in rows) == summary['successes']
        assert hashlib.sha256((folder/'source_model.zip').read_bytes()).hexdigest() == summary['source_sha256']
        summaries.append(summary)
        evaluation_rows.append(rows)
        seed_sequences.append([int(r['seed']) for r in rows])
    assert seed_sequences[0] == seed_sequences[1] == seed_sequences[2]
    assert [s['successes'] for s in summaries] == [68, 87, 92]
    assert summaries[-1]['model_steps'] == best['steps']
    assert hashlib.sha256((FINAL_RUN/'best/best_model.zip').read_bytes()).hexdigest() == summaries[-1]['source_sha256']
    source(FINAL_RUN/'best/best_model.zip')
    source(FINAL_RUN/'best/best_model.pt')
    source(ROOT/'PPO/config.py')
    source(ROOT/'PPO/rewards.py')
    source(ROOT/'PPO/env.py')
    torch.set_num_threads(1)
    model = PPO.load(FINAL_RUN/'best/best_model.zip', device='cpu')
    model_details = dict(parameter_count=sum(p.numel() for p in model.policy.parameters()),
        observation_size=model.observation_space.shape[0], features_dim=model.policy.features_dim,
        net_arch=model.policy.net_arch, activation=model.policy.activation_fn.__name__,
        share_features_extractor=model.policy.share_features_extractor,
        vf_coef=model.vf_coef, normalize_advantage=model.normalize_advantage)
    start_step = status['steps']-config['training']['total_timesteps']
    last = training[-1]
    stats = dict(start_step=start_step, end_step=status['steps'], best_step=best['steps'],
        added_steps=config['training']['total_timesteps'], episodes=len(training),
        successes=sum(int(r['success']) for r in training),
        last_100_success=float(last['success_rate_100']),
        last_100_base=float(last['mean_base_reward_100']),
        last_100_aux=float(last['mean_shaping_reward_100']),
        final_small_evaluation=float(frequent[-1]['success_rate']))
    failure_counts = [sum(r['success'] == '0' and int(r['sections']) == k
                          for r in evaluation_rows[-1]) for k in range(4)]
    assert sum(failure_counts) == 8
    data = dict(created_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
        final_run=str(FINAL_RUN.relative_to(ROOT)), config=config, status=status,
        best=best, model=model_details, stats=stats, evaluation_summaries=summaries,
        evaluation_rows=evaluation_rows, training=training, frequent_evaluations=frequent,
        policy_health=health, parameter_history=parameters, failure_counts=failure_counts,
        source_sha256=sources,
        notes=['All three models use the same 100 evaluation seeds on the original tutorial 2.',
               'Resume counters branch from earlier best checkpoints; they are not total compute spent.',
               'The 92% result belongs to the 800000-step best model, not the 920000-step final model.'])
    (OUTPUT/'report_data.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    plot_figures(data)
    print(json.dumps(stats, ensure_ascii=False))
    print(f'보고서 데이터와 그래프 준비 완료: {OUTPUT}')


def plot_figures(data):
    import os
    os.environ.setdefault('MPLCONFIGDIR', str(OUTPUT/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager
    from matplotlib.ticker import FuncFormatter
    font = ROOT/'assets/fonts/NanumGothic-Regular.ttf'
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font)).get_name(),
        'axes.unicode_minus': False, 'font.size': 12, 'axes.titlesize': 12.5,
        'axes.labelsize': 11, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
        'legend.fontsize': 9, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
        'text.color': '#173047', 'axes.labelcolor': '#344E62',
        'xtick.color': '#526A7C', 'ytick.color': '#526A7C', 'axes.edgecolor': '#B8C7D1'})
    blue, green, orange, gray, purple = '#176D9D', '#19846D', '#BD6A30', '#B6C4CE', '#8564A5'
    def style(ax):
        ax.grid(axis='y', color='#DFE6EB', linewidth=.7)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    t, e = data['training'], data['frequent_evaluations']
    start, length = data['stats']['start_step'], data['stats']['added_steps']
    x = [int(r['steps'])-start for r in t]
    xe = [int(r['steps'])-start for r in e]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8), layout='constrained')
    for ax in axes.flat:
        style(ax)
        ax.set_xlim(0, length)
        ax.set_xticks([0, 50000, 100000, 150000, 200000])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value/10000:g}'))
        ax.set_xlabel('이번 실행의 추가 학습 행동 수 (만)')
        ax.axvline(data['stats']['best_step']-start, color=purple, linestyle=':', linewidth=1.1)
    axes[0, 0].plot(x, [float(r['success_rate_100'])*100 for r in t], color=blue, label='학습 최근 최대 100회')
    axes[0, 0].plot(xe, [float(r['success_rate'])*100 for r in e], color=green, marker='o', ms=3.5,
                     linewidth=1, label='정기 평가 6회')
    axes[0, 0].axhline(90, color=gray, linestyle='--', linewidth=1)
    axes[0, 0].set(title='실제 이글루 도착 성공률', ylim=(0, 105), ylabel='성공률 (%)')
    axes[0, 0].legend(loc='lower right')
    for ax, key, mean, title, color, bounds in [
        (axes[0, 1], 'base_reward', 'mean_base_reward_100', '공통 보상', blue, (-30, 140)),
        (axes[1, 0], 'shaping_reward', 'mean_shaping_reward_100', '보조 보상', purple, (0, 3.2)),
    ]:
        ax.scatter(x, [float(r[key]) for r in t], color=gray, s=2.5, alpha=.2, rasterized=True)
        ax.plot(x, [float(r[mean]) for r in t], color=color, label='최근 최대 100회 평균')
        ax.set(title=title, ylabel='보상', ylim=bounds)
        ax.legend(loc='lower right')
    sections = [int(r['sections']) for r in t]
    means = [sum(sections[max(0, i-99):i+1])/len(sections[max(0, i-99):i+1]) for i in range(len(t))]
    axes[1, 1].scatter(x, sections, color=gray, s=2.5, alpha=.2, rasterized=True)
    axes[1, 1].plot(x, means, color=green, label='최근 최대 100회 평균')
    axes[1, 1].set(title='실제 착지한 핵심 구간', ylabel='달성 구간 수', ylim=(0, 3.2))
    axes[1, 1].legend(loc='lower right')
    figures = OUTPUT/'figures'
    figures.mkdir(exist_ok=True)
    fig.savefig(figures/'training_progress.png', dpi=190)
    plt.close(fig)

    summaries, rows = data['evaluation_summaries'], data['evaluation_rows'][-1]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8), layout='constrained')
    for ax in axes.flat:
        style(ax)
    rates = np.array([s['success_rate']*100 for s in summaries])
    lower = np.array([s['wilson_95_interval'][0]*100 for s in summaries])
    upper = np.array([s['wilson_95_interval'][1]*100 for s in summaries])
    bars = axes[0, 0].bar(range(3), rates, color=blue, width=.52)
    axes[0, 0].errorbar(range(3), rates, yerr=[rates-lower, upper-rates], fmt='none',
                      ecolor='#344E62', capsize=4, linewidth=1)
    axes[0, 0].set_xticks(range(3), ['56만 모델', '72만 모델', '80만 모델'])
    axes[0, 0].bar_label(bars, labels=[f'{r:.0f}%' for r in rates], label_type='center', color='white', fontsize=13)
    axes[0, 0].axhline(90, color=orange, linestyle='--', linewidth=1)
    axes[0, 0].set(title='최고 모델별 100회 평가', ylabel='성공률 (%)', ylim=(0, 105))
    wins, cumulative = 0, []
    for i, row in enumerate(rows):
        wins += int(row['success'])
        cumulative.append(wins/(i+1)*100)
    axes[0, 1].plot(range(1, 101), cumulative, color=blue)
    axes[0, 1].axhline(90, color=orange, linestyle='--', linewidth=1)
    axes[0, 1].set(title='80만 모델: 고정 가중치 평가 추이', xlabel='평가 회차',
                  ylabel='누적 성공률 (%)', ylim=(0, 105))
    counts = data['failure_counts']
    bars = axes[1, 0].barh(['첫 착지 전', '1구간 달성 후', '2구간 달성 후', '3구간 달성 후'], counts, color=orange, height=.55)
    axes[1, 0].bar_label(bars, labels=[f'{n}회' for n in counts], padding=4, fontsize=11)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set(title='80만 모델: 실패 8회의 종료 구간', xlabel='실패 횟수', xlim=(0, 5.2))
    for success, label, color in [(1, '성공', green), (0, '실패', orange)]:
        indexes = [i for i, r in enumerate(rows) if int(r['success']) == success]
        axes[1, 1].scatter([i+1 for i in indexes], [float(rows[i]['simulation_seconds']) for i in indexes],
                           color=color, s=15, label=label, alpha=.9)
    axes[1, 1].set(title='80만 모델: 회차별 종료 시간', xlabel='평가 회차', ylabel='게임 내 시간 (초)')
    axes[1, 1].legend()
    fig.savefig(figures/'model_evaluation.png', dpi=190)
    plt.close(fig)


def build_pdf():
    from reportlab.pdfgen import canvas
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.colors import HexColor, Color
    from reportlab.lib.pagesizes import A4
    data = json.loads((OUTPUT/'report_data.json').read_text())
    pdfmetrics.registerFont(TTFont('NG', str(ROOT/'assets/fonts/NanumGothic-Regular.ttf')))
    pdfmetrics.registerFont(TTFont('NGB', str(ROOT/'assets/fonts/NanumGothic-Bold.ttf')))
    path = OUTPUT/'ppo_final_report.pdf'
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setTitle('튜토리얼 2 PPO 최종 설정 및 학습 성능 보고서')
    c.setAuthor('Pingu Ball PPO project')
    W, H = A4
    M, CW = 42, W-84
    ink, muted = HexColor('#173047'), HexColor('#526A7C')
    blue, pale, grid = HexColor('#176D9D'), HexColor('#EFF5F8'), HexColor('#DCE6ED')
    def text(value, x, y, size=10, bold=False, color=ink):
        c.setFillColor(color)
        c.setFont('NGB' if bold else 'NG', size)
        c.drawString(x, y, str(value))
    def lines(value, width, size, bold=False):
        font = 'NGB' if bold else 'NG'
        result = []
        for paragraph in str(value).split('\n'):
            line = ''
            for char in paragraph:
                if line and pdfmetrics.stringWidth(line+char, font, size) > width:
                    result.append(line)
                    line = char
                else:
                    line += char
            result.append(line)
        return result
    def paragraph(value, x, top, width=CW, size=10, leading=15, bold=False, color=ink):
        for line in lines(value, width, size, bold):
            text(line, x, top, size, bold, color)
            top -= leading
        return top
    def header(page, label):
        c.setFillColor(blue)
        c.rect(0, H-11, W, 11, fill=1, stroke=0)
        text('PINGU BALL  /  PPO-CLIP', M, H-37, 9, True, blue)
        c.setStrokeColor(grid)
        c.line(M, 44, W-M, 44)
        text('튜토리얼 2 점프 블록 | 2026-10-31 | 실제 저장 로그 기준', M, 28, 8, color=muted)
        text(f'{page} / 4', W-M-26, 28, 8, color=muted)
        text(label, M, 764, 25, True)
    def table(top, headers, rows, widths, heights=None, size=9.3):
        x = M
        c.setFillColor(blue)
        c.rect(M, top-26, sum(widths), 26, fill=1, stroke=0)
        for value, width in zip(headers, widths):
            text(value, x+9, top-17, size, True, HexColor('#FFFFFF'))
            x += width
        y = top-26
        for i, row in enumerate(rows):
            height = heights[i] if heights else 26
            c.setFillColor(pale if i % 2 == 0 else HexColor('#FFFFFF'))
            c.rect(M, y-height, sum(widths), height, fill=1, stroke=0)
            c.setStrokeColor(grid)
            c.line(M, y-height, M+sum(widths), y-height)
            x = M
            for j, (value, width) in enumerate(zip(row, widths)):
                wrapped = lines(value, width-18, size, bold=False)
                assert len(wrapped)*12 <= height-5, (value, height)
                yy = y-(height-len(wrapped)*12)/2-9
                for line in wrapped:
                    text(line, x+9, yy, size, False, ink if j % 2 else muted)
                    yy -= 12
                x += width
            y -= height
        return y
    def cards(y, items):
        width = (CW-20)/3
        for i, (label, value, note) in enumerate(items):
            x = M+i*(width+10)
            c.setFillColor(pale)
            c.roundRect(x, y, width, 72, 7, fill=1, stroke=0)
            text(label, x+12, y+52, 9, color=muted)
            text(value, x+12, y+26, 23, True, blue)
            text(note, x+12, y+11, 8, color=muted)
    def image(name, top=711):
        width, height = CW, CW*6.8/9.2
        c.drawImage(str(OUTPUT/'figures'/name), M, top-height, width, height,
                    preserveAspectRatio=True, mask='auto')
        return top-height

    header(1, '최종 PPO 설정')
    paragraph('원래 튜토리얼 2 점프 블록만 학습했습니다. 최종 실행의 설정과 저장된 최고 모델을 기준으로 정리했습니다.', M, 733, size=10.5)
    cards(626, [('별도 100회 평가', '92%', '최고 모델 92회 성공 / 8회 실패'),
                ('최고 모델 학습 시점', '80만 행동', '최종 실행 종료 시점은 92만 행동'),
                ('최종 실행 추가 학습', '20만 행동', '72만 행동 모델에서 이어 학습')])
    settings = [
        ['알고리즘', 'PPO-Clip', '학습 대상', '튜토리얼 2 점프 블록'],
        ['학습률', '0.0001', '할인율 gamma', '1.0'],
        ['추가 학습 행동', '200,000회', '업데이트 반복', '5회 (n_epochs)'],
        ['환경 수', '4개', '환경당 수집 길이', '512 (n_steps)'],
        ['미니배치 크기', '256', '1회 수집 묶음', '2,048 행동 (4 x 512)'],
        ['GAE lambda', '0.95', '정책 clip 범위', '0.2'],
        ['엔트로피 계수', '0.03', '가치 손실 계수', '0.5'],
        ['최대 gradient norm', '0.5', '목표 KL', '0.03'],
        ['advantage 정규화', '사용', '학습 seed', '42'],
        ['에피소드 제한', '180초', '행동 유지', '20 물리 틱 (frame_skip)'],
        ['정기 평가 간격', '20,000 행동', '정기 평가 횟수', '최대 확률 1회 + 확률적 5회'],
        ['체크포인트 간격', '50,000 행동', '학습 장치', 'CPU / 1 스레드'],
        ['관측 / 특징 차원', '416 / 128', '정책 / 가치 MLP', '[128, 128] / [128, 128]'],
        ['학습 파라미터', '136,964개', '계산 시간 비율', '0.5 (학습 시 대기 포함)'],
    ]
    table(605, ['설정', '값', '설정', '값'], settings, [96, 154, 96, CW-346], size=8.7)
    paragraph('모델: LocalGeometryExtractor + 분리된 정책·가치 특징 추출기. MLP 활성화는 Tanh이며, 특징 추출기 내부는 ReLU입니다. 행동은 왼쪽·키 놓기·오른쪽의 3개입니다.', M, 191, size=9.3, leading=15)
    paragraph('행동 수는 4개 환경의 합계입니다. 정기 평가와 별도 100회 평가는 학습 행동 수에 포함되지 않습니다. 임의 연습 맵과 정답 행동 주입은 사용하지 않습니다.', M, 132, size=9.3, leading=15)
    paragraph('출처: 최종 실행 config.json, best/best_model.zip, PPO/config.py. 사용한 원본 경로와 SHA-256은 함께 제공한 report_data.json에 기록했습니다.', M, 78, size=8, leading=12, color=muted)
    c.showPage()

    header(2, '최종 보상 조건')
    paragraph('공통 보상과 보조 보상을 분리했습니다. 보조 보상은 점프 블록을 사용한 해당 구간의 도약 중에만 적용합니다.', M, 733, size=10.5)
    rewards = [
        ['이글루 도착', '+100', '도착 성공 시 지급하고 에피소드를 종료합니다.'],
        ['실패', '-25', '낙하·장애물 충돌 등 실제 실패 시 종료합니다.'],
        ['시간 초과', '-25', '게임 내 180초 안에 성공하지 못하면 종료합니다.'],
        ['핵심 구간 최초 달성', '+10', '점프 블록을 밟은 후 해당 다음 목표 발판에 실제 최초 착지했을 때 지급합니다. 밟기만 하거나 옆면·아랫면에 닿으면 지급하지 않습니다.'],
        ['목표 높이 최초 진입', '+0.5', '점프 블록 사용 후 공의 발밑이 다음 목표 발판 윗면의 ±16픽셀 범위에 처음 들어왔을 때 지급합니다.'],
        ['목표와 가로 정렬', '+0.5', '목표 높이 범위에서 공의 가로 범위가 목표 발판과 처음 겹쳤을 때 지급합니다. 실제 착지 이전에도 받을 수 있습니다.'],
        ['일반 이동·자동 반동·생존', '0', '단순 이동과 반복 반동·생존에는 보상이 없습니다.'],
    ]
    table(691, ['상황', '보상', '지급 조건'], rewards, [126, 54, CW-180],
          heights=[37, 37, 37, 65, 57, 57, 39], size=9.2)
    text('중복 지급과 종료 처리', M, 291, 14, True)
    rules = [
        '구간당 +10과 두 보조 보상은 에피소드마다 각각 1회만 지급합니다. 같은 구간 재방문과 하나로 연결된 발판 내부 이동은 중복 인정하지 않습니다.',
        '다른 발판에 먼저 착지하면 이전 점프 블록의 구간 달성 자격을 취소합니다. 다시 점프 블록을 사용해도 이미 받은 보조 보상은 반복 지급하지 않습니다.',
        '실패와 시간 초과가 겹쳐도 -25는 한 번만 적용합니다. 실패·시간 초과가 발생한 물리 틱에는 새 보조 보상을 지급하지 않습니다.',
        '마지막 구간 착지와 도착 성공이 함께 발생하면 +10과 +100을 합산합니다. 목표 높이는 실제 발판에 대한 상대 위치로 판정합니다.',
    ]
    y = 266
    for i, rule in enumerate(rules, 1):
        y = paragraph(f'{i}. {rule}', M, y, size=9.2, leading=14)-10
    c.setFillColor(pale)
    c.roundRect(M, 71, CW, 53, 7, fill=1, stroke=0)
    text('튜토리얼 2 최대 보상', M+14, 104, 10, True)
    text('성공 100 + 구간 30 + 보조 3 = 133점', M+14, 83, 15, True, blue)
    c.showPage()

    header(3, '최종 20만 행동의 학습 추이')
    paragraph('72만 행동의 최고 모델에서 이어 학습해 92만 행동에 종료했습니다. 점선은 이번 실행의 최고 모델이 저장된 추가 8만 행동(누적 80만) 시점입니다.', M, 733, size=10)
    image('training_progress.png', top=700)
    s = data['stats']
    cards(232, [('학습 최근 100회 성공률', f'{s["last_100_success"]:.0%}', '학습 마지막 100회: 88회 성공'),
                ('마지막 모델 정기 평가', f'{s["final_small_evaluation"]:.1%}', '92만 행동 모델 / 6회 중 5회'),
                ('최고 모델 별도 평가', '92%', '80만 행동 모델 / 100회 중 92회')])
    paragraph(f'이번 실행은 {s["episodes"]:,}개 에피소드를 완료했고 {s["successes"]:,}회 성공했습니다. 전체 에피소드 성공률은 {s["successes"]/s["episodes"]:.2%}이며, 마지막 100회 평균 보상은 공통 {s["last_100_base"]:.2f}, 보조 {s["last_100_aux"]:.2f}입니다.', M, 203, size=9.4, leading=15)
    paragraph('학습 곡선은 최근 최대 100개 에피소드의 이동 평균입니다. 정기 평가는 최대 확률 행동 1회와 확률적 행동 5회의 합계입니다. 같은 행동 수에서 마지막 업데이트 전후의 두 평가가 있으면 모두 표시했습니다.', M, 145, size=9.1, leading=14, color=muted)
    paragraph('92%는 최고 모델의 별도 평가 결과이며, 마지막 모델의 성공률과 구분해야 합니다. 그림은 저장된 로그를 그대로 사용했으며, 학습 중의 하락 구간도 포함합니다.', M, 92, size=9.1, leading=14, color=muted)
    c.showPage()

    header(4, '최고 모델 100회 평가 비교')
    paragraph('세 모델 모두 같은 원래 튜토리얼 2와 동일한 100개 평가 시드에서 확률에 따라 행동했습니다. 최대 확률 행동 1회는 각 100회 집계에서 제외했습니다.', M, 733, size=10)
    image('model_evaluation.png', top=700)
    comparisons = []
    for summary in data['evaluation_summaries']:
        low, high = summary['wilson_95_interval']
        comparisons.append([f'{summary["model_steps"]/10000:g}만 행동',
            f'{summary["successes"]} / 100', f'{summary["success_rate"]:.0%}',
            f'{low:.1%} - {high:.1%}',
            f'성공 / {summary["deterministic"]["simulation_seconds"]:.2f}초'])
    table(303, ['최고 모델', '성공 / 평가', '성공률', '95% Wilson 구간', '별도 최대 확률 행동'], comparisons,
          [86, 82, 60, 130, CW-358], heights=[30, 30, 30], size=9)
    paragraph('최고 모델의 평가 성공률은 68% → 87% → 92%로 개선됐습니다. 최종 100회 평가에서는 92회 성공·8회 실패했고, 별도 최대 확률 행동 실행은 약 9.02초에 성공했습니다.', M, 165, size=9.4, leading=15)
    paragraph('표의 구간은 고정 모델의 확률적 행동 성공률에 대한 95% Wilson 구간입니다. 표본은 모델당 100회이며, 92%가 모든 실행에서 90% 이상을 보장한다는 뜻은 아닙니다. 설정 변경의 단독 효과를 입증하는 대조 실험도 아닙니다.', M, 109, size=8.6, leading=13, color=muted)
    paragraph('범위: 원래 튜토리얼 2의 성능입니다. 일반 스테이지 성능이나 새로운 맵에 대한 일반화는 이 평가에서 측정하지 않았습니다.', M, 63, size=8.5, leading=12, color=muted)
    c.save()
    print(f'최종 PDF 생성: {path}')


def main(argv=None):
    parser = argparse.ArgumentParser(description='최종 PPO 설정·보상·성능 보고서 생성')
    parser.add_argument('stage', choices=['prepare', 'build'])
    args = parser.parse_args(argv)
    if args.stage == 'prepare':
        prepare()
    else:
        build_pdf()


if __name__ == '__main__':
    main()
