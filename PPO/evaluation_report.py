"""Reproduce every saved evaluation trial and build an offline replay report."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path


def plot_summary(folder, summary, replays):
    import os
    folder = Path(folder)
    os.environ.setdefault('MPLCONFIGDIR', str(folder/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = Path(__file__).resolve().parents[1]/'assets/fonts/NanumGothic-Regular.ttf'
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font)).get_name(),
                         'axes.unicode_minus': False, 'font.size': 11})
    trials = [r for r in replays if not r['deterministic']]
    x = list(range(1, len(trials)+1))
    cumulative, wins = [], 0
    for i, r in enumerate(trials):
        wins += r['success']
        cumulative.append(wins/(i+1)*100)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout='constrained')
    fig.set_facecolor('#101b29')
    for ax in axes.flat:
        ax.set_facecolor('#192b3e')
        ax.tick_params(colors='#d5e4ef')
        ax.xaxis.label.set_color('#d5e4ef')
        ax.yaxis.label.set_color('#d5e4ef')
        ax.title.set_color('#edf4fc')
        ax.grid(alpha=.13)
        for spine in ax.spines.values():
            spine.set_color('#496178')
    axes[0, 0].plot(x, cumulative, color='#8ecaff')
    axes[0, 0].axhline(90, color='#b6c8da', linestyle='--', linewidth=1)
    axes[0, 0].set(title=f'누적 성공률 · {wins}/{len(trials)} 성공',
                  xlabel='평가 회차', ylabel='성공률 (%)', ylim=(0, 105))
    colors = ['#7ce1b1' if r['success'] else '#ffab9d' for r in trials]
    axes[0, 1].plot(x, [r['base_reward'] for r in trials], color='#496178', linewidth=.7)
    axes[0, 1].scatter(x, [r['base_reward'] for r in trials], c=colors, s=13)
    axes[0, 1].set(title='회차별 공통 보상 · 성공 초록 / 실패 주황',
                  xlabel='평가 회차', ylabel='공통 보상', ylim=(-30, 140))
    axes[1, 0].plot(x, [r['shaping_reward'] for r in trials], color='#e3c18f')
    axes[1, 0].set(title='회차별 보조 보상', xlabel='평가 회차',
                  ylabel='보조 보상', ylim=(0, 3.2))
    counts = [sum(not r['success'] and r['sections'] == k for r in trials) for k in range(4)]
    labels = ['첫 착지 전', '1구간 달성 후', '2구간 달성 후', '3구간 달성 후']
    if not counts[-1]:
        counts, labels = counts[:-1], labels[:-1]
    bars = axes[1, 1].bar(labels, counts, color='#ffab9d', width=.55)
    axes[1, 1].bar_label(bars, labels=[f'{n}회' for n in counts], padding=5, color='#edf4fc')
    axes[1, 1].set(title=f'실패 {len(trials)-wins}회의 발생 구간', ylabel='실패 횟수', ylim=(0, max(counts)+2))
    fig.suptitle(f'튜토리얼 2 · 고정된 최고 모델 · 100회 평가 {summary["success_rate"]:.0%}\n'
                 f'{summary["model_steps"]:,} 행동 시점 · 가중치 갱신 없음', color='#edf4fc', fontsize=17)
    fig.savefig(folder/'overview.png', dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def create_report(evaluation_dir, *, limiter=None):
    import torch
    from stable_baselines3 import PPO
    from .config import RewardConfig, ShapingConfig
    from .env import JumpBlockEnv
    from .map_info import make_training_level
    from .policy_stats import action_probabilities
    from .report import image_uri

    folder = Path(evaluation_dir).resolve()
    summary = json.loads((folder/'summary.json').read_text())
    if summary.get('status') != 'completed':
        raise ValueError('완료된 평가 결과가 필요합니다')
    payload = (folder/'source_model.zip').read_bytes()
    if hashlib.sha256(payload).hexdigest() != summary['source_sha256']:
        raise ValueError('평가 당시 모델 사본이 일치하지 않습니다')
    config = json.loads((folder/'config.json').read_text())
    with (folder/'episodes.csv').open(encoding='utf-8') as handle:
        expected = list(csv.DictReader(handle))
    if len(expected) != summary['stochastic_episodes']+1:
        raise ValueError('평가 회차 수가 일치하지 않습니다')
    output = folder/'visualization'
    output.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    model = PPO.load(io.BytesIO(payload), device='cpu')
    if summary.get('parameters_loaded_from_pt'):
        parameters = (folder/'evaluated_policy.pt').read_bytes()
        if hashlib.sha256(parameters).hexdigest() != summary['parameter_sha256']:
            raise ValueError('평가 당시 .pt 파일이 일치하지 않습니다')
        model.policy.load_state_dict(torch.load(io.BytesIO(parameters),
            map_location='cpu', weights_only=True), strict=True)
    env = JumpBlockEnv(frame_skip=config['training']['frame_skip'],
        time_limit=config['training']['time_limit'],
        reward_config=RewardConfig(**config['rewards']),
        shaping_config=ShapingConfig(**summary['shaping']))
    replays = []
    print('평가 당시 가중치·난수 시드를 고정해 전체 성공·실패 회차를 재현합니다.', flush=True)
    try:
        with torch.random.fork_rng(devices=[]):
            for row in expected:
                trial, seed = int(row['trial']), int(row['seed'])
                deterministic = row['deterministic'] == 'True'
                torch.manual_seed(seed)
                obs, _ = env.reset(seed=seed)
                events = []
                def frame(probabilities, action):
                    return [round(env.world.time, 6), round(env.world.ball.x, 3),
                        round(env.world.ball.y, 3), env.base_return, env.shaping_return,
                        *[round(float(p), 6) for p in probabilities], int(action),
                        len(env.rewards.completed)]
                frames = [frame(action_probabilities(model, obs), 1)]
                while True:
                    probabilities = action_probabilities(model, obs)
                    action, _ = model.predict(obs, deterministic=deterministic)
                    obs, _, terminated, truncated, info = env.step(action)
                    frames.append(frame(probabilities, action))
                    events.extend(info['reward_events'])
                    if limiter:
                        limiter.pace()
                    if terminated or truncated:
                        break
                if (info['reason'] != row['reason']
                        or info['is_success'] != bool(int(row['success']))
                        or info['sections_completed'] != int(row['sections'])
                        or env.episode_steps != int(row['steps'])
                        or abs(info['simulation_time']-float(row['simulation_seconds'])) > 1e-6
                        or abs(info['base_return']-float(row['base_reward'])) > 1e-6
                        or abs(info['shaping_return']-float(row['shaping_reward'])) > 1e-6):
                    raise RuntimeError(f'회차 {trial} 재현 결과가 기존 평가와 다릅니다')
                replays.append(dict(trial=trial, seed=seed, deterministic=deterministic,
                    success=bool(info['is_success']), reason=info['reason'],
                    seconds=info['simulation_time'], sections=info['sections_completed'],
                    base_reward=info['base_return'], shaping_reward=info['shaping_return'],
                    failure_detail=info.get('failure_detail', ''), frames=frames, events=events))
                if trial % 10 == 0:
                    print(f'검증된 평가 재생 {trial}/{summary["stochastic_episodes"]}', flush=True)
    finally:
        env.close()
    stochastic = [r for r in replays if not r['deterministic']]
    if sum(r['success'] for r in stochastic) != summary['successes']:
        raise RuntimeError('재현한 성공 횟수가 기존 평가와 다릅니다')
    failure_counts = [sum(not r['success'] and r['sections'] == i for r in stochastic)
                      for i in range(4)]
    analysis = dict(successes=summary['successes'], trials=len(stochastic),
        failure_by_completed_sections=failure_counts,
        exact_reproduction_verified=True, training_performed=False)
    (output/'analysis.json').write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding='utf-8')
    (output/'replays.json').write_text(json.dumps(replays, ensure_ascii=False), encoding='utf-8')
    plot_summary(output, summary, replays)
    level = make_training_level()
    assets = Path(__file__).resolve().parents[1]/'assets'
    winter = assets/'assets_v2/winter_cartoon'
    data = dict(summary=summary, analysis=analysis, replays=replays,
        map=dict(width=level.width, height=level.height, goal=level.goal,
            tiles=[dict(x=p.x, y=p.y, w=p.w, h=p.h, kind=p.kind) for p in level.platforms]),
        images=dict(background=image_uri(assets/'stage_background.png'),
            normal=image_uri(winter/'block_basic.png', crop_alpha=128),
            spring=image_uri(winter/'block_jump.png', crop_alpha=1),
            goal=image_uri(winter/'goal_igloo.png', crop_alpha=1),
            ball=image_uri(winter/'ball.png', crop_alpha=1)))
    html = HTML.replace('__DATA__', json.dumps(data, ensure_ascii=False).replace('<', '\\u003c'))
    path = output/'index.html'
    path.write_text(html, encoding='utf-8')
    print(f'평가 시각화 완료: {path}', flush=True)
    return path


HTML = '''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>튜토리얼 2 · 100회 평가</title>
<style>
:root{color-scheme:dark;--bg:#101b29;--panel:#192b3e;--text:#edf4fc;--muted:#b6c8da;--line:#496178;--success:#7ce1b1;--failure:#ffab9d;--blue:#8ecaff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px system-ui,sans-serif;line-height:1.6}main{max-width:1220px;margin:auto;padding:24px}h1{font-size:26px;margin:0 0 8px}h2{font-size:19px;margin:0 0 12px}p{margin:8px 0}.muted{color:var(--muted)}.panel{background:var(--panel);padding:20px;border-radius:14px;margin:20px 0}.row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}.row label{display:flex;align-items:center;gap:8px}button,select{font:inherit;color:var(--text);background:#27455e;border:1px solid #56738c;border-radius:8px;padding:8px 12px;cursor:pointer}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--blue);outline-offset:3px}button:disabled{opacity:.45;cursor:default}.primary{background:#335b7b}canvas{display:block;width:100%;height:auto;border-radius:10px;background:#bde7fc}#seek{width:100%;accent-color:var(--blue)}.grid{display:grid;grid-template-columns:repeat(20,minmax(0,1fr));gap:5px;margin:14px 0}.trial{padding:6px 0;border:1px solid transparent;font-variant-numeric:tabular-nums;font-size:12px}.trial.success{background:#1e5049}.trial.failure{background:#673d3c}.trial[aria-pressed=true]{border:2px solid var(--text);padding:5px 0}.legend{display:flex;gap:18px;flex-wrap:wrap}.dot{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}.dot.success{background:var(--success)}.dot.failure{background:var(--failure)}.charts{display:grid;grid-template-columns:1fr 1fr;gap:20px}.chart{width:100%;height:auto;display:block;overflow:visible}.chart text{fill:var(--muted);font:12px system-ui}.probabilities{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-top:12px}.track{height:9px;background:#0d1c2a;border-radius:9px;overflow:hidden}.fill{height:100%;background:var(--blue)}.probability[data-active=true] .fill{background:var(--success)}.probability[data-active=true] .key:after{content:' · 선택';color:var(--success)}.key{display:flex;justify-content:space-between;gap:6px;font-variant-numeric:tabular-nums}.notice{border-left:3px solid var(--blue);padding-left:12px}.mono{font-variant-numeric:tabular-nums}.event{color:var(--success)}.replay-head{justify-content:space-between;margin-bottom:12px}#current{min-height:24px}#failure{color:var(--failure)}.fact{font-size:24px;font-weight:600;color:var(--text)}.score{display:flex;gap:28px;flex-wrap:wrap}.score span{display:block}.failure-bars{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:12px}.failure-bar{background:#0d1c2a;height:9px;border-radius:9px;overflow:hidden}.failure-bar span{display:block;background:var(--failure);height:100%}#tablewrap{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;font-size:13px}@media(max-width:760px){main{padding:14px}.panel{padding:14px}.charts{grid-template-columns:1fr}.grid{grid-template-columns:repeat(10,minmax(0,1fr))}.probabilities{gap:8px}.failure-bars{grid-template-columns:1fr}.key{flex-wrap:wrap}.fact{font-size:21px}}
</style>
<main><h1>튜토리얼 2 · 최고 모델 100회 평가</h1><p class="muted" id="subtitle"></p>
<section class="panel"><div class="score"><div><span class="muted">확률적 행동 100회</span><span id="score" class="fact"></span></div><div><span class="muted">최대 확률 행동 · 별도 1회</span><span id="greedy" class="fact"></span></div><div><span class="muted">모델 학습 시점</span><span id="step" class="fact"></span></div></div><p class="muted" id="confidence"></p><p class="notice">평가 당시 .pt 가중치와 난수 시드로 모든 회차를 다시 실행하고, 저장된 성공·실패·보상·시간과 일치하는지 검증했습니다. 추가 학습 없이 재생합니다.</p></section>
<section class="panel"><div class="row replay-head"><h2 style="margin:0">평가 행동 재생</h2><label>보기 <select id="filter"><option value="all">전체 100회</option><option value="failure">실패 13회</option><option value="success">성공 87회</option></select></label></div><div class="legend muted"><span><i class="dot success"></i>성공</span><span><i class="dot failure"></i>실패</span><span>회차를 선택하면 해당 행동을 재생합니다.</span></div><div class="grid" id="trials" aria-label="평가 회차 선택"></div>
<div class="row"><label>선택 회차 <select id="episode" aria-label="재생할 평가 회차"></select></label><button id="play" class="primary">재생</button><button id="ending">종료 2초 전</button><button id="next">다음 회차</button><label>속도 <select id="speed"><option value="0.5">0.5배</option><option value="1" selected>1배</option><option value="2">2배</option><option value="4">4배</option></select></label><label><input id="sequence" type="checkbox">연속 재생</label></div>
<p id="result" class="mono" aria-live="polite"></p><canvas id="world" width="1260" height="540" aria-label="원래 튜토리얼 2에서 평가 모델의 실제 움직임"></canvas><input id="seek" type="range" min="0" value="0" aria-label="재생 시간"><p id="current" class="mono"></p><p id="failure"></p>
<div class="probabilities"><div class="probability" id="prob0"><div class="key"><span>← 왼쪽</span><span id="p0"></span></div><div class="track"><div class="fill" id="bar0"></div></div></div><div class="probability" id="prob1"><div class="key"><span>키 놓기</span><span id="p1"></span></div><div class="track"><div class="fill" id="bar1"></div></div></div><div class="probability" id="prob2"><div class="key"><span>오른쪽 →</span><span id="p2"></span></div><div class="track"><div class="fill" id="bar2"></div></div></div></div><p class="muted">입력 확률은 해당 행동을 선택한 순간의 정책 출력입니다. 착지 목표·정답 경로는 표시하지 않습니다.</p>
</section>
<section class="panel"><h2>100회 평가 추이</h2><div class="charts"><div><p>누적 성공률 <span class="muted">· 모델 고정</span></p><svg id="rate" class="chart" viewBox="0 0 520 240" role="img" aria-label="평가 회차별 누적 성공률"></svg></div><div><p>회차별 보상 <span class="muted">· 공통 / 보조</span></p><svg id="rewards" class="chart" viewBox="0 0 520 240" role="img" aria-label="평가 회차별 공통 보상과 보조 보상"></svg></div></div><p class="muted">100%에서 내려가는 누적선은 같은 모델의 평가 집계입니다. 이 화면에서는 가중치를 업데이트하지 않습니다.</p></section>
<section class="panel"><h2>실패가 발생한 구간</h2><p id="diagnosis"></p><div class="failure-bars" id="failurebars"></div><p class="muted">실패 전 완료한 착지 구간 수로 분류했습니다. 정확한 실수 동작은 각 실패 회차의 재생으로 확인할 수 있습니다.</p><details><summary>회차별 수치 보기</summary><div id="tablewrap"><table><thead><tr><th>회차</th><th>결과</th><th>시간</th><th>착지 구간</th><th>공통 보상</th><th>보조 보상</th><th>seed</th></tr></thead><tbody id="rows"></tbody></table></div></details></section></main>
<script>
const D=__DATA__, $=id=>document.getElementById(id), trials=D.replays.filter(r=>!r.deterministic), greedy=D.replays.find(r=>r.deterministic), all=D.replays;
const name=r=>r.success?'성공':r.reason==='time_limit'?'시간 초과':'실패', percent=x=>(x*100).toFixed(1)+'%', fmt=x=>Number(x).toLocaleString('ko-KR');
$('score').textContent=`${D.summary.successes} / ${trials.length} 성공 · ${percent(D.summary.success_rate)}`;$('greedy').textContent=`${name(greedy)} · ${greedy.seconds.toFixed(2)}초`;$('step').textContent=fmt(D.summary.model_steps)+' 행동';$('subtitle').textContent='원래 튜토리얼 2 · 저장된 최고 모델 · 성공·실패 전체 회차';$('confidence').textContent=`확률적 행동 성공률의 95% 구간: ${D.summary.wilson_95_interval.map(percent).join(' ~ ')} · 최대 확률 행동 1회는 100회 집계에서 제외`;
$('filter').options[1].textContent=`실패 ${trials.filter(r=>!r.success).length}회`;$('filter').options[2].textContent=`성공 ${D.summary.successes}회`;
let selected=1, visible=trials, playing=false, origin=0, started=0, requestId=0, ready=false;
const replay=()=>all.find(r=>r.trial===selected), images={}, ctx=$('world').getContext('2d');
const imageReady=Promise.all(Object.entries(D.images).map(([k,src])=>new Promise(resolve=>{const im=new Image();im.onload=()=>resolve();im.onerror=()=>resolve();im.src=src;images[k]=im})));
function pause(){playing=false;cancelAnimationFrame(requestId);$('play').textContent='재생'}
function draw(){if(!ready)return;const r=replay(),index=Number($('seek').value),f=r.frames[index],m=D.map;ctx.clearRect(0,0,1260,540);if(images.background.naturalWidth)ctx.drawImage(images.background,0,0,1260,540);ctx.save();ctx.scale(1260/m.width,540/m.height);m.tiles.forEach(p=>{const im=images[p.kind]||images.normal;if(im.naturalWidth)ctx.drawImage(im,p.x,p.y,p.w,p.h)});if(images.goal.naturalWidth)ctx.drawImage(images.goal,...m.goal);if(images.ball.naturalWidth)ctx.drawImage(images.ball,f[1]-14,f[2]-14,28,28);ctx.restore();$('current').textContent=`${f[0].toFixed(2)} / ${r.seconds.toFixed(2)}초 · 공통 ${f[3]>=0?'+':''}${f[3]} · 보조 +${f[4]} · 착지 ${f[9]}/3 구간`;
for(let a=0;a<3;a++){$('p'+a).textContent=percent(f[5+a]);$('bar'+a).style.width=(f[5+a]*100)+'%';$('prob'+a).dataset.active=String(index>0&&f[8]===a)}
$('failure').textContent=!r.success&&index===r.frames.length-1?`실패 · ${r.sections}/3 구간 달성 후 종료`:' ';
}
function select(id){pause();selected=id;const r=replay();$('episode').value=String(id);$('seek').max=r.frames.length-1;$('seek').value=0;$('result').textContent=`${r.deterministic?'최대 확률 행동':r.trial+'회차 · 확률적 행동'} · ${name(r)} · 최종 공통 ${r.base_reward} / 보조 +${r.shaping_reward} · seed ${r.seed}`;document.querySelectorAll('.trial').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.trial)===id)));$('next').disabled=id===visible.at(-1)?.trial;draw()}
function build(){pause();visible=trials.filter(r=>$('filter').value==='all'||($('filter').value==='success')===r.success);$('trials').replaceChildren();$('episode').replaceChildren();const det=document.createElement('option');det.value=greedy.trial;det.textContent='별도 · 최대 확률 행동';$('episode').append(det);visible.forEach(r=>{const b=document.createElement('button');b.className='trial '+(r.success?'success':'failure');b.textContent=r.trial;b.dataset.trial=r.trial;b.setAttribute('aria-label',`${r.trial}회차 ${name(r)}`);b.setAttribute('aria-pressed','false');b.onclick=()=>select(r.trial);$('trials').append(b);const o=document.createElement('option');o.value=r.trial;o.textContent=`${r.trial}회차 · ${name(r)}`;$('episode').append(o)});select(visible.some(r=>r.trial===selected)?selected:visible[0]?.trial??greedy.trial)}
function begin(){const r=replay();if(Number($('seek').value)>=r.frames.length-1)$('seek').value=0;origin=r.frames[Number($('seek').value)][0];started=performance.now();playing=true;$('play').textContent='일시 정지';requestId=requestAnimationFrame(animate)}
function next(){const i=visible.findIndex(r=>r.trial===selected);if(i+1<visible.length)select(visible[i+1].trial)}
function animate(now){if(!playing)return;const r=replay(),t=origin+(now-started)/1000*Number($('speed').value);let i=Number($('seek').value);while(i+1<r.frames.length&&r.frames[i+1][0]<=t)i++;$('seek').value=i;draw();if(i===r.frames.length-1){const more=visible.findIndex(v=>v.trial===selected)<visible.length-1;pause();if($('sequence').checked&&more){next();begin()}}else requestId=requestAnimationFrame(animate)}
$('play').onclick=()=>playing?pause():begin();$('episode').onchange=()=>select(Number($('episode').value));$('filter').onchange=build;$('next').onclick=next;$('seek').oninput=()=>{pause();draw()};$('speed').onchange=()=>{if(playing){origin=replay().frames[Number($('seek').value)][0];started=performance.now()}};$('ending').onclick=()=>{pause();const r=replay(),target=Math.max(0,r.seconds-2);let i=r.frames.findIndex(f=>f[0]>=target);$('seek').value=Math.max(0,i);draw()};
const ns='http://www.w3.org/2000/svg';function svgEl(tag,attrs,text){const el=document.createElementNS(ns,tag);Object.entries(attrs).forEach(([k,v])=>el.setAttribute(k,v));if(text!==undefined)el.textContent=text;return el}
function chart(id,series,min,max,labels){const svg=$(id),w=520,h=240,L=44,R=12,T=12,B=40,x=n=>L+(n-1)/(trials.length-1)*(w-L-R),y=v=>h-B-(v-min)/(max-min)*(h-T-B);[0,.5,1].forEach(t=>{const v=min+(max-min)*t;svg.append(svgEl('line',{x1:L,x2:w-R,y1:y(v),y2:y(v),stroke:'#496178','stroke-width':.6}));svg.append(svgEl('text',{x:L-7,y:y(v)+4,'text-anchor':'end'},labels(v)))});[1,25,50,75,100].filter(n=>n<=trials.length).forEach(n=>svg.append(svgEl('text',{x:x(n),y:h-20,'text-anchor':'middle'},n)));svg.append(svgEl('text',{x:w-R,y:h-2,'text-anchor':'end'},'평가 회차'));series.forEach(s=>{svg.append(svgEl('path',{d:s.values.map((v,i)=>(i?'L':'M')+x(i+1).toFixed(2)+','+y(v).toFixed(2)).join(' '),fill:'none',stroke:s.color,'stroke-width':1.7}));if(s.points)s.values.forEach((v,i)=>svg.append(svgEl('circle',{cx:x(i+1),cy:y(v),r:2.2,fill:trials[i].success?'#7ce1b1':'#ffab9d'})))});svg.append(svgEl('rect',{x:L,y:T,width:w-L-R,height:h-T-B,fill:'transparent',tabindex:0,'aria-label':'클릭하면 해당 회차 선택'}));svg.lastChild.addEventListener('click',e=>{const rect=svg.getBoundingClientRect(),px=(e.clientX-rect.left)/rect.width*w;const i=Math.max(0,Math.min(trials.length-1,Math.round((px-L)/(w-L-R)*(trials.length-1))));if($('filter').value!=='all'){$('filter').value='all';build()}select(trials[i].trial)})}
let wins=0;chart('rate',[{values:trials.map((r,i)=>(wins+=Number(r.success))/(i+1)*100),color:'#8ecaff'}],0,100,v=>Math.round(v)+'%');chart('rewards',[{values:trials.map(r=>r.base_reward),color:'#8ecaff',points:true},{values:trials.map(r=>r.shaping_reward),color:'#e3c18f'}],-25,135,v=>Math.round(v));$('rewards').append(svgEl('text',{x:46,y:25,fill:'#8ecaff'},'공통 보상'));$('rewards').append(svgEl('text',{x:140,y:25,fill:'#e3c18f'},'보조 보상'));
const fail=D.analysis.failure_by_completed_sections;$('diagnosis').textContent=`실패 ${trials.length-D.summary.successes}회: 첫 착지 전 ${fail[0]}회 · 1구간 달성 후 ${fail[1]}회 · 2구간 달성 후 ${fail[2]}회`+(fail[3]?` · 3구간 달성 후 ${fail[3]}회`:'');
['첫 착지 전','1구간 달성 후','2구간 달성 후','3구간 달성 후'].forEach((label,i)=>{if(i===3&&!fail[3])return;const d=document.createElement('div'),text=document.createElement('span'),track=document.createElement('div'),fill=document.createElement('span');text.textContent=`${label} · ${fail[i]}회`;track.className='failure-bar';fill.style.width=(fail[i]/Math.max(1,...fail)*100)+'%';track.append(fill);d.append(text,track);$('failurebars').append(d)});
trials.forEach(r=>{const tr=document.createElement('tr');[r.trial,name(r),r.seconds.toFixed(2)+'초',r.sections+'/3',r.base_reward,'+'+r.shaping_reward,r.seed].forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.append(td)});$('rows').append(tr)});
build();imageReady.then(()=>{ready=true;draw()});
</script></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description='완료된 100회 평가의 전체 행동 재생과 추이 시각화')
    parser.add_argument('evaluation_dir', type=Path)
    parser.add_argument('--cpu-duty-cycle', type=float, default=.5)
    args = parser.parse_args(argv)
    from .runtime import DutyCycleLimiter
    create_report(args.evaluation_dir, limiter=DutyCycleLimiter(args.cpu_duty_cycle))


if __name__ == '__main__':
    main()
