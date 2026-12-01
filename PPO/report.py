"""Build offline plots and real policy replays only after training completes."""
import argparse
import base64
import csv
import json
import os
from pathlib import Path


def read_csv(path):
    if not path.is_file():
        return []
    with path.open(encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def latest_per_step(rows):
    return list({row['steps']: row for row in rows}.values())


def plot_history(run_dir, output):
    os.environ.setdefault('MPLCONFIGDIR', str(output/'.matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = Path(__file__).resolve().parents[1]/'assets/fonts/NanumGothic-Regular.ttf'
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font)).get_name(),
                         'axes.unicode_minus': False, 'font.size': 10})
    episodes = read_csv(run_dir/'episodes.csv')
    # The final optimizer update can have a second evaluation at the same
    # action count. Preserve both models' results rather than dropping best.
    evaluations = read_csv(run_dir/'evaluations.csv')
    health = latest_per_step(read_csv(run_dir/'policy_health.csv'))
    weights = latest_per_step(read_csv(run_dir/'parameters.csv'))
    config = json.loads((run_dir/'config.json').read_text())
    fig, panels = plt.subplots(3, 2, figsize=(15, 11), layout='constrained')
    fig.set_facecolor('#101c2d')
    for panel in panels.flat:
        panel.set_facecolor('#182b40')
        panel.tick_params(colors='#d5e4ef')
        panel.xaxis.label.set_color('#d5e4ef')
        panel.yaxis.label.set_color('#d5e4ef')
        panel.title.set_color('#ecf5ff')
        panel.grid(alpha=.15)
        for spine in panel.spines.values():
            spine.set_color('#40536a')
        panel.set_xlabel('학습 행동 수')

    def line(panel, rows, key, label, color, **kwargs):
        if rows:
            panel.plot([int(r['steps']) for r in rows], [float(r[key]) for r in rows],
                       label=label, color=color, **kwargs)

    line(panels[0, 0], episodes, 'base_reward', '회차 보상', '#51677f', linewidth=.6)
    line(panels[0, 0], episodes, 'mean_base_reward_100', '최근 100회 평균', '#66def4')
    panels[0, 0].set(title='공통 보상: 착지·성공·실패', ylim=(-27, 135))
    line(panels[0, 1], episodes, 'shaping_reward', '회차 보조 보상', '#74698b', linewidth=.6)
    line(panels[0, 1], episodes, 'mean_shaping_reward_100', '최근 100회 평균', '#c7aaf5')
    panels[0, 1].set(title='보조 보상: 높이·가로 정렬', ylim=(-.05, 3.1))
    line(panels[1, 0], episodes, 'success_rate_100', '학습 최근 100회', '#ffcd6a')
    line(panels[1, 0], evaluations, 'success_rate', '별도 평가', '#81e5a5', marker='o')
    panels[1, 0].set(title='실제 이글루 도착 성공률', ylim=(-.02, 1.02), ylabel='비율 (1 = 100%)')
    for key, label, color in [('left_probability', '왼쪽', '#7cbaff'),
                               ('release_probability', '키 놓기', '#ffcd6a'),
                               ('right_probability', '오른쪽', '#66def4')]:
        line(panels[1, 1], health, key, label, color)
    panels[1, 1].set(title='실제 수집 상태들의 평균 입력 확률', ylim=(-.02, 1.02))
    line(panels[2, 0], episodes, 'sections', '회차 달성', '#51677f', linewidth=.6)
    if episodes:
        mean_sections = []
        values = [int(row['sections']) for row in episodes]
        for index in range(len(values)):
            window = values[max(0, index-99):index+1]
            mean_sections.append(sum(window)/len(window))
        panels[2, 0].plot([int(r['steps']) for r in episodes], mean_sections,
                          label='최근 100회 평균', color='#81e5a5')
    panels[2, 0].set(title='실제 착지한 핵심 구간 수', ylim=(-.05, 3.1))
    line(panels[2, 1], weights, 'weight_l2', '전체 가중치 L2', '#ffcd6a')
    panels[2, 1].set(title='학습된 가중치 크기 변화', ylabel='L2 노름')
    for panel in panels.flat:
        if panel.lines:
            panel.legend(facecolor='#182b40', labelcolor='#ecf5ff', fontsize=9)
    steps = json.loads((run_dir/'status.json').read_text())['steps']
    fig.suptitle(f'튜토리얼 2 · PPO-Clip · {steps:,} 행동 · seed {config["training"]["seed"]}\n'
                 '보조 보상과 실제 성공률을 분리한 학습 기록', color='#ecf5ff', fontsize=17)
    fig.savefig(output/'progress.png', dpi=130, facecolor=fig.get_facecolor())
    fig.savefig(output/'progress.svg', facecolor=fig.get_facecolor())
    plt.close(fig)


def collect_replay(path, config, *, stochastic=False, limiter=None, evaluation_index=None):
    import torch
    from stable_baselines3 import PPO
    from .env import JumpBlockEnv
    from .config import RewardConfig, ShapingConfig
    from .policy_stats import action_probabilities
    model = PPO.load(path, device='cpu')
    env = JumpBlockEnv(frame_skip=config['training']['frame_skip'],
        time_limit=config['training']['time_limit'], reward_config=RewardConfig(**config['rewards']),
        shaping_config=ShapingConfig(**config.get('shaping', {'enabled': False})))
    frames = []
    try:
        with torch.random.fork_rng(devices=[]):
            offset = 20_000 if evaluation_index is None else 10_000
            torch.manual_seed(config['training']['seed']+offset)
            def frame(probabilities, action):
                return [round(env.world.time, 5), round(env.world.ball.x, 3),
                        round(env.world.ball.y, 3), env.base_return, env.shaping_return,
                        *[round(float(p), 5) for p in probabilities], int(action)]
            # Replay the evaluation's preceding draws too, so the successful
            # AND failed trials reproduce the saved callback measurements.
            for trial in range(1 if evaluation_index is None else evaluation_index+1):
                obs, info = env.reset(seed=config['training']['seed']+offset+trial)
                deterministic = not stochastic if evaluation_index is None else trial == 0
                frames = [frame(action_probabilities(model, obs), 1)]
                while True:
                    probabilities = action_probabilities(model, obs)
                    action, _ = model.predict(obs, deterministic=deterministic)
                    obs, _, terminated, truncated, info = env.step(action)
                    frames.append(frame(probabilities, action))
                    if limiter is not None:
                        limiter.pace()
                    if terminated or truncated:
                        break
        return dict(model=str(path.name), steps=int(model.num_timesteps),
                    stochastic=stochastic, evaluation_index=evaluation_index,
                    frames=frames, result=info['reason'],
                    base_reward=info['base_return'], shaping_reward=info['shaping_return'],
                    sections=info['sections_completed'])
    finally:
        env.close()


def image_uri(path, *, crop_alpha=None):
    if crop_alpha is None:
        return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
    from PIL import Image
    from io import BytesIO
    with Image.open(path) as source:
        source = source.convert('RGBA')
        bounds = source.getchannel('A').point(lambda a: 255 if a >= crop_alpha else 0).getbbox()
        source = source.crop(bounds)
        buffer = BytesIO()
        source.save(buffer, format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buffer.getvalue()).decode()


def create_report(run_dir, *, limiter=None):
    import torch
    from .export_pt import export_parameters
    from .map_info import make_training_level
    torch.set_num_threads(1)
    run_dir = Path(run_dir).resolve()
    status_path = run_dir/'status.json'
    if not status_path.is_file() or json.loads(status_path.read_text()).get('status') != 'completed':
        raise ValueError('학습이 완료된 실행에서만 완료 후 시각화 자료를 생성합니다.')
    output = run_dir/'report'
    output.mkdir(exist_ok=True)
    def notify(message):
        print(message, flush=True)
        with (run_dir/'terminal.log').open('a', encoding='utf-8') as handle:
            handle.write(message+'\n')
    notify('학습 완료 후 자료 생성 시작: 그래프와 저장 모델의 실제 행동 기록을 만듭니다.')
    config = json.loads((run_dir/'config.json').read_text())
    plot_history(run_dir, output)
    paths = [('학습 전', run_dir/'initial_model.zip', False),
             ('10만 행동', run_dir/'checkpoints/ppo_100000.zip', False),
             ('20만 행동', run_dir/'checkpoints/ppo_200000.zip', False),
             ('최고 평가 모델 · 평가 1', run_dir/'best/best_model.zip', False),
             ('마지막 모델', run_dir/'final_model.zip', False)]
    replays = []
    for label, path, stochastic in paths:
        if path.is_file():
            notify(f'완료 후 재생 기록 생성: {label}')
            replay = collect_replay(path, config, stochastic=stochastic, limiter=limiter,
                                   evaluation_index=0 if label.startswith('최고 평가') else None)
            replay['label'] = label
            replays.append(replay)
    best_path = run_dir/'best/best_model.zip'
    best_metrics = json.loads((run_dir/'best/metrics.json').read_text()) if best_path.is_file() else None
    if best_path.is_file():
        for index in range(1, 1+config['training']['eval_episodes']):
            notify(f'최고 모델 저장 당시 평가 {index+1} 재현')
            replay = collect_replay(best_path, config, stochastic=True, limiter=limiter,
                                   evaluation_index=index)
            replay['label'] = f'최고 모델 · 평가 {index+1}'
            replays.append(replay)
        saved_episodes = best_metrics['episodes']['tutorial2']
        reproduced = sorted((r for r in replays if r['evaluation_index'] is not None),
                            key=lambda r:r['evaluation_index'])
        if any(r['result'] != original['reason'] or r['base_reward'] != original['base_return']
               for r, original in zip(reproduced, saved_episodes)):
            raise RuntimeError('최고 모델 재생과 저장된 평가 기록이 일치하지 않습니다')
    (output/'replays.json').write_text(json.dumps(replays, ensure_ascii=False), encoding='utf-8')
    for path in (run_dir/'final_model.zip', run_dir/'best/best_model.zip'):
        if path.is_file():
            export_parameters(path)
    level = make_training_level()
    assets = Path(__file__).resolve().parents[1]/'assets'
    winter = assets/'assets_v2/winter_cartoon'
    device_benchmark = run_dir/'device_benchmark.json'
    data = dict(config=config, replays=replays, best_metrics=best_metrics,
        device_benchmark=json.loads(device_benchmark.read_text()) if device_benchmark.is_file() else None,
        evaluations=read_csv(run_dir/'evaluations.csv'),
        parameters=latest_per_step(read_csv(run_dir/'parameters.csv')),
        map=dict(width=level.width, height=level.height, goal=level.goal,
                 tiles=[dict(x=p.x, y=p.y, w=p.w, h=p.h, kind=p.kind) for p in level.platforms]),
        images=dict(background=image_uri(assets/'stage_background.png'),
            normal=image_uri(winter/'block_basic.png', crop_alpha=128),
            spring=image_uri(winter/'block_jump.png', crop_alpha=1),
            goal=image_uri(winter/'goal_igloo.png', crop_alpha=1),
            ball=image_uri(winter/'ball.png', crop_alpha=1)),
        graph=image_uri(output/'progress.png'))
    html = HTML.replace('__DATA__', json.dumps(data, ensure_ascii=False).replace('<', '\\u003c'))
    report = output/'index.html'
    report.write_text(html, encoding='utf-8')
    (output/'summary.json').write_text(json.dumps({
        'training_status': json.loads((run_dir/'status.json').read_text()),
        'replay_results': [{k:v for k,v in r.items() if k != 'frames'} for r in replays],
        'evaluations': data['evaluations'],
        'parameters': data['parameters'][-1] if data['parameters'] else None,
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    notify(f'자료 생성 완료: {report}\n'
           f'그래프: {output/"progress.png"}\n'
           f'가중치: {run_dir/"final_model.pt"} / {run_dir/"best/best_model.pt"}')
    progress_path = run_dir/'progress.json'
    if progress_path.is_file():
        progress = json.loads(progress_path.read_text())
        progress['phase'] = '학습 및 자료 생성 완료'
        if data['evaluations']:
            progress['eval_success_rate'] = float(data['evaluations'][-1]['success_rate'])
        progress['report'] = str(report)
        progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


HTML = '''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>튜토리얼 2 학습 결과</title>
<style>body{margin:0;background:#101c2d;color:#e7f0fa;font:16px system-ui,sans-serif}main{max-width:1280px;margin:auto;padding:28px}h1{font-size:27px}p{color:#bbccde;line-height:1.7}.panel{background:#182b40;padding:20px;border-radius:16px;margin:20px 0}img,canvas{max-width:100%;border-radius:10px}canvas{width:100%;background:#bfe8fc}button,select{padding:10px 14px;background:#294a65;color:white;border:1px solid #50738e;border-radius:8px;margin:5px}input{width:100%}table{width:100%;border-collapse:collapse;font-size:14px}td,th{text-align:left;padding:9px;border-bottom:1px solid #40536a}pre{white-space:pre-wrap;overflow-wrap:anywhere}#current{font-variant-numeric:tabular-nums}.muted{color:#aabdd0;font-size:14px}</style>
<main><h1>튜토리얼 2 · 학습 완료 기록</h1><p id="intro"></p><p id="scores"></p>
<section class="panel"><h2>학습 추이</h2><p>공통 보상·보조 보상·실제 성공률을 분리했습니다. 입력 확률은 당시 수집 상태들의 평균입니다.</p><img id="graph" alt="보상, 성공률, 방향키 확률, 착지 구간, 가중치 변화 그래프"></section>
<section class="panel"><h2>학습 시점별 실제 행동 재생</h2><p>각 저장 모델을 원래 맵에서 새로 실행한 기록입니다. 최고 모델은 저장 당시 평가의 성공·실패 전체를 재현했습니다. 학습 당시 화면 녹화와는 구분되며, 재생 버튼을 누를 때만 움직입니다.</p>
<select id="model" aria-label="재생할 모델"></select><button id="play">재생</button><button id="reset">처음으로</button><select id="speed" aria-label="배속"><option value="1">1배속</option><option value="4" selected>4배속</option><option value="12">12배속</option></select>
<p id="result"></p><canvas id="world" width="1260" height="540"></canvas><input id="seek" type="range" min="0" value="0" aria-label="재생 시점"><p id="current"></p><p class="muted">← 왼쪽 / 키 놓기 / → 오른쪽 확률은 해당 행동을 선택한 순간의 값입니다.</p></section>
<section class="panel"><h2>별도 평가 기록</h2><p>최고 모델은 실제 성공률과 공통 보상으로 선정합니다. 보조 보상은 순위에 합산하지 않습니다.</p><div style="overflow:auto"><table><thead><tr><th>학습 행동</th><th>성공률</th><th>공통 보상</th><th>보조 보상</th><th>착지 구간</th></tr></thead><tbody id="eval"></tbody></table></div></section>
<section class="panel"><h2>마지막 가중치 요약</h2><pre id="weights"></pre><p id="device"></p><details><summary>전체 학습 설정 보기</summary><pre id="config"></pre></details></section></main>
<script>const D=__DATA__;const $=id=>document.getElementById(id);const fmt=x=>Number(x).toLocaleString('ko-KR');
$('intro').textContent=`원래 튜토리얼 2만 학습 · ${fmt(D.config.training.total_timesteps)} 행동 · 학습률 ${D.config.training.learning_rate} · 할인율 ${D.config.training.gamma} · seed ${D.config.training.seed}`;
$('graph').src=D.graph;$('config').textContent=JSON.stringify(D.config,null,2);
if(D.best_metrics&&D.evaluations.length){let b=D.best_metrics,f=D.evaluations.at(-1),n=D.config.training.eval_episodes+1;$('scores').textContent=`최고 모델 선정 시 평가 ${(b.success_rate*100).toFixed(1)}% / 마지막 모델 평가 ${(f.success_rate*100).toFixed(1)}% · 각 ${n}회 (최대 확률 행동 1회 + 확률 샘플링 ${n-1}회). 같은 행동 수의 두 평가는 마지막 학습 업데이트 전후 결과입니다.`}
if(D.device_benchmark){let b=D.device_benchmark;let scores=Object.entries(b.results).map(([name,r])=>name+': '+(r.seconds?Number(r.seconds).toFixed(2)+'초':'실행 불가')).join(' / ');$('device').textContent=`장치 속도 비교 (동일 모델·2,048행동, 계산 대기 없음): ${scores}. 빠른 장치: ${b.fastest_device}. 본학습의 계산 비율은 별도 설정입니다.`}
const names={success:'이글루 도착',failure:'실패',time_limit:'180초 시간 초과'};
D.replays.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`${r.label} (${fmt(r.steps)} 행동) · ${names[r.result]||r.result}`;$('model').append(o)});
D.evaluations.forEach(r=>{let tr=document.createElement('tr');[fmt(r.steps),(r.success_rate*100).toFixed(1)+'%',Number(r.mean_reward).toFixed(2),Number(r.mean_shaping_reward).toFixed(2),Number(r.mean_sections).toFixed(2)+'/3'].forEach(x=>{let td=document.createElement('td');td.textContent=x;tr.append(td)});$('eval').append(tr)});
let last=D.parameters.at(-1);$('weights').textContent=last?`학습 파라미터: ${fmt(last.parameter_count)}개 / 텐서: ${last.parameter_tensors}개\n평균: ${Number(last.weight_mean).toFixed(6)} / 표준편차: ${Number(last.weight_std).toFixed(6)} / L2: ${Number(last.weight_l2).toFixed(4)}\n최솟값: ${Number(last.weight_min).toFixed(4)} / 최댓값: ${Number(last.weight_max).toFixed(4)}\n출력층 bias: [${[last.actor_bias_left,last.actor_bias_release,last.actor_bias_right].map(x=>Number(x).toFixed(5)).join(', ')}]`:'가중치 이력 없음';
const images={};let imagesReady=Promise.all(Object.entries(D.images).map(([k,src])=>new Promise(resolve=>{let image=new Image();image.onload=()=>resolve();image.onerror=()=>resolve();image.src=src;images[k]=image})));
const ctx=$('world').getContext('2d');let playing=false,origin=0,startTime=0;const replay=()=>D.replays[Number($('model').value)||0];
function draw(){let r=replay();if(!r)return;let f=r.frames[Number($('seek').value)||0],m=D.map;ctx.clearRect(0,0,1260,540);ctx.drawImage(images.background,0,0,1260,540);ctx.save();ctx.scale(1260/m.width,540/m.height);m.tiles.forEach(p=>{let image=images[p.kind]||images.normal;ctx.drawImage(image,p.x,p.y,p.w,p.h)});ctx.drawImage(images.goal,...m.goal);ctx.drawImage(images.ball,f[1]-14,f[2]-14,28,28);ctx.restore();$('current').textContent=`시간 ${f[0].toFixed(2)}초 · 공통 ${f[3]>=0?'+':''}${f[3]} / 보조 +${f[4]} · 선택: ${['← 왼쪽','키 놓기','→ 오른쪽'][f[8]]} · 확률: ${f.slice(5,8).map(x=>(x*100).toFixed(1)+'%').join(' / ')}`}
function pause(){playing=false;$('play').textContent='재생'}
function select(){pause();let r=replay();$('seek').max=Math.max(0,r.frames.length-1);$('seek').value=0;$('result').textContent=`최종 결과: ${names[r.result]||r.result} · 공통 ${r.base_reward} / 보조 +${r.shaping_reward} · 실제 착지 ${r.sections}/3구간`;draw()}
function animate(now){if(!playing)return;let r=replay(),t=origin+(now-startTime)/1000*Number($('speed').value);let i=Number($('seek').value);while(i+1<r.frames.length&&r.frames[i+1][0]<=t)i++;$('seek').value=i;draw();if(i+1>=r.frames.length)pause();else requestAnimationFrame(animate)}
$('model').onchange=select;$('reset').onclick=select;$('seek').oninput=()=>{pause();draw()};$('speed').onchange=()=>{if(playing){origin=replay().frames[Number($('seek').value)][0];startTime=performance.now()}};
$('play').onclick=()=>{if(playing){pause();return}let r=replay();if(Number($('seek').value)>=r.frames.length-1)$('seek').value=0;origin=r.frames[Number($('seek').value)][0];startTime=performance.now();playing=true;$('play').textContent='일시 정지';requestAnimationFrame(animate)};
imagesReady.then(select);</script></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description='완료된 PPO 학습을 그래프·재생 자료로 변환')
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args(argv)
    from .runtime import DutyCycleLimiter
    print(create_report(args.run_dir, limiter=DutyCycleLimiter(.5)))


if __name__ == '__main__':
    main()
