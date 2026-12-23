"""Run Rolling training and stop on sustained kick/episode collapse."""
import json, math, os, re, signal, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path('/workspace/project')
os.chdir(ROOT)
RUNS = ROOT / 'runs'
RUNS.mkdir(exist_ok=True)
state = {'phase':'starting', 'task':'Booster-K1-BKick-Rolling', 'ball_size':4,
         'commit':'6b3f97b', 'stop_rule':'After iteration 50, stop after 10 consecutive reports with kicks < max(0.5, 25% initial median), or episode length < 25% initial median. Initial median: iterations 10-29.'}
def save():
    state['updated_at'] = time.time()
    tmp=RUNS/'rolling_status.tmp'
    tmp.write_text(json.dumps(state,indent=2)+'\n'); tmp.replace(RUNS/'rolling_status.json')
save()
env=os.environ.copy()
env.update(PYTHONPATH=str(ROOT/'booster'),K1_BALL_SIZE='4',K1_BKICK_INIT=str(ROOT/'booster/policies/k1_bkick_plus_v1.pt'))
for key in ('K1_KICK_INIT','K1_KICK_CLIP','K1_KICK_CRITIC'):
    env.pop(key,None)
cmd=[sys.executable,'-u',str(ROOT/'train_capture.py'),'Booster-K1-BKick-Rolling','--env.scene.num-envs','4096','--agent.logger','tensorboard','--agent.run-name','rolling_v1']
proc=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
state.update(phase='training',training_pid=proc.pid,command=cmd); save()
initial_kicks=[]; initial_length=[]; bad_kicks=bad_length=0
report={}
ansi=re.compile(r'\x1b\[[0-9;]*m')
with (RUNS/'train_rolling_v1.log').open('w',buffering=1) as log:
    for raw in proc.stdout:
        print(raw,end='',flush=True); log.write(raw)
        line=ansi.sub('',raw).strip()
        if line.startswith('[bkick] training starts from '):
            actual=line.split('starts from ',1)[1]
            state['initialization_verified'] = actual == env['K1_BKICK_INIT']
            save()
            if not state['initialization_verified']:
                state.update(stop_reason='Wrong starting checkpoint',phase='stopping')
                os.killpg(proc.pid,signal.SIGTERM)
        if 'Learning iteration' in line and not state.get('initialization_verified'):
            state.update(stop_reason='Missing initialization confirmation',phase='stopping')
            os.killpg(proc.pid,signal.SIGTERM)
        m=re.search(r'Learning iteration (\d+)/3000',line)
        if m: report={'iteration':int(m.group(1))}
        for label,key in [('Metrics/kick/kicks','kicks'),('Mean episode length','episode_length'),('Mean reward','reward'),('Iteration time','iteration_seconds'),('Metrics/kick/rolling_kick_direction_error','rolling_direction_error'),('Metrics/kick/balls_escaped','balls_escaped'),('Episode_Termination/fell','fell')]:
            m=re.search(re.escape(label)+r':\s*([-+\d.eE]+)',line)
            if m: report[key]=float(m.group(1))
        if line.startswith('ETA:') and 'iteration' in report:
            i=report['iteration']
            if 10 <= i < 30:
                if 'kicks' in report: initial_kicks.append(report['kicks'])
                if 'episode_length' in report: initial_length.append(report['episode_length'])
            if i >= 50:
                kt=max(0.5,0.25*statistics.median(initial_kicks)) if initial_kicks else 0.5
                lt=0.25*statistics.median(initial_length) if initial_length else 0
                bad_kicks=bad_kicks+1 if report.get('kicks',math.inf)<kt else 0
                bad_length=bad_length+1 if report.get('episode_length',math.inf)<lt else 0
                if bad_kicks>=10 or bad_length>=10:
                    state.update(stop_reason='Sustained kicks collapse' if bad_kicks>=10 else 'Sustained episode length collapse',phase='stopping')
                    os.killpg(proc.pid,signal.SIGTERM)
            state.update(latest=report.copy(),bad_kicks=bad_kicks,bad_length=bad_length)
            if initial_kicks: state['baseline_kicks']=statistics.median(initial_kicks)
            if initial_length: state['baseline_episode_length']=statistics.median(initial_length)
            save()
code=proc.wait()
state.update(phase='stopped' if state.get('stop_reason') else ('completed' if code==0 else 'failed'),train_exit=code)
save()
sys.exit(0 if code==0 else 1)
