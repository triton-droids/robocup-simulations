"""Score the preserved checkpoints against Plus under fixed evaluation settings."""
import json,os,subprocess,sys
from pathlib import Path
root=Path('/workspace/project'); os.chdir(root)
out=root/'runs/rolling_eval'; out.mkdir(parents=True,exist_ok=True)
folders=list((root/'logs/rsl_rl/k1_bkick_rolling').glob('*_rolling_v1'))
assert len(folders)==1,folders
run=folders[0]
policies={'plus_v1':root/'booster/policies/k1_bkick_plus_v1.pt',**{f'rolling_{i}':run/f'model_{i}.pt' for i in (999,1999,2999)}}
env=os.environ.copy(); env.update(PYTHONPATH=str(root/'booster'),K1_BALL_SIZE='4')
records=[]
for condition in ('rolling','plus'):
 for name,checkpoint in policies.items():
  if condition=='plus' and name not in ('plus_v1','rolling_2999'): continue
  if not checkpoint.exists():
   records.append({'policy':name,'condition':condition,'status':'missing_checkpoint'}); continue
  for seed in (0,1):
   label=f'{condition}_{name}_seed{seed}'
   args=[sys.executable,'-u','-m','k1_mjlab.scripts.check_bkick','--'+condition,'--checkpoint',str(checkpoint),'--num-envs','64','--steps','1500','--device','cuda:0','--seed',str(seed),'--out',str(out/(label+'.json'))]
   try:
    with (out/(label+'.log')).open('w') as log:
     code=subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1200).returncode
   except subprocess.TimeoutExpired: code=124
   records.append({'policy':name,'condition':condition,'seed':seed,'exit_code':code,'file':label+'.json'})
   (out/'index.json').write_text(json.dumps(records,indent=2)+'\n')
print(json.dumps(records,indent=2))
