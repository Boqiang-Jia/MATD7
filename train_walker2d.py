import os,time,json,csv,random,signal,argparse,hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from walker2d_environment import Walker2dMapped as MultiAgentMujoco
MAPS={'Walker2d':None}
from matd7_target import Config,MATD7Target
PROTOCOL='original_matd7_walker2d_joint_actuator_mapping_20261201_v2'
from replay import JointLAP

STOP=False
def stop_handler(*_):
 global STOP
 STOP=True
 print('STOP requested; saving at the next completed episode/training boundary',flush=True)

def atomic_json(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)

def evaluate(agent,env,episodes,seed):
 values=[]
 for ep in range(episodes):
  o,s=env.reset(seed=seed+1000000+ep);ret=0.
  while True:
   o,s,r,term,trunc=env.step(agent.act(o,checkpoint=True));ret+=r
   if term or trunc:break
  values.append(ret)
 return values

def main():
 import fcntl
 p=argparse.ArgumentParser()
 p.add_argument('--env',choices=list(MAPS),required=True)
 p.add_argument('--seed',type=int,default=1);p.add_argument('--steps',type=int,default=10_000_000)
 p.add_argument('--episode-limit',type=int,default=1000);p.add_argument('--warmup',type=int,default=25000)
 p.add_argument('--eval-every',type=int,default=100000);p.add_argument('--eval-episodes',type=int,default=10)
 p.add_argument('--save-every',type=int,default=100000);p.add_argument('--capacity',type=int,default=1_000_000)
 p.add_argument('--batch',type=int,default=256);p.add_argument('--hidden',type=int,default=256)
 p.add_argument('--latent',type=int,default=256);p.add_argument('--target-update',type=int,default=250)
 p.add_argument('--checkpoint-after',type=int,default=750000)
 p.add_argument('--sale-target-tau',type=float,default=.01)
 p.add_argument('--device',default='cuda');p.add_argument('--resume',action='store_true')
 p.add_argument('--output',type=Path,required=True)
 a=p.parse_args()
 if a.steps<=0 or a.steps%a.episode_limit: p.error('steps must be a positive multiple of episode-limit')
 if a.capacity<a.batch or a.warmup<a.batch:p.error('capacity and warmup must be >= batch')
 torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(a.seed)
 a.output.mkdir(parents=True,exist_ok=True)
 run_lock=(a.output/'.training.lock').open('a')
 fcntl.flock(run_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if a.resume and not (a.output/'latest.pt').is_file():raise RuntimeError('Resume checkpoint missing')
 if (a.output/'latest.pt').exists() and not a.resume:raise RuntimeError('Use --resume or a new output directory')
 env=MultiAgentMujoco(a.env,a.episode_limit);ev=MultiAgentMujoco(a.env,a.episode_limit)
 cfg=Config(batch=a.batch,hidden=a.hidden,latent=a.latent,target_update=a.target_update,checkpoint_after=a.checkpoint_after,sale_target_tau=a.sale_target_tau)
 agent=MATD7Target(env.obs_dim,env.state_dim,cfg,a.device,n_agents=env.n_agents);replay=JointLAP(a.capacity,env.obs_dim,env.state_dim,a.seed,n_agents=env.n_agents)
 import mujoco,gymnasium
 meta=dict(algorithm='MATD7-original-TARGET',protocol=PROTOCOL,env=env.gym_id,partition=env.partition,agent_obsk=0,
  n_agents=env.n_agents,obs_dim=env.obs_dim,state_dim=env.state_dim,episode_limit=a.episode_limit,
  reward='Single environment reward, shared by all agents; no reward scaling',config=asdict(cfg),
  args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
  versions=dict(torch=torch.__version__,mujoco=mujoco.__version__,gymnasium=gymnasium.__version__),
  local_sale=dict(observation='own observation o_i',action='FULL JOINT ACTION A',action_dimension=env.n_agents),
  critic=dict(input='x=[global state; flatten(all observations)], joint actions, central SALE embeddings',
   global_input_dim=agent.joint_dim,joint_action_dim=env.n_agents,twin_critics_per_agent=2),
  sale_target=dict(update='polyak_soft',interval_gradient_updates=1,tau=a.sale_target_tau,
   target_retention=1.-a.sale_target_tau,target='f only, local and central',
   actor_features='current fixed local encoder, copied every 250 updates',
   reference='Existing original MATD7_NEW_SOFT implementation'),
  action_routing=dict(agent_order=[part[0].label for part in env.parts],
   agent_to_actuator=env.agent_to_actuator.tolist(),convention='Replay uses agent order; MuJoCo uses actuator order'),
  extra_global_guidance_branch=False,strict_paper_reproduction=False,
  source_sha256={name:hashlib.sha256((Path(__file__).resolve().parent/name).read_bytes()).hexdigest()
   for name in ['matd7_target.py','train_walker2d.py','walker2d_environment.py','environment.py','replay.py','vendor/mat_obsk.py','vendor/original/TD7.py','vendor/original/buffer.py']})
 steps=episode=0;next_eval=0;next_save=a.save_every;best_eval=-float('inf');history=[]
 if a.resume and (a.output/'latest.pt').exists():
  d=torch.load(a.output/'latest.pt',map_location=a.device,weights_only=False)
  if d.get('protocol')!=PROTOCOL:raise ValueError('Checkpoint belongs to a different architecture/protocol')
  for key in ['env','seed','episode_limit','capacity','warmup','batch','hidden','latent','target_update','checkpoint_after','sale_target_tau','eval_every','eval_episodes','save_every','device']:
   if d['args'][key]!=meta['args'][key]:raise ValueError('Resume configuration mismatch: '+key)
  if d['source_sha256']!=meta['source_sha256']:raise ValueError('Resume source code differs from the saved experiment')
  agent.load_training_state(d['agent']);replay.load_state_dict(d['replay'])
  steps=d['steps'];episode=d['episode'];next_eval=d['next_eval'];next_save=d['next_save']
  best_eval=d['best_eval'];history=d['history'];np.random.set_state(d['numpy_rng']);random.setstate(d['python_rng'])
  torch.set_rng_state(d['torch_rng'].cpu())
  if torch.cuda.is_available():torch.cuda.set_rng_state_all([x.cpu() for x in d['cuda_rng']])
 if a.resume and (a.output/'latest.pt').exists():
  restored=dict(checkpoint=str((a.output/'latest.pt').resolve()),seed=a.seed,environment_steps=steps,episode=episode,gradient_updates=agent.updates,replay_size=replay.size,replay_ptr=replay.ptr,actor_optimizer_states=[len(x.state) for x in agent.actor_opts],critic_optimizer_states=[len(x.state) for x in agent.critic_opts],encoder_optimizer_states=len(agent.enc_opt.state),history_points=len(history),best_eval=best_eval,next_eval=next_eval,next_save=next_save,rng_restored=['python','numpy','torch','cuda','replay'],wall_time=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
  atomic_json(a.output/('resume_'+time.strftime('%Y%m%d_%H%M%S')+'.json'),restored)
  print('RESUMED_FULL_CHECKPOINT '+json.dumps(restored),flush=True)
  del d
 if a.resume and (a.output/'latest.pt').exists():
  # Drop rows newer than the persisted state after a crash; avoid duplicate step curves.
  for name in ['episodes.csv','evaluation.csv']:
   path=a.output/name
   if path.exists():
    with path.open() as f: records=list(csv.reader(f))
    with path.open('w',newline='') as f:
     w=csv.writer(f);w.writerow(records[0]);w.writerows(row for row in records[1:] if int(row[0])<=steps)
 atomic_json(a.output/'metadata.json',meta)
 start=time.monotonic();initial_steps=steps;last_metrics={}
 def status(phase,**extra):
  elapsed=time.monotonic()-start;rate=(steps-initial_steps)/max(elapsed,1e-6)
  atomic_json(a.output/'progress.json',dict(seed=a.seed,phase=phase,environment_steps=steps,total_steps=a.steps,
   percent=100*steps/a.steps,episode=episode,gradient_updates=agent.updates,steps_per_second=rate,
   algorithm='MATD7-original-TARGET',env=a.env,local_sale_action_dim=env.n_agents,critic_global_input_dim=agent.joint_dim,
   sale_target_update=meta['sale_target']['update'],sale_target_tau=meta['sale_target']['tau'],
   sale_target_updates=int(agent.sale_target_sync_count),
   last_training_metrics=last_metrics,
   elapsed_seconds=elapsed,wall_time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
   estimated_remaining_hours=(a.steps-steps)/rate/3600 if rate>0 else None,**extra))
 def save():
  status('saving')
  # Serialize replay snapshots to bound concurrent peak RAM and disk usage.
  with (Path(__file__).resolve().parent/'.checkpoint_io.lock').open('a') as io_lock:
   fcntl.flock(io_lock,fcntl.LOCK_EX)
   tmp=a.output/'latest.tmp'
   torch.save(dict(protocol=PROTOCOL,args=meta['args'],source_sha256=meta['source_sha256'],
    agent=agent.training_state(),replay=replay.state_dict(),steps=steps,
    episode=episode,next_eval=next_eval,next_save=next_save,best_eval=best_eval,history=history,
    numpy_rng=np.random.get_state(),python_rng=random.getstate(),torch_rng=torch.get_rng_state(),
    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []),tmp)
   tmp.replace(a.output/'latest.pt')
  print(f'SAVED seed={a.seed} env_steps={steps} updates={agent.updates}',flush=True)
 agent.on_progress=lambda: status('training')
 signal.signal(signal.SIGTERM,stop_handler);signal.signal(signal.SIGINT,stop_handler)
 if not a.resume:
  weights=hashlib.sha256()
  for name,value in agent.state_dict().items():
   if not name.startswith('sale_target_'):
    weights.update(name.encode());weights.update(value.detach().cpu().numpy().tobytes())
  atomic_json(a.output/'initialization.json',dict(seed=a.seed,from_scratch=True,
   shared_parameter_sha256=weights.hexdigest(),protocol=PROTOCOL,algorithm='MATD7-original-TARGET',env=a.env,
   cpu_rng_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()))
 print('START '+json.dumps(meta),flush=True)
 try:
  with (a.output/'episodes.csv').open('a',buffering=1) as ef,(a.output/'evaluation.csv').open('a',buffering=1) as vf:
   ew=csv.writer(ef);vw=csv.writer(vf)
   metric_columns=['encoder_loss','critic_loss','actor_loss']
   if ef.tell()==0:ew.writerow(['environment_steps','episode','episode_reward','gradient_updates',*metric_columns])
   if vf.tell()==0:vw.writerow(['environment_steps','mean_reward','sd_across_eval_episodes','episode_rewards'])
   while steps<a.steps and not STOP:
    if steps>=next_eval:
     status('evaluation');values=evaluate(agent,ev,a.eval_episodes,a.seed)
     mean=float(np.mean(values));history.append([steps,mean]);next_eval=steps+a.eval_every
     vw.writerow([steps,mean,float(np.std(values)),json.dumps(values)])
     print(f'EVAL seed={a.seed} env_steps={steps}/{a.steps} reward={mean:.3f}',flush=True)
     if mean>best_eval:
      best_eval=mean;torch.save(dict(model=agent.state_dict(),config=asdict(cfg),metadata=meta),a.output/'best_policy.pt')
     if steps==0:save()  # Recoverable from the initial policy even before the first 100k save.
    episode+=1;o,s=env.reset(seed=a.seed*10000000+episode);ret=0.;length=0
    while True:
     action=np.random.uniform(-1,1,env.n_agents).astype(np.float32) if steps<a.warmup else agent.act(o,explore=True)
     no,ns,r,term,trunc=env.step(action);replay.add(o,s,action,no,ns,r,term)
     o,s=no,ns;steps+=1;length+=1;ret+=r
     if term or trunc or steps>=a.steps:break
    metrics={}
    if steps>a.warmup:
     status('training',episode_reward=ret)
     # Episode-frozen actor and batched learning follow TD7 checkpoint scheduling.
     metrics=agent.finish_episode(length,ret,replay)
    if metrics:last_metrics=metrics
    ew.writerow([steps,episode,ret,agent.updates,*[metrics.get(key,'') for key in metric_columns]])
    status('collecting',episode_reward=ret)
    print(f'TRAIN seed={a.seed} env_steps={steps}/{a.steps} ({100*steps/a.steps:.2f}%) ep={episode} return={ret:.2f} updates={agent.updates}',flush=True)
    if steps>=next_save:
     next_save=steps+a.save_every;save()
    if agent.updates>0 and not (a.output/'first_training_checkpoint.json').exists():
     save();atomic_json(a.output/'first_training_checkpoint.json',dict(environment_steps=steps,gradient_updates=agent.updates))
   # Flush any checkpoint evaluation group pending at the budget boundary.
   if not STOP and agent.steps_since:
    agent.eps_since=agent.max_eps-1
    agent.finish_episode(0,agent.min_return,replay)
   if not STOP:
    values=evaluate(agent,ev,a.eval_episodes,a.seed);history.append([steps,float(np.mean(values))])
    vw.writerow([steps,float(np.mean(values)),float(np.std(values)),json.dumps(values)])
   save();status('stopped' if STOP else 'complete')
   if not STOP:atomic_json(a.output/'done.json',dict(seed=a.seed,steps=steps,final_reward=history[-1][1]))
 finally:env.close();ev.close()
if __name__=='__main__':main()
