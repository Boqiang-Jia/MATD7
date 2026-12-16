"""Launch, stop and inspect three original-MATD7 + TARGET experiments."""
from pathlib import Path
import argparse,csv,fcntl,json,os,signal,subprocess,sys,time

ROOT=Path(__file__).resolve().parent
MAPS=['HalfCheetah','Hopper','Walker2d']

def read_json(path):
 try:return json.loads(path.read_text())
 except (OSError,ValueError):return {}

def run_dir(name):return ROOT/'runs'/name/'seed_1'

def trainer(name):return ROOT/('train_walker2d.py' if name=='Walker2d' else 'train.py')

def workers(name):
 found=[]
 for proc in Path('/proc').iterdir():
  if not proc.name.isdigit():continue
  try:
   args=(proc/'cmdline').read_bytes().split(b'\0')
   if ((proc/'stat').read_text().split()[2]!='Z' and any(str(path).encode() in args for path in [ROOT/'train.py',trainer(name)])
       and str(run_dir(name)).encode() in args):found.append(int(proc.name))
  except (OSError,ProcessLookupError):pass
 return found

def available_ram():
 for line in Path('/proc/meminfo').read_text().splitlines():
  if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
 return None

def show(selected):
 budget=read_json(ROOT/'experiment_manifest.json').get('common_args',{}).get('steps',5000000)
 print(f'Original MATD7 + TARGET | joint-action local SALE | seed 1 | {budget:,} total steps per map')
 print('SALE f target: 0.99 target + 0.01 online each update; Actor/Critic snapshots: 250 updates')
 print('Walker2d: actions mapped to the joint observed by each agent (fixed 2026-12-01)')
 print(f'{"Map":<13} {"PID":<9} {"Phase":<19} {"Env steps":>12} {"Progress":>9} {"Updates":>12} {"Last eval":>12}')
 for name in selected:
  run=run_dir(name);state=read_json(run/'progress.json');pids=workers(name)
  phase=state.get('phase','not started')
  if not pids and phase not in ['stopped','complete','not started']:phase='exited: check log'
  reward='-'
  try:
   with (run/'evaluation.csv').open() as stream:rows=list(csv.DictReader(stream))
   if rows:reward=f'{float(rows[-1]["mean_reward"]):.1f}'
  except (OSError,ValueError):pass
  percent=100*state.get('environment_steps',0)/budget
  print(f'{name:<13} {str(pids[0]) if pids else "-":<9} {phase:<19} {state.get("environment_steps",0):>12,} {percent:>8.2f}% {state.get("gradient_updates",0):>12,} {reward:>12}')
 print('Runs:',ROOT/'runs')

def monitor():
 with (ROOT/'.monitor.lock').open('a') as lock:
  try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return
  with (ROOT/'resources.csv').open('a',buffering=1) as stream:
   writer=csv.writer(stream)
   if stream.tell()==0:writer.writerow(['wall_time','map','pid','environment_steps','updates','phase','rss_mib','available_ram_mib','gpu_memory_mib','gpu_util_percent','disk_available_gib'])
   while True:
    current={name:workers(name) for name in MAPS}
    if not any(current.values()):return
    try:gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).splitlines()[0].split(',')
    except (OSError,subprocess.SubprocessError):gpu=['','']
    disk=os.statvfs(ROOT);ram=available_ram()
    for name,pids in current.items():
     state=read_json(run_dir(name)/'progress.json')
     for pid in pids:
      try:rss=int((Path('/proc')/str(pid)/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')/2**20
      except (OSError,ValueError):rss=''
      writer.writerow([time.strftime('%Y-%m-%dT%H:%M:%S%z'),name,pid,state.get('environment_steps'),state.get('gradient_updates'),state.get('phase'),rss,ram/2**20 if ram else '',*[x.strip() for x in gpu],disk.f_bavail*disk.f_frsize/2**30])
    time.sleep(30)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['start','stop','status','monitor'])
 parser.add_argument('--env',choices=['all',*MAPS],default='all');args=parser.parse_args()
 selected=MAPS if args.env=='all' else [args.env]
 if args.action=='monitor':monitor();return
 if args.action=='status':show(selected);return
 with (ROOT/'.launcher.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if args.action=='stop':
   for name in selected:
    active=workers(name)
    for pid in active:os.kill(pid,signal.SIGTERM)
    print(name,'save-and-stop requested' if active else 'already stopped')
   return
  remaining=[name for name in selected if not workers(name) and not (run_dir(name)/'done.json').exists()]
  ram=available_ram();disk=os.statvfs(ROOT)
  if disk.f_bavail*disk.f_frsize<8*2**30:raise RuntimeError('Need at least 8 GiB free disk for checkpoints')
  if ram is not None and ram<(2.3*len(remaining)+1.5)*2**30:raise RuntimeError('Insufficient RAM for requested workers')
  manifest=read_json(ROOT/'experiment_manifest.json')
  environment=os.environ.copy();environment.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MUJOCO_GL='egl',PYTHONUNBUFFERED='1')
  for name in selected:
   run=run_dir(name);active=workers(name)
   if active:print(name,'already running',active);continue
   if (run/'done.json').exists():print(name,'already complete');continue
   run.mkdir(parents=True,exist_ok=True)
   if (run/'metadata.json').exists() and not (run/'latest.pt').exists():raise RuntimeError('Initialized run has no recoverable checkpoint: '+name)
   command=[sys.executable,'-u',str(trainer(name)),'--env',name]
   for key,value in manifest['common_args'].items():command+=['--'+key.replace('_','-'),str(value)]
   command+=['--output',str(run)]
   if (run/'latest.pt').exists():command.append('--resume')
   (run/'launch_command.json').write_text(json.dumps(command,indent=2))
   with (run/'training.log').open('a') as log:
    process=subprocess.Popen(command,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   (run/'training.pid').write_text(str(process.pid)+'\n')
   print('STARTED',name,'PID',process.pid,'run',run)
  with (ROOT/'monitor.log').open('a') as log:
   subprocess.Popen([sys.executable,'-u',str(ROOT/'suite.py'),'monitor'],cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)

if __name__=='__main__':main()
