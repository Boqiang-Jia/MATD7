"""Research CTDE extension of TD7. Not an established MATD7 reference implementation."""
import copy,sys
from pathlib import Path
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).parent/'vendor/original'))
from TD7 import Actor,Encoder,Critic,LAP_huber,AvgL1Norm

@dataclass
class Config:
 batch:int=256
 hidden:int=256
 latent:int=256
 gamma:float=.99
 lr:float=3e-4
 policy_freq:int=2
 target_update:int=250
 sale_target_tau:float=.01
 target_noise:float=.2
 noise_clip:float=.5
 alpha:float=.4
 exploration:float=.1
 checkpoint_after:int=750000
 checkpoint_episodes:int=20
 reset_weight:float=.9

def frozen(m):
 m.requires_grad_(False)
 return m

class StateTarget(nn.Module):
 """Independent f only: no g, no optimizer, no random reinitialization."""
 def __init__(self,online):
  super().__init__();self.activ=online.activ
  for name in ['zs1','zs2','zs3']:setattr(self,name,copy.deepcopy(getattr(online,name)))
  self.requires_grad_(False)
 def forward(self,state):
  return AvgL1Norm(self.zs3(self.activ(self.zs2(self.activ(self.zs1(state))))))
 @torch.no_grad()
 def copy_from(self,online):
  for name in ['zs1','zs2','zs3']:getattr(self,name).load_state_dict(getattr(online,name).state_dict())

 @torch.no_grad()
 def soft_update_from(self,online,tau):
  for name in ['zs1','zs2','zs3']:
   for target,source in zip(getattr(self,name).parameters(),getattr(online,name).parameters()):
    target.mul_(1.-tau).add_(source,alpha=tau)

class MATD7Target(nn.Module):
 def __init__(self,obs_dim,state_dim,config=None,device='cuda',n_agents=6):
  super().__init__();self.cfg=config or Config();c=self.cfg
  if not 0.<c.sale_target_tau<=1.:raise ValueError("sale_target_tau must be in (0, 1]")
  if n_agents not in (3,6):raise ValueError('Expected Hopper 3x1 or HalfCheetah/Walker2d 6x1')
  self.n_agents=n_agents
  self.device=torch.device(device);self.obs_dim=obs_dim;self.joint_dim=state_dim+self.n_agents*obs_dim
  self.actors=nn.ModuleList([Actor(obs_dim,1,c.latent,c.hidden) for _ in range(self.n_agents)])
  # Local SALE predicts next local embedding conditioned on the *joint* action.
  # Actor execution uses zs(o_i) alone, so no joint action/global state leaks to execution.
  self.local=nn.ModuleList([Encoder(obs_dim,self.n_agents,c.latent,c.hidden) for _ in range(self.n_agents)])
  self.central=Encoder(self.joint_dim,self.n_agents,c.latent,c.hidden)
  self.critics=nn.ModuleList([Critic(self.joint_dim,self.n_agents,c.latent,c.hidden) for _ in range(self.n_agents)])
  self.fixed_local=frozen(copy.deepcopy(self.local));self.target_local=frozen(copy.deepcopy(self.local))
  self.fixed_central=frozen(copy.deepcopy(self.central));self.target_central=frozen(copy.deepcopy(self.central))
  self.target_actors=frozen(copy.deepcopy(self.actors));self.target_critics=frozen(copy.deepcopy(self.critics))
  self.checkpoint_actors=frozen(copy.deepcopy(self.actors));self.checkpoint_local=frozen(copy.deepcopy(self.local))
  # Separate SALE targets. Existing fixed/target encoders for Q learning are unchanged.
  self.sale_target_local=nn.ModuleList([StateTarget(enc) for enc in self.local])
  self.sale_target_central=StateTarget(self.central)
  self.register_buffer('sale_target_last_update',torch.tensor(0,dtype=torch.int64))
  self.register_buffer('sale_target_sync_count',torch.tensor(0,dtype=torch.int64))
  self.to(self.device)
  self.actor_opts=[torch.optim.Adam(a.parameters(),lr=c.lr) for a in self.actors]
  self.critic_opts=[torch.optim.Adam(a.parameters(),lr=c.lr) for a in self.critics]
  self.enc_opt=torch.optim.Adam(list(self.local.parameters())+list(self.central.parameters()),lr=c.lr)
  self.updates=0;self.eps_since=0;self.steps_since=0;self.max_eps=1
  self.min_return=float('inf');self.best_min=-float('inf')
  self.min_seen=torch.full((self.n_agents,),float('inf'),device=self.device)
  self.max_seen=torch.full((self.n_agents,),-float('inf'),device=self.device)
  self.min_target=torch.zeros(self.n_agents,device=self.device);self.max_target=torch.zeros(self.n_agents,device=self.device)
 @torch.no_grad()
 def act(self,obs,checkpoint=False,explore=False):
  o=torch.as_tensor(obs,dtype=torch.float32,device=self.device)
  actors=self.checkpoint_actors if checkpoint else self.actors
  encs=self.checkpoint_local if checkpoint else self.fixed_local
  a=torch.cat([actors[i](o[i:i+1],encs[i].zs(o[i:i+1])) for i in range(self.n_agents)],1)
  if explore:a=a+torch.randn_like(a)*self.cfg.exploration
  return a.clamp(-1,1).cpu().numpy()[0]
 def train_step(self,replay):
  c=self.cfg;d,idx=replay.sample(c.batch,self.device)
  o,s,a,no,ns,r,nd=[d[k] for k in ['obs','state','action','next_obs','next_state','reward','not_done']]
  x=torch.cat([s,o.flatten(1)],1);nx=torch.cat([ns,no.flatten(1)],1)
  nextz=self.sale_target_central(nx)  # Frozen target f: no detach needed.
  enc_loss=F.mse_loss(self.central.zsa(self.central.zs(x),a),nextz)
  for i in range(self.n_agents):
   nz=self.sale_target_local[i](no[:,i])
   enc_loss=enc_loss+F.mse_loss(self.local[i].zsa(self.local[i].zs(o[:,i]),a),nz)/self.n_agents
  self.enc_opt.zero_grad(set_to_none=True);enc_loss.backward();self.enc_opt.step()
  errors=[];closs=[]
  with torch.no_grad():
   na=torch.cat([self.target_actors[i](no[:,i],self.target_local[i].zs(no[:,i])) for i in range(self.n_agents)],1)
   noise=(torch.randn_like(na)*c.target_noise).clamp(-c.noise_clip,c.noise_clip)
   na=(na+noise).clamp(-1,1)
   tz=self.target_central.zs(nx);tza=self.target_central.zsa(tz,na)
   z=self.fixed_central.zs(x);za=self.fixed_central.zsa(z,a)
  for i in range(self.n_agents):
   with torch.no_grad():
    tq=self.target_critics[i](nx,na,tza,tz).min(1,keepdim=True)[0]
    y=r+nd*c.gamma*tq.clamp(self.min_target[i],self.max_target[i])
    self.min_seen[i]=torch.minimum(self.min_seen[i],y.min());self.max_seen[i]=torch.maximum(self.max_seen[i],y.max())
   err=(self.critics[i](x,a,za,z)-y).abs()
   loss=LAP_huber(err)
   self.critic_opts[i].zero_grad(set_to_none=True);loss.backward();self.critic_opts[i].step()
   errors.append(err.detach().amax(1));closs.append(loss.detach())
  replay.update(idx,torch.stack(errors).amax(0).clamp(min=1).pow(c.alpha))
  self.updates+=1;aloss=[]
  # TD7 Appendix D.1, Eq. (39): theta_target <- .99*theta_target + .01*theta.
  # Update after EVERY online-encoder optimizer step, independent of Q target cadence.
  self.sale_target_central.soft_update_from(self.central,c.sale_target_tau)
  for target,online in zip(self.sale_target_local,self.local):
   target.soft_update_from(online,c.sale_target_tau)
  self.sale_target_last_update.fill_(self.updates)
  self.sale_target_sync_count.add_(1)
  if self.updates%c.policy_freq==0:
   for i in range(self.n_agents):
    with torch.no_grad():lz=self.fixed_local[i].zs(o[:,i])
    ai=self.actors[i](o[:,i],lz)
    joint=torch.cat([a[:,:i].detach(),ai,a[:,i+1:].detach()],1)
    self.critics[i].requires_grad_(False)
    # Frozen encoder parameters, but retain derivative d z_sa / d action_i.
    pred=self.critics[i](x,joint,self.fixed_central.zsa(z,joint),z)
    loss=-pred.mean()
    self.actor_opts[i].zero_grad(set_to_none=True);loss.backward();self.actor_opts[i].step()
    self.critics[i].requires_grad_(True);aloss.append(loss.detach())
  if self.updates%c.target_update==0:
   self.target_actors.load_state_dict(self.actors.state_dict())
   self.target_critics.load_state_dict(self.critics.state_dict())
   self.target_local.load_state_dict(self.fixed_local.state_dict())
   self.target_central.load_state_dict(self.fixed_central.state_dict())
   self.fixed_local.load_state_dict(self.local.state_dict())
   self.fixed_central.load_state_dict(self.central.state_dict())
   self.min_target=self.min_seen.clone();self.max_target=self.max_seen.clone();replay.reset_max()
  out=dict(encoder_loss=float(enc_loss.detach()),critic_loss=float(torch.stack(closs).mean()),
   actor_loss=float(torch.stack(aloss).mean()) if aloss else None,updates=self.updates)
  assert all(v is None or torch.isfinite(torch.tensor(v)) for v in out.values()),out
  return out
 def finish_episode(self,steps,ret,replay,checkpointing=True):
  self.eps_since+=1;self.steps_since+=steps;self.min_return=min(self.min_return,ret)
  if not checkpointing or self.min_return<self.best_min or self.eps_since==self.max_eps:
   if checkpointing and self.min_return>=self.best_min:
    self.best_min=self.min_return
    # Atomic team checkpoint: all actors and their matching local encoders.
    self.checkpoint_actors.load_state_dict(self.actors.state_dict())
    self.checkpoint_local.load_state_dict(self.fixed_local.state_dict())
   metrics={}
   for _ in range(self.steps_since):
    if self.updates==self.cfg.checkpoint_after:
     self.best_min*=self.cfg.reset_weight;self.max_eps=self.cfg.checkpoint_episodes
    metrics=self.train_step(replay)
    if self.updates%1000==0:
     print(f'UPDATE gradient_steps={self.updates} encoder_loss={metrics["encoder_loss"]:.4f} critic_loss={metrics["critic_loss"]:.4f}',flush=True)
     if hasattr(self,'on_progress'):self.on_progress()
   self.eps_since=0;self.steps_since=0;self.min_return=float('inf')
   return metrics
  return {}
 def training_state(self):
  return dict(model=self.state_dict(),enc_opt=self.enc_opt.state_dict(),
   actor_opts=[o.state_dict() for o in self.actor_opts],critic_opts=[o.state_dict() for o in self.critic_opts],
   scalars={k:getattr(self,k) for k in ['updates','eps_since','steps_since','max_eps','min_return','best_min']},
   bounds={k:getattr(self,k).cpu() for k in ['min_seen','max_seen','min_target','max_target']})
 def load_training_state(self,d):
  self.load_state_dict(d['model']);self.enc_opt.load_state_dict(d['enc_opt'])
  for opts,states in [(self.actor_opts,d['actor_opts']),(self.critic_opts,d['critic_opts'])]:
   for opt,state in zip(opts,states):opt.load_state_dict(state)
  for k,v in d['scalars'].items():setattr(self,k,v)
  for k,v in d['bounds'].items():setattr(self,k,v.to(self.device))
