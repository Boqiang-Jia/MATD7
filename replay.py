"""Joint float32 replay and O(log capacity) loss-adjusted priority sampling."""
import numpy as np
import torch
class JointLAP:
 def __init__(self,capacity,obs_dim,state_dim,seed=0,n_agents=6):
  self.capacity=capacity;self.ptr=0;self.size=0
  self.rng=np.random.default_rng(seed)
  self.data={k:np.empty((capacity,*shape),np.float32) for k,shape in {
   'obs':(n_agents,obs_dim),'state':(state_dim,),'action':(n_agents,),
   'next_obs':(n_agents,obs_dim),'next_state':(state_dim,),'reward':(1,),'not_done':(1,)}.items()}
  self.base=1<<(capacity-1).bit_length()
  self.tree=np.zeros(2*self.base,np.float64);self.max_priority=1.
 def _set(self,idx,priority):
  idx=np.asarray(idx);priority=np.asarray(priority)
  unique,inv=np.unique(idx,return_inverse=True)
  # A repeated sampled transition keeps the maximum proposed priority.
  vals=np.zeros(len(unique));np.maximum.at(vals,inv,priority)
  nodes=unique+self.base;self.tree[nodes]=vals
  while nodes[0]>1:
   nodes=np.unique(nodes//2)
   self.tree[nodes]=self.tree[2*nodes]+self.tree[2*nodes+1]
 def add(self,obs,state,action,next_obs,next_state,reward,terminated):
  for k,v in zip(self.data,[obs,state,action,next_obs,next_state,[reward],[1.-terminated]]):self.data[k][self.ptr]=v
  self._set([self.ptr],[self.max_priority]);self.ptr=(self.ptr+1)%self.capacity
  self.size=min(self.size+1,self.capacity)
 def sample(self,batch,device):
  vals=self.rng.random(batch)*self.tree[1];nodes=np.ones(batch,dtype=np.int64)
  while nodes[0]<self.base:
   left=nodes*2;go_right=vals>=self.tree[left]
   vals-=np.where(go_right,self.tree[left],0.);nodes=left+go_right
  idx=nodes-self.base
  assert np.all(idx<self.size)
  return {k:torch.as_tensor(v[idx],device=device) for k,v in self.data.items()},idx
 def update(self,idx,priority):
  p=priority.detach().cpu().numpy();self._set(idx,p);self.max_priority=max(self.max_priority,float(p.max()))
 def reset_max(self):self.max_priority=float(self.tree[self.base:self.base+self.size].max())
 def state_dict(self):
  return dict(data={k:v[:self.size].copy() for k,v in self.data.items()},size=self.size,ptr=self.ptr,
   tree=self.tree.copy(),max_priority=self.max_priority,rng=self.rng.bit_generator.state)
 def load_state_dict(self,s):
  self.size=s['size'];self.ptr=s['ptr'];self.tree=s['tree'];self.max_priority=s['max_priority']
  self.rng.bit_generator.state=s['rng']
  for k,v in s['data'].items():self.data[k][:self.size]=v
