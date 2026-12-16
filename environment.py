"""Original MAT k=0 observations and normalization, extended to three maps."""
from types import SimpleNamespace
import gymnasium as gym
import numpy as np
from vendor.mat_obsk import get_parts_and_edges,get_joints_at_kdist,build_obs

MAPS = {
 'HalfCheetah': ('HalfCheetah-v4','HalfCheetah-v2','6x1'),
 'Hopper': ('Hopper-v4','Hopper-v2','3x1'),
 'Walker2d': ('Walker2d-v4','Walker2d-v2','6x1'),
}

class MultiAgentMujoco:
 def __init__(self,name='HalfCheetah',episode_limit=1000):
  self.name=name;self.gym_id,self.graph_id,self.partition=MAPS[name]
  self.env=gym.make(self.gym_id,max_episode_steps=episode_limit)
  self.parts,self.edges,self.globals=get_parts_and_edges(self.graph_id,self.partition)
  self.n_agents=len(self.parts)
  if self.env.action_space.shape!=(self.n_agents,):raise ValueError('Expected one scalar action per agent')
  self.kdict=[get_joints_at_kdist(i,self.parts,self.edges,k=0,kagents=False) for i in range(self.n_agents)]
  self.bridge=SimpleNamespace(sim=SimpleNamespace(data=self.env.unwrapped.data))
  self.reset(0)
  self.obs_dim=self.observations()[0].shape[1];self.state_dim=self.observations()[1].shape[0]
 def observations(self):
  ids=np.eye(self.n_agents,dtype=np.float32);obs=[]
  for i in range(self.n_agents):
   local=build_obs(self.bridge,self.kdict[i],[['qpos','qvel']],self.globals,['qpos','qvel'])
   x=np.concatenate([local,ids[i]])
   obs.append((x-x.mean())/max(x.std(),1e-8))
  return np.asarray(obs,dtype=np.float32),np.asarray(self.env.unwrapped._get_obs(),dtype=np.float32)
 def reset(self,seed=None):
  self.env.reset(seed=seed);return self.observations()
 def step(self,actions):
  # Preserve the original MAT agent-order concatenation without joint-ID reordering.
  _,r,term,trunc,info=self.env.step(np.asarray(actions,dtype=np.float32).reshape(self.n_agents).clip(-1,1))
  o,s=self.observations();return o,s,float(r),bool(term),bool(trunc)
 def close(self):self.env.close()
