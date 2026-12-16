"""Walker2d actuator routing matched to the existing MAT agent partitions."""
import mujoco
import numpy as np
from environment import MultiAgentMujoco as OriginalMultiAgentMujoco


class Walker2dMapped(OriginalMultiAgentMujoco):
 def __init__(self,name='Walker2d',episode_limit=1000):
  if name!='Walker2d':raise ValueError('This routing adapter is Walker2d only')
  super().__init__(name,episode_limit)
  self.agent_to_actuator=np.asarray([int(part[0].act_ids) for part in self.parts],dtype=np.int64)
  if sorted(self.agent_to_actuator.tolist())!=list(range(self.n_agents)):
   raise ValueError('Agent partitions must cover every actuator exactly once')
  model=self.env.unwrapped.model
  for part,actuator in zip(self.parts,self.agent_to_actuator):
   joint_id=int(model.actuator_trnid[actuator,0])
   joint_name=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,joint_id)
   if joint_name!=part[0].label:
    raise ValueError('Observed joint does not match its declared actuator')
 def step(self,actions):
  # Replay, local SALE and Critic continue using actions in agent order.
  # Convert only at the boundary that sends controls into MuJoCo.
  agent_actions=np.asarray(actions,dtype=np.float32).reshape(self.n_agents).clip(-1,1)
  controls=np.empty(self.n_agents,dtype=np.float32)
  controls[self.agent_to_actuator]=agent_actions
  _,r,term,trunc,info=self.env.step(controls)
  o,s=self.observations()
  return o,s,float(r),bool(term),bool(trunc)
