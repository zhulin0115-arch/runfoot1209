"""Captured positive-control operations restored; CPU-testable, no Isaac imports."""
import math
import torch

def run_pair_probe(env,robot,safety,physics_dt,reserve):
    dt=float(physics_dt)
    if not math.isfinite(dt) or dt<=0:raise RuntimeError('Invalid probe physics timestep')
    sensor=env.scene['feet_pair']
    probe=torch.tensor([0],device=env.device,dtype=torch.long)
    hips,_=robot.find_joints(['left_hip_roll_joint','right_hip_roll_joint'],preserve_order=True)
    if len(hips)!=2 or hips[0]==hips[1]:raise RuntimeError('Probe hip IDs unavailable')
    peak=0.
    for j,angle in enumerate(torch.linspace(0.,.45,61).tolist()):
        if j%10==0:reserve()
        root=robot.data.default_root_state[probe].clone()
        root[:,:3]+=env.scene.env_origins[probe];root[:,2]+=.3
        joints=robot.data.default_joint_pos[probe].clone()
        joints[:,hips[0]]=-angle;joints[:,hips[1]]=angle
        robot.write_root_state_to_sim(root,env_ids=probe)
        robot.write_joint_state_to_sim(joints,torch.zeros_like(joints),env_ids=probe)
        # Both operations below were present in the prior captured evaluator.
        robot.set_joint_position_target(joints,env_ids=probe)
        env.scene.write_data_to_sim();env.sim.step(render=False);env.scene.update(dt)
        sensor.update(dt,force_recompute=True)
        matrix=sensor.data.force_matrix_w
        if matrix is None or tuple(matrix.shape)!=(env.num_envs,1,1,3):
            raise RuntimeError('Probe requires one-left/one-right filtered force matrix')
        observed=float(safety.pair_force_cost(matrix)[1][0])
        if not math.isfinite(observed):raise RuntimeError('Nonfinite probe pair force')
        peak=max(peak,observed)
        if peak>1.:
            return {'peak_N':peak,'steps':j+1,'joint_target_set':True,
                'sensor_force_recompute':True,'physics_dt':dt,'scope':'sensor_positive_control_not_policy_quality'}
    raise RuntimeError('Pair-sensor positive control failed')