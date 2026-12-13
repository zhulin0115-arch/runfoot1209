"""CPU-testable geometry and pair-specific penalties; no simulator imports.

The SAT gap is a conservative clearance proxy for local collision-envelope
boxes, NOT an exact mesh distance. Dimensions must be measured from live USD.
All reward functions return nonnegative costs, to be given negative weights.
"""
import torch


def rotation_wxyz(q):
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)
    ), -1).reshape(*q.shape[:-1], 3, 3)


def box_gap(centers, rotations, half_sizes):
    """15-axis SAT gap for two 3D OBBs, positive when separated.

    centers: (N,2,3), rotations: (N,2,3,3), half_sizes: (2,3).
    Degenerate near-parallel cross axes are ignored, not normalized to zero.
    """
    a, b = rotations[:, 0], rotations[:, 1]
    ac, bc = a.transpose(-1, -2), b.transpose(-1, -2)
    cross = torch.linalg.cross(ac[:, :, None, :], bc[:, None, :, :], dim=-1).flatten(1, 2)
    axes = torch.cat((ac, bc, cross), dim=1)
    lengths = axes.norm(dim=-1)
    valid = lengths > 1e-6
    axes = axes / lengths.clamp_min(1e-6).unsqueeze(-1)
    delta = centers[:, 1] - centers[:, 0]
    dist = torch.abs(torch.einsum('nki,ni->nk', axes, delta))
    ra = (torch.abs(torch.einsum('nki,nij->nkj', axes, a))*half_sizes[0]).sum(-1)
    rb = (torch.abs(torch.einsum('nki,nij->nkj', axes, b))*half_sizes[1]).sum(-1)
    gap = (dist-ra-rb).masked_fill(~valid, -torch.inf).amax(-1)
    return gap


def clearance_cost(gap, margin=0.025):
    """C1 hinge at the margin: no reward for excessively widening gait."""
    return (torch.relu((margin-gap)/margin)**2).clamp_max(9.0)


def crossover_cost(left_minus_right_body, commands):
    """Penalize reversed left/right lateral order only for near-straight forward commands."""
    straight = (commands[:, 0] > 0.3) & (commands[:, 1].abs() < 0.1) & (commands[:, 2].abs() < 0.15)
    return (torch.relu(-left_minus_right_body[:, 1])/0.05).square().clamp_max(9.0)*straight


def pair_force_cost(force_matrix, threshold=1.0):
    """Input MUST be a left-foot sensor filtered to right foot, never net ground forces."""
    if force_matrix is None or force_matrix.ndim != 4 or force_matrix.shape[1] != 1:
        raise RuntimeError('A single-left-body, right-foot-filtered contact matrix is required')
    magnitude = torch.linalg.vector_norm(force_matrix, dim=-1).sum(dim=(1, 2))
    return torch.tanh(torch.relu(magnitude-threshold)/100.0), magnitude


def ramp(env):
    return float(getattr(env, '_feet_safety_scale', 0.0))


def geometry(env):
    robot = env.scene['robot']
    ids = env._feet_safety_ids
    rotations = rotation_wxyz(robot.data.body_quat_w[:, ids])
    centers = robot.data.body_pos_w[:, ids] + torch.einsum('nfij,fj->nfi', rotations, env._feet_safety_offsets)
    return centers, rotations, box_gap(centers, rotations, env._feet_safety_half_sizes)


def feet_clearance_penalty(env):
    return clearance_cost(geometry(env)[2])*ramp(env)


def feet_crossover_penalty(env):
    centers, _, _ = geometry(env)
    root_rot = rotation_wxyz(env.scene['robot'].data.root_quat_w)
    delta = torch.einsum('nji,nj->ni', root_rot, centers[:, 0]-centers[:, 1])
    return crossover_cost(delta, env.command_manager.get_command('base_velocity'))*ramp(env)


def feet_pair_contact_penalty(env):
    return pair_force_cost(env.scene['feet_pair'].data.force_matrix_w)[0]*ramp(env)