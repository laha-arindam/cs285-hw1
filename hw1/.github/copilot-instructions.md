# CS285 Homework 1: Behavior Cloning & DAgger

## Project Overview
This is a CS285 Deep RL homework assignment implementing imitation learning algorithms (Behavior Cloning and DAgger) for continuous control tasks using MuJoCo environments. The codebase follows a homework structure with `TODO` markers indicating sections students need to implement.

## Architecture & Data Flow

### Core Components
- **Policies** ([cs285/policies/](cs285/policies/)): Neural network policies that map observations to actions
  - `MLPPolicySL`: Student-implemented supervised learning policy with `forward()` and `update()` methods
  - `LoadedGaussianPolicy`: Pre-trained expert policy for querying expert actions
  - `BasePolicy`: Abstract interface requiring `get_action()`, `update()`, and `save()` methods

- **Infrastructure** ([cs285/infrastructure/](cs285/infrastructure/)): Core utilities for training loop
  - `ReplayBuffer`: Stores rollout trajectories as concatenated arrays (`obs`, `acs`, `rews`, `next_obs`, `terminals`)
  - `Logger`: TensorboardX wrapper for scalar/video logging to `data/` directory
  - `pytorch_util.py`: Global device management with `init_gpu()`, `from_numpy()`, `to_numpy()`

- **Training Script** ([cs285/scripts/run_hw1.py](cs285/scripts/run_hw1.py)): Main orchestrator with `run_training_loop()`
  - Iteration 0: Load expert data from pickle files
  - Later iterations (DAgger): Sample trajectories with student policy, relabel with expert

### Training Loop Flow
1. **Data Collection**: Load expert data (BC) or sample trajectories + relabel with expert (DAgger)
2. **Replay Buffer**: Add rollouts via `replay_buffer.add_rollouts(paths)`
3. **Training**: Sample minibatches using `np.random.permutation`, call `actor.update(ob_batch, ac_batch)`
4. **Logging**: Collect eval trajectories, compute metrics, log to TensorBoard

## Critical Workflows

### Running Experiments
```bash
# Behavior Cloning (single iteration)
python cs285/scripts/run_hw1.py \
  --expert_policy_file cs285/policies/experts/Ant.pkl \
  --env_name Ant-v4 --exp_name bc_ant --n_iter 1 \
  --expert_data cs285/expert_data/expert_data_Ant-v4.pkl \
  --video_log_freq -1

# DAgger (multiple iterations with expert relabeling)
python cs285/scripts/run_hw1.py \
  --expert_policy_file cs285/policies/experts/Ant.pkl \
  --env_name Ant-v4 --exp_name dagger_ant --n_iter 10 \
  --do_dagger --expert_data cs285/expert_data/expert_data_Ant-v4.pkl
```

### Viewing Results
```bash
tensorboard --logdir data
```
Logs are saved to `data/q{1,2}_{exp_name}_{env_name}_{timestamp}/` with prefix `q1_` for BC, `q2_` for DAgger.

## Key Implementation Patterns

### TODO Markers
The codebase uses `TODO` comments to mark student implementation sections:
- [cs285/infrastructure/utils.py](cs285/infrastructure/utils.py): `sample_trajectory()` - complete trajectory sampling logic
- [cs285/policies/MLP_policy.py](cs285/policies/MLP_policy.py): `forward()` and `update()` - policy forward pass and training
- [cs285/scripts/run_hw1.py](cs285/scripts/run_hw1.py): DAgger data collection and minibatch sampling

### PyTorch Conventions
- **Device Management**: Always use `ptu.device` (set via `init_gpu()`) rather than hardcoding device
- **Tensor Conversion**: Use `ptu.from_numpy()` and `ptu.to_numpy()` for consistent device placement
- **Network Building**: Use `build_mlp()` helper which creates `nn.Sequential` with Tanh activations

### Trajectory Data Structure
Trajectories from `sample_trajectory()` are dicts with numpy arrays:
```python
{
    "observation": np.array(..., dtype=np.float32),
    "action": np.array(..., dtype=np.float32),
    "reward": np.array(..., dtype=np.float32),
    "next_observation": np.array(..., dtype=np.float32),
    "terminal": np.array(..., dtype=np.float32),  # 0 or 1
    "image_obs": np.array(..., dtype=np.uint8)    # for video rendering
}
```

## Environment Setup

### Installation
```bash
# Create conda environment
conda create -n cs285 python=3.9
conda activate cs285

# Install dependencies
pip install -r requirements.txt

# Install package in editable mode
pip install -e .
```

### Headless Rendering
For machines without displays (e.g., servers):
```bash
export MUJOCO_GL=egl
```

## Dependencies & Versions
- PyTorch 1.12.1 for neural networks
- MuJoCo 2.2.0 + Gym 0.25.2 for continuous control environments
- TensorboardX 2.5.1 for logging (not native PyTorch tensorboard)
- Supported environments: `Ant-v4`, `Walker2d-v4`, `HalfCheetah-v4`, `Hopper-v4`

## Code Editing Priorities
When implementing TODOs, follow this order:
1. [utils.py:sample_trajectory()](cs285/infrastructure/utils.py) - enables data collection
2. [MLP_policy.py:forward()](cs285/policies/MLP_policy.py) - enables policy queries
3. [MLP_policy.py:update()](cs285/policies/MLP_policy.py) - enables training
4. [run_hw1.py](cs285/scripts/run_hw1.py) - completes DAgger and training loop
