# P3: Probabilistic Propagation in PPO with VAE for Humanoid Locomotion

**P3** is a humanoid robot reinforcement learning locomotion control project based on Isaac Lab and RSL_RL. 

## Dependencies

This project depends on the following environments and libraries:

-   **Linux 64-bit**: Ubuntu 20.04 or higher is recommended.
-   **Python 3.11**: Ensuring compatibility.
-   **Isaac Lab**: Please refer to the [Isaac Lab Installation Guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) for installation. This project is based on Isaac Sim 5.1.0 and Isaac Lab v2.3.0.
-   **RSL_RL**: Used for the implementation of reinforcement learning algorithms.

## Usage

The training process of this project is divided into two phases: moment matching and Latent Space Fine-tuning.

### 1. Training

The first phase uses `sample_times = 1` for training.

**Configuration Check**:
Ensure the parameters in `source/g1_locomotion/tasks/manager_based/g1_locomotion/agents/p3_rl_ppo_cfg.py` are set as follows:
```python
sample_times = 1
probabilistic_actor = True
```

**Run Command**:
```bash
bash run_train.sh
```
This script will perform training for 15,000 iterations.

### 2. Finetuning

The second phase builds upon the initial training by increasing the number of samples for finetuning to enhance the robustness of the policy.

**Configuration Modification**:
Please modify the `source/g1_locomotion/tasks/manager_based/g1_locomotion/agents/p3_rl_ppo_cfg.py` file:
```python
sample_times = 15  # Modify here
probabilistic_actor = True
```

**Run Command**:
```bash
bash run_finetune.sh
```
This script will load the model checkpoint from the initial training and perform finetuning for approximately 1,500 iterations.

> **Note**: `run_finetune.sh` is designed by default to load previous run results. Please ensure that the `--load_run` and `--checkpoint` parameters in the script match the actual path and filename output from your first training phase.

### 3. Inference/Play

After training is complete, visualize the policy performance in the simulator using the following command:

```bash
bash run_play.sh
```

## Code Structure

-   `run_train.sh`: Script to start the initial training phase.
-   `run_finetune.sh`: Script to start the finetuning phase.
-   `run_play.sh`: Script for inference and policy visualization.
-   `source/`: Contains project source code including task definitions, MDP (Markov Decision Process) settings, and related configurations.
    -   `g1_locomotion/tasks/manager_based/g1_locomotion/agents/p3_rl_ppo_cfg.py`: Core configuration file for PPO algorithm, P3, and VAE network structures.
    -   `g1_locomotion/tasks/manager_based/g1_locomotion/mdp/`: Contains extra MDP definitions such as rewards.py, observations, and actions.
-   `rl_p3/`: Contains custom Reinforcement Learning modules and algorithm implementations.
    -   `modules/`: Neural network modules.
        -   `actor_critic_vae_mlp_cnn.py`: Implementation of the Actor-Critic network integrating VAE and CNN for height scan processing.
        -   `probabilistic_actor.py`: Implementation of the Probabilistic Actor for P3, handling distribution propagation.
        -   `vae_encoders_decoders.py`: Definitions for VAE encoders, decoders and VAE base classes.
        -   `probabilistic_layers.py`: Custom neural network layers supporting probabilistic operations.
    -   `algorithms/`: RL algorithms.
        -   `ppo.py`: PPO (Proximal Policy Optimization) algorithm implementation.
    -   `runners/`: Contains runners for training and evaluation loops.
    -   `storage/`: Classes for storing and managing rollout data.
