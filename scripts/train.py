"""
scripts/train.py
Training execution loop for Multi-Agent PPO (MAPPO) controlling satellite beam hopping.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Ensure 'src' is in Python path when executing from project root
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.envs.sat_env import SatComBeamEnv
from src.models.mappo_policy import MAPPOPolicy
from src.observability.metrics import (
    MAPPO_ACTOR_LOSS,
    MAPPO_CRITIC_LOSS,
    MAPPO_EPISODE_REWARD,
    start_metrics_exporter,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_mappo")

NUM_EPISODES = 100
EPISODE_LENGTH = 50
LEARNING_RATE = 3e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
PPO_EPOCHS = 4
CHECKPOINT_DIR = Path("checkpoints")


def compute_gae(
    rewards,
    values,
    next_value,
    dones,
    gamma=0.99,
    lam=0.95,
):
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    device = rewards.device
    T, N = rewards.shape

    values = torch.as_tensor(values, dtype=torch.float32, device=device)
    if values.dim() == 1:
        values = values.unsqueeze(-1)
    values = values.expand(T, N)

    next_value = torch.as_tensor(next_value, dtype=torch.float32, device=device).reshape(-1)
    if next_value.numel() == 1:
        next_value = next_value.expand(N)
    elif next_value.numel() != N:
        raise ValueError(f"next_value must contain 1 or {N} elements, got {next_value.numel()}")

    dones = torch.as_tensor(dones, dtype=torch.float32, device=device)
    if dones.dim() == 1:
        dones = dones.unsqueeze(-1)
    dones = dones.expand(T, N)

    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(N, dtype=torch.float32, device=device)

    for t in reversed(range(T)):
        next_val = next_value if t == T - 1 else values[t + 1]
        non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_val * non_terminal - values[t]
        last_gae = delta + gamma * lam * non_terminal * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


def run_training(
    num_episodes: int = NUM_EPISODES,
    metrics_port: int = 8000,
    keep_alive: bool = False,
    poll_interval_sec: float = 5.0,
) -> dict:
    logger.info("Initializing MAPPO Satellite Beam-Hopping Training Run...")
    start_metrics_exporter(port=metrics_port, addr="0.0.0.0")

    num_sats = 4
    num_cells = 8
    env = SatComBeamEnv(num_satellites=num_sats, num_cells=num_cells)

    obs_dim = env.observation_space[0].shape[0] if hasattr(env.observation_space, "__getitem__") else env.observation_space.shape[-1]
    act_dim = env.action_space[0].n if hasattr(env.action_space, "__getitem__") else env.action_space.n
    global_state_dim = obs_dim * num_sats

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using execution device: {device}")

    policy = MAPPOPolicy(
        obs_dim=obs_dim,
        act_dim=act_dim,
        global_state_dim=global_state_dim,
        lr=LEARNING_RATE,
        device=device,
    )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    last_reward = 0.0
    last_actor_loss = 0.0
    last_critic_loss = 0.0

    for episode in range(1, num_episodes + 1):
        obs, global_state = env.reset()
        ep_obs, ep_actions, ep_log_probs = [], [], []
        ep_rewards, ep_values, ep_dones, ep_global_states = [], [], [], []
        total_reward = 0.0

        for _ in range(EPISODE_LENGTH):
            obs_tensor = torch.tensor(np.array(obs), dtype=torch.float32, device=device)
            global_state_tensor = torch.tensor(global_state, dtype=torch.float32, device=device)

            with torch.no_grad():
                actions, log_probs, values = policy.get_actions(obs_tensor, global_state_tensor)

            next_obs, next_global_state, rewards, done, _ = env.step(actions.cpu().numpy())

            ep_obs.append(obs_tensor)
            ep_actions.append(actions)
            ep_log_probs.append(log_probs)
            ep_rewards.append(torch.tensor(rewards, dtype=torch.float32, device=device))
            ep_values.append(values)
            ep_dones.append(torch.tensor(done, dtype=torch.float32, device=device))
            ep_global_states.append(global_state_tensor)

            total_reward += sum(rewards)
            obs = next_obs
            global_state = next_global_state

            if done:
                break

        with torch.no_grad():
            next_global_tensor = torch.as_tensor(global_state, dtype=torch.float32, device=device)
            next_value = policy.get_value(next_global_tensor)

        ep_obs_tensor = torch.stack(ep_obs)
        ep_actions_tensor = torch.stack(ep_actions)
        ep_log_probs_tensor = torch.stack(ep_log_probs)
        ep_rewards_tensor = torch.stack(ep_rewards).reshape(-1, num_sats)
        ep_values_tensor = torch.stack(ep_values)
        ep_dones_tensor = torch.stack(ep_dones)
        ep_global_states_tensor = torch.stack(ep_global_states)

        T = ep_rewards_tensor.shape[0]
        N = num_sats

        advantages, returns = compute_gae(
            rewards=ep_rewards_tensor,
            values=ep_values_tensor,
            next_value=next_value,
            dones=ep_dones_tensor,
            gamma=GAMMA,
            lam=GAE_LAMBDA,
        )

        b_obs = ep_obs_tensor.reshape(T * N, obs_dim)
        b_actions = ep_actions_tensor.reshape(T * N)
        b_old_log_probs = ep_log_probs_tensor.reshape(T * N)
        b_returns = returns.reshape(T * N)
        b_advantages = advantages.reshape(T * N)
        b_global_states = (
            ep_global_states_tensor.unsqueeze(1)
            .expand(T, N, global_state_dim)
            .reshape(T * N, global_state_dim)
        )

        actor_loss, critic_loss = policy.update(
            b_obs,
            b_global_states,
            b_actions,
            b_old_log_probs,
            b_returns,
            b_advantages,
            epochs=PPO_EPOCHS,
        )

        last_reward = float(total_reward)
        last_actor_loss = float(actor_loss)
        last_critic_loss = float(critic_loss)

        MAPPO_EPISODE_REWARD.set(last_reward)
        MAPPO_ACTOR_LOSS.set(last_actor_loss)
        MAPPO_CRITIC_LOSS.set(last_critic_loss)

        if episode % 10 == 0 or episode == 1:
            logger.info(
                f"Episode {episode:3d}/{num_episodes} | "
                f"Total Reward: {last_reward:8.2f} | "
                f"Actor Loss: {last_actor_loss:6.4f} | "
                f"Critic Loss: {last_critic_loss:6.4f}"
            )

        if episode % 50 == 0:
            ckpt_path = CHECKPOINT_DIR / f"mappo_ep{episode}.pt"
            policy.save(ckpt_path)
            logger.info(f"Saved model checkpoint to '{ckpt_path}'")

    logger.info("MAPPO training run completed successfully.")

    if keep_alive:
        logger.info(f"Keeping Prometheus metrics server alive on port {metrics_port}...")
        while True:
            time.sleep(poll_interval_sec)

    return {
        "reward": last_reward,
        "actor_loss": last_actor_loss,
        "critic_loss": last_critic_loss,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MAPPO beam-hopping training")
    parser.add_argument("--episodes", type=int, default=NUM_EPISODES)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--keep-alive", action="store_true")
    args = parser.parse_args()
    run_training(num_episodes=args.episodes, metrics_port=args.port, keep_alive=args.keep_alive)


if __name__ == "__main__":
    main()