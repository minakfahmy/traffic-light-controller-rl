import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import torch
from sumo_rl import SumoEnvironment

from agents.reinforce_baseline_agent import ReinforceBaselineAgent
from agents.reinforce_agent import ReinforceAgent
from rewards import get_mean_queued


NETWORK = Path(__file__).resolve().parent / "networks" / "two-way-single-intersection" / "single-intersection.net.xml"


def run_episode(agent, env, seed, training):
    state, _ = env.reset(seed=seed)
    observations, actions, rewards = [], [], []
    done = False
    while not done:
        action = agent.make_action(state, test=not training)
        next_state, reward, terminated, truncated, _ = env.step(action)
        observations.append(state)
        actions.append(action)
        rewards.append(reward)
        state = next_state
        done = terminated or truncated

    losses = agent.update(np.stack(observations), actions, rewards) if training else {}
    return float(np.mean(rewards)), len(rewards), losses


def train_agent(agent, env, output_dir, num_episodes=300, eval_interval=25, seed=0, evaluation_seeds=None):
    envs = list(env) if isinstance(env, (list, tuple)) else [env]
    if not envs:
        raise ValueError("At least one environment is required")
    evaluation_seeds = evaluation_seeds or ((601,) if len(envs) > 1 else (601, 602, 603))

    def collect_episode(current_env, episode_seed, training):
        try:
            return run_episode(agent, current_env, seed=episode_seed, training=training)
        finally:
            if len(envs) > 1:
                current_env.close()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {key: [] for key in ("episode", "train_reward", "episode_len", "eval_episode", "eval_reward", "train_scenario", "eval_reward_by_scenario")}
    best_eval_reward = float("-inf")
    for episode in range(1, num_episodes + 1):
        scenario = episode % len(envs)
        reward, length, losses = collect_episode(envs[scenario], seed, True)
        for key, value in {"episode": episode, "train_reward": reward, "episode_len": length, "train_scenario": scenario, **losses}.items():
            metrics.setdefault(key, []).append(value)
        if episode % eval_interval == 0 or episode == num_episodes:
            scenario_rewards = [float(np.mean([
                collect_episode(eval_env, evaluation_seed, False)[0]
                for evaluation_seed in evaluation_seeds
            ])) for eval_env in envs]
            eval_reward = float(np.mean(scenario_rewards))
            metrics["eval_reward_by_scenario"].append(scenario_rewards)
            metrics["eval_episode"].append(episode)
            metrics["eval_reward"].append(eval_reward)
            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                torch.save(agent.state_dict(), output_dir / "best_model.pth")
            print(f"Episode {episode}: train {reward:.5f}, evaluation {eval_reward:.5f}", flush=True)
            (output_dir / "training_results.json").write_text(json.dumps(metrics, indent=2) + "\n")
    torch.save(agent.state_dict(), output_dir / "last_model.pth")


def main():
    parser = argparse.ArgumentParser(description="Train an episodic REINFORCE agent")
    parser.add_argument("--agent", choices=("reinforce", "reinforce_baseline"), default="reinforce_baseline")
    routes = parser.add_mutually_exclusive_group(required=True)
    routes.add_argument("--route-file", type=Path, help="One SUMO route file")
    routes.add_argument("--route-files", type=Path, nargs="+", help="Route files to cycle through")
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--num-seconds", type=int, default=3600)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--policy-lr", type=float, default=5e-4)
    parser.add_argument("--policy-weighting", choices=("discounted", "uniform"), default="discounted")
    args = parser.parse_args()
    if min(args.episodes, args.num_seconds, args.eval_interval) < 1:
        parser.error("episodes, num-seconds, and eval-interval must be positive")
    if not 0 <= args.gamma <= 1 or args.policy_lr <= 0:
        parser.error("gamma must be in [0, 1] and policy-lr must be positive")
    route_files = args.route_files or [args.route_file]
    for route in route_files:
        if not route.is_file():
            parser.error(f"route file does not exist: {route}")
    evaluation_seeds = args.eval_seeds or ([601] if len(route_files) > 1 else [601, 602, 603])
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        **vars(args), "route_file": str(route_files[0].resolve()) if len(route_files) == 1 else None,
        "route_files": [str(route.resolve()) for route in route_files],
        "routes": [{"path": str(route.resolve()), "sha256": hashlib.sha256(route.read_bytes()).hexdigest()}
                   for route in route_files],
        "cycle_start_index": 1 % len(route_files),
        "output_dir": str(args.output_dir.resolve()),
        "network_sha256": hashlib.sha256(NETWORK.read_bytes()).hexdigest(),
        "evaluation_seeds": evaluation_seeds,
    }
    if args.agent == "reinforce_baseline":
        config["value_lr"] = 1e-3
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    envs = []
    try:
        for route in route_files:
            envs.append(SumoEnvironment(
                net_file=str(NETWORK), route_file=str(route.resolve()),
                single_agent=True, use_gui=False, num_seconds=args.num_seconds,
                reward_fn=get_mean_queued, additional_sumo_cmd="--no-step-log true",
            ))
        env = envs[0]
        if any(other.observation_space.shape != env.observation_space.shape
               or other.action_space.n != env.action_space.n for other in envs):
            raise ValueError("All scenarios must have matching observation and action spaces")
        agent_class = ReinforceAgent if args.agent == "reinforce" else ReinforceBaselineAgent
        agent = agent_class(env, gamma=args.gamma, policy_lr=args.policy_lr, policy_weighting=args.policy_weighting)
        train_agent(agent, envs, args.output_dir, args.episodes, args.eval_interval, args.seed, evaluation_seeds)
    finally:
        for env in envs:
            env.close()


if __name__ == "__main__":
    main()
