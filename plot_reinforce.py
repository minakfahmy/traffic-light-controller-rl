import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_runs(run_dirs, output):
    figure, axes = plt.subplots(len(run_dirs), 2, figsize=(12, 3.5 * len(run_dirs)), squeeze=False)
    for row, directory in enumerate(run_dirs):
        directory = Path(directory)
        metrics = json.loads((directory / 'training_results.json').read_text())
        config = json.loads((directory / 'config.json').read_text())
        routes = config.get('route_files') or [config['route_file']]
        names = [Path(route).name.replace('scenario-', '').replace('.rou.xml', '') for route in routes]
        episodes = np.asarray(metrics['episode'])
        scenarios = np.asarray(metrics.get('train_scenario', [0] * len(episodes)))
        rewards = np.asarray(metrics['train_reward'])
        for index, name in enumerate(names):
            mask = scenarios == index
            axes[row, 0].plot(episodes[mask], rewards[mask], label=name, alpha=0.8)
        validation = np.asarray(metrics.get('eval_reward_by_scenario', []))
        if validation.size:
            for index, name in enumerate(names):
                axes[row, 1].plot(metrics['eval_episode'], validation[:, index], label=name, alpha=0.8)
        axes[row, 1].plot(metrics['eval_episode'], metrics['eval_reward'], color='black', linestyle='--', label='Mean')
        selected = int(np.argmax(metrics['eval_reward']))
        axes[row, 1].scatter(metrics['eval_episode'][selected], metrics['eval_reward'][selected], color='black', marker='*', s=90, zorder=5)
        axes[row, 0].set_title(f"Training seed {config['seed']} — sampled training")
        axes[row, 1].set_title('Deterministic checkpoint validation')
        for axis in axes[row]:
            axis.set_xlabel('Training episode')
            axis.set_ylabel('Mean reward')
            axis.grid(alpha=0.2)
            axis.legend(fontsize=8, loc='best')
    figure.tight_layout()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Plot REINFORCE training and checkpoint-validation rewards')
    parser.add_argument('--run-dirs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plot_runs(args.run_dirs, args.output)
