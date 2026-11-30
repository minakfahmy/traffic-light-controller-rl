import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from train_reinforce import train_agent


class ScenarioTrainingTests(unittest.TestCase):
    def test_cycles_scenarios_and_validates_each_on_seed_601(self):
        envs = [Mock(name=f'scenario_{i}') for i in range(4)]
        calls = []

        def episode(agent, env, seed, training):
            scenario = envs.index(env)
            calls.append((scenario, seed, training))
            return -float(scenario), 720, {'policy_loss': 0.0} if training else {}

        with tempfile.TemporaryDirectory() as directory, patch('train_reinforce.run_episode', side_effect=episode), patch('train_reinforce.torch.save'):
            train_agent(Mock(), envs, directory, num_episodes=4, eval_interval=2, seed=7)
            metrics = json.loads((Path(directory) / 'training_results.json').read_text())
        self.assertEqual([c for c in calls if c[2]], [(1, 7, True), (2, 7, True), (3, 7, True), (0, 7, True)])
        self.assertEqual([c for c in calls if not c[2]], [(i, 601, False) for _ in range(2) for i in range(4)])
        self.assertEqual(metrics['train_scenario'], [1, 2, 3, 0])
        self.assertEqual(metrics['eval_reward'], [-1.5, -1.5])
        self.assertEqual(metrics['eval_reward_by_scenario'], [[0.0, -1.0, -2.0, -3.0]] * 2)
        self.assertEqual(sum(env.close.call_count for env in envs), 12)

    def test_single_scenario_preserves_three_validation_seeds(self):
        with tempfile.TemporaryDirectory() as directory, patch('train_reinforce.run_episode', return_value=(0.0, 1, {})) as episode, patch('train_reinforce.torch.save'):
            train_agent(Mock(), Mock(), directory, num_episodes=1)
        self.assertEqual([c.kwargs['seed'] for c in episode.call_args_list], [0, 601, 602, 603])


if __name__ == '__main__':
    unittest.main()
