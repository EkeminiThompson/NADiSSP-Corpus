import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from environment import MaintenanceEnvironment
from agent import QLearningAgent
from domain_adaptation import DomainAdapter


class PipelineTests(unittest.TestCase):

    def test_environment_actions_and_metrics(self):
        env = MaintenanceEnvironment(seed=42, max_steps=5)
        obs = env.reset("source")
        self.assertIn("risk", obs)
        done = False
        while not done:
            obs, reward, done, info = env.step("monitor")
        self.assertEqual(info["metrics"]["failures"], 0)
        self.assertEqual(info["metrics"]["downtime"], 0)

    def test_invalid_domain_rejected(self):
        env = MaintenanceEnvironment(seed=42)
        with self.assertRaises(ValueError):
            env.reset("unknown")

    def test_agent_checkpoint_roundtrip(self):
        agent = QLearningAgent(seed=42)
        agent.update([0.2, 0.1, 1.0], "inspect", 2.0,
                     [0.3, 0.1, 1.0], False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "agent.json"
            agent.save(path)
            loaded = QLearningAgent.load(path)
            self.assertEqual(agent.q, loaded.q)

    def test_domain_adapter_checkpoint_roundtrip(self):
        adapter = DomainAdapter().fit(
            [[0.1, 0.0, 1.0], [0.2, 0.1, 1.0]],
            [[0.4, 0.2, 0.0], [0.6, 0.3, 1.0]],
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter.json"
            adapter.save(path)
            loaded = DomainAdapter.load(path)
            self.assertEqual(
                adapter.transform([0.5, 0.25, 0.5], "shifted"),
                loaded.transform([0.5, 0.25, 0.5], "shifted"),
            )


if __name__ == "__main__":
    unittest.main()
