import copy
import shutil
import tempfile
import unittest
from types import SimpleNamespace

import networkx as nx
import numpy as np
import torch

from cfn_stand.algorithm.mate.agents.checkpoint_utils import (
    INDEPENDENT_PPO_POLICY_FILENAME,
    LEGACY_HG_ONLY_CHECKPOINT_FORMAT,
    build_independent_ppo_checkpoint_payload,
    load_independent_ppo_policy_payload,
)
from cfn_stand.algorithm.mate.lib.actor import DomainActor
from cfn_stand.algorithm.sl.dataset import SupervisedReplayBuffer
from cfn_stand.algorithm.sl.teacher import RLCheckpointTeacher
from cfn_stand.config import Config


def _build_graph(node_names: list[str]) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for node_name in node_names:
        graph.add_node(node_name)

    incoming_nodes: list[int] = []
    outcoming_nodes: list[int] = []
    for idx in range(len(node_names) - 1):
        src = node_names[idx]
        dst = node_names[idx + 1]
        graph.add_edge(src, dst, 0)
        graph.add_edge(dst, src, 0)
        incoming_nodes.extend([idx, idx + 1])
        outcoming_nodes.extend([idx + 1, idx])

    graph.add_node(
        "graph_data",
        incoming_nodes=incoming_nodes,
        outcoming_nodes=outcoming_nodes,
    )
    return graph


class FakeResourceManager:
    def __init__(self):
        self.domain_sequence = ["d0", "d1"]
        self._domain_nodes = {
            "d0": ["d0_n0", "d0_n1"],
            "d1": ["d1_n0", "d1_n1"],
        }
        self._domain_graphs = {
            "d0": _build_graph(self._domain_nodes["d0"]),
            "d1": _build_graph(self._domain_nodes["d1"]),
        }

    def domain_node_sequence(self, domain_id: str) -> list[str]:
        return list(self._domain_nodes[str(domain_id)])

    def get_domain_graph(self, domain_id: str):
        return copy.deepcopy(self._domain_graphs[str(domain_id)])


class FakeEnv:
    def __init__(self):
        self.domain_ids = ["d0", "d1"]
        self.num_features = 2
        self.hg_num_features = 3
        self.state_mode = "sequence"
        self.domain_state_to_sequence = {}
        self._resource_manager = FakeResourceManager()
        self._hyper_graph = _build_graph(["d0", "d1"])

    def get_hyper_graph(self):
        return copy.deepcopy(self._hyper_graph)

    def get_domain_graph(self, domain_id: str):
        return self._resource_manager.get_domain_graph(domain_id)

    def get_domain_state(self, task, domain_id: str):
        domain_offset = 0.0 if domain_id == "d0" else 10.0
        return np.asarray([1.0, 2.0, 3.0, 4.0, domain_offset, domain_offset + 1.0, domain_offset + 2.0, domain_offset + 3.0], dtype=np.float32)

    def get_hg_state(self, task, chosen_nodes: dict[str, int], max_fractions: dict[str, float]):
        return np.asarray(
            [
                1.0,
                2.0,
                3.0,
                4.0,
                float(chosen_nodes["d0"]),
                float(max_fractions["d0"]),
                0.5,
                float(chosen_nodes["d1"]),
                float(max_fractions["d1"]),
                0.7,
            ],
            dtype=np.float32,
        )

    def check_node_candidate_constraints(self, task, node_index: int, domain_id: str, bandwidth_fraction=None):
        if domain_id == "d0" and int(node_index) == 1:
            return False, None, 0.0, 0.0, None
        return True, None, 1.0, 10.0 + int(node_index), None

    def select_valid_node(self, task, logits: np.ndarray, domain_id: str, eps: float):
        logits_work = np.asarray(logits, dtype=np.float64).copy()
        for _ in range(len(logits_work)):
            action = int(np.argmax(logits_work))
            ok, _, max_frac, avail_bw, _ = self.check_node_candidate_constraints(task, action, domain_id)
            if ok:
                return action, 0.0, max_frac, avail_bw
            logits_work[action] = -1e9
        return 0, 0.0, 0.0, 0.0

    def check_domain_candidate_constraints(self, task, domain_index: int, chosen_nodes: dict[str, int]) -> bool:
        return int(domain_index) == 0

    def select_valid_domain(self, task, logits: np.ndarray, chosen_nodes: dict[str, int], eps: float):
        logits_work = np.asarray(logits, dtype=np.float64).copy()
        for _ in range(len(logits_work)):
            action = int(np.argmax(logits_work))
            if self.check_domain_candidate_constraints(task, action, chosen_nodes):
                return action, 0.0
            logits_work[action] = -1e9
        return 0, 0.0

    def weights_to_fractions(self, weights, max_fractions):
        raw = np.asarray(weights, dtype=np.float64)
        caps = np.asarray([float(max_fractions[domain_id]) for domain_id in self.domain_ids], dtype=np.float64)
        scaled = raw * caps
        total = float(scaled.sum())
        if total <= 0.0:
            return None
        return scaled / total


def _load_test_config(teacher_label_mode: str, teacher_model_dir: str) -> None:
    Config.load_config_from_dict(
        {
            "algorithm": "cfn_stand.algorithm.SLAlgorithm",
            "path_calculator": "cfn_stand.paths.mcp_dijkstra.MCPCalculator",
            "phi": "cfn_stand.phi_calculator.PhiCalculator.calculate_phi",
            "iterations": 1,
            "plot_period": 1,
            "log_path": "./experiment.log",
            "log_level": "INFO",
            "debug_check_cycles": 0,
            "store_hashweights": 0,
            "store_nexthops": 0,
            "mate": {
                "episode_duration": 1,
                "episodes": 1,
                "gamma": 0.9,
                "gae_lambda": 0.95,
                "reward": "phi_decrement",
                "reward_computation": "value",
                "constraints": "zero_prob",
                "penalty": True,
                "penalty_type": "constraints_verbose_v2",
                "penalty_scaling": 0.5,
                "mock_actor": False,
                "max_part_estimation_steps": 1,
                "min_weight": 1.0,
                "max_weight": 1.0,
                "greedy_epsilon": 1.0,
                "message_iterations": 2,
                "max_time_diff": 0,
                "memory_to_state": True,
                "cpu_to_state": True,
                "memory_deviation_to_state": False,
                "cpu_deviation_to_state": False,
                "normalize_state": False,
                "phi_calculation_moment": "cur_tasks_finish",
                "phi_final_interval": "last_deadline",
            },
            "greedy": {
                "alpha": 0.5,
                "beta": 0.5,
            },
            "sl": {
                "model_type": "hybrid_gnn",
                "dropout_rate": 0.0,
                "device_preference": "cpu",
                "teacher_source": "rl_checkpoint",
                "teacher_model_dir": teacher_model_dir,
                "teacher_label_mode": teacher_label_mode,
            },
            "phi_calculator": {
                "cpu_coef": 0.0,
                "memory_coef": 0.0,
                "deviation_coef": 1.0,
                "use_cpu_in_deviation": True,
                "use_memory_in_deviation": True,
                "penalty_calculation": "phi",
            },
        }
    )


def _constant_actor(graph, num_features: int, output_biases: list[float]) -> DomainActor:
    actor = DomainActor(graph, num_features=num_features, dropout_rate=0.0)
    actor.build()
    with torch.no_grad():
        actor.read_fc1.weight.zero_()
        actor.read_fc1.bias.zero_()
        actor.read_fc2.weight.zero_()
        actor.read_fc2.bias.zero_()
        actor.read_fc3.weight.zero_()
        actor.read_fc3.bias.copy_(torch.as_tensor(output_biases, dtype=torch.float32))
    actor.eval()
    return actor


class RLCheckpointTeacherTests(unittest.TestCase):
    def setUp(self):
        self.env = FakeEnv()
        self.task = SimpleNamespace(splittable=False)

    def _build_checkpoint_dir(self) -> str:
        tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp_dir, ignore_errors=True)
        payload = build_independent_ppo_checkpoint_payload(
            hg_actor=_constant_actor(self.env.get_hyper_graph(), self.env.hg_num_features, [-0.2, 1.5]),
            domain_actors={
                "d0": _constant_actor(self.env.get_domain_graph("d0"), self.env.num_features, [0.1, 2.0]),
                "d1": _constant_actor(self.env.get_domain_graph("d1"), self.env.num_features, [-0.3, 0.7]),
            },
        )
        torch.save(payload, f"{tmp_dir}/{INDEPENDENT_PPO_POLICY_FILENAME}")
        return tmp_dir

    def test_rl_teacher_hard_labels_follow_valid_actions(self):
        checkpoint_dir = self._build_checkpoint_dir()
        _load_test_config("hard", checkpoint_dir)

        teacher = RLCheckpointTeacher(checkpoint_dir)
        decision = teacher.build_teacher_decision(self.env, self.task)

        self.assertEqual(decision.chosen_nodes["d0"], 0)
        self.assertEqual(decision.chosen_nodes["d1"], 1)
        np.testing.assert_allclose(decision.domain_target_probs["d0"], np.asarray([1.0, 0.0], dtype=np.float32))
        np.testing.assert_allclose(decision.domain_target_probs["d1"], np.asarray([0.0, 1.0], dtype=np.float32))
        np.testing.assert_allclose(decision.hg_target_probs, np.asarray([1.0, 0.0], dtype=np.float32))
        self.assertEqual(decision.hg_action_index, 0)

    def test_rl_teacher_soft_labels_mask_invalid_actions_and_buffer_keeps_probs(self):
        checkpoint_dir = self._build_checkpoint_dir()
        _load_test_config("soft", checkpoint_dir)

        teacher = RLCheckpointTeacher(checkpoint_dir)
        decision = teacher.build_teacher_decision(self.env, self.task)

        np.testing.assert_allclose(decision.domain_target_probs["d0"], np.asarray([1.0, 0.0], dtype=np.float32))
        self.assertGreater(float(decision.domain_target_probs["d1"][1]), float(decision.domain_target_probs["d1"][0]))
        self.assertAlmostEqual(float(np.sum(decision.domain_target_probs["d1"])), 1.0, places=6)
        np.testing.assert_allclose(decision.hg_target_probs, np.asarray([1.0, 0.0], dtype=np.float32))

        buffer = SupervisedReplayBuffer(self.env.domain_ids)
        buffer.add(
            domain_states={
                domain_id: self.env.get_domain_state(self.task, domain_id)
                for domain_id in self.env.domain_ids
            },
            domain_targets=decision.chosen_nodes,
            domain_target_probs=decision.domain_target_probs,
            hg_state=self.env.get_hg_state(self.task, decision.chosen_nodes, decision.max_fractions),
            hg_target_probs=decision.hg_target_probs,
            is_split=False,
        )
        _, targets_d1, target_probs_d1 = buffer.get_domain_arrays("d1")
        self.assertEqual(int(targets_d1[0]), 1)
        self.assertEqual(tuple(target_probs_d1.shape), (1, 2))
        self.assertGreater(float(target_probs_d1[0, 1]), float(target_probs_d1[0, 0]))

    def test_legacy_actor_checkpoint_loads_as_hg_only_payload(self):
        checkpoint_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, checkpoint_dir, ignore_errors=True)
        hg_actor = _constant_actor(self.env.get_hyper_graph(), self.env.hg_num_features, [-0.2, 1.5])
        torch.save(hg_actor.state_dict(), f"{checkpoint_dir}/actor.pt")

        payload = load_independent_ppo_policy_payload(checkpoint_dir)

        self.assertEqual(payload["checkpoint_format"], LEGACY_HG_ONLY_CHECKPOINT_FORMAT)
        self.assertIsInstance(payload["hg_actor"], dict)
        self.assertEqual(payload["domain_actors"], {})
        self.assertEqual(payload["domain_actor_source"], "greedy_fallback")


if __name__ == "__main__":
    unittest.main()
