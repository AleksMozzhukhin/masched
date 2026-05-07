import logging
import os

import gin
import networkx
import random
import numpy as np
from networkx import diameter as graph_diameter

from cfn_stand.algorithm.mate.agents.domain_ppo_agent import GNNPPOAgent, IndependentPPOAgent, MockPPOAgent
from cfn_stand.algorithm.mate.environment.domain_environment import IndependentDomainEnvironment as Environment
from cfn_stand.config import Config

LOG = logging.getLogger(__name__)


@gin.configurable
class Runner(object):
    def __init__(self,
                 topology_object,
                 resource_manager,
                 phi_func,
                 algorithm='PPO',
                 mock_actor=False,
                 reload_model=False,
                 model_dir='checkpoints/training/gravity_1/PPO_agg_period100/clip0.2/gamma0.95/episode',
                 base_dir='cfn_stand/algorithm/mate/logs',
                 checkpoint_dir='cfn_stand/algorithm/mate/checkpoints',
                 save_checkpoints=True):

        # Uncomment these to make the experiment deterministic
        seed = 1437
        os.environ['PYTHONHASHSEED'] = str(seed)
        random.seed(seed)
        np.random.seed(seed)

        # PyTorch seeding
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        # Для MPS (Mac M1/M2/M3)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.manual_seed(seed)

        config = Config.config()
        mate_config = config.mate
        try:
            message_iterations = (
                mate_config.message_iterations if mate_config.message_iterations > 0
                else graph_diameter(topology_object)
            )
        except networkx.NetworkXError:
            LOG.exception('Message iterations is not given in config '
                          'and topology does not have all links in both directions')
            raise Exception(
                'Message iterations is not given in config '
                'and topology does not have all links in both directions.\n'
                'Either set message_iterations to a positive value in mate section in config '
                'or the topology must be strongly connected in both directions.')
        self.save_checkpoints = save_checkpoints
        self.env = Environment(
            resource_manager=resource_manager,
            current_topology=topology_object,
            phi_func=phi_func,
            base_reward=mate_config.reward,
            reward_computation=mate_config.reward_computation,
            constraints=mate_config.constraints,
            use_penalty=mate_config.penalty,
            penalty_type=mate_config.penalty_type,
            penalty_scaling=mate_config.penalty_scaling,
            max_time_diff=mate_config.max_time_diff,
            penalty_to_reward=bool(config.phi_calculator.penalty_calculation == 'reward'),
            penalty_to_phi=bool(config.phi_calculator.penalty_calculation == 'phi'),
            phi_calculation_moment=mate_config.phi_calculation_moment,
            phi_final_interval=mate_config.phi_final_interval,
            memory_to_states=mate_config.memory_to_state,
            cpu_to_states=mate_config.cpu_to_state,
            cpu_deviation_to_states=mate_config.cpu_deviation_to_state,
            memory_deviation_to_states=mate_config.memory_deviation_to_state,
            normalize_state=mate_config.normalize_state,
            reset_normalizers_each_episode=mate_config.reset_normalizers_each_episode,
            # THE REST ARE EXPERIMENTAL
            task_cpu_scaling_coef=1000,
            hg_greedy_heuristic='min_load',  # 'min_load' or 'task_end'
            use_less_memory=False
        )
        self.mock_actor = mate_config.mock_actor
        policy_backbone = str(getattr(mate_config, "domain_backbone", "mlp")).lower()
        if self.mock_actor:
            agent = MockPPOAgent
        elif policy_backbone in ("mlp", "independent"):
            agent = IndependentPPOAgent
        elif policy_backbone in ("gnn", "graph"):
            agent = GNNPPOAgent
        else:
            raise ValueError(f"Unsupported mate.domain_backbone '{policy_backbone}'")
        if algorithm == 'PPO':
            self.agent = agent(
                self.env,
                checkpoint_dir=checkpoint_dir,
                message_iterations=message_iterations,
                plot_period=config.plot_period,
                eval_period=mate_config.episodes,
                gamma=mate_config.gamma,
                gae_lambda=mate_config.gae_lambda,
                greedy_eplison=mate_config.greedy_epsilon,
                save_checkpoints=save_checkpoints,
                # THE REST ARE EXPERIMENTAL
                clip_param=mate_config.clip_param,
                entropy_loss_factor=mate_config.entropy_loss_factor,
                epsilon_decrease_period=mate_config.epsilon_decrease_period,
                epsilon_decrease_value=mate_config.epsilon_decrease_value,
                epsilon_min=mate_config.epsilon_min,
                hg_use_greedy=mate_config.hg_use_greedy,
                batch_size=mate_config.batch_size,
                partial_history_size=mate_config.partial_history_size,
                epochs=mate_config.epochs,
                max_grad_norm=mate_config.max_grad_norm,
                normalize_rewards=mate_config.normalize_rewards,
                # profiler flags are not defined in the PyTorch port yet
                # use_profiler = False,
                # profiler_logdir="./tb_logs/ppo_agent"
                device_preference=getattr(mate_config, "device_preference", "auto"),
                num_envs=getattr(mate_config, "num_envs", None),
            )
        else:
            assert False, 'RL Algorithm %s is not implemented' % algorithm
        self.base_dir = base_dir
        self.checkpoint_base_dir = checkpoint_dir

        if reload_model:
            self.agent.load_saved_model(model_dir)

        if self.save_checkpoints and (not os.path.exists(self.checkpoint_base_dir)):
            os.makedirs(self.checkpoint_base_dir)

    def update(self, tasks, checkpoint_dir):
        self.env.set_current_tasks(tasks)
        if self.save_checkpoints:
            self.checkpoint_base_dir = checkpoint_dir
            self.agent.set_checkpoint_dir(checkpoint_dir)
            if not os.path.exists(checkpoint_dir):
                os.makedirs(checkpoint_dir)

    def set_training_task_suites(self, suites):
        if hasattr(self.agent, "set_training_task_suites"):
            self.agent.set_training_task_suites(suites)

    def set_validation_task_suites(self, suites):
        if hasattr(self.agent, "set_validation_task_suites"):
            self.agent.set_validation_task_suites(suites)

    def set_greedy_phi(self, greedy_phi):
        """Передаём greedy phi в окружение и агент, если это поддерживается."""
        if hasattr(self.env, 'set_greedy_phi'):
            self.env.set_greedy_phi(greedy_phi)
        if hasattr(self.agent, 'greedy_phi_reference'):
            try:
                if isinstance(greedy_phi, (list, tuple, np.ndarray)):
                    if len(greedy_phi) == 0:
                        return
                    self.agent.greedy_phi_reference = float(np.mean(greedy_phi))
                else:
                    self.agent.greedy_phi_reference = float(greedy_phi)
            except Exception:
                LOG.warning("Failed to set greedy_phi_reference on agent", exc_info=True)

    def run_experiment(self) -> None:
        import time
        train_start = time.perf_counter()
        try:
            self.agent.train_and_evaluate()
            train_time = time.perf_counter() - train_start
            LOG.info("TRAIN_TIME_SEC=%.6f", train_time)
            if hasattr(self.agent, "vec_env_init_seconds"):
                LOG.info("VEC_ENV_INIT_SEC=%.6f", float(self.agent.vec_env_init_seconds))

            # Final evaluation on the main environment to populate the main ResourceManager
            # This ensures that ExperimentController gets the correct final statistics
            # regardless of strict-test mode.
            LOG.info("Finalizing experiment: Running full schedule on main environment...")
            self.agent.evaluate_on_env(self.env)
        finally:
            if hasattr(self.agent, "close"):
                self.agent.close()
