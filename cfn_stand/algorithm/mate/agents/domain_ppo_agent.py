import csv
import itertools
import os
import random
import copy
import multiprocessing
from collections import defaultdict
import gin
import numpy as np
import torch
from torch.distributions import Categorical
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_

import time
from cfn_stand.config import Config
from cfn_stand.vector_env import CustomSubprocVecEnv
from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.algorithm.mate.environment.domain_environment import (
    BaseDomainEnvironment, GNNDomainEnvironment, IndependentDomainEnvironment
)
from cfn_stand.algorithm.mate.lib.actor import Actor, DomainActor
from cfn_stand.algorithm.mate.lib.critic import Critic, DomainCritic
from cfn_stand.utils import get_task_fraction
from cfn_stand.history import HistoryTracker

from logging import getLogger

LOG = getLogger(__name__)
if LOG.hasHandlers():
    LOG.handlers.clear()
# TODO calculate it based on topology
decision_time = 0


@gin.configurable
class BaseDomainPPOAgent(object):
    """An implementation of a GNN-based PPO Agent"""

    def __init__(self,
                 env: BaseDomainEnvironment,
                 message_iterations,
                 plot_period=1000,
                 critic_loss_factor=0.5,
                 entropy_loss_factor=0.001,
                 normalize_advantages=True,
                 max_grad_norm=1.0,
                 gamma=0.99,
                 gae_lambda=0.95,
                 epochs=3,
                 eval_period=150,
                 optimizer=None,
                 base_dir='logs',
                 checkpoint_dir='checkpoints',
                 save_checkpoints=True,
                 greedy_eplison=1,
                 # THE REST ARE EXPERIMENTAL
                 clip_param=0.12,
                 epsilon_decrease_period=5,
                 epsilon_decrease_value=0,
                 hg_use_greedy=False,
                 batch_size=256,  # было 25
                 partial_history_size=2048,  # было 0
                 device_preference='cpu',
                 num_envs=None,
                 ):
        self.env = env
        self.num_envs = num_envs if num_envs is not None else max(2, multiprocessing.cpu_count())

        if self.num_envs < 1:
            raise ValueError(f"num_envs must be >= 1, got {self.num_envs}")

        # Если num_envs=1, можно было бы не создавать SubprocVecEnv, но для унификации кода оставим.
        # Оверхед на 1 процесс минимален по сравнению с вычислениями внутри среды.

        def make_silent_env(env_orig):
            new_env = copy.deepcopy(env_orig)
            if hasattr(new_env, 'disable_logging'):
                new_env.disable_logging()
            else:
                new_env.logging_enabled = False
            return new_env

        self.vec_env = CustomSubprocVecEnv([lambda: make_silent_env(env) for _ in range(self.num_envs)])
        print(f"Start time{time.time()}")
        self.number_of_domains = self.env.number_of_domains()
        self.message_iterations = message_iterations
        self._get_actor_critic_functions()

        # 1. Определяем лучшее устройство для ОБУЧЕНИЯ (GPU/MPS/CPU) один раз
        self.train_device = self._select_device(device_preference)
        LOG.info(f"Training device selected: {self.train_device}")

        # 2. Инициализируем текущее устройство как CPU (модели создаются там)
        self.device = torch.device('cpu')

        # 3. Переносим модели на устройство обучения для начала (инициализация весов и т.д.)
        self._move_models_to(self.train_device)

        # В TensorFlow здесь использовался tf.keras.optimizers.Adam.
        # В PyTorch используем torch.optim.Adam.
        # Все акторы/критики (гиперграф + по доменам) оптимизируются одним оптимизатором,
        # как и раньше: один оптимизатор на все trainable_variables.
        if optimizer is None:
            params = []
            params += list(self.hg_actor.parameters())
            params += list(self.hg_critic.parameters())
            for _domain_id, domain_actor in self.domain_actors.items():
                params += list(domain_actor.parameters())
            for _domain_id, domain_critic in self.domain_critics.items():
                params += list(domain_critic.parameters())

            self.optimizer = optim.Adam(
                params,
                lr=0.0003,
                betas=(0.9, 0.999),
                eps=1e-5,
            )
        else:
            self.optimizer = optimizer

        self.critic_loss_factor = critic_loss_factor
        self.entropy_loss_factor = entropy_loss_factor
        self.normalize_advantages = normalize_advantages
        self.max_grad_norm = max_grad_norm

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.epochs = epochs
        self.eval_period = eval_period
        self.base_dir = base_dir
        self.checkpoint_dir = checkpoint_dir
        self.save_checkpoints = save_checkpoints
        self.reload_model = False
        self.eps = greedy_eplison
        self.plot_period = plot_period
        self.tracker = HistoryTracker()

        # EXPERIMENTAL
        # how often to decrease epsilon (number of episodes)
        self.epsilon_decrease_period = epsilon_decrease_period
        # by how much to decrease epsilon in each period
        # epsilon varies from starting value in config (mate.greedy_epsilon) to 0, so set these two values accordingly
        self.epsilon_decrease_value = epsilon_decrease_value

        # if true, node candidates will be chosen by greedy algorithm
        # heuristic is controlled by environment's 'hg_greedy_heuristic' parameter
        self.hg_use_greedy = hg_use_greedy

        # PPO learns by taking a random sample (batch) of actions-rewards from the whole episode
        #   and feeding them to gradient calculation algorithm
        # this parameter controls the size of this batch
        self.batch_size = batch_size
        # if set to positive value, general advantage estimation and PPO learning
        #   happen on action-reward history of the given size
        # this is different from batch size in a sense that batches are taken from the history,
        #   and this parameter controls the size of the history
        # for example (very simplified):
        #   batch_size = 25, partial_history_size = 100, number of tasks = 1000:
        #       PPO will learn 10 times, each time it will be on the history of 100 actions,
        #           during learning it will take random batches of 25 from these 100 actions
        #   batch_size = 50, partial_history_size = 0, number of tasks = 500:
        #       PPO will learn 1 time on the whole history of 500 actions
        #           during learning it will take random batches of 50 from these 500 actions
        # this was introduced because on very long lists of tasks it is unknown if small batch size is adequate
        self.partial_history_size = partial_history_size
        # PPO limits how large changes to model can be
        #   this is kinda like percentage of how different new NN weights can be from old ones
        self.clip_param = clip_param

        # Load strict test period from config
        self.strict_test_period = Config.config().mate.strict_test_period

        self.set_experiment_identifier(False)

    def _mps_is_available(self):
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    def _move_models_to(self, target_device_input):
        """
        Перемещает все модели агента на указанное устройство.
        """
        target_device = torch.device(target_device_input)
        self.device = target_device

        # 1. Переносим гиперграфовые модели (если они есть)
        if hasattr(self, 'hg_actor') and self.hg_actor:
            self.hg_actor.to(target_device)
        if hasattr(self, 'hg_critic') and self.hg_critic:
            self.hg_critic.to(target_device)

        # 2. Переносим доменные модели
        if hasattr(self, 'domain_actors') and self.domain_actors:
            for actor in self.domain_actors.values():
                actor.to(target_device)
        if hasattr(self, 'domain_critics') and self.domain_critics:
            for critic in self.domain_critics.values():
                critic.to(target_device)

            # --- ПЕРЕНОС СОСТОЯНИЯ ОПТИМИЗАТОРА ---
            # Если оптимизатор уже создан, переносим его внутренние буферы (momentum, variance)
            # на целевое устройство, иначе обучение сломается.
        if hasattr(self, 'optimizer') and self.optimizer:
            for state in self.optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(target_device)

    def _select_device(self, preference):
        """Выбирает и возвращает torch.device для обучения."""
        pref = (preference or 'auto').lower()

        # 1. Явный запрос
        if pref == 'cuda':
            if torch.cuda.is_available():
                return torch.device("cuda")
            LOG.warning("CUDA requested but not available. Falling back to auto.")
        elif pref == 'mps':
            if self._mps_is_available():
                return torch.device("mps")
            LOG.warning("MPS requested but not available. Falling back to auto.")
        elif pref == 'cpu':
            return torch.device("cpu")

        # 2. Автоматический выбор
        if torch.cuda.is_available():
            return torch.device("cuda")
        if self._mps_is_available():
            return torch.device("mps")

        return torch.device("cpu")

    def set_checkpoint_dir(self, checkpoint_dir):
        self.checkpoint_dir = checkpoint_dir

    def _get_actor_critic_functions(self):
        self.hg_actor = Actor(self.env.get_hyper_graph(), num_actions=1, num_features=self.env.num_features,
                              message_iterations=self.message_iterations)
        self.hg_actor.build()
        self.domain_actors = {}
        for domain_id in self.env.domain_ids:
            # TODO different number of message iterations for each domain
            domain_actor = Actor(self.env.get_domain_graph(domain_id), num_actions=1,
                                 num_features=self.env.num_features, message_iterations=self.message_iterations)
            domain_actor.build()
            self.domain_actors[domain_id] = domain_actor

        self.hg_critic = Critic(self.env.get_hyper_graph(), num_features=self.env.num_features,
                                message_iterations=self.message_iterations)
        self.hg_critic.build()
        self.domain_critics = {}
        for domain_id in self.env.domain_ids:
            # TODO different number of message iterations for each domain
            domain_critic = Critic(self.env.get_domain_graph(domain_id), num_features=self.env.num_features,
                                   message_iterations=self.message_iterations)
            domain_critic.build()
            self.domain_critics[domain_id] = domain_critic

    def _calc_gae(self, rewards, values, last_value):
        last_gae_lambda = 0
        advantages = np.zeros_like(values, dtype=np.float32)
        n_horizons = len(rewards)
        for i in reversed(range(n_horizons)):
            if i == n_horizons - 1:
                next_value = last_value
            else:
                next_value = values[i + 1]
            delta = rewards[i] + self.gamma * next_value - values[i]
            advantages[i] = last_gae_lambda = delta + self.gamma * self.gae_lambda * last_gae_lambda
        returns = values + advantages
        if self.normalize_advantages:
            advantages = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)
        return returns, advantages

    def gae_estimation_partial(self, rewards, values, last_value):
        # rewards = rewards / (np.std(rewards) + 1e-8)
        advantages = np.zeros_like(values, dtype=np.float32)
        returns = np.zeros_like(values, dtype=np.float32)
        for start in range(0, len(rewards), 100):
            end = min(start + 100, len(values))
            last_value = values[end] if end < len(values) else last_value
            batch_returns, batch_advantages = self._calc_gae(rewards[start:end], values[start:end], last_value)
            advantages[start:end] = batch_advantages
            returns[start:end] = batch_returns
        return returns, advantages

    def gae_estimation_full(self, rewards, values, last_value):
        # rewards = rewards / (np.std(rewards) + 1e-8)
        return self._calc_gae(rewards, values, last_value)

    def prepare_domain_history(self, n_tasks, domain_id):
        states = np.zeros((n_tasks, self.env.get_number_of_nodes(domain_id) *
                           self.domain_actors[domain_id].num_features), dtype=np.float32)
        actions = np.zeros(n_tasks, dtype=np.float32)
        rewards = np.zeros(n_tasks, dtype=np.float32)
        log_probs = np.zeros(n_tasks, dtype=np.float32)
        values = np.zeros(n_tasks + 1, dtype=np.float32)
        probabilities = []

        return states, actions, rewards, log_probs, values, probabilities

    def run_episode(self):
        # to be declared by subclasses
        return {}

    def run_update(self, actor, critic, states, actions, returns, advantages, log_probs):
        actor_losses, critic_losses, losses = [], [], []
        n_horizons = len(states)
        inds = np.arange(n_horizons)
        for _ in range(self.epochs):
            np.random.shuffle(inds)
            for start in range(0, n_horizons, self.batch_size):
                end = start + self.batch_size
                minibatch_ind = inds[start:end]

                # Переносим минибатч на GPU один раз
                states_batch = self._batch_to_device(states[minibatch_ind], torch.float32)
                actions_batch = self._batch_to_device(actions[minibatch_ind], torch.int64)
                returns_batch = self._batch_to_device(returns[minibatch_ind], torch.float32)
                advantages_batch = self._batch_to_device(advantages[minibatch_ind], torch.float32)
                old_logp_batch = self._batch_to_device(log_probs[minibatch_ind], torch.float32)

                actor_loss, critic_loss, loss, grads = self.compute_losses_and_grads(
                    actor, critic, states_batch, actions_batch, returns_batch, advantages_batch, old_logp_batch
                )

                self.apply_grads(actor, critic, grads)

                actor_losses.append(actor_loss.detach().cpu().numpy())
                critic_losses.append(critic_loss.detach().cpu().numpy())
                losses.append(loss.detach().cpu().numpy())
        return actor_losses, critic_losses, losses

    def run_update_partial(self, rewards, values, last_value, states, actions, log_probs, domain_history):
        returns, advantages = self.gae_estimation_partial(rewards, values, last_value)
        for start in range(0, len(states), self.partial_history_size):
            end = min(start + self.partial_history_size, len(states))
            self.run_update(self.hg_actor, self.hg_critic,
                            states[start:end], actions[start:end], returns[start:end],
                            advantages[start:end], log_probs[start:end])

        for domain_id, history in domain_history.items():
            d_states, d_actions, d_rewards, d_log_probs, d_values, _ = history
            d_values, d_last_value = d_values[:-1], d_values[-1]
            d_returns, d_advantages = self.gae_estimation_partial(d_rewards, d_values, d_last_value)
            for start in range(0, len(d_states), self.partial_history_size):
                end = min(start + self.partial_history_size, len(d_states))
                self.run_update(
                    self.domain_actors[domain_id], self.domain_critics[domain_id],
                    d_states[start:end], d_actions[start:end], d_returns[start:end],
                    d_advantages[start:end], d_log_probs[start:end])

    def run_update_full(self, rewards, values, last_value, states, actions, log_probs, domain_history):
        returns, advantages = self.gae_estimation_full(rewards, values, last_value)
        self.run_update(self.hg_actor, self.hg_critic, states, actions, returns, advantages, log_probs)
        for domain_id, history in domain_history.items():
            d_states, d_actions, d_rewards, d_log_probs, d_values, _ = history
            d_values, d_last_value = d_values[:-1], d_values[-1]
            d_returns, d_advantages = self.gae_estimation_full(d_rewards, d_values, d_last_value)
            self.run_update(
                self.domain_actors[domain_id], self.domain_critics[domain_id],
                d_states, d_actions, d_returns, d_advantages, d_log_probs
            )

    def evaluate_on_env(self, env):
        """
        Runs one episode on the specific environment instance (env) using current policy.
        This populates the ResourceManager associated with this env.
        Returns metrics tuple similarly to get_episode_metrics.
        """
        env.reset()
        # Ensure models are in eval mode and on CPU for sequential simulation
        self._move_models_to('cpu')

        # Logic adapted from run_episode/vec_env for a single environment
        # We assume env.current_tasks are already set

        # Initial task
        task = env.get_next_task()

        while task:
            # 1. Domain Phase
            chosen_nodes = {}
            max_fractions = {}
            available_bw = {}

            for domain_id in env.domain_ids:
                d_state = env.get_domain_state(task, domain_id)
                # Inference
                d_action, _, _, d_logits = self.act(self.domain_actors[domain_id], d_state)

                # Selection logic (using numpy version inside env)
                logits_np = d_logits.detach().cpu().numpy()
                chosen_node, _, max_frac, avail_b = env.select_valid_node(
                    task, logits_np, domain_id, self.eps
                )

                chosen_nodes[domain_id] = chosen_node
                max_fractions[domain_id] = max_frac if max_frac is not None else 0.0
                available_bw[domain_id] = avail_b if avail_b is not None else 0.0

            # 2. Hypergraph Phase
            hg_state = env.get_hg_state(task, chosen_nodes, max_fractions)
            hg_action, _, _, hg_logits = self.act(self.hg_actor, hg_state)

            # 3. Step Phase
            action_idx = hg_action.item()

            if not task.splittable:
                reward, next_task = env.step(action_idx, chosen_nodes, task, last=False)
            else:
                # Splitting logic
                raw_p = np.array([float(x.detach().cpu().numpy()) for x in hg_logits])
                exps = np.exp(raw_p - np.max(raw_p))
                probs = exps / np.sum(exps)

                fracs = env.weights_to_fractions(probs, max_fractions)
                actions_to_split = list(range(len(env.domain_ids)))

                # Align available_bw order
                avail_bw_list = [available_bw[d] for d in env.domain_ids]

                reward, next_task = env.step_split(
                    actions_to_split, chosen_nodes, task, fracs,
                    available_bandwidths=available_bw, last=False
                )

            task = next_task

        metrics = env.get_episode_metrics()
        env.end_episode()
        return metrics


    def train_and_evaluate(self):
        is_accelerator = self.train_device.type != 'cpu'

        for training_episode in range(self.eval_period):
            LOG.info(f"Episode {training_episode}...")
            simulation_start_time = time.time()
            # 1. ROLLOUT -> CPU
            self._move_models_to('cpu')

            # Запускаем симуляцию
            states, domain_ids, actions, rewards, log_probs, values, last_value, domain_history = self.run_episode()
            simulation_end_time = time.time()

            # 2. UPDATE -> Accelerator (GPU/MPS), если он выбран
            if is_accelerator:
                self._move_models_to(self.train_device)

            # Запускаем обновление весов
            if self.partial_history_size > 0:
                self.run_update_partial(rewards, values, last_value, states, actions, log_probs, domain_history)
            else:
                self.run_update_full(rewards, values, last_value, states, actions, log_probs, domain_history)
            update_time = time.time()

            LOG.info(
                f"TIME for ep.: collect_data={simulation_end_time - simulation_start_time:.2f}, update_weights={update_time - simulation_end_time:.2f}")

            # --- LOGGING & VALIDATION LOGIC ---

            # Check if we need to run Strict Test (Sequential on full dataset)
            do_strict_test = (self.strict_test_period > 0) and ((training_episode + 1) % self.strict_test_period == 0)

            if do_strict_test:
                LOG.info(
                    f"Strict testing enabled (every {self.strict_test_period} ep). Running sequential evaluation...")
                avg_phi, sample_phi_hist, avg_pen, sample_pen_hist, avg_phi_vec = self.evaluate_on_env(self.env)

                LOG.info(
                    f"STRICT RESULT - Phi: {avg_phi:.4f} (cpu={avg_phi_vec[0]:.4f}, mem={avg_phi_vec[1]:.4f}) | Pen: {avg_pen:.4f}")

                # Add to PhiCalculator (draws plots .png)
                PhiCalculator.add_external_episode_data(avg_phi, sample_phi_hist, avg_pen, sample_pen_hist)
                # Add to HistoryTracker (saves .json)
                self.tracker.add_value('phi_values', sample_phi_hist)
                self.tracker.add_value('penalties', sample_pen_hist)
            else:
                # Use averaged metrics from vectorized environments
                metrics_list = self.vec_env.call_all('get_episode_metrics')

                # Теперь безопасно очищаем память воркеров. Файлы они писать не будут.
                self.vec_env.call_all('end_episode')

                # 1. Average Scalar values (Final Phi/Pen)
                avg_phi = np.mean([m[0] for m in metrics_list])
                avg_pen = np.mean([m[2] for m in metrics_list])

                # 2. Average Histories (Element-wise mean of lists)
                # This creates a smooth "average trajectory" for the JSON/Plots.
                all_phi_hists = [m[1] for m in metrics_list]
                # axis=0 averages across environments for each time step
                # We use min length to avoid mismatch if envs drifted slightly
                min_len = min(len(h) for h in all_phi_hists)
                truncated_phi_hists = [h[:min_len] for h in all_phi_hists]
                avg_phi_hist = np.mean(truncated_phi_hists, axis=0).tolist()

                all_pen_hists = [m[3] for m in metrics_list]
                min_len_pen = min(len(h) for h in all_pen_hists)
                truncated_pen_hists = [h[:min_len_pen] for h in all_pen_hists]
                avg_pen_hist = np.mean(truncated_pen_hists, axis=0).tolist()

                LOG.info(f"Mean Phi (parallel): {avg_phi:.4f} | Mean Pen: {avg_pen:.4f}")

                # Add to PhiCalculator (draws plots .png)
                PhiCalculator.add_external_episode_data(avg_phi, avg_phi_hist, avg_pen, avg_pen_hist)
                # Add to HistoryTracker (saves .json)
                self.tracker.add_value('phi_values', avg_phi_hist)
                self.tracker.add_value('penalties', avg_pen_hist)

            if training_episode == self.eval_period - 1:
                if self.save_checkpoints:
                    # TODO save domain models too
                    self.hg_actor._set_inputs(states[0])
                    self.hg_critic._set_inputs(states[0])
                    self.save_model(self.checkpoint_dir)

            # Save JSONs via Agent's tracker
            self.tracker.end_iteration()

            # Update Plots via PhiCalculator
            PhiCalculator.end_episode()

            if (training_episode + 1) % self.plot_period == 0:
                PhiCalculator.plot_result()

            if (training_episode + 1) % self.epsilon_decrease_period == 0:
                self.eps -= self.epsilon_decrease_value

        # Force save any remaining data in tracker even if plot_period not reached
        self.tracker.flush()

    def compute_actor_loss(self, new_log_probs, old_log_probs, advantages):
        ratio = torch.exp(new_log_probs - old_log_probs)
        pg_loss_1 = - advantages * ratio
        pg_loss_2 = - advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
        actor_loss = torch.mean(torch.maximum(pg_loss_1, pg_loss_2))
        return actor_loss

    def get_new_log_prob_and_entropy(self, actor, state, action):
        # режим обучения: включаем dropout
        actor.train()
        if not isinstance(state, torch.Tensor):
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        else:
            state_t = state.to(dtype=torch.float32, device=self.device)

        logits = actor(state_t)

        dist = Categorical(logits=logits)
        action_t = torch.as_tensor(action, dtype=torch.int64, device=self.device)
        log_prob = dist.log_prob(action_t)
        entropy = dist.entropy()
        return log_prob, entropy

    def compute_losses_and_grads(self, actor, critic, states, actions, returns, advantages, old_log_probs):
        # Мягкое приведение к тензорам на нужном device
        if not isinstance(states, torch.Tensor):
            states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        if not isinstance(actions, torch.Tensor):
            actions = torch.as_tensor(actions, dtype=torch.int64, device=self.device)
        if not isinstance(returns, torch.Tensor):
            returns = torch.as_tensor(returns, dtype=torch.float32, device=self.device)
        if not isinstance(advantages, torch.Tensor):
            advantages = torch.as_tensor(advantages, dtype=torch.float32, device=self.device)
        if not isinstance(old_log_probs, torch.Tensor):
            old_log_probs = torch.as_tensor(old_log_probs, dtype=torch.float32, device=self.device)

        actor.train()
        critic.train()
        self.optimizer.zero_grad(set_to_none=True)

        logits = actor(states)
        dist = Categorical(logits=logits)
        new_lp = dist.log_prob(actions)
        entropy = dist.entropy()
        values = critic(states)

        critic_loss = torch.mean((returns - values) ** 2)
        entropy_loss = torch.mean(entropy)
        actor_loss = self.compute_actor_loss(new_lp, old_log_probs, advantages)

        loss = actor_loss - self.entropy_loss_factor * entropy_loss + self.critic_loss_factor * critic_loss

        loss.backward()

        grads = [p.grad for p in actor.parameters()] + [p.grad for p in critic.parameters()]
        return actor_loss, critic_loss, loss, grads

    def apply_grads(self, actor, critic, grads):
        params = list(actor.parameters()) + list(critic.parameters())
        if self.max_grad_norm is not None:
            clip_grad_norm_(params, self.max_grad_norm)
        self.optimizer.step()

    def act(self, actor, state):
        # inference mode: Dropout выключен
        actor.eval()
        with torch.no_grad():
            state_t = state if isinstance(state, torch.Tensor) else torch.as_tensor(state, dtype=torch.float32)
            state_t = state_t.to(device=self.device, dtype=torch.float32)  # <- перенос на self.device

            logits = actor(state_t)
            logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)

            dist = Categorical(logits=logits)
            probabilities = [dist.probs[x] for x in range(len(logits))]

            if random.uniform(0, 1) > self.eps:
                action = torch.argmax(logits).to(torch.int64)
            else:
                action = dist.sample().to(torch.int64)

            log_prob = dist.log_prob(action)

        return action, log_prob, probabilities, logits

    def run_critic(self, critic, state):
        critic.eval()
        with torch.no_grad():
            state_t = state if isinstance(state, torch.Tensor) else torch.as_tensor(state, dtype=torch.float32)
            state_t = state_t.to(device=self.device, dtype=torch.float32)
            return critic(state_t)

    def save_model(self, checkpoint_dir):
        # TODO save domain models too (сохраняем как и раньше только гиперграф)
        torch.save(self.hg_actor.state_dict(), checkpoint_dir + '/actor.pt')
        torch.save(self.hg_critic.state_dict(), checkpoint_dir + '/critic.pt')

    def load_model(self, actor_model, critic_model):
        # В новой версии ожидаем state_dict (PyTorch)
        if isinstance(actor_model, dict):
            self.hg_actor.load_state_dict(actor_model)
        if isinstance(critic_model, dict):
            self.hg_critic.load_state_dict(critic_model)

    def load_saved_model(self, model_dir):
        self.hg_actor.load_state_dict(torch.load(model_dir + '/actor.pt', map_location='cpu'))
        self.hg_critic.load_state_dict(torch.load(model_dir + '/critic.pt', map_location='cpu'))
        self.model_dir = model_dir
        self.reload_model = True

    def write_eval_results(self, step, value):
        csv_dir = os.path.join('./notebooks/logs', self.experiment_identifier)
        if not os.path.exists(csv_dir):
            os.makedirs(csv_dir)
        with open(csv_dir + '/results.csv', "a") as csv_file:
            writer = csv.writer(csv_file, delimiter=',')
            writer.writerow([step, value])

    def set_experiment_identifier(self, only_eval):
        mode = 'eval' if only_eval else 'training'

        if mode == 'training':
            # PPOAGENT
            batch = 'batch' + str(self.batch_size)
            gae_lambda = 'gae' + str(self.gae_lambda)
            lr = 'lr' + str(self.optimizer.param_groups[0]['lr'])
            epsilon = 'epsilon' + str(self.optimizer.defaults['eps'])
            clip = 'clip' + str(self.clip_param)
            gamma = 'gamma' + str(self.gamma)
            episodes = 'episodes' + str(self.eval_period)
            epoch = 'epoch' + str(self.epochs)
            greedy_eps = 'greedyeps' + str(self.eps)
            agent_folder = '-'.join((batch, lr, epsilon, gae_lambda, clip, gamma,
                                     episodes, epoch, greedy_eps))

            # ACTOR-CRITIC-ENV
            try:
                state_size = 'size' + str(self.hg_actor.node_state_size)
                iters = 'iters' + str(self.hg_actor.message_iterations)
                aggregation = self.hg_actor.aggregation
            except AttributeError:
                state_size = ''
                iters = ''
                aggregation = ''
            nn_size = 'nnsize' + str(self.hg_actor.final_hidden_layer_size)
            dropout = 'drop' + str(self.hg_actor.dropout_rate)
            activation = self.hg_actor.activation_fn
            base_reward = self.env.base_reward
            reward_comp = self.env.reward_computation
            function_folder = '-'.join((state_size, iters, aggregation, nn_size, dropout, activation,
                                        base_reward, reward_comp))

            self.experiment_identifier = os.path.join(agent_folder, function_folder)

        else:
            model_dir = self.model_dir

            routing = self.env.routing
            eval_env_folder = ('-').join([routing])

            # RELOADED MODEL
            env_folder = os.path.join(model_dir.split('/')[3])
            agent_folder = os.path.join(model_dir.split('/')[4])
            function_folder = os.path.join(model_dir.split('/')[5])
            episode = os.path.join(model_dir.split('/')[6])

            self.experiment_identifier = os.path.join(mode, eval_env_folder, env_folder, agent_folder, function_folder,
                                                      episode)
        return self.experiment_identifier

    def _batch_to_device(self, x, dtype):
        """
        Безопасно и быстро переносит батч в self.device.
        Поддерживает CUDA pinned memory и MPS.
        """
        target_dev = torch.device(self.device)

        if isinstance(x, torch.Tensor):
            # Если тензор уже на нужном устройстве - просто кастим тип
            if x.device == target_dev:
                return x.to(dtype=dtype)

            # Логика переноса
            if target_dev.type == 'cuda':
                if x.device.type == 'cpu':
                    return x.pin_memory().to(target_dev, dtype=dtype, non_blocking=True)
                else:
                    return x.to(target_dev, dtype=dtype, non_blocking=True)
            elif target_dev.type == 'mps':
                return x.to(target_dev, dtype=dtype)
            else:
                return x.to(target_dev, dtype=dtype)
        else:
            # Если это список или numpy array
            t = torch.as_tensor(x)
            if target_dev.type == 'cuda':
                return t.pin_memory().to(target_dev, dtype=dtype, non_blocking=True)
            else:
                return t.to(target_dev, dtype=dtype)

    def __del__(self):
        if hasattr(self, 'vec_env'):
            self.vec_env.close()


class GNNPPOAgent(BaseDomainPPOAgent):
    # little hack to make type hinting work
    def __init__(self,
                 env: GNNDomainEnvironment,
                 *args, **kwargs):
        super().__init__(env, *args, **kwargs)
        self.env = env

    def run_episode(self):
        self.env.reset()
        n_tasks = len(self.env.current_tasks)  # number of horizons in this episode
        hg_state, task = self.env.get_hg_state()

        hg_states = np.zeros((n_tasks, self.number_of_domains *
                              self.hg_actor.num_features), dtype=np.float32)
        hg_domain_ids = np.zeros(n_tasks, dtype=np.float32)
        hg_actions = np.zeros(n_tasks, dtype=np.float32)
        hg_rewards = np.zeros(n_tasks, dtype=np.float32)
        hg_log_probs = np.zeros(n_tasks, dtype=np.float32)
        hg_values = np.zeros(n_tasks + 1, dtype=np.float32)
        hg_probabilities = []

        domain_history = {domain_id: self.prepare_domain_history(n_tasks, domain_id)
                          for domain_id in self.env.domain_ids}

        horizon_number = 0
        while task:
            # choosing domain
            action, log_prob, raw_probs, logits = self.act(self.hg_actor, hg_state)
            # В оригинале log_prob приходит из TF. В версии на torch гарантируем эквивалент:
            # пересчёт log_prob по (logits, action) — это не функциональное изменение,
            # а точная замена backend-а.
            if log_prob is None:
                dist = Categorical(logits=logits)
                log_prob = dist.log_prob(action)

            value = self.run_critic(self.hg_critic, hg_state)
            action_numpy = action.detach().cpu().numpy()  # chosen domain index
            d_state, domain_id = self.env.step_hg(action_numpy, task, last=(horizon_number == n_tasks - 1))

            # save data about this action in hyper graph
            hg_probabilities.append(raw_probs)
            hg_states[horizon_number] = hg_state
            hg_domain_ids[horizon_number] = domain_id
            hg_actions[horizon_number] = action.detach().cpu().numpy()
            hg_log_probs[horizon_number] = log_prob.detach().cpu().numpy() if isinstance(log_prob,
                                                                                         torch.Tensor) else float(
                log_prob)
            hg_values[horizon_number] = value.detach().cpu().numpy()[0]

            # choose node within domain
            d_action, d_log_prob, d_raw_probs, d_logits = self.act(self.domain_actors[domain_id], d_state)
            if d_log_prob is None:
                d_dist = Categorical(logits=d_logits)
                d_log_prob = d_dist.log_prob(d_action)

            d_value = self.run_critic(self.domain_critics[domain_id], d_state)
            # В исходнике здесь используется именно переменная `action` (а не d_action);
            # оставляем как есть, чтобы не менять поведение.
            action_numpy = action.detach().cpu().numpy()  # chosen node index
            hg_state, task, d_reward = self.env.step_domain(
                domain_id, action_numpy, task, last=(horizon_number == n_tasks - 1)
            )

            # save data about this action in domain graph
            states, actions, rewards, log_probs, values, probabilities = domain_history[domain_id]
            probabilities.append(d_raw_probs)
            states[horizon_number] = d_state
            actions[horizon_number] = d_action.detach().cpu().numpy()
            rewards[horizon_number] = d_reward
            hg_rewards[horizon_number] = d_reward  # TODO different reward for domain action? unknown what it should be
            log_probs[horizon_number] = d_log_prob.detach().cpu().numpy()
            values[horizon_number] = d_value.detach().cpu().numpy()[0]

            horizon_number += 1

        value = self.run_critic(self.hg_critic, hg_state)
        last_value = value.detach().cpu().numpy()[0]

        for domain_id, history in domain_history.items():
            d_state = self.env.get_domain_state(domain_id)
            d_last_value = self.run_critic(self.domain_critics[domain_id], d_state)
            _, _, _, _, d_values, _ = history
            d_values[-1] = d_last_value.detach().cpu().numpy()[0]

        # self.tracker.add_value('actions', hg_actions)
        # self.tracker.add_value('rewards', hg_rewards)
        # self.tracker.add_value('probabilities', hg_probabilities)
        return hg_states, hg_domain_ids, hg_actions, hg_rewards, hg_log_probs, hg_values, last_value, domain_history


class IndependentPPOAgent(BaseDomainPPOAgent):
    # little hack to make type hinting work
    def __init__(self,
                 env: IndependentDomainEnvironment,
                 *args, **kwargs):
        super().__init__(env, *args, **kwargs)
        self.env = env

    def prepare_domain_history(self, n_tasks, domain_id):
        states = np.zeros((n_tasks, self.domain_actors[domain_id].input_size), dtype=np.float32)
        actions = np.zeros(n_tasks, dtype=np.float32)
        rewards = np.zeros(n_tasks, dtype=np.float32)
        log_probs = np.zeros(n_tasks, dtype=np.float32)
        values = np.zeros(n_tasks + 1, dtype=np.float32)
        probabilities = []

        return states, actions, rewards, log_probs, values, probabilities

    def _get_actor_critic_functions(self):
        # Гиперграфовые (междоменные) политики и критики
        self.hg_actor = DomainActor(self.env.get_hyper_graph(), num_features=self.env.hg_num_features)
        self.hg_actor.build()
        self.domain_actors = {}
        for domain_id in self.env.domain_ids:
            domain_actor = DomainActor(self.env.get_domain_graph(domain_id), num_features=self.env.num_features)
            domain_actor.build()
            self.domain_actors[domain_id] = domain_actor

        self.hg_critic = DomainCritic(self.env.get_hyper_graph(), num_features=self.env.hg_num_features)
        self.hg_critic.build()
        self.domain_critics = {}
        for domain_id in self.env.domain_ids:
            domain_critic = DomainCritic(self.env.get_domain_graph(domain_id), num_features=self.env.num_features)
            domain_critic.build()
            self.domain_critics[domain_id] = domain_critic

    def _check_domain_candidates(self, task, action, log_prob, logits_t, chosen_nodes):
        """
        logits_t: torch.Tensor на self.device, форма [n_domains]
        """
        # рабочая копия для маскирования (без градиентов)
        logits_work = logits_t.detach().clone()

        new_action = action
        new_log_prob = log_prob

        n = int(logits_work.shape[0])
        for try_num in range(n):
            idx = int(new_action.item()) if isinstance(new_action, torch.Tensor) else int(new_action)
            if self.env.check_domain_candidate_constraints(task, idx, chosen_nodes):
                break
            elif try_num < n - 1:
                logits_work[idx] = float('-inf')
                new_action, new_log_prob = self.choose_action(logits_work)
            else:
                break
        return new_action, new_log_prob

    def _check_node_candidates(self, task, action, log_prob, logits_t, domain_id):
        """
        logits_t: torch.Tensor на self.device, форма [n_nodes_in_domain]
        Возвращает: (new_action, new_log_prob, max_frac, avail_bw)
        """
        logits_work = logits_t.detach().clone()

        new_action = action
        new_log_prob = log_prob
        max_frac = None
        avail_bw = None

        n = int(logits_work.shape[0])

        if not task.splittable:
            for try_num in range(n):
                idx = int(new_action.item()) if isinstance(new_action, torch.Tensor) else int(new_action)
                ok, _, = self.env.check_node_candidate_constraints(task, idx, domain_id)[0:2]
                if ok:
                    max_frac = 1.
                    break
                elif try_num < n - 1:
                    max_frac = 0.
                    logits_work[idx] = float('-inf')
                    new_action, new_log_prob = self.choose_action(logits_work)
                else:
                    if max_frac is None:
                        max_frac = 0.
                    break
        else:
            required_frac = min(1.5 / self.env.number_of_domains(), 1.)
            task_alt = get_task_fraction(task, required_frac)
            task_alt.splittable = False

            for try_num in range(n):
                idx = int(new_action.item()) if isinstance(new_action, torch.Tensor) else int(new_action)

                ok = self.env.check_node_candidate_constraints(
                    task_alt, idx, domain_id, bandwidth_fraction=required_frac
                )[0]
                if ok:
                    _, _, max_frac, avail_bw, _ = self.env.check_node_candidate_constraints(
                        task, idx, domain_id
                    )
                    break
                elif try_num < n - 1:
                    max_frac = 0.
                    logits_work[idx] = float('-inf')
                    new_action, new_log_prob = self.choose_action(logits_work)
                else:
                    if max_frac is None:
                        max_frac = 0.
                    break

        return new_action, new_log_prob, max_frac, avail_bw

    def run_episode(self):
        # 1. Сброс сред и распределение задач
        self.vec_env.call_all('reset')

        all_tasks = self.env.current_tasks
        n_total_tasks = len(all_tasks)
        if n_total_tasks == 0:
            return []

        chunk_size = int(np.ceil(n_total_tasks / self.num_envs))
        tasks_chunks = [all_tasks[i * chunk_size: min((i + 1) * chunk_size, n_total_tasks)]
                        for i in range(self.num_envs)]

        self.vec_env.call('set_current_tasks', [[t] for t in tasks_chunks])
        current_tasks = self.vec_env.call_all('get_next_task')

        # 2. Инициализация буферов истории
        env_buffers = []
        for i in range(self.num_envs):
            n_env_tasks = len(tasks_chunks[i])
            if n_env_tasks == 0:
                env_buffers.append(None)
                continue

            hg_buf = {
                'states': np.zeros((n_env_tasks, self.hg_actor.input_size), dtype=np.float32),
                'actions': np.zeros(n_env_tasks, dtype=np.float32),
                'rewards': np.zeros(n_env_tasks, dtype=np.float32),
                'log_probs': np.zeros(n_env_tasks, dtype=np.float32),
                'values': np.zeros(n_env_tasks + 1, dtype=np.float32),
                'probs': []
            }
            dom_buf = {}
            for d_id in self.env.domain_ids:
                d_actor = self.domain_actors[d_id]
                dom_buf[d_id] = {
                    'states': np.zeros((n_env_tasks, d_actor.input_size), dtype=np.float32),
                    'actions': np.zeros(n_env_tasks, dtype=np.float32),
                    'rewards': np.zeros(n_env_tasks, dtype=np.float32),
                    'log_probs': np.zeros(n_env_tasks, dtype=np.float32),
                    'values': np.zeros(n_env_tasks + 1, dtype=np.float32),
                    'probs': []
                }
            env_buffers.append({'hg': hg_buf, 'domains': dom_buf, 'ptr': 0})

        active_envs = [t is not None for t in current_tasks]

        # 3. Основной цикл симуляции
        while any(active_envs):
            active_idx = [i for i, active in enumerate(active_envs) if active]
            # Безопасная заглушка для неактивных сред
            safe_task_idx = active_idx[0]

            chosen_nodes_per_env = [{} for _ in range(self.num_envs)]
            max_fractions_per_env = [{} for _ in range(self.num_envs)]
            available_bw_per_env = [{} for _ in range(self.num_envs)]

            # --- Фаза Доменов ---
            for domain_id in self.env.domain_ids:
                # Получение состояний
                args_list = [(current_tasks[i] if active_envs[i] else current_tasks[safe_task_idx], domain_id)
                             for i in range(self.num_envs)]
                d_states_all = self.vec_env.call('get_domain_state', args_list)
                active_d_states = np.array([d_states_all[i] for i in active_idx])

                # Инференс (GPU)
                d_actions, d_log_probs, d_raw_probs, d_logits = self.act(self.domain_actors[domain_id], active_d_states)
                d_values = self.run_critic(self.domain_critics[domain_id], active_d_states)

                # Выбор валидного узла (параллельно в воркерах)
                sel_args = []
                for idx_in_batch, env_i in enumerate(active_idx):
                    sel_args.append((
                        current_tasks[env_i],
                        d_logits[idx_in_batch].detach().cpu().numpy(),
                        domain_id,
                        self.eps
                    ))

                safe_sel_args = [sel_args[active_idx.index(i)] if active_envs[i] else sel_args[0]
                                 for i in range(self.num_envs)]
                selection_results = self.vec_env.call('select_valid_node', safe_sel_args)

                # Запись результатов
                for idx_in_batch, env_i in enumerate(active_idx):
                    res = selection_results[env_i]
                    chosen_node, chosen_lp, max_frac, avail_bw = res

                    chosen_nodes_per_env[env_i][domain_id] = chosen_node
                    max_fractions_per_env[env_i][domain_id] = max_frac if max_frac is not None else 0.0
                    available_bw_per_env[env_i][domain_id] = avail_bw if avail_bw is not None else 0.0

                    ptr = env_buffers[env_i]['ptr']
                    db = env_buffers[env_i]['domains'][domain_id]
                    db['states'][ptr] = active_d_states[idx_in_batch]
                    db['actions'][ptr] = chosen_node
                    db['log_probs'][ptr] = chosen_lp
                    db['values'][ptr] = d_values[idx_in_batch].detach().cpu().item()
                    db['probs'].append(d_raw_probs[idx_in_batch])

            # --- Фаза Гиперграфа ---
            hg_args_list = []
            for i in range(self.num_envs):
                if active_envs[i]:
                    hg_args_list.append((current_tasks[i], chosen_nodes_per_env[i], max_fractions_per_env[i]))
                else:
                    hg_args_list.append((current_tasks[safe_task_idx], chosen_nodes_per_env[safe_task_idx],
                                         max_fractions_per_env[safe_task_idx]))

            hg_states_all = self.vec_env.call('get_hg_state', hg_args_list)
            active_hg_states = np.array([hg_states_all[i] for i in active_idx])

            # Инференс HG (GPU)
            hg_actions, hg_log_probs, hg_raw_probs, hg_logits = self.act(self.hg_actor, active_hg_states)
            hg_values = self.run_critic(self.hg_critic, active_hg_states)

            # --- Фаза Шага (Step) ---
            for i in range(self.num_envs):
                if active_envs[i]:
                    idx_in_batch = active_idx.index(i)
                    task = current_tasks[i]
                    action = hg_actions[idx_in_batch]

                    if not task.splittable:
                        fname = 'step'
                        fargs = (action.item(), chosen_nodes_per_env[i], task)
                    else:
                        fname = 'step_split'
                        raw_p = np.array([float(x.detach().cpu().numpy()) for x in hg_raw_probs[idx_in_batch]])
                        # Конвертация весов локально, т.к. знаем домены
                        dom_seq = self.env.domain_ids
                        max_fracs = [max_fractions_per_env[i][d] for d in dom_seq]
                        fracs = self.env.weights_to_fractions(raw_p, max_fractions_per_env[i])
                        act_vals = list(range(len(hg_logits[idx_in_batch])))
                        fargs = (act_vals, chosen_nodes_per_env[i], task, fracs, available_bw_per_env[i])

                    self.vec_env.remotes[i].send((1, (fname, fargs, {'last': False})))  # CMD_CALL=1

            # Получение результатов шага
            for i in range(self.num_envs):
                if active_envs[i]:
                    reward, next_task = self.vec_env.remotes[i].recv()
                    idx_in_batch = active_idx.index(i)

                    ptr = env_buffers[i]['ptr']
                    hb = env_buffers[i]['hg']
                    hb['states'][ptr] = active_hg_states[idx_in_batch]
                    hb['actions'][ptr] = hg_actions[idx_in_batch].item()
                    hb['rewards'][ptr] = reward
                    hb['log_probs'][ptr] = hg_log_probs[idx_in_batch].item()
                    hb['values'][ptr] = hg_values[idx_in_batch].item()
                    hb['probs'].append(hg_raw_probs[idx_in_batch])

                    for d_id in self.env.domain_ids:
                        env_buffers[i]['domains'][d_id]['rewards'][ptr] = reward

                    env_buffers[i]['ptr'] += 1
                    current_tasks[i] = next_task
                    if next_task is None:
                        active_envs[i] = False

        # 4. Bootstrapping последнего значения
        for i in range(self.num_envs):
            if env_buffers[i] is None: continue
            ptr = env_buffers[i]['ptr']
            if ptr > 0:
                last_hg_state = env_buffers[i]['hg']['states'][ptr - 1]
                last_hg_val = self.run_critic(self.hg_critic, last_hg_state).item()
                env_buffers[i]['hg']['values'][ptr] = last_hg_val

                for d_id in self.env.domain_ids:
                    last_d_state = env_buffers[i]['domains'][d_id]['states'][ptr - 1]
                    last_d_val = self.run_critic(self.domain_critics[d_id], last_d_state).item()
                    env_buffers[i]['domains'][d_id]['values'][ptr] = last_d_val

        return env_buffers

    def train_and_evaluate(self):
        is_accelerator = self.train_device.type != 'cpu'
        last_strict_phi = None

        for training_episode in range(self.eval_period):
            LOG.info(f"Episode {training_episode}...")

            # Для векторизации лучше держать модели на GPU (батчевый инференс)
            # Если ресурсы позволяют, не переносим на CPU
            if is_accelerator:
                self._move_models_to(self.train_device)

            # Симуляция
            env_buffers = self.run_episode()
            env_buffers = [b for b in env_buffers if b is not None]
            if not env_buffers: continue

            # Агрегация данных
            all_hg = defaultdict(list)
            domain_collections = {d_id: defaultdict(list) for d_id in self.env.domain_ids}

            for buf in env_buffers:
                ptr = buf['ptr']
                # HG GAE
                hg = buf['hg']
                returns, advantages = self.gae_estimation_full(
                    hg['rewards'][:ptr], hg['values'][:ptr], hg['values'][ptr]
                )
                all_hg['states'].append(hg['states'][:ptr])
                all_hg['actions'].append(hg['actions'][:ptr])
                all_hg['log_probs'].append(hg['log_probs'][:ptr])
                all_hg['returns'].append(returns)
                all_hg['advantages'].append(advantages)

                # Domains GAE
                for d_id in self.env.domain_ids:
                    db = buf['domains'][d_id]
                    d_ret, d_adv = self.gae_estimation_full(
                        db['rewards'][:ptr], db['values'][:ptr], db['values'][ptr]
                    )
                    domain_collections[d_id]['states'].append(db['states'][:ptr])
                    domain_collections[d_id]['actions'].append(db['actions'][:ptr])
                    domain_collections[d_id]['log_probs'].append(db['log_probs'][:ptr])
                    domain_collections[d_id]['returns'].append(d_ret)
                    domain_collections[d_id]['advantages'].append(d_adv)

            # Обновление HG
            self.run_update(
                self.hg_actor, self.hg_critic,
                np.concatenate(all_hg['states']), np.concatenate(all_hg['actions']),
                np.concatenate(all_hg['returns']), np.concatenate(all_hg['advantages']),
                np.concatenate(all_hg['log_probs'])
            )

            # Обновление Domains
            for d_id in self.env.domain_ids:
                col = domain_collections[d_id]
                self.run_update(
                    self.domain_actors[d_id], self.domain_critics[d_id],
                    np.concatenate(col['states']), np.concatenate(col['actions']),
                    np.concatenate(col['returns']), np.concatenate(col['advantages']),
                    np.concatenate(col['log_probs'])
                )

            # === СБОР СТАТИСТИКИ И ЛОГИРОВАНИЕ ===
            # 1) Всегда собираем тренировочные метрики по воркерам.
            # 2) Если включён strict-test — раз в N эпизодов дополнительно считаем строгую валидацию
            #    на полной задаче (self.env) и ТОЛЬКО её пишем в ключи без префикса.
            metrics_list = self.vec_env.call_all('get_episode_metrics')
            metrics_list = [m for m in metrics_list if m is not None]

            # ВАЖНО: очищаем историю в воркерах после сбора метрик, иначе данные будут дублироваться
            self.vec_env.call_all('end_episode')

            if not metrics_list:
                continue

            def _avg_hist(hists):
                hists = [h for h in hists if isinstance(h, list) and len(h) > 0]
                if not hists:
                    return []
                min_len = min(len(h) for h in hists)
                arr = np.array([h[:min_len] for h in hists], dtype=np.float64)
                return np.mean(arr, axis=0).tolist()

            # --------- training metrics (по чанкам/воркерам) ---------
            avg_phi = float(np.mean([m["phi"] for m in metrics_list]))
            _pen_terms = [m["penalties"][-1] for m in metrics_list if m.get("penalties")]
            avg_pen = float(np.mean(_pen_terms)) if _pen_terms else 0.0

            avg_phi_hist = _avg_hist([m["phi_history"] for m in metrics_list])
            avg_pen_hist = _avg_hist([m["penalties"] for m in metrics_list])
            avg_pen_unscaled_hist = _avg_hist([m["penalties_unscaled"] for m in metrics_list])

            avg_phi_load_cpu = _avg_hist([m["phi_load_cpu"] for m in metrics_list])
            avg_phi_load_mem = _avg_hist([m["phi_load_memory"] for m in metrics_list])
            avg_phi_dev_cpu = _avg_hist([m["phi_deviation_cpu"] for m in metrics_list])
            avg_phi_dev_mem = _avg_hist([m["phi_deviation_memory"] for m in metrics_list])

            tasks_placed_total = int(np.sum([m["tasks_placed"] for m in metrics_list]))
            fail_sum = [
                int(np.sum([m["failures_deadline_mem_transfer"][0] for m in metrics_list])),
                int(np.sum([m["failures_deadline_mem_transfer"][1] for m in metrics_list])),
                int(np.sum([m["failures_deadline_mem_transfer"][2] for m in metrics_list])),
            ]

            chosen_nodes = list(itertools.chain.from_iterable(m["chosen_nodes"] for m in metrics_list))
            constraints = list(itertools.chain.from_iterable(m["constraints"] for m in metrics_list))
            rewards = list(itertools.chain.from_iterable(m["rewards"] for m in metrics_list))

            # Пишем тренировочные метрики ТОЛЬКО в ключи с префиксом train_
            self.tracker.add_value("train_phi_mean", avg_phi)
            self.tracker.add_value("train_phi_history", avg_phi_hist)
            self.tracker.add_value("train_penalties_mean", avg_pen)
            self.tracker.add_value("train_penalties", avg_pen_hist)
            self.tracker.add_value("train_penalties_unscaled", avg_pen_unscaled_hist)
            self.tracker.add_value("train_phi_load_cpu", avg_phi_load_cpu)
            self.tracker.add_value("train_phi_load_memory", avg_phi_load_mem)
            self.tracker.add_value("train_phi_deviation_cpu", avg_phi_dev_cpu)
            self.tracker.add_value("train_phi_deviation_memory", avg_phi_dev_mem)
            self.tracker.add_value("train_tasks_placed", tasks_placed_total)
            self.tracker.add_value("train_failures_deadline_mem_transfer", fail_sum)
            self.tracker.add_value("train_rewards", rewards)
            self.tracker.add_value("train_chosen_nodes", chosen_nodes)
            self.tracker.add_value("train_constraints", constraints)

            # --------- strict test (полная детерминированная оценка) ---------
            strict_metrics = None
            strict_enabled = self.strict_test_period > 0
            # Строгая валидация на эпизодах 0, N, 2N, ... (0-индексация).
            do_strict_test = strict_enabled and (training_episode % self.strict_test_period == 0)
            if strict_enabled and (last_strict_phi is None or do_strict_test):
                old_eps = self.eps
                self.eps = 0.0
                strict_metrics = self.evaluate_on_env(self.env)
                self.eps = old_eps
                if isinstance(strict_metrics, dict) and "phi" in strict_metrics:
                    last_strict_phi = float(strict_metrics["phi"])

            # Важное правило:
            # * ключи без префикса — ТОЛЬКО strict (full-eval)
            # * ничего не «дотягиваем»/не повторяем между строгими проверками
            if isinstance(strict_metrics, dict) and "phi" in strict_metrics:
                strict_phi = float(strict_metrics.get("phi", 0.0))
                strict_phi_hist = strict_metrics.get("phi_history", [])
                strict_pen_hist = strict_metrics.get("penalties", [])
                strict_pen = float(strict_pen_hist[-1]) if isinstance(strict_pen_hist,
                                                                      list) and strict_pen_hist else 0.0

                PhiCalculator.add_external_episode_data(strict_phi, strict_phi_hist, strict_pen, strict_pen_hist)

                self.tracker.add_value("phi_values", strict_phi)
                self.tracker.add_value("phi_load_cpu", strict_metrics.get("phi_load_cpu", []))
                self.tracker.add_value("phi_load_memory", strict_metrics.get("phi_load_memory", []))
                self.tracker.add_value("phi_deviation_cpu", strict_metrics.get("phi_deviation_cpu", []))
                self.tracker.add_value("phi_deviation_memory", strict_metrics.get("phi_deviation_memory", []))

                self.tracker.add_value("tasks_placed", int(strict_metrics.get("tasks_placed", 0)))
                self.tracker.add_value("failures_deadline_mem_transfer",
                                       strict_metrics.get("failures_deadline_mem_transfer", [0, 0, 0]))

                self.tracker.add_value("rewards", strict_metrics.get("rewards", []))
                self.tracker.add_value("chosen_nodes", strict_metrics.get("chosen_nodes", []))
                self.tracker.add_value("constraints", strict_metrics.get("constraints", []))

                self.tracker.add_value("penalties_unscaled", strict_metrics.get("penalties_unscaled", []))
                self.tracker.add_value("penalties", strict_pen_hist)

            # Сохранение и логирование
            if training_episode == self.eval_period - 1 and self.save_checkpoints:
                sample_state = all_hg['states'][0][0]
                self.hg_actor._set_inputs(sample_state)
                self.hg_critic._set_inputs(sample_state)
                self.save_model(self.checkpoint_dir)

            self.tracker.end_iteration()
            # Чтобы не было "пилы" и периодических артефактов на графиках,
            # при включённом strict-test обновляем промежуточные графики
            # только в эпизодах, где посчитан strict.
            if self.plot_period > 0 and (training_episode + 1) % self.plot_period == 0:
                if self.strict_test_period > 0:
                    if isinstance(strict_metrics, dict) and "phi" in strict_metrics:
                        PhiCalculator.plot_result()
                else:
                    PhiCalculator.plot_result()
            if (training_episode + 1) % self.epsilon_decrease_period == 0:
                self.eps -= self.epsilon_decrease_value

    def act(self, actor, state):
        # выбор действия актором (доменным или гиперграфовым)
        actor.eval()
        with torch.no_grad():
            state_t = state if isinstance(state, torch.Tensor) else torch.as_tensor(state, dtype=torch.float32)
            state_t = state_t.to(device=self.device, dtype=torch.float32)  # <- перенос на self.device

            logits = actor(state_t)
            logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)

            dist = Categorical(logits=logits)
            probabilities = [dist.probs[x] for x in range(len(logits))]

            if random.uniform(0, 1) > self.eps:
                action = torch.argmax(logits).to(torch.int64)
            else:
                action = dist.sample().to(torch.int64)

            log_prob = dist.log_prob(action)

        return action, log_prob, probabilities, logits

    def choose_action(self, logits_in):
        if isinstance(logits_in, torch.Tensor):
            logits = logits_in.to(device=self.device, dtype=torch.float32)
        else:
            logits = torch.as_tensor(logits_in, dtype=torch.float32, device=self.device)

        logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)
        dist = Categorical(logits=logits)

        if random.uniform(0, 1) > self.eps:
            action = torch.argmax(logits).to(torch.int64)
        else:
            action = dist.sample().to(torch.int64)

        return action, dist.log_prob(action)


class MockPPOAgent(BaseDomainPPOAgent):
    """
    like IndependentPPOAgent, but actors' choices are constrained by predefined node choices in tasks data.
    used to test the algorithm on deterministic test cases, where node choices are predefined.
    """

    # little hack to make type hinting work
    def __init__(self,
                 env: IndependentDomainEnvironment,
                 *args, **kwargs):
        super().__init__(env, *args, **kwargs)
        self.env = env

    def prepare_domain_history(self, n_tasks, domain_id):
        states = np.zeros((n_tasks, self.domain_actors[domain_id].input_size), dtype=np.float32)
        actions = np.zeros(n_tasks, dtype=np.float32)
        rewards = np.zeros(n_tasks, dtype=np.float32)
        log_probs = np.zeros(n_tasks, dtype=np.float32)
        values = np.zeros(n_tasks + 1, dtype=np.float32)
        probabilities = []

        return states, actions, rewards, log_probs, values, probabilities

    def _get_actor_critic_functions(self):
        self.hg_actor = DomainActor(self.env.get_hyper_graph(), num_features=self.env.hg_num_features)
        self.hg_actor.build()
        self.domain_actors = {}
        for domain_id in self.env.domain_ids:
            domain_actor = DomainActor(self.env.get_domain_graph(domain_id), num_features=self.env.num_features)
            domain_actor.build()
            self.domain_actors[domain_id] = domain_actor

        self.hg_critic = DomainCritic(self.env.get_hyper_graph(), num_features=self.env.hg_num_features)
        self.hg_critic.build()
        self.domain_critics = {}
        for domain_id in self.env.domain_ids:
            domain_critic = DomainCritic(self.env.get_domain_graph(domain_id), num_features=self.env.num_features)
            domain_critic.build()
            self.domain_critics[domain_id] = domain_critic

    def run_episode(self):
        self.env.reset()
        n_tasks = len(self.env.current_tasks)  # number of horizons in this episode
        task = self.env.get_next_task()

        hg_states = np.zeros((n_tasks, self.hg_actor.input_size), dtype=np.float32)
        hg_domain_ids = np.zeros(n_tasks, dtype=np.float32)
        hg_actions = np.zeros(n_tasks, dtype=np.float32)
        hg_rewards = np.zeros(n_tasks, dtype=np.float32)
        hg_log_probs = np.zeros(n_tasks, dtype=np.float32)
        hg_values = np.zeros(n_tasks + 1, dtype=np.float32)
        hg_probabilities = []

        domain_history = {domain_id: self.prepare_domain_history(n_tasks, domain_id)
                          for domain_id in self.env.domain_ids}

        horizon_number = 0
        while task:
            # Modify task so that its start_time now means not its spawn timestamp,
            # but its spawn timestamp + decision duration (decision_time).
            # As a result, state extraction / constraint checks / deployment
            # are evaluated at (spawn_time + decision_time).
            task = copy.deepcopy(task)
            task.start_time += decision_time
            task.max_response -= decision_time

            # each domain chooses a node
            chosen_nodes = {}
            max_fractions = {}
            available_bandwidths = {}

            forced_domain_id = None
            forced_node = None
            forced_chosen_nodes: dict[int, int] = {}
            forced_split: dict[int, float] = {}

            if not task.splittable:
                assert (task.forced_dst_node != '')
                forced_node = task.forced_dst_node
                forced_domain_id = self.env.get_node_domain_id(forced_node)
            else:
                assert (task.forced_dst_node_split != {})
                for node, fraction in task.forced_dst_node_split.items():
                    _forced_domain_id = self.env.get_node_domain_id(node)
                    forced_split[_forced_domain_id] = float(fraction)
                    forced_chosen_nodes[_forced_domain_id] = int(node)

            drop_splittable_task = False  # оставляем как есть; используется для отладки/аналитики

            for domain_id in self.env.domain_ids:
                d_state = self.env.get_domain_state(task, domain_id)
                LOG.debug(f"STATE (domain)    : {list(d_state)}")
                d_value = self.run_critic(self.domain_critics[domain_id], d_state)
                d_action, d_log_prob, d_raw_probs, d_logits = self.act(self.domain_actors[domain_id], d_state)
                d_action_numpy = d_action.detach().cpu().numpy()

                # logits_numpy = d_logits.detach().cpu().numpy()
                forced_node_idx = None
                max_fractions[domain_id] = 1.
                if (not task.splittable) and (domain_id == forced_domain_id):
                    forced_node_idx = self.env.get_node_idx_in_domain(forced_node, domain_id)
                elif task.splittable and (domain_id in forced_chosen_nodes):
                    forced_node_idx = self.env.get_node_idx_in_domain(forced_chosen_nodes[domain_id], domain_id)

                if forced_node_idx is not None:
                    # Маскирование logits: оставляем только разрешённый узел
                    mask = torch.zeros_like(d_logits, dtype=torch.bool, device=self.device)
                    mask[forced_node_idx] = True
                    masked_logits = d_logits.masked_fill(~mask, float('-inf'))
                    d_action, d_log_prob = self.choose_action(masked_logits)

                    d_action_numpy = d_action.detach().cpu().numpy()
                    if task.splittable:
                        _, _, max_frac, avail_bw, _ = self.env.check_node_candidate_constraints(
                            task, d_action_numpy, domain_id
                        )
                        max_fractions[domain_id] = max_frac
                        available_bandwidths[domain_id] = avail_bw

                chosen_nodes[domain_id] = d_action_numpy

                # save data about this action in domain history
                states, actions, _, log_probs, values, probabilities = domain_history[domain_id]
                probabilities.append(d_raw_probs)
                states[horizon_number] = d_state
                actions[horizon_number] = d_action
                log_probs[horizon_number] = d_log_prob
                values[horizon_number] = d_value.detach().cpu().numpy()[0]

            hg_state = self.env.get_hg_state(task, chosen_nodes, max_fractions)
            LOG.debug(f"STATE (hypergraph): {list(hg_state)}")

            action, log_prob, raw_probs, logits = self.act(self.hg_actor, hg_state)
            # logits: torch.Tensor на self.device
            if not task.splittable and (forced_domain_id is not None):
                forced_domain_idx = self.env.get_domain_idx(forced_domain_id)
                mask = torch.zeros_like(logits, dtype=torch.bool, device=self.device)
                mask[forced_domain_idx] = True
                masked_logits = logits.masked_fill(~mask, float('-inf'))
                action, log_prob = self.choose_action(masked_logits)
            elif task.splittable and forced_chosen_nodes:
                mask = torch.zeros_like(logits, dtype=torch.bool, device=self.device)
                for dom_id in forced_chosen_nodes.keys():
                    mask[self.env.get_domain_idx(dom_id)] = True
                masked_logits = logits.masked_fill(~mask, float('-inf'))
                action, log_prob = self.choose_action(masked_logits)
            else:
                # нет принудительных ограничений — используем исходные logits
                action, log_prob, _, _ = self.act(self.hg_actor, hg_state)

            value = self.run_critic(self.hg_critic, hg_state)
            action_numpy = action.detach().cpu().numpy()  # chosen candidate index

            if not task.splittable:
                reward, task = self.env.step(
                    action_numpy,
                    chosen_nodes,
                    task,
                    last=(horizon_number == n_tasks - 1)
                )
            else:
                actions_to_split = list(range(len(logits)))
                fractions = np.zeros(len(logits), dtype='float')
                for domain_id in self.env.domain_ids:
                    domain_idx = self.env.get_domain_idx(domain_id)
                    fractions[domain_idx] = forced_split.get(domain_id, 0.)
                # fractions = fractions / fractions.sum()
                reward, task = self.env.step_split(
                    actions_to_split,
                    chosen_nodes,
                    task,
                    fractions,
                    available_bandwidths=available_bandwidths,
                    last=(horizon_number == n_tasks - 1)
                )

            # save data about this action in hyper graph
            hg_probabilities.append(raw_probs)
            hg_states[horizon_number] = hg_state
            hg_actions[horizon_number] = action
            hg_log_probs[horizon_number] = log_prob
            hg_values[horizon_number] = value.detach().cpu().numpy()[0]

            hg_rewards[horizon_number] = reward  # TODO different reward for domain action? unknown what it should be
            for hist in domain_history.values():
                _, _, rewards, _, _, _ = hist
                rewards[horizon_number] = reward

            horizon_number += 1

        value = self.run_critic(self.hg_critic, hg_states[-1])
        last_value = value.detach().cpu().numpy()[0]

        for domain_id, history in domain_history.items():
            d_states, _, _, _, d_values, _ = history
            d_state = d_states[-1]
            d_last_value = self.run_critic(self.domain_critics[domain_id], d_state)
            d_values[-1] = d_last_value.detach().cpu().numpy()[0]

        # self.tracker.add_value('actions', hg_actions)
        # self.tracker.add_value('rewards', hg_rewards)
        # self.tracker.add_value('probabilities', hg_probabilities)
        return (
            hg_states,
            hg_domain_ids,
            hg_actions,
            hg_rewards,
            hg_log_probs,
            hg_values,
            last_value,
            domain_history
        )

    def act(self, actor, state):
        # выбираем действие согласно политике `actor`
        actor.eval()
        with torch.no_grad():
            state_t = state if isinstance(state, torch.Tensor) else torch.as_tensor(state, dtype=torch.float32)
            state_t = state_t.to(device=self.device, dtype=torch.float32)  # <- перенос на self.device

            logits = actor(state_t)
            logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)

            dist = Categorical(logits=logits)
            probabilities = [dist.probs[x] for x in range(len(logits))]

            if random.uniform(0, 1) > self.eps:
                action = torch.argmax(logits).to(torch.int64)
            else:
                action = dist.sample().to(torch.int64)

            log_prob = dist.log_prob(action)

        return action, log_prob, probabilities, logits

    def choose_action(self, logits_in):
        if isinstance(logits_in, torch.Tensor):
            logits = logits_in.to(device=self.device, dtype=torch.float32)
        else:
            logits = torch.as_tensor(logits_in, dtype=torch.float32, device=self.device)

        logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)
        dist = Categorical(logits=logits)

        if random.uniform(0, 1) > self.eps:
            action = torch.argmax(logits).to(torch.int64)
        else:
            action = dist.sample().to(torch.int64)

        return action, dist.log_prob(action)
