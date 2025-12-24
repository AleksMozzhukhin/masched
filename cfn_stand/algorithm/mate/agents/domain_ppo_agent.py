import csv
import os
import random
import copy
import gin
import numpy as np
import torch
from typing import Optional
from torch.distributions import Categorical
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_

import time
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
                 entropy_loss_factor=0.0005,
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
                 epsilon_min=0.05,
                 normalize_rewards=False,
                 hg_use_greedy=False,
                 batch_size=256,  # было 25
                 partial_history_size=2048,  # было 0
                 device_preference='cpu',
                 # adaptive slowdown near greedy/best phi
                 conservative_warmup_episodes=5,
                 conservative_phi_tolerance=0.05,
                 aggressive_lr_multiplier=1.2,
                 conservative_lr_multiplier=0.35,
                 conservative_clip_multiplier=0.5,
                 conservative_entropy_multiplier=0.7,
                 conservatism_smoothing=0.2,
                 min_lr_multiplier=0.05,
                 freeze_conservatism_level=0.6,
                 min_eps=0.02,
                 epoch_shrink_strength=0.6,
                 greedy_phi_reference=None,
                 ):
        self.env = env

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
                lr=0.0001,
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
        self.eps = max(greedy_eplison, epsilon_min)
        self.plot_period = plot_period
        self.tracker = HistoryTracker()

        # EXPERIMENTAL
        # how often to decrease epsilon (number of episodes)
        self.epsilon_decrease_period = epsilon_decrease_period
        # by how much to decrease epsilon in each period
        # epsilon varies from starting value in config (mate.greedy_epsilon) to 0, so set these two values accordingly
        self.epsilon_decrease_value = epsilon_decrease_value
        self.epsilon_min = epsilon_min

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

        # reward normalization can make reward scale jump between episodes
        self.normalize_rewards = normalize_rewards

        # adaptive conservatism settings
        self._base_lr = self.optimizer.param_groups[0]['lr']
        self._base_clip_param = clip_param
        self._base_entropy_loss_factor = entropy_loss_factor
        self.aggressive_lr_multiplier = aggressive_lr_multiplier
        self.conservative_lr_multiplier = conservative_lr_multiplier
        self.conservative_clip_multiplier = conservative_clip_multiplier
        self.conservative_entropy_multiplier = conservative_entropy_multiplier
        self.conservative_phi_tolerance = conservative_phi_tolerance
        self.conservatism_smoothing = conservatism_smoothing
        self.conservative_warmup_episodes = conservative_warmup_episodes
        self.greedy_phi_reference = greedy_phi_reference
        self.min_lr_multiplier = min_lr_multiplier
        self.freeze_conservatism_level = freeze_conservatism_level
        self.min_eps = min_eps
        self.epoch_shrink_strength = epoch_shrink_strength
        self.best_phi = None
        self._conservatism_level = 0.0
        self._adaptive_epochs = self.epochs
        self._base_eps = self.eps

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

    def _normalize_rewards_inplace(self, rewards: np.ndarray, used_mask: Optional[np.ndarray] = None):
        """
        Нормализация наград внутри эпизода (mean/std) для стабильности обучения.
        Если передан used_mask, нормализуем только отмеченные элементы.
        """
        if not self.normalize_rewards:
            return rewards
        if used_mask is not None:
            sub = rewards[used_mask]
            if sub.size == 0:
                return rewards
            mean = sub.mean()
            std = sub.std()
            sub_norm = (sub - mean) / (std + 1e-8)
            rewards[used_mask] = sub_norm
        else:
            mean = rewards.mean()
            std = rewards.std()
            rewards -= mean
            rewards /= (std + 1e-8)
        return rewards

    def gae_estimation_masked(self, rewards, values, last_value, used_mask):
        """
        GAE только по тем шагам, где used_mask=True.
        Для остальных индексов возвращает нули, чтобы последующая маска просто выбрала нужные позиции.
        """
        values_with_bootstrap = np.concatenate([values, np.asarray([last_value], dtype=np.float32)])
        advantages = np.zeros_like(values, dtype=np.float32)
        returns = np.zeros_like(values, dtype=np.float32)
        last_gae_lambda = 0.0

        for i in reversed(range(len(rewards))):
            if not used_mask[i]:
                # разрыв траектории для домена: обнуляем накопленный GAE
                last_gae_lambda = 0.0
                continue
            next_value = values_with_bootstrap[i + 1]
            delta = rewards[i] + self.gamma * next_value - values[i]
            last_gae_lambda = delta + self.gamma * self.gae_lambda * last_gae_lambda
            advantages[i] = last_gae_lambda
            returns[i] = values[i] + last_gae_lambda

        if self.normalize_advantages and used_mask.any():
            mask_values = advantages[used_mask]
            advantages[used_mask] = (mask_values - np.mean(mask_values)) / (np.std(mask_values) + 1e-8)
        return returns, advantages

    def prepare_domain_history(self, n_tasks, domain_id):
        states = np.zeros((n_tasks, self.env.get_number_of_nodes(domain_id) *
                           self.domain_actors[domain_id].num_features), dtype=np.float32)
        actions = np.zeros(n_tasks, dtype=np.float32)
        rewards = np.zeros(n_tasks, dtype=np.float32)
        log_probs = np.zeros(n_tasks, dtype=np.float32)
        values = np.zeros(n_tasks + 1, dtype=np.float32)
        probabilities = []

        used_flags = np.zeros(n_tasks, dtype=bool)

        return states, actions, rewards, log_probs, values, probabilities, used_flags

    def run_episode(self):
        # to be declared by subclasses
        return {}

    def run_update(self, actor, critic, states, actions, returns, advantages, log_probs, action_masks=None):
        actor_losses, critic_losses, losses = [], [], []
        n_horizons = len(states)
        inds = np.arange(n_horizons)
        for _ in range(self._adaptive_epochs):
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
                masks_batch = None
                if action_masks is not None:
                    masks_batch = np.asarray(action_masks, dtype=object)[minibatch_ind]

                actor_loss, critic_loss, loss, grads = self.compute_losses_and_grads(
                    actor, critic, states_batch, actions_batch, returns_batch, advantages_batch, old_logp_batch,
                    action_masks=masks_batch
                )

                self.apply_grads(actor, critic, grads)

                actor_losses.append(actor_loss.detach().cpu().numpy())
                critic_losses.append(critic_loss.detach().cpu().numpy())
                losses.append(loss.detach().cpu().numpy())
        return actor_losses, critic_losses, losses

    def run_update_partial(self, rewards, values, last_value, states, actions, log_probs, domain_history, hg_action_masks):
        # нормализация наград для гиперграфа
        rewards = self._normalize_rewards_inplace(rewards)
        returns, advantages = self.gae_estimation_partial(rewards, values, last_value)
        for start in range(0, len(states), self.partial_history_size):
            end = min(start + self.partial_history_size, len(states))
            self.run_update(self.hg_actor, self.hg_critic,
                            states[start:end], actions[start:end], returns[start:end],
                            advantages[start:end], log_probs[start:end],
                            action_masks=hg_action_masks[start:end] if hg_action_masks is not None else None)

        for domain_id, history in domain_history.items():
            d_states, d_actions, d_rewards, d_log_probs, d_values, _, d_used, d_masks = history
            used_mask = np.asarray(d_used, dtype=bool)
            # нормализация наград только по используемым шагам домена
            d_rewards = self._normalize_rewards_inplace(d_rewards, used_mask)
            d_values_arr, d_last_value = d_values[:-1], d_values[-1]
            d_returns_full, d_advantages_full = self.gae_estimation_masked(
                d_rewards, d_values_arr, d_last_value, used_mask
            )

            for start in range(0, len(d_states), self.partial_history_size):
                end = min(start + self.partial_history_size, len(d_states))
                local_mask = np.asarray(d_used[start:end], dtype=bool)
                if not local_mask.any():
                    continue
                masks_slice = None
                if d_masks is not None:
                    masks_slice = np.asarray(d_masks[start:end])[local_mask]
                self.run_update(
                    self.domain_actors[domain_id], self.domain_critics[domain_id],
                    d_states[start:end][local_mask], d_actions[start:end][local_mask],
                    d_returns_full[start:end][local_mask], d_advantages_full[start:end][local_mask],
                    d_log_probs[start:end][local_mask],
                    action_masks=masks_slice)

    def run_update_full(self, rewards, values, last_value, states, actions, log_probs, domain_history, hg_action_masks):
        # нормализация наград для гиперграфа
        rewards = self._normalize_rewards_inplace(rewards)
        returns, advantages = self.gae_estimation_full(rewards, values, last_value)
        self.run_update(self.hg_actor, self.hg_critic, states, actions, returns, advantages, log_probs,
                        action_masks=hg_action_masks)
        for domain_id, history in domain_history.items():
            d_states, d_actions, d_rewards, d_log_probs, d_values, _, d_used, d_masks = history
            used_mask = np.asarray(d_used, dtype=bool)
            d_values_arr, d_last_value = d_values[:-1], d_values[-1]
            # нормализация наград только по используемым шагам домена
            d_rewards = self._normalize_rewards_inplace(d_rewards, used_mask)
            d_returns_full, d_advantages_full = self.gae_estimation_masked(
                d_rewards, d_values_arr, d_last_value, used_mask
            )
            if not used_mask.any():
                continue
            masks_used = None
            if d_masks is not None:
                masks_used = np.asarray(d_masks)[used_mask]
            self.run_update(
                self.domain_actors[domain_id], self.domain_critics[domain_id],
                d_states[used_mask], d_actions[used_mask],
                d_returns_full[used_mask], d_advantages_full[used_mask], d_log_probs[used_mask],
                action_masks=masks_used
            )

    def train_and_evaluate(self):
        # Проверяем, отличается ли устройство обучения от CPU (есть ли смысл переключать)
        is_accelerator = self.train_device.type != 'cpu'

        for training_episode in range(self.eval_period):
            LOG.info(f"Episode {training_episode}...")
            simulation_start_time = time.time()
            # 1. ROLLOUT -> CPU
            self._move_models_to('cpu')

            # Запускаем симуляцию
            states, domain_ids, actions, rewards, log_probs, values, last_value, domain_history, hg_action_masks = \
                self.run_episode()
            simulation_end_time = time.time()

            # 2. UPDATE -> Accelerator (GPU/MPS), если он выбран
            if is_accelerator:
                self._move_models_to(self.train_device)

            # Запускаем обновление весов
            if self.partial_history_size > 0:
                self.run_update_partial(rewards, values, last_value, states, actions, log_probs, domain_history,
                                        hg_action_masks)
            else:
                self.run_update_full(rewards, values, last_value, states, actions, log_probs, domain_history,
                                     hg_action_masks)

            episode_phi = self._extract_episode_phi()
            self._update_conservatism(training_episode, episode_phi)
            update_time=time.time()

            LOG.info(f"TIME for ep.: collect_data={simulation_end_time - simulation_start_time}, update_weights={update_time- simulation_end_time}")
            if training_episode == self.eval_period - 1:
                if self.save_checkpoints:
                    # TODO save domain models too
                    self.hg_actor._set_inputs(states[0])
                    self.hg_critic._set_inputs(states[0])
                    self.save_model(self.checkpoint_dir)
            self.tracker.end_iteration()
            self.env.end_episode()
            PhiCalculator.end_episode()

            if (training_episode + 1) % self.plot_period == 0:
                PhiCalculator.plot_result()

            if (training_episode + 1) % self.epsilon_decrease_period == 0:
                self.eps = max(self.epsilon_min, self.eps - self.epsilon_decrease_value)

    def compute_actor_loss(self, new_log_probs, old_log_probs, advantages):
        ratio = torch.exp(new_log_probs - old_log_probs)
        pg_loss_1 = - advantages * ratio
        pg_loss_2 = - advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
        actor_loss = torch.mean(torch.maximum(pg_loss_1, pg_loss_2))
        return actor_loss

    def _behavior_log_prob(self, probs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        Лог-вероятность действия для эпсилон-жадной политики:
        (1-eps) * one_hot(argmax) + eps * Categorical(probs).
        """
        probs_2d = probs if probs.dim() > 1 else probs.unsqueeze(0)
        actions_1d = actions.view(-1)

        greedy_idx = torch.argmax(probs_2d, dim=-1)
        action_prob = probs_2d.gather(-1, actions_1d.unsqueeze(-1)).squeeze(-1)
        greedy_prob = probs_2d.gather(-1, greedy_idx.unsqueeze(-1)).squeeze(-1)

        behavior_prob = torch.where(
            actions_1d == greedy_idx,
            (1.0 - self.eps) + self.eps * greedy_prob,
            self.eps * action_prob,
        )
        log_prob = torch.log(behavior_prob + 1e-8)
        return log_prob if probs.dim() > 1 else log_prob.squeeze(0)

    def get_new_log_prob_and_entropy(self, actor, state, action):
        # режим обучения: включаем dropout
        actor.train()
        if not isinstance(state, torch.Tensor):
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        else:
            state_t = state.to(dtype=torch.float32, device=self.device)

        logits = actor(state_t)

        dist = Categorical(logits=logits)
        probs = dist.probs
        action_t = torch.as_tensor(action, dtype=torch.int64, device=self.device)
        log_prob = self._behavior_log_prob(probs, action_t)
        entropy = dist.entropy()
        return log_prob, entropy

    def compute_losses_and_grads(self, actor, critic, states, actions, returns, advantages, old_log_probs,
                                 action_masks=None):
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

        # В rollout мы считаем logits в eval() без dropout; сохраняем тот же режим при обновлении,
        # чтобы old_log_probs и new_log_probs относились к одной политике.
        actor.eval()
        critic.eval()
        self.optimizer.zero_grad(set_to_none=True)

        logits = actor(states)
        if action_masks is not None:
            if isinstance(action_masks, torch.Tensor):
                mask_t = action_masks.to(dtype=torch.bool, device=self.device)
            else:
                masks_list = []
                # action_masks может быть массивом с None -> заполняем ones там, где маски нет
                flat_masks = np.asarray(action_masks, dtype=object)
                if flat_masks.ndim == 0:
                    flat_masks = flat_masks[None]
                for m in flat_masks:
                    if m is None:
                        masks_list.append(np.ones(logits.shape[-1], dtype=bool))
                    else:
                        masks_list.append(np.asarray(m, dtype=bool))
                mask_t = torch.as_tensor(np.stack(masks_list), dtype=torch.bool, device=self.device)
            if mask_t.dim() < logits.dim():
                mask_t = mask_t.unsqueeze(0)
            logits = logits.masked_fill(~mask_t, float('-inf'))
        dist = Categorical(logits=logits)
        probs = dist.probs
        new_lp = self._behavior_log_prob(probs, actions)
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

    def _apply_lr(self, lr_value: float):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr_value

    def _extract_episode_phi(self):
        """
        Берём последний phi, накопленный окружением за эпизод.
        Возвращает None, если метрика недоступна.
        """
        phi_history = getattr(self.env, "phi_history", None)
        if isinstance(phi_history, (list, tuple)) and len(phi_history) > 0:
            try:
                return float(phi_history[-1])
            except (TypeError, ValueError):
                try:
                    return float(np.asarray(phi_history).reshape(-1)[-1])
                except Exception:
                    return None
        return None

    def _target_phi(self):
        """
        Приоритет: явная greedy_phi_reference -> env._greedy_phi -> лучшая phi за обучение.
        """
        if self.greedy_phi_reference is not None:
            try:
                return float(self.greedy_phi_reference)
            except (TypeError, ValueError):
                return None
        env_greedy = getattr(self.env, "_greedy_phi", None)
        if env_greedy is not None:
            try:
                if isinstance(env_greedy, (list, tuple, np.ndarray)):
                    if len(env_greedy) == 0:
                        return None
                    return float(np.mean(env_greedy))
                return float(env_greedy)
            except Exception:
                return None
        return self.best_phi

    def _update_conservatism(self, episode_idx: int, episode_phi):
        """
        Замедляем обучение, когда вплотную подходим к greedy/best по phi:
        уменьшаем LR, PPO clip и вес энтропии.
        """
        if episode_phi is None:
            return
        if episode_idx < self.conservative_warmup_episodes:
            self._apply_lr(self._base_lr * self.aggressive_lr_multiplier)
            self.clip_param = self._base_clip_param
            self.entropy_loss_factor = self._base_entropy_loss_factor
            return

        if self.best_phi is None or episode_phi < self.best_phi:
            self.best_phi = episode_phi

        target_phi = self._target_phi()
        if target_phi is None:
            return

        denom = abs(target_phi) + 1e-8
        tolerance_window = denom * self.conservative_phi_tolerance
        proximity_raw = 1.0 - max(0.0, episode_phi - target_phi) / (tolerance_window + 1e-8)
        proximity = float(np.clip(proximity_raw, 0.0, 1.0))
        self._conservatism_level = (1.0 - self.conservatism_smoothing) * self._conservatism_level + \
                                   self.conservatism_smoothing * proximity

        lr_mult = self.aggressive_lr_multiplier - \
            (self.aggressive_lr_multiplier - self.conservative_lr_multiplier) * self._conservatism_level
        lr_mult = float(np.clip(lr_mult, self.min_lr_multiplier, self.aggressive_lr_multiplier))
        self._apply_lr(self._base_lr * lr_mult)

        self.clip_param = self._base_clip_param * (
            1.0 - (1.0 - self.conservative_clip_multiplier) * self._conservatism_level
        )
        self.entropy_loss_factor = self._base_entropy_loss_factor * (
            1.0 - (1.0 - self.conservative_entropy_multiplier) * self._conservatism_level
        )
        epochs_scaled = self.epochs * (1.0 - self.epoch_shrink_strength * self._conservatism_level)
        self._adaptive_epochs = max(1, int(round(epochs_scaled)))
        self.eps = max(self.epsilon_min, self._base_eps * (1.0 - 0.8 * self._conservatism_level))

        if self._conservatism_level >= self.freeze_conservatism_level:
            self._apply_lr(self._base_lr * self.min_lr_multiplier)
            self.clip_param = self._base_clip_param * self.conservative_clip_multiplier * 0.5
            self.entropy_loss_factor = self._base_entropy_loss_factor * self.conservative_entropy_multiplier * 0.5
            self._adaptive_epochs = 1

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

            greedy_idx = torch.argmax(dist.probs)
            if random.uniform(0, 1) > self.eps:
                action = greedy_idx.to(torch.int64)
            else:
                action = dist.sample().to(torch.int64)

            log_prob = self._behavior_log_prob(dist.probs, action)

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
        hg_action_masks: list[Optional[np.ndarray]] = [None] * n_tasks
        hg_action_masks: list[Optional[np.ndarray]] = [None] * n_tasks
        hg_action_masks: list[Optional[np.ndarray]] = [None] * n_tasks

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
            hg_action_masks[horizon_number] = None  # нет маскировки для GNN-агента в этой ветке

            # choose node within domain
            d_action, d_log_prob, d_raw_probs, d_logits = self.act(self.domain_actors[domain_id], d_state)
            if d_log_prob is None:
                d_dist = Categorical(logits=d_logits)
                d_log_prob = d_dist.log_prob(d_action)

            d_value = self.run_critic(self.domain_critics[domain_id], d_state)
            node_action_numpy = d_action.detach().cpu().numpy()  # chosen node index
            hg_state, task, d_reward = self.env.step_domain(
                domain_id, node_action_numpy, task, last=(horizon_number == n_tasks - 1)
            )

            # save data about this action in domain graph
            states, actions, rewards, log_probs, values, probabilities, used_flags, masks = domain_history[domain_id]
            probabilities.append(d_raw_probs)
            states[horizon_number] = d_state
            actions[horizon_number] = d_action.detach().cpu().numpy()
            rewards[horizon_number] = d_reward
            hg_rewards[horizon_number] = d_reward  # TODO different reward for domain action? unknown what it should be
            log_probs[horizon_number] = d_log_prob.detach().cpu().numpy()
            values[horizon_number] = d_value.detach().cpu().numpy()[0]
            used_flags[horizon_number] = True
            masks[horizon_number] = None

            horizon_number += 1

        value = self.run_critic(self.hg_critic, hg_state)
        last_value = value.detach().cpu().numpy()[0]

        for domain_id, history in domain_history.items():
            d_state = self.env.get_domain_state(domain_id)
            d_last_value = self.run_critic(self.domain_critics[domain_id], d_state)
            _, _, _, _, d_values, _, _, _ = history
            d_values[-1] = d_last_value.detach().cpu().numpy()[0]

        # self.tracker.add_value('actions', hg_actions)
        # self.tracker.add_value('rewards', hg_rewards)
        # self.tracker.add_value('probabilities', hg_probabilities)
        return hg_states, hg_domain_ids, hg_actions, hg_rewards, hg_log_probs, hg_values, last_value, domain_history, \
            hg_action_masks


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

        used_flags = np.zeros(n_tasks, dtype=bool)
        action_masks: list[Optional[np.ndarray]] = [None] * n_tasks

        return states, actions, rewards, log_probs, values, probabilities, used_flags, action_masks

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
        valid_mask = torch.ones_like(logits_work, dtype=torch.bool, device=self.device)

        n = int(logits_work.shape[0])
        for try_num in range(n):
            idx = int(new_action.item()) if isinstance(new_action, torch.Tensor) else int(new_action)
            if self.env.check_domain_candidate_constraints(task, idx, chosen_nodes):
                break
            elif try_num < n - 1:
                logits_work[idx] = float('-inf')
                valid_mask[idx] = False
                new_action, new_log_prob = self.choose_action(logits_work)
            else:
                break
        return new_action, new_log_prob, valid_mask.detach()

    def _check_node_candidates(self, task, action, log_prob, logits_t, domain_id):
        """
        logits_t: torch.Tensor на self.device, форма [n_nodes_in_domain]
        Возвращает: (new_action, new_log_prob, max_frac, avail_bw, valid_mask)
        """
        logits_work = logits_t.detach().clone()

        new_action = action
        new_log_prob = log_prob
        max_frac = None
        avail_bw = None

        n = int(logits_work.shape[0])
        valid_mask = torch.ones_like(logits_work, dtype=torch.bool, device=self.device)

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
                    valid_mask[idx] = False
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
                    valid_mask[idx] = False
                    new_action, new_log_prob = self.choose_action(logits_work)
                else:
                    if max_frac is None:
                        max_frac = 0.
                    break

        return new_action, new_log_prob, max_frac, avail_bw, valid_mask.detach()

    def run_episode(self):
        self.env.reset()
        n_tasks = len(self.env.current_tasks)  # количество горизонтов в эпизоде
        task = self.env.get_next_task()

        hg_states = np.zeros((n_tasks, self.hg_actor.input_size), dtype=np.float32)
        hg_domain_ids = np.zeros(n_tasks, dtype=np.float32)
        hg_actions = np.zeros(n_tasks, dtype=np.float32)
        hg_rewards = np.zeros(n_tasks, dtype=np.float32)
        hg_log_probs = np.zeros(n_tasks, dtype=np.float32)
        hg_values = np.zeros(n_tasks + 1, dtype=np.float32)
        hg_probabilities = []
        hg_action_masks: list[Optional[np.ndarray]] = [None] * n_tasks

        domain_history = {
            domain_id: self.prepare_domain_history(n_tasks, domain_id)
            for domain_id in self.env.domain_ids
        }

        horizon_number = 0
        while task:
            # Клонируем задачу и сдвигаем start_time/ max_response на время принятия решения
            task = copy.deepcopy(task)
            task.start_time += decision_time
            task.max_response -= decision_time

            # Каждый домен предлагает узел-кандидат
            chosen_nodes = {}
            max_fractions = {}
            available_bandwidths = {}
            domain_candidates = {}

            for domain_id in self.env.domain_ids:
                d_state = self.env.get_domain_state(task, domain_id)
                LOG.debug(f"STATE (domain)    : {list(d_state)}")
                d_value = self.run_critic(self.domain_critics[domain_id], d_state)
                d_action, d_log_prob, d_raw_probs, d_logits = self.act(self.domain_actors[domain_id], d_state)

                # Проверка ограничений узлов внутри домена
                d_action, d_log_prob, max_frac, avail_bw, valid_mask = self._check_node_candidates(
                    task,
                    d_action,
                    d_log_prob,
                    d_logits,  # ← передаём тензор на self.device
                    domain_id
                )
                max_fractions[domain_id] = max_frac
                available_bandwidths[domain_id] = avail_bw
                chosen_nodes[domain_id] = d_action.detach().cpu().numpy()  # индекс выбранного узла

                domain_candidates[domain_id] = (d_state, d_action, d_log_prob, d_value, d_raw_probs, valid_mask)

                # Записываем траекторию для домена (reward позже скорректируем)
                states, actions_arr, rewards_arr, log_probs_arr, values_arr, probabilities, used_flags, masks = \
                    domain_history[domain_id]
                probabilities.append(d_raw_probs)
                states[horizon_number] = d_state
                actions_arr[horizon_number] = d_action.detach().cpu().numpy()
                log_probs_arr[horizon_number] = float(d_log_prob.detach().cpu().numpy())
                values_arr[horizon_number] = d_value.detach().cpu().numpy()[0]
                masks[horizon_number] = valid_mask.detach().cpu().numpy()

            # Формируем состояние гиперграфа (агрегированное по доменам)
            hg_state = self.env.get_hg_state(task, chosen_nodes, max_fractions)
            LOG.debug(f"STATE (hypergraph): {list(d_state)}")  # оставлено без изменений

            # Выбор домена-кандидата гиперграфовым актором
            action, log_prob, raw_probs, logits = self.act(self.hg_actor, hg_state)
            value = self.run_critic(self.hg_critic, hg_state)

            if not task.splittable:
                if self.hg_use_greedy:
                    # жёстко выбираем домен по жадной эвристике окружения
                    action = torch.as_tensor(
                        self.env.choose_domain_candidate_greedy(chosen_nodes),
                        dtype=torch.int64
                    )
                    valid_hg_mask = torch.ones_like(logits, dtype=torch.bool, device=self.device)
                else:
                    # штрафуем запрещённые домены (меняем logits), если нарушают ограничения
                    valid_hg_mask = torch.ones_like(logits, dtype=torch.bool, device=self.device)
                    action, log_prob, valid_hg_mask = self._check_domain_candidates(
                        task,
                        action,
                        log_prob,
                        logits,  # ← тензор на self.device
                        chosen_nodes
                    )
                reward, task = self.env.step(
                    action.detach().cpu().numpy(),
                    chosen_nodes,
                    task,
                    last=(horizon_number == n_tasks - 1)
                )

                # Фиксируем историю только для выбранного домена
                action_idx = int(action.detach().cpu().numpy())
                if self.env.state_mode == 'sequence':
                    domain_id_selected = self.env._resource_manager.domain_sequence[action_idx]
                else:
                    domain_id_selected = self.env._resource_manager.domain_sequence[
                        self.env.hg_state_to_sequence[action_idx]
                    ]
                _, _, _, _, _, _ = domain_candidates[domain_id_selected]
                _, _, rewards_arr, _, _, _, used_flags, _ = domain_history[domain_id_selected]
                rewards_arr[horizon_number] = reward
                used_flags[horizon_number] = True
            else:
                valid_hg_mask = torch.ones_like(logits, dtype=torch.bool, device=self.device)
                # Задача разбиваемая: берём распределение весов по доменам
                raw_probs_numpy = np.array(
                    [float(x.detach().cpu().numpy()) for x in raw_probs]
                )
                actions_to_split = list(range(len(logits)))
                fractions = self.env.weights_to_fractions(raw_probs_numpy, max_fractions)
                LOG.debug(f"max fractions for task {task.task_id}: {max_fractions}")
                reward, task = self.env.step_split(
                    actions_to_split,
                    chosen_nodes,
                    task,
                    fractions,
                    available_bandwidths=available_bandwidths,
                    last=(horizon_number == n_tasks - 1)
                )

                # Фиксируем историю только для доменов, которые реально получили долю задачи
                for domain_id in self.env.domain_ids:
                    domain_idx = self.env.get_domain_idx(domain_id)
                    fraction = fractions[domain_idx]
                    if fraction <= 0:
                        continue
                    _, _, _, _, _ = domain_candidates[domain_id]
                    _, _, rewards_arr, _, _, _, used_flags = \
                        domain_history[domain_id]
                    rewards_arr[horizon_number] = reward * fraction
                    used_flags[horizon_number] = True

            # Логируем шаг гиперграфа
            hg_probabilities.append(raw_probs)
            hg_states[horizon_number] = hg_state
            hg_actions[horizon_number] = action
            hg_log_probs[horizon_number] = log_prob
            hg_values[horizon_number] = value.detach().cpu().numpy()[0]
            hg_action_masks[horizon_number] = valid_hg_mask.detach().cpu().numpy() \
                if valid_hg_mask is not None else None

            hg_rewards[horizon_number] = reward

            horizon_number += 1

        # Финальное value для гиперграфа: эпизод терминален, используем bootstrap 0
        last_value = 0.0

        # Финальные values по доменам: терминал -> 0
        for domain_id, history in domain_history.items():
            _, _, _, _, d_values, _, _, _ = history
            d_values[-1] = 0.0

        # self.tracker.add_value('actions', hg_actions)
        return (
            hg_states,
            hg_domain_ids,
            hg_actions,
            hg_rewards,
            hg_log_probs,
            hg_values,
            last_value,
            domain_history,
            hg_action_masks
        )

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

            greedy_idx = torch.argmax(dist.probs)
            if random.uniform(0, 1) > self.eps:
                action = greedy_idx.to(torch.int64)
            else:
                action = dist.sample().to(torch.int64)

            log_prob = self._behavior_log_prob(dist.probs, action)

        return action, log_prob, probabilities, logits

    def choose_action(self, logits_in):
        if isinstance(logits_in, torch.Tensor):
            logits = logits_in.to(device=self.device, dtype=torch.float32)
        else:
            logits = torch.as_tensor(logits_in, dtype=torch.float32, device=self.device)

        logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)
        dist = Categorical(logits=logits)

        greedy_idx = torch.argmax(dist.probs)
        if random.uniform(0, 1) > self.eps:
            action = greedy_idx.to(torch.int64)
        else:
            action = dist.sample().to(torch.int64)

        return action, self._behavior_log_prob(dist.probs, action)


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

        used_flags = np.zeros(n_tasks, dtype=bool)
        action_masks: list[Optional[np.ndarray]] = [None] * n_tasks

        return states, actions, rewards, log_probs, values, probabilities, used_flags, action_masks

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
        hg_action_masks: list[Optional[np.ndarray]] = [None] * n_tasks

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
            domain_candidates = {}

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

                forced_node_idx = None
                max_fractions[domain_id] = 1.
                if (not task.splittable) and (domain_id == forced_domain_id):
                    forced_node_idx = self.env.get_node_idx_in_domain(forced_node, domain_id)
                elif task.splittable and (domain_id in forced_chosen_nodes):
                    forced_node_idx = self.env.get_node_idx_in_domain(forced_chosen_nodes[domain_id], domain_id)

                valid_mask = torch.ones_like(d_logits, dtype=torch.bool, device=self.device)
                if forced_node_idx is not None:
                    # Маскирование logits: оставляем только разрешённый узел
                    mask = torch.zeros_like(d_logits, dtype=torch.bool, device=self.device)
                    mask[forced_node_idx] = True
                    masked_logits = d_logits.masked_fill(~mask, float('-inf'))
                    d_action, d_log_prob = self.choose_action(masked_logits)
                    valid_mask = mask.detach().clone()

                    d_action_numpy = d_action.detach().cpu().numpy()
                    if task.splittable:
                        _, _, max_frac, avail_bw, _ = self.env.check_node_candidate_constraints(
                            task, d_action_numpy, domain_id
                        )
                        max_fractions[domain_id] = max_frac
                        available_bandwidths[domain_id] = avail_bw

                chosen_nodes[domain_id] = d_action_numpy

                domain_candidates[domain_id] = (d_state, d_action, d_log_prob, d_value, d_raw_probs, valid_mask)
                # Сохраняем кандидатное действие (reward выставим после выбора доменов)
                states, actions_arr, rewards_arr, log_probs_arr, values_arr, probabilities, used_flags, masks = \
                    domain_history[domain_id]
                probabilities.append(d_raw_probs)
                states[horizon_number] = d_state
                actions_arr[horizon_number] = d_action.detach().cpu().numpy()
                log_probs_arr[horizon_number] = float(d_log_prob.detach().cpu().numpy())
                values_arr[horizon_number] = d_value.detach().cpu().numpy()[0]
                rewards_arr[horizon_number] = 0.0
                used_flags[horizon_number] = False
                masks[horizon_number] = valid_mask.detach().cpu().numpy()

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
                valid_hg_mask = mask.detach().clone()
            elif task.splittable and forced_chosen_nodes:
                mask = torch.zeros_like(logits, dtype=torch.bool, device=self.device)
                for dom_id in forced_chosen_nodes.keys():
                    mask[self.env.get_domain_idx(dom_id)] = True
                masked_logits = logits.masked_fill(~mask, float('-inf'))
                action, log_prob = self.choose_action(masked_logits)
                valid_hg_mask = mask.detach().clone()
            else:
                # нет принудительных ограничений — используем исходные logits
                action, log_prob, _, _ = self.act(self.hg_actor, hg_state)
                valid_hg_mask = torch.ones_like(logits, dtype=torch.bool, device=self.device)

            value = self.run_critic(self.hg_critic, hg_state)
            action_numpy = action.detach().cpu().numpy()  # chosen candidate index

            if not task.splittable:
                reward, task = self.env.step(
                    action_numpy,
                    chosen_nodes,
                    task,
                    last=(horizon_number == n_tasks - 1)
                )

                action_idx = int(action_numpy)
                if self.env.state_mode == 'sequence':
                    domain_id_selected = self.env._resource_manager.domain_sequence[action_idx]
                else:
                    domain_id_selected = self.env._resource_manager.domain_sequence[
                        self.env.hg_state_to_sequence[action_idx]
                    ]
                _, _, _, _, _, _ = domain_candidates[domain_id_selected]
                _, _, rewards_arr, _, _, _, used_flags, _ = \
                    domain_history[domain_id_selected]
                rewards_arr[horizon_number] = reward
                used_flags[horizon_number] = True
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

                for domain_id in self.env.domain_ids:
                    domain_idx = self.env.get_domain_idx(domain_id)
                    fraction = fractions[domain_idx]
                    if fraction <= 0:
                        continue
                    d_state, d_action, d_log_prob, d_value, d_raw_probs, valid_mask = domain_candidates[domain_id]
                    states, actions_arr, rewards_arr, log_probs_arr, values_arr, probabilities, used_flags, masks = \
                        domain_history[domain_id]
                    probabilities.append(d_raw_probs)
                    states[horizon_number] = d_state
                    actions_arr[horizon_number] = d_action.detach().cpu().numpy()
                    log_probs_arr[horizon_number] = float(d_log_prob.detach().cpu().numpy())
                    values_arr[horizon_number] = d_value.detach().cpu().numpy()[0]
                    rewards_arr[horizon_number] = reward * fraction
                    used_flags[horizon_number] = True
                    masks[horizon_number] = valid_mask.detach().cpu().numpy()

            # save data about this action in hyper graph
            hg_probabilities.append(raw_probs)
            hg_states[horizon_number] = hg_state
            hg_actions[horizon_number] = action
            hg_log_probs[horizon_number] = log_prob
            hg_values[horizon_number] = value.detach().cpu().numpy()[0]
            hg_action_masks[horizon_number] = valid_hg_mask.detach().cpu().numpy() \
                if valid_hg_mask is not None else None
            hg_rewards[horizon_number] = reward  # TODO different reward for domain action? unknown what it should be

            horizon_number += 1

        value = self.run_critic(self.hg_critic, hg_states[-1])
        last_value = 0.0

        for domain_id, history in domain_history.items():
            _, _, _, _, d_values, _, _, _ = history
            d_values[-1] = 0.0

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
            domain_history,
            hg_action_masks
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

            greedy_idx = torch.argmax(dist.probs)
            if random.uniform(0, 1) > self.eps:
                action = greedy_idx.to(torch.int64)
            else:
                action = dist.sample().to(torch.int64)

            log_prob = self._behavior_log_prob(dist.probs, action)

        return action, log_prob, probabilities, logits

    def choose_action(self, logits_in):
        if isinstance(logits_in, torch.Tensor):
            logits = logits_in.to(device=self.device, dtype=torch.float32)
        else:
            logits = torch.as_tensor(logits_in, dtype=torch.float32, device=self.device)

        logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)
        dist = Categorical(logits=logits)

        greedy_idx = torch.argmax(dist.probs)
        if random.uniform(0, 1) > self.eps:
            action = greedy_idx.to(torch.int64)
        else:
            action = dist.sample().to(torch.int64)

        return action, self._behavior_log_prob(dist.probs, action)
