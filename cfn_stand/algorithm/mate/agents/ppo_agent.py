import csv
import os
import random
import gin
import numpy as np
import torch
from torch.distributions import Categorical
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_


from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.algorithm.mate.environment.environment import Environment
from cfn_stand.algorithm.mate.lib.actor import Actor
from cfn_stand.algorithm.mate.lib.critic import Critic
from cfn_stand.history import HistoryTracker

from logging import getLogger

LOG = getLogger(__name__)


@gin.configurable
class PPOAgent(object):
    """An implementation of a GNN-based PPO Agent (PyTorch port)."""

    def __init__(self,
                 env: Environment,
                 message_iterations,
                 plot_period=1000,
                 clip_param=0.25,
                 critic_loss_factor=0.5,
                 entropy_loss_factor=0.0005,
                 normalize_advantages=True,
                 max_grad_norm=1.0,
                 gamma=0.99,
                 gae_lambda=0.95,
                 batch_size=256,  # было 25
                 epochs=3,
                 eval_period=150,
                 optimizer=None,
                 base_dir='logs',
                 checkpoint_dir='checkpoints',
                 save_checkpoints=True,
                 greedy_eplison=1,
                 device_preference='cpu',
                 # adaptive slowdown near greedy/best phi
                 conservative_warmup_episodes=5,
                 conservative_phi_tolerance=0.05,
                 aggressive_lr_multiplier=1.2,
                 conservative_lr_multiplier=0.35,
                 conservative_clip_multiplier=0.5,
                 conservative_entropy_multiplier=0.7,
                 conservatism_smoothing=0.2,
                 greedy_phi_reference=None,
                 min_lr_multiplier=0.05,
                 freeze_conservatism_level=0.6,
                 min_eps=0.02,
                 epoch_shrink_strength=0.6,
                 ):

        self.env = env
        self.clip_param = clip_param
        self.actor = None
        self.message_iterations = message_iterations
        self._get_actor_critic_functions()

        # 1. Выбираем устройство для обучения
        self.train_device = self._select_device(device_preference)
        LOG.info(f"PPOAgent training device: {self.train_device}")

        # 2. Инициализируем текущее как CPU
        self.device = torch.device('cpu')

        # 3. Переносим модели
        self._move_models_to(self.train_device)

        # Оптимизатор: замена keras.optimizers.Adam -> torch.optim.Adam
        if optimizer is None:
            self.optimizer = optim.Adam(
                list(self.actor.parameters()) + list(self.critic.parameters()),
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
        self.batch_size = batch_size
        self.eval_period = eval_period
        self.base_dir = base_dir
        self.checkpoint_dir = checkpoint_dir
        self.save_checkpoints = save_checkpoints
        self.reload_model = False
        self.eps = greedy_eplison
        self.plot_period = plot_period
        self.tracker = HistoryTracker()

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
        self._base_eps = greedy_eplison
        self.best_phi = None
        self._conservatism_level = 0.0
        self._adaptive_epochs = self.epochs

        self.set_experiment_identifier(False)

    def _mps_is_available(self):
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    def _select_device(self, preference):
        """Выбирает и возвращает torch.device для обучения."""
        pref = (preference or 'auto').lower()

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

        if torch.cuda.is_available():
            return torch.device("cuda")
        if self._mps_is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _move_models_to(self, target_device_input):
        target_device = torch.device(target_device_input)
        self.device = target_device

        if self.actor:
            self.actor.to(target_device)
        if self.critic:
            self.critic.to(target_device)

        # Перенос состояния оптимизатора, если он уже создан
        if hasattr(self, 'optimizer') and self.optimizer:
            for state in self.optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(target_device)


    def set_checkpoint_dir(self, checkpoint_dir):
        self.checkpoint_dir = checkpoint_dir

    def _get_actor_critic_functions(self):
        # LOG.debug(f"======links dicts: {self.env.node_labels}, {self.env.node_indices}, "
        #           f"{self.env.G.nodes()['graph_data']['incoming_nodes']}, "
        #           f"{self.env.G.nodes()['graph_data']['outcoming_nodes']}")
        self.actor = Actor(self.env.G, num_actions=1, num_features=self.env.num_features,
                           message_iterations=self.message_iterations)
        self.actor.build()
        self.critic = Critic(self.env.G, num_features=self.env.num_features,
                             message_iterations=self.message_iterations)
        self.critic.build()

    def gae_estimation(self, rewards, values, last_value):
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

    def run_episode(self):
        self.env.reset()
        n_tasks = len(self.env.current_tasks)  # number of horizons in this episode
        state, task = self.env.get_state()
        states = np.zeros((n_tasks, self.env.n_nodes *
                           self.actor.num_features), dtype=np.float32)
        actions = np.zeros(n_tasks, dtype=np.float32)
        rewards = np.zeros(n_tasks, dtype=np.float32)
        log_probs = np.zeros(n_tasks, dtype=np.float32)
        values = np.zeros(n_tasks, dtype=np.float32)
        action_labels = []
        probabilities = []

        # for i, task in enumerate(current_tasks):
        horizon_number = 0
        while task:
            print()
            LOG.debug(f"state: {self.env.num_features}, {self.env.n_nodes}, {state.shape}, {state}")
            action, log_prob, raw_probs, logits = self.act(state)
            value = self.run_critic(state)

            if self.env.constraints == 'zero_prob':
                max_fractions = []
                if not task.splittable:
                    # формируем булеву маску допустимых действий на CPU, переносим на GPU ОДИН раз
                    allow = []
                    for a2 in range(len(logits)):
                        ok, _, _max_frac = self.env.check_constraints(a2, task, last=(horizon_number == n_tasks - 1))
                        allow.append(bool(ok))
                    mask = torch.as_tensor(allow, dtype=torch.bool, device=self.device)
                    masked_logits = logits.masked_fill(~mask, float('-inf'))
                    action, log_prob, raw_probs, logits = self.choose_action(masked_logits)
                else:
                    # для разбиения — только собираем max_fractions, маску не применяем
                    for a2 in range(len(logits)):
                        _, _, max_fraction = self.env.check_constraints(a2, task, last=(horizon_number == n_tasks - 1))
                        max_fractions.append(max_fraction)
            else:
                max_fractions = np.ones(len(logits))

            action_numpy = action.detach().cpu().numpy()  # chosen node idx
            if action_numpy >= len(logits):
                # can't deploy task on any node, but we'll still choose one (TODO different approach)
                action_numpy = random.randint(0, len(logits) - 1)
                action = torch.as_tensor(action_numpy)

            # НЕ перезатираем log_prob вероятностью!
            # log_prob = raw_probs[action_numpy]
            LOG.debug(f"logits {logits.detach().cpu().numpy()}, action {action_numpy}")
            LOG.debug(f"raw_probs {[float(x.detach().cpu().numpy()) for x in raw_probs]}")
            action_node = self.env.node_labels[action_numpy]
            if not task.splittable:
                next_state, task, reward = self.env.step(action_numpy, task, last=(horizon_number == n_tasks - 1))
            else:
                actions_to_split = list(range(len(logits)))
                # assert(abs(sum(raw_probs) - 1.) <= 1e-5)
                raw_probs_numpy = np.array([float(x.detach().cpu().numpy()) for x in raw_probs])
                fractions = self.env.weights_to_fractions(raw_probs_numpy, max_fractions)
                LOG.debug(f"max fractions for task {task.task_id}: {max_fractions}")
                next_state, task, reward = self.env.step_split(
                    actions_to_split,
                    task,
                    fractions,
                    last=(horizon_number == n_tasks - 1)
                )
            probabilities.append(raw_probs)
            action_labels.append(action_node)
            states[horizon_number] = state
            actions[horizon_number] = action
            rewards[horizon_number] = reward
            # log_probs[horizon_number] = log_prob
            # log_prob уже является torch.Tensor (log-вероятность выбранного действия)
            log_probs[horizon_number] = float(log_prob.detach().cpu().numpy())
            values[horizon_number] = value.detach().cpu().numpy()[0]
            state = next_state
            horizon_number += 1
        value = self.run_critic(state)
        last_value = value.detach().cpu().numpy()[0]
        self.tracker.add_value('actions', actions)
        self.tracker.add_value('action_labels', action_labels)
        self.tracker.add_value('rewards', rewards)
        self.tracker.add_value('probabilities', probabilities)
        return states, actions, rewards, log_probs, values, last_value

    def run_update(self, states, actions, returns, advantages, log_probs):
        actor_losses, critic_losses, losses = [], [], []
        n_horizons = len(states)
        inds = np.arange(n_horizons)
        for _ in range(self._adaptive_epochs):
            np.random.shuffle(inds)
            for start in range(0, n_horizons, self.batch_size):
                end = start + self.batch_size
                minibatch_ind = inds[start:end]

                states_batch = self._batch_to_device(states[minibatch_ind], torch.float32)
                actions_batch = self._batch_to_device(actions[minibatch_ind], torch.int64)
                returns_batch = self._batch_to_device(returns[minibatch_ind], torch.float32)
                advantages_batch = self._batch_to_device(advantages[minibatch_ind], torch.float32)
                old_logp_batch = self._batch_to_device(log_probs[minibatch_ind], torch.float32)

                actor_loss, critic_loss, loss, grads = self.compute_losses_and_grads(
                    states_batch, actions_batch, returns_batch, advantages_batch, old_logp_batch
                )
                self.apply_grads(grads)

                actor_losses.append(actor_loss.detach().cpu().numpy())
                critic_losses.append(critic_loss.detach().cpu().numpy())
                losses.append(loss.detach().cpu().numpy())

        return actor_losses, critic_losses, losses

    def train_and_evaluate(self):
        is_accelerator = self.train_device.type != 'cpu'

        for training_episode in range(self.eval_period):
            LOG.info(f"Episode {training_episode} ...")

            # 1. ROLLOUT -> CPU
            self._move_models_to('cpu')

            states, actions, rewards, log_probs, values, last_value = self.run_episode()

            # 2. UPDATE -> Accelerator (GPU/MPS)
            if is_accelerator:
                self._move_models_to(self.train_device)

            returns, advantages = self.gae_estimation(rewards, values, last_value)
            self.run_update(states, actions, returns, advantages, log_probs)

            episode_phi = self._extract_episode_phi()
            self._update_conservatism(training_episode, episode_phi)

            if training_episode == self.eval_period - 1:
                # Перед сохранением лучше убедиться, что мы на CPU, или Pytorch сам справится
                if self.save_checkpoints:
                    self.actor._set_inputs(states[0])
                    self.critic._set_inputs(states[0])
                    self.save_model(self.checkpoint_dir)
            PhiCalculator.end_episode()
            self.tracker.end_iteration()
            self.env.end_episode()

            if (training_episode + 1) % self.plot_period == 0:
                PhiCalculator.plot_result()
        return self.env.G

    def compute_actor_loss(self, new_log_probs, old_log_probs, advantages):
        ratio = torch.exp(new_log_probs - old_log_probs)
        pg_loss_1 = - advantages * ratio
        pg_loss_2 = - advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
        actor_loss = torch.mean(torch.maximum(pg_loss_1, pg_loss_2))
        return actor_loss

    def _behavior_log_prob(self, probs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        Вычисляет log π(a|s) для эпсилон-жадной политики:
        - с вероятностью (1 - eps) выбирается greedy действие,
        - с вероятностью eps выбирается сэмпл из Categorical(probs).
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

    def get_new_log_prob_and_entropy(self, state, action):
        # Режим обучения: включаем dropout и т.д.
        self.actor.train()
        if not isinstance(state, torch.Tensor):
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        else:
            state_t = state.to(dtype=torch.float32, device=self.device)

        logits = self.actor(state_t)

        dist = Categorical(logits=logits)
        probs = dist.probs
        action_t = torch.as_tensor(action, dtype=torch.int64, device=self.device)
        log_prob = self._behavior_log_prob(probs, action_t)
        entropy = dist.entropy()
        return log_prob, entropy

    def compute_losses_and_grads(self, states, actions, returns, advantages, old_log_probs):
        # Ожидаем ТЕНЗОРЫ на self.device; при необходимости — мягко приводим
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

        # В rollout логиты считаются в eval() без dropout; здесь делаем так же,
        # чтобы old_log_probs и new_log_probs соответствовали одной политике.
        self.actor.eval()
        self.critic.eval()
        self.optimizer.zero_grad(set_to_none=True)

        logits = self.actor(states)
        values = self.critic(states)

        dist = Categorical(logits=logits)
        probs = dist.probs
        new_lp = self._behavior_log_prob(probs, actions)
        entropy = dist.entropy()

        critic_loss = torch.mean((returns - values) ** 2)
        entropy_loss = torch.mean(entropy)
        actor_loss = self.compute_actor_loss(new_lp, old_log_probs, advantages)

        loss = actor_loss - self.entropy_loss_factor * entropy_loss + self.critic_loss_factor * critic_loss

        loss.backward()

        grads = [p.grad for p in self.actor.parameters()] + [p.grad for p in self.critic.parameters()]
        return actor_loss, critic_loss, loss, grads

    def apply_grads(self, grads):
        params = list(self.actor.parameters()) + list(self.critic.parameters())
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
        # уменьшаем количество эпох и epsilon, чтобы не расшатывать политику
        epochs_scaled = self.epochs * (1.0 - self.epoch_shrink_strength * self._conservatism_level)
        self._adaptive_epochs = max(1, int(round(epochs_scaled)))
        self.eps = max(self.min_eps, self._base_eps * (1.0 - 0.8 * self._conservatism_level))

        # Жёсткий «ступор» рядом с целью
        if self._conservatism_level >= self.freeze_conservatism_level:
            self._apply_lr(self._base_lr * self.min_lr_multiplier)
            self.clip_param = self._base_clip_param * self.conservative_clip_multiplier * 0.5
            self.entropy_loss_factor = self._base_entropy_loss_factor * self.conservative_entropy_multiplier * 0.5
            self._adaptive_epochs = 1

    def act(self, state):
        # inference mode: Dropout выключен
        self.actor.eval()
        with torch.no_grad():
            state_t = state if isinstance(state, torch.Tensor) else torch.as_tensor(state, dtype=torch.float32)
            state_t = state_t.to(device=self.device, dtype=torch.float32)  # <- перенос на self.device
            logits = self.actor(state_t)

            # безопасная санация чисел: NaN->-1e9, +/-inf->прижимаем к большим по модулю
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

    # TODO what to do if any action violates the constraints? e.g. all logits are zeros
    def choose_action(self, logits_in):
        # допускаем и torch.Tensor, и np.ndarray
        if isinstance(logits_in, torch.Tensor):
            logits = logits_in.to(device=self.device, dtype=torch.float32)
        else:
            logits = torch.as_tensor(logits_in, dtype=torch.float32, device=self.device)

        logits = torch.nan_to_num(logits, nan=-1e9, posinf=1e9, neginf=-1e9)

        dist = Categorical(logits=logits)
        # для логов/step_split удобнее список float
        probabilities = dist.probs.detach().cpu().tolist()

        greedy_idx = torch.argmax(dist.probs)
        if random.uniform(0, 1) > self.eps:
            action = greedy_idx.to(torch.int64)
        else:
            action = dist.sample().to(torch.int64)

        log_prob = self._behavior_log_prob(dist.probs, action)
        return action, log_prob, probabilities, logits

    def run_critic(self, state):
        self.critic.eval()
        with torch.no_grad():
            state_t = state if isinstance(state, torch.Tensor) else torch.as_tensor(state, dtype=torch.float32)
            state_t = state_t.to(device=self.device, dtype=torch.float32)
            return self.critic(state_t)

    def save_model(self, checkpoint_dir):
        torch.save(self.actor.state_dict(), checkpoint_dir + '/actor.pt')
        torch.save(self.critic.state_dict(), checkpoint_dir + '/critic.pt')

    def load_model(self, actor_model, critic_model):
        # В новой версии ожидаем state_dict (PyTorch)
        if isinstance(actor_model, dict):
            self.actor.load_state_dict(actor_model)
        if isinstance(critic_model, dict):
            self.critic.load_state_dict(critic_model)

    def load_saved_model(self, model_dir):
        self.actor.load_state_dict(torch.load(model_dir + '/actor.pt', map_location='cpu'))
        self.critic.load_state_dict(torch.load(model_dir + '/critic.pt', map_location='cpu'))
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
            state_size = 'size' + str(self.actor.node_state_size)
            iters = 'iters' + str(self.actor.message_iterations)
            aggregation = self.actor.aggregation
            nn_size = 'nnsize' + str(self.actor.final_hidden_layer_size)
            dropout = 'drop' + str(self.actor.dropout_rate)
            activation = self.actor.activation_fn
            base_reward = self.env.base_reward
            reward_computation = self.env.reward_computation
            function_folder = '-'.join((state_size, iters, aggregation, nn_size, dropout, activation,
                                        base_reward, reward_computation))

            self.experiment_identifier = os.path.join(agent_folder, function_folder)

        else:
            model_dir = self.model_dir

            traffic_profile = self.env.traffic_profile
            routing = self.env.routing
            eval_env_folder = ('-').join([traffic_profile, routing])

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
        Поддерживает torch.Tensor / np.ndarray / list. Для CUDA: pin_memory()+non_blocking.
        """
        if isinstance(x, torch.Tensor):
            # уже тензор
            if self.device == 'cuda':
                if x.device.type == 'cpu':
                    # CPU->CUDA с закреплением памяти и асинхронным копированием
                    return x.pin_memory().to(self.device, dtype=dtype, non_blocking=True)
                else:
                    # уже на CUDA
                    return x.to(self.device, dtype=dtype, non_blocking=True)
            else:
                # устройство CPU
                return x.to(self.device, dtype=dtype)
        else:
            # ndarray / list -> CPU tensor
            t = torch.as_tensor(x)
            if self.device == 'cuda':
                return t.pin_memory().to(self.device, dtype=dtype, non_blocking=True)
            else:
                return t.to(self.device, dtype=dtype)
