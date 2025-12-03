import csv
import os
import random
import gin
import numpy as np
import torch
from torch.distributions import Categorical
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
from torch import amp

from torch import profiler as tprof
from torch.profiler import ProfilerActivity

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
                 entropy_loss_factor=0.001,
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
                 use_amp=None,
                 use_profiler: bool = False,  # ← добавлено
                 profiler_logdir: str = "./tb_logs/ppo_agent"  # ← добавлено
                 ):

        self.env = env
        self.clip_param = clip_param

        self.actor = None
        self.message_iterations = message_iterations
        self._get_actor_critic_functions()

        self.device = self._select_device(device_preference)

        self.actor.to(self.device)
        self.critic.to(self.device)

        # AMP: включаем по умолчанию на CUDA, можно переопределить
        if use_amp is None:
            self.use_amp = self.device.type == "cuda"
        else:
            self.use_amp = bool(use_amp) and (self.device.type == "cuda")
        self.scaler = amp.GradScaler('cuda', enabled=self.use_amp) if self.device.type == "cuda" else None

        # Оптимизатор: замена keras.optimizers.Adam -> torch.optim.Adam
        if optimizer is None:
            self.optimizer = optim.Adam(
                list(self.actor.parameters()) + list(self.critic.parameters()),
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
        self.batch_size = batch_size
        self.eval_period = eval_period
        self.base_dir = base_dir
        self.checkpoint_dir = checkpoint_dir
        self.save_checkpoints = save_checkpoints
        self.reload_model = False
        self.eps = greedy_eplison
        self.plot_period = plot_period
        self.tracker = HistoryTracker()
        self.set_experiment_identifier(False)

        # Профайлер
        self.use_profiler = bool(use_profiler)
        self.profiler_logdir = profiler_logdir

    def set_checkpoint_dir(self, checkpoint_dir):
        self.checkpoint_dir = checkpoint_dir

    def _mps_is_available(self) -> bool:
        return hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

    def _select_device(self, preference: str) -> torch.device:
        pref = (preference or "auto").lower()
        if pref == "cuda":
            if torch.cuda.is_available():
                return torch.device("cuda")
            LOG.warning("CUDA requested but not available; falling back to automatic selection.")
        elif pref == "mps":
            if self._mps_is_available():
                return torch.device("mps")
            LOG.warning("MPS requested but not available; falling back to automatic selection.")
        elif pref == "cpu":
            return torch.device("cpu")

        if torch.cuda.is_available():
            return torch.device("cuda")
        if self._mps_is_available():
            return torch.device("mps")
        return torch.device("cpu")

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
            with tprof.record_function("POLICY/act"):
                action, log_prob, raw_probs, logits = self.act(state)

            with tprof.record_function("CRITIC/value"):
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
                with tprof.record_function("ENV/rollout_step"):
                    next_state, task, reward = self.env.step(action_numpy, task, last=(horizon_number == n_tasks - 1))
            else:
                actions_to_split = list(range(len(logits)))
                # assert(abs(sum(raw_probs) - 1.) <= 1e-5)
                raw_probs_numpy = np.array([float(x.detach().cpu().numpy()) for x in raw_probs])
                fractions = self.env.weights_to_fractions(raw_probs_numpy, max_fractions)
                LOG.debug(f"max fractions for task {task.task_id}: {max_fractions}")
                with tprof.record_function("ENV/rollout_step"):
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
        # подготовка профайлера (включаем только при self.use_profiler)
        prof = None
        if self.use_profiler:
            prof = tprof.profile(
                schedule=tprof.schedule(wait=1, warmup=1, active=3, repeat=1),
                activities=([ProfilerActivity.CPU, ProfilerActivity.CUDA]
                            if self.device == 'cuda' else [ProfilerActivity.CPU]),
                on_trace_ready=tprof.tensorboard_trace_handler(self.profiler_logdir),
                record_shapes=True,
                profile_memory=True,
                with_stack=True
            )
            prof.__enter__()

        try:
            for _ in range(self.epochs):
                np.random.shuffle(inds)
                for start in range(0, n_horizons, self.batch_size):
                    end = start + self.batch_size
                    minibatch_ind = inds[start:end]

                    states_batch = self._batch_to_device(states[minibatch_ind], torch.float32)
                    actions_batch = self._batch_to_device(actions[minibatch_ind], torch.int64)
                    returns_batch = self._batch_to_device(returns[minibatch_ind], torch.float32)
                    advantages_batch = self._batch_to_device(advantages[minibatch_ind], torch.float32)
                    old_logp_batch = self._batch_to_device(log_probs[minibatch_ind], torch.float32)

                    with tprof.record_function("PPO/compute_losses_and_grads"):
                        actor_loss, critic_loss, loss, grads = self.compute_losses_and_grads(
                            states_batch, actions_batch, returns_batch, advantages_batch, old_logp_batch
                        )
                    with tprof.record_function("PPO/apply_grads"):
                        self.apply_grads(grads)

                    actor_losses.append(actor_loss.detach().cpu().numpy())
                    critic_losses.append(critic_loss.detach().cpu().numpy())
                    losses.append(loss.detach().cpu().numpy())

                    if prof is not None:
                        prof.step()
        finally:
            if prof is not None:
                prof.__exit__(None, None, None)

        return actor_losses, critic_losses, losses

    def train_and_evaluate(self):
        for training_episode in range(self.eval_period):
            LOG.info(f"Episode {training_episode} ...")
            states, actions, rewards, log_probs, values, last_value = self.run_episode()

            returns, advantages = self.gae_estimation(rewards, values, last_value)
            self.run_update(states, actions, returns, advantages, log_probs)

            if training_episode == self.eval_period - 1:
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

    def get_new_log_prob_and_entropy(self, state, action):
        # Режим обучения: включаем dropout и т.д.
        self.actor.train()
        if not isinstance(state, torch.Tensor):
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        else:
            state_t = state.to(dtype=torch.float32, device=self.device)

        logits = self.actor(state_t)

        dist = Categorical(logits=logits)
        action_t = torch.as_tensor(action, dtype=torch.int64, device=self.device)
        log_prob = dist.log_prob(action_t)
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

        self.actor.train()
        self.critic.train()
        self.optimizer.zero_grad(set_to_none=True)

        with amp.autocast('cuda', dtype=torch.float16, enabled=self.use_amp):
            with tprof.record_function("POLICY/forward_actor"):
                logits = self.actor(states)
            with tprof.record_function("CRITIC/forward_critic"):
                values = self.critic(states)

            with tprof.record_function("PPO/loss_build"):
                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(actions)
                entropy = dist.entropy()

                critic_loss = torch.mean((returns - values) ** 2)
                entropy_loss = torch.mean(entropy)
                actor_loss = self.compute_actor_loss(new_lp, old_log_probs, advantages)

                loss = actor_loss - self.entropy_loss_factor * entropy_loss + self.critic_loss_factor * critic_loss

        if self.use_amp:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        # Примечание: клиппинг и step выполняются в apply_grads (ниже), где при AMP делаем unscale_ перед clip.
        grads = [p.grad for p in self.actor.parameters()] + [p.grad for p in self.critic.parameters()]
        return actor_loss, critic_loss, loss, grads

    def apply_grads(self, grads):
        params = list(self.actor.parameters()) + list(self.critic.parameters())
        if self.use_amp:
            # сначала снимаем масштаб, затем клиппинг и шаг
            self.scaler.unscale_(self.optimizer)
            if self.max_grad_norm is not None:
                clip_grad_norm_(params, self.max_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            if self.max_grad_norm is not None:
                clip_grad_norm_(params, self.max_grad_norm)
            self.optimizer.step()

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

            if random.uniform(0, 1) > self.eps:
                action = torch.argmax(logits).to(torch.int64)
            else:
                action = dist.sample().to(torch.int64)

            log_prob = dist.log_prob(action)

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

        if random.uniform(0, 1) > self.eps:
            action = torch.argmax(logits).to(torch.int64)
        else:
            action = dist.sample().to(torch.int64)

        log_prob = dist.log_prob(action)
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
