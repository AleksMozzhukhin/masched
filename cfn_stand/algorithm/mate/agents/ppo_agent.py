import copy
import csv
import os
import random
import gin.tf
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow import keras

from cfn_stand.phi_calculator import PhiCalculator
import cfn_stand.algorithm.mate.utils.tf_logs as tf_logs
from cfn_stand.algorithm.mate.environment.environment import Environment
from cfn_stand.algorithm.mate.lib.actor import Actor
from cfn_stand.algorithm.mate.lib.critic import Critic
from cfn_stand.config import MateActions
from cfn_stand.history import HistoryTracker


@gin.configurable
class PPOAgent(object):
    """An implementation of a GNN-based PPO Agent"""

    def __init__(self,
                 env: Environment,
                 action_config: MateActions,
                 message_iterations,
                 plot_period=1000,
                 clip_param=0.25,
                 critic_loss_factor=0.5,
                 entropy_loss_factor=0.001,
                 normalize_advantages=True,
                 max_grad_norm=1.0,
                 gamma=0.99,
                 gae_lambda=0.95,
                 episode_duration=30000,
                 batch_size=25,
                 epochs=3,
                 eval_period=150,
                 optimizer=tf.keras.optimizers.legacy.Adam(  # for tensorflow<2.11 remove legacy!
                     learning_rate=0.0003,
                     beta_1=0.9,
                     epsilon=0.00001),
                 base_dir='logs',
                 checkpoint_dir='checkpoints',
                 save_checkpoints=True,
                 greedy_eplison=1):

        self.env = env
        self.action_config = action_config
        self.clip_param = clip_param

        self.actor = None
        self.message_iterations = message_iterations
        self._get_actor_critic_functions()
        self.optimizer = optimizer
        self.critic_loss_factor = critic_loss_factor
        self.entropy_loss_factor = entropy_loss_factor
        self.normalize_advantages = normalize_advantages
        self.max_grad_norm = max_grad_norm

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.episode_duration = episode_duration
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

    def set_checkpoint_dir(self, checkpoint_dir):
        self.checkpoint_dir = checkpoint_dir

    def _get_actor_critic_functions(self):
        self.actions = {}
        self.num_actions = 0

        if self.action_config.deploy.action:
            self.actions[self.num_actions] = 'deploy'
            self.num_actions += 1


        print("======links dicts:", self.env.node_labels, self.env.node_indices, self.env.G.nodes()['graph_data']['incoming_nodes'], self.env.G.nodes()['graph_data']['outcoming_nodes'])
        self.actor = Actor(self.env.G, num_actions=self.num_actions, num_features=self.env.num_features,
                           message_iterations=self.message_iterations)
        self.actor.build()
        self.critic = Critic(self.env.G, num_features=self.env.num_features, message_iterations=self.message_iterations)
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
            print("state (in run_episode):", self.env.num_features, self.env.n_nodes, state.shape, state)
            action, log_prob, raw_probs, logits = self.act(state)
            # print("raw_probs", len(raw_probs), raw_probs)
            value = self.run_critic(state)

            if self.env.constraints == 'zero_prob':
                # set logits to -inf for actions which would violate the constraints,
                # then choose the actions according to new logits
                logits_numpy = logits.numpy()
                changed = False
                for action2 in range(len(logits)):
                    action_type = self.actions[action2 % self.num_actions]
                    act_val = action2 // self.num_actions # chosen node idx
                    test_penalty = self.env.check_constraints(action_type, act_val, task, last=(horizon_number == n_tasks - 1))
                    if test_penalty > 0:
                        changed = True
                        logits_numpy[action2] = float('-inf')
                if changed:
                    action, log_prob, raw_probs, logits = self.choose_action(logits_numpy)

            action_numpy = action.numpy()
            if action_numpy >= len(logits):
                # can't deploy task on any node, but we'll still choose one (TODO different approach)
                action_numpy = random.randint(0, len(logits)-1)
                action = tf.convert_to_tensor(action_numpy)
            log_prob = raw_probs[action_numpy]
            print("logits", logits.numpy(), "action", action_numpy)
            print("raw_probs", [float(x.numpy()) for x in raw_probs])
            action_type = self.actions[action_numpy % self.num_actions]
            act_val = action_numpy // self.num_actions # chosen node idx
            act_val_node = self.env.node_labels[act_val]
            next_state, task, reward = self.env.step(action_type, act_val, task, last=(horizon_number == n_tasks - 1))
            print("\n") # DEBUG
            probabilities.append(raw_probs)
            action_labels.append(act_val_node)
            states[horizon_number] = state
            actions[horizon_number] = action
            rewards[horizon_number] = reward
            log_probs[horizon_number] = log_prob
            values[horizon_number] = value.numpy()[0]
            state = next_state
            horizon_number += 1
        value = self.run_critic(state)
        last_value = value.numpy()[0]
        self.tracker.add_value('actions', actions)
        self.tracker.add_value('action_labels', action_labels)
        self.tracker.add_value('rewards', rewards)
        self.tracker.add_value('probabilities', probabilities)
        return states, actions, rewards, log_probs, values, last_value

    def run_update(self, states, actions, returns, advantages, log_probs):
        actor_losses, critic_losses, losses = [], [], []
        n_horizons = len(states)
        inds = np.arange(n_horizons)
        for _ in range(self.epochs):
            np.random.shuffle(inds)
            for start in range(0, n_horizons, self.batch_size):
                end = start + self.batch_size
                minibatch_ind = inds[start:end]
                actor_loss, critic_loss, loss, grads = self.compute_losses_and_grads(states[minibatch_ind],
                                                                                     actions[minibatch_ind],
                                                                                     returns[minibatch_ind],
                                                                                     advantages[minibatch_ind],
                                                                                     log_probs[minibatch_ind])
                self.apply_grads(grads)
                actor_losses.append(actor_loss.numpy())
                critic_losses.append(critic_loss.numpy())
                losses.append(loss.numpy())
        return actor_losses, critic_losses, losses

    def train_and_evaluate(self):
        for training_episode in range(self.eval_period):
            print('Episode ', training_episode, '...')
            self.env.reset()
            states, actions, rewards, log_probs, values, last_value = self.run_episode()
            print("\n\n") # DEBUG
            returns, advantages = self.gae_estimation(rewards, values, last_value)

            actor_losses, critic_losses, losses = self.run_update(states, actions, returns,
                                                                  advantages, log_probs)
            # tf_logs.training_episode_logs(self.writer, self.env, training_episode, states, rewards, losses,
            #                               actor_losses, critic_losses)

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

    @tf.function
    def compute_actor_loss(self, new_log_probs, old_log_probs, advantages):
        ratio = tf.exp(new_log_probs - old_log_probs)
        pg_loss_1 = - advantages * ratio
        pg_loss_2 = - advantages * \
            tf.clip_by_value(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
        actor_loss = tf.reduce_mean(tf.maximum(pg_loss_1, pg_loss_2))
        return actor_loss

    @tf.function
    def get_new_log_prob_and_entropy(self, state, action):
        logits = self.actor(state, training=True)
        probs = tfp.distributions.Categorical(logits=logits)
        return (probs.log_prob(action), probs.entropy())

    @tf.function
    def compute_losses_and_grads(self, states, actions, returns, advantages, old_log_probs):
        with tf.GradientTape(persistent=True) as tape:
            new_log_probs, entropy = tf.map_fn(lambda x: self.get_new_log_prob_and_entropy(x[0], x[1]),
                                               (states, actions), fn_output_signature=(tf.float32, tf.float32))
            values = tf.map_fn(lambda x: self.critic(x, training=True),
                               states, fn_output_signature=tf.float32)
            values = tf.reshape(values, [-1])
            critic_loss = tf.reduce_mean(tf.square(returns - values))
            entropy_loss = tf.reduce_mean(entropy)
            actor_loss = self.compute_actor_loss(new_log_probs, old_log_probs, advantages)
            loss = actor_loss - self.entropy_loss_factor * entropy_loss + self.critic_loss_factor * critic_loss
        grads = tape.gradient(loss, self.actor.trainable_variables +
                              self.critic.trainable_variables)
        if self.max_grad_norm is not None:
            grads, _grad_norm = tf.clip_by_global_norm(grads, self.max_grad_norm)
        return actor_loss, critic_loss, loss, grads

    def apply_grads(self, grads):
        self.optimizer.apply_gradients(
            zip(grads, self.actor.trainable_variables + self.critic.trainable_variables))

    @tf.function
    def act(self, state):
        logits = self.actor(state)
        if tf.math.reduce_any(tf.math.is_nan(logits)):
            logits = tf.ones(logits.shape, dtype=tf.dtypes.float32)
        probs = tfp.distributions.Categorical(logits=logits)
        probabilities = [probs.prob(x) for x in range(len(logits))]
        if random.uniform(0, 1) > self.eps:
            action = tf.cast(tf.argmax(logits), tf.dtypes.int64)
        else:
            action = tf.cast(probs.sample(), tf.dtypes.int64)
        log_probs = None
        # log_probs = probs.log_prob(action) # activate this when fixed nans issue
        return action, log_probs, probabilities, logits

    # TODO what to do if any action violates the constraints? e.g. all logits are zeros
    @tf.function
    def choose_action(self, logits_numpy):
        logits = tf.convert_to_tensor(logits_numpy)
        probs = tfp.distributions.Categorical(logits=logits)
        probabilities = [probs.prob(x) for x in range(len(logits))]
        if random.uniform(0, 1) > self.eps:
            action = tf.cast(tf.argmax(logits), tf.dtypes.int64)
        else:
            action = tf.cast(probs.sample(), tf.dtypes.int64)

        log_probs = None
        # log_probs = probs.log_prob(action) # activate this when fixed nans issue
        return action, log_probs, probabilities, logits

    @tf.function
    def run_critic(self, state):
        return self.critic(state)

    def save_model(self, checkpoint_dir):
        self.actor.save(checkpoint_dir + '/actor')
        self.critic.save(checkpoint_dir + '/critic')

    def load_model(self, actor_model, critic_model):
        for w_model, w_actor in zip(actor_model,
                                    self.actor.trainable_variables):
            w_actor.assign(w_model)
        for w_model, w_critic in zip(critic_model,
                                     self.critic.trainable_variables):
            w_critic.assign(w_model)

    def load_saved_model(self, model_dir):
        model = keras.models.load_model(model_dir + '/actor')
        for w_model, w_actor in zip(model.trainable_variables,
                                    self.actor.trainable_variables):
            w_actor.assign(w_model)
        model = keras.models.load_model(model_dir + '/critic')
        for w_model, w_critic in zip(model.trainable_variables,
                                     self.critic.trainable_variables):
            w_critic.assign(w_model)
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
            lr = 'lr' + str(self.optimizer.get_config()['learning_rate'])
            epsilon = 'epsilon' + str(self.optimizer.epsilon)
            clip = 'clip' + str(self.clip_param)
            gamma = 'gamma' + str(self.gamma)
            episodes = 'episodes' + str(self.eval_period)
            episode_duration = 'episode_duration' + str(self.episode_duration)
            epoch = 'epoch' + str(self.epochs)
            greedy_eps = 'greedyeps' + str(self.eps)
            agent_folder = '-'.join((batch, lr, epsilon, gae_lambda, clip, gamma,
                                     episodes, episode_duration, epoch, greedy_eps))

            # ACTOR-CRITIC-ENV
            state_size = 'size' + str(self.actor.node_state_size)
            iters = 'iters' + str(self.actor.message_iterations)
            aggregation = self.actor.aggregation
            nn_size = 'nnsize' + str(self.actor.final_hidden_layer_size)
            dropout = 'drop' + str(self.actor.dropout_rate)
            activation = self.actor.activation_fn
            base_reward = self.env.base_reward
            reward_comp = self.env.reward_computation
            function_folder = '-'.join((state_size, iters, aggregation, nn_size, dropout, activation,
                                        base_reward, reward_comp))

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
