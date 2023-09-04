import logging
import os

import gin.tf
import networkx
import tensorflow as tf
import logging
from networkx import diameter as graph_diameter

# from cfn_stand.algorithm.mate.agents.ppo_agent import  PPOAgent
# from cfn_stand.algorithm.mate.environment.environment import  Environment
from cfn_stand.algorithm.mate.agents.domain_ppo_agent import IndependentPPOAgent as PPOAgent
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
                 reload_model=False,
                 model_dir='checkpoints/training/gravity_1/PPO_agg_period100/clip0.2/gamma0.95/episode',
                 base_dir='cfn_stand/algorithm/mate/logs',
                 checkpoint_dir='cfn_stand/algorithm/mate/checkpoints',
                 save_checkpoints=True):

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
        mate_actions = mate_config.actions
        self.save_checkpoints = save_checkpoints
        self.env = Environment(
                resource_manager=resource_manager,
                current_topology=topology_object,
                action_config=mate_actions,
                phi_func=phi_func,
                base_reward=mate_config.reward,
                reward_computation=mate_config.reward_computation,
                constraints=mate_config.constraints,
                use_penalty=mate_config.penalty,
        )
        agent = PPOAgent
        if algorithm == 'PPO':
            self.agent = agent(
                    self.env,
                    mate_actions,
                    checkpoint_dir=checkpoint_dir,
                    message_iterations=message_iterations,
                    plot_period=config.plot_period,
                    episode_duration=mate_config.episode_duration, # number of episodes is how many tasks will arrive in episode_duration ms
                    eval_period=mate_config.episodes,
                    gamma=mate_config.gamma,
                    gae_lambda=mate_config.gae_lambda,
                    greedy_eplison=mate_config.greedy_epsilon,
                    save_checkpoints=save_checkpoints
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

    def run_experiment(self) -> None:
        self.agent.train_and_evaluate()
