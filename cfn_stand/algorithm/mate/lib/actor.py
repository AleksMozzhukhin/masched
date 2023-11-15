import gin.tf
import numpy as np
import tensorflow as tf
from tensorflow import keras
import networkx as nx


@gin.configurable
class Actor(keras.Model):
    def __init__(self,
                 graph: nx.MultiDiGraph,
                 num_actions=1,
                 num_features=2,
                 node_state_size=16,
                 aggregation='min_max',
                 first_hidden_layer_size=128,
                 dropout_rate=0.15,
                 final_hidden_layer_size=64,
                 message_iterations=8,
                 activation_fn='tanh',
                 final_activation_fn='linear'):

        super(Actor, self).__init__()
        # HYPERPARAMETERS
        self.num_actions = num_actions
        self.num_features = num_features
        self.n_nodes = len([i for i in graph.nodes if i != 'graph_data'])
        # print("============= actor:", self.num_features, self.n_nodes)
        self.node_state_size = node_state_size
        self.message_hidden_layer_size = final_hidden_layer_size
        self.aggregation = aggregation
        self.message_iterations = message_iterations

        # FIXED INPUTS
        self.incoming_nodes = graph.nodes()['graph_data']['incoming_nodes']
        self.outcoming_nodes = graph.nodes()['graph_data']['outcoming_nodes']

        # NEURAL NETWORKS
        self.hidden_layer_initializer = tf.keras.initializers.Orthogonal(gain=np.sqrt(2))
        self.final_layer_initializer = tf.keras.initializers.Orthogonal(gain=0.01)
        self.kernel_regularizer = None
        self.activation_fn = activation_fn
        self.final_hidden_layer_size = final_hidden_layer_size
        self.first_hidden_layer_size = first_hidden_layer_size
        self.dropout_rate = dropout_rate
        self.final_activation_fn = final_activation_fn
        self.define_network()

    def define_network(self):
        self.create_message = keras.models.Sequential(name='create_message')
        self.create_message.add(keras.layers.Dense(self.message_hidden_layer_size,
                                                   kernel_initializer=self.hidden_layer_initializer,
                                                   activation=self.activation_fn))
        self.create_message.add(keras.layers.Dense(self.node_state_size,
                                                   kernel_initializer=self.hidden_layer_initializer,
                                                   activation=self.activation_fn))

        # node update
        self.node_update = keras.models.Sequential(name='node_update')
        self.node_update.add(keras.layers.Dense(self.first_hidden_layer_size,
                                                kernel_initializer=self.hidden_layer_initializer,
                                                activation=self.activation_fn))
        self.node_update.add(keras.layers.Dense(self.final_hidden_layer_size,
                                                kernel_initializer=self.hidden_layer_initializer,
                                                activation=self.activation_fn))
        self.node_update.add(keras.layers.Dense(self.node_state_size,
                                                kernel_initializer=self.hidden_layer_initializer,
                                                activation=self.activation_fn))
        self.readout = keras.models.Sequential(name='readout')
        self.readout.add(
            keras.layers.Dense(self.first_hidden_layer_size, kernel_initializer=self.hidden_layer_initializer,
                               kernel_regularizer=self.kernel_regularizer, activation=self.activation_fn))
        self.readout.add(keras.layers.Dropout(self.dropout_rate))
        self.readout.add(
            keras.layers.Dense(self.final_hidden_layer_size, kernel_initializer=self.hidden_layer_initializer,
                               kernel_regularizer=self.kernel_regularizer, activation=self.activation_fn))
        self.readout.add(keras.layers.Dropout(self.dropout_rate))
        self.readout.add(keras.layers.Dense(self.num_actions, kernel_initializer=self.final_layer_initializer,
                                            kernel_regularizer=self.kernel_regularizer,
                                            activation=self.final_activation_fn))

    def build(self, input_shape=None):
        self.create_message.build(input_shape=[None, 2 * self.node_state_size])
        if self.aggregation == 'sum':
            self.node_update.build(input_shape=[None, 2 * self.node_state_size])
        elif self.aggregation == 'min_max':
            self.node_update.build(input_shape=[None, 3 * self.node_state_size])
        self.readout.build(input_shape=[None, self.node_state_size])
        self.built = True

    @tf.function
    def message_passing(self, input):
        input_tensor = tf.convert_to_tensor(input)
        node_states = tf.reshape(input_tensor, [self.num_features, self.n_nodes])
        node_states = tf.transpose(node_states)
        padding = [[0, 0], [0, self.node_state_size - self.num_features]]
        node_states = tf.pad(node_states, padding)
        for _ in range(self.message_iterations):
            incoming_node_states = tf.gather(node_states, self.incoming_nodes)
            outcoming_node_states = tf.gather(node_states, self.outcoming_nodes)
            message_inputs = tf.cast(tf.concat([incoming_node_states, outcoming_node_states], axis=1), tf.float32)
            messages = self.create_message(message_inputs)
            aggregated_messages = self.message_aggregation(messages)
            node_update_input = tf.cast(tf.concat([node_states, aggregated_messages], axis=1), tf.float32)
            node_states = self.node_update(node_update_input)
        return node_states

    @tf.function
    def message_aggregation(self, messages):
        if self.aggregation == 'sum':
            aggregated_messages = tf.math.unsorted_segment_sum(messages, self.outcoming_nodes,
                                                               num_segments=self.n_nodes)
        elif self.aggregation == 'min_max':
            agg_max = tf.math.unsorted_segment_max(messages, self.outcoming_nodes, num_segments=self.n_nodes)
            agg_min = tf.math.unsorted_segment_min(messages, self.outcoming_nodes, num_segments=self.n_nodes)
            aggregated_messages = tf.concat([agg_max, agg_min], axis=1)
        return aggregated_messages

    @tf.function
    def call(self, input):
        node_states = self.message_passing(input)
        policy = self.readout(node_states)
        policy = tf.reshape(policy, [-1])
        return policy


@gin.configurable
class DomainActor(keras.Model):
    def __init__(self,
                 graph: nx.MultiDiGraph,
                 num_features,
                 first_hidden_layer_size=128,
                 dropout_rate=0.15,
                 final_hidden_layer_size=64,
                 activation_fn='tanh',
                 final_activation_fn='linear'):
        super(DomainActor, self).__init__()
        self.num_features = num_features
        self.hidden_layer_initializer = tf.keras.initializers.Orthogonal(gain=np.sqrt(2))
        self.final_layer_initializer = tf.keras.initializers.Orthogonal(gain=0.01)
        self.activation_fn = activation_fn
        self.final_hidden_layer_size = final_hidden_layer_size
        self.first_hidden_layer_size = first_hidden_layer_size
        self.dropout_rate = dropout_rate
        self.final_activation_fn = final_activation_fn
        self.kernel_regularizer = None

        self.n_nodes = len([i for i in graph.nodes if i != 'graph_data'])
        self.input_size = 4 + self.n_nodes * self.num_features
        self.define_network()

    def define_network(self):
        self.readout = keras.models.Sequential(name='readout')
        self.readout.add(
            keras.layers.InputLayer(input_shape=(self.input_size, ))
        )
        self.readout.add(
            keras.layers.Dense(self.first_hidden_layer_size, kernel_initializer=self.hidden_layer_initializer,
                               kernel_regularizer=self.kernel_regularizer, activation=self.activation_fn))
        self.readout.add(keras.layers.Dropout(self.dropout_rate))
        self.readout.add(
            keras.layers.Dense(self.final_hidden_layer_size, kernel_initializer=self.hidden_layer_initializer,
                               kernel_regularizer=self.kernel_regularizer, activation=self.activation_fn))
        self.readout.add(keras.layers.Dropout(self.dropout_rate))
        self.readout.add(keras.layers.Dense(self.n_nodes, kernel_initializer=self.final_layer_initializer,
                                            kernel_regularizer=self.kernel_regularizer,
                                            activation=self.final_activation_fn))

    def build(self, input_shape=None):
        # self.readout.build(input_shape=[None, 5 + self.num_features * self.n_nodes])
        self.readout.build()
        self.built = True

    @tf.function
    def call(self, state):
        input_tensor = tf.convert_to_tensor(state)
        input_tensor = tf.reshape(input_tensor, [1, -1])
        # input_tensor = tf.expand_dims(input_tensor, axis=1)
        policy = self.readout(input_tensor)
        policy = tf.reshape(policy, [-1])
        return policy
