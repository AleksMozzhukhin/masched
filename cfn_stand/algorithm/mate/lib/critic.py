import gin.tf
import numpy as np
import tensorflow as tf
from tensorflow import keras
import networkx as nx


@gin.configurable
class Critic(keras.Model):
    def __init__(self,
                 graph: nx.MultiDiGraph,
                 num_features=2,
                 node_state_size=16,
                 aggregation='min_max',
                 first_hidden_layer_size=128,
                 dropout_rate=0.15,
                 final_hidden_layer_size=64,
                 message_iterations=8,
                 activation_fn='tanh',
                 final_activation_fn='linear'):

        super(Critic, self).__init__()
        # HYPERPARAMETERS
        self.num_features = num_features
        self.n_nodes = len([i for i in graph.nodes if i != 'graph_data'])
        self.node_state_size = node_state_size
        self.message_hidden_layer_size = final_hidden_layer_size
        self.aggregation = aggregation
        self.message_iterations = message_iterations

        self.num_readout_input_aggregations = 4

        # FIXED INPUTS
        self.incoming_nodes = graph.nodes()['graph_data']['incoming_nodes']
        self.outcoming_nodes = graph.nodes()['graph_data']['outcoming_nodes']

        # NEURAL NETWORKS
        self.hidden_layer_initializer = tf.keras.initializers.Orthogonal(gain=np.sqrt(2))
        self.final_layer_initializer = tf.keras.initializers.Orthogonal(gain=1)
        self.kernel_regularizer = None  # keras.regularizers.l2(0.01)
        self.activation_fn = activation_fn
        self.final_hidden_layer_size = final_hidden_layer_size
        self.first_hidden_layer_size = first_hidden_layer_size
        self.dropout_rate = dropout_rate
        self.final_activation_fn = final_activation_fn
        self.define_network()

    def define_network(self):
        # message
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

        # readout
        self.readout = keras.models.Sequential(name='readout')
        self.readout.add(
            keras.layers.Dense(self.first_hidden_layer_size, kernel_initializer=self.hidden_layer_initializer,
                               kernel_regularizer=self.kernel_regularizer, activation=self.activation_fn))
        self.readout.add(keras.layers.Dropout(self.dropout_rate))
        self.readout.add(
            keras.layers.Dense(self.final_hidden_layer_size, kernel_initializer=self.hidden_layer_initializer,
                               kernel_regularizer=self.kernel_regularizer, activation=self.activation_fn))
        self.readout.add(keras.layers.Dropout(self.dropout_rate))
        self.readout.add(keras.layers.Dense(1, kernel_initializer=self.final_layer_initializer,
                                            kernel_regularizer=self.kernel_regularizer,
                                            activation=self.final_activation_fn))

    def build(self, input_shape=None):
        del input_shape
        self.create_message.build(input_shape=[None, 2 * self.node_state_size])
        if self.aggregation == 'sum':
            self.node_update.build(input_shape=[None, 2 * self.node_state_size])
        elif self.aggregation == 'min_max':
            self.node_update.build(input_shape=[None, 3 * self.node_state_size])
        self.readout.build(input_shape=[None, self.node_state_size * self.num_readout_input_aggregations])
        self.built = True

    @tf.function
    def message_passing(self, input):
        input_tensor = tf.convert_to_tensor(input)
        node_states = tf.reshape(input_tensor, [self.num_features, self.n_nodes])
        node_states = tf.transpose(node_states)
        padding = [[0, 0], [0, self.node_state_size - self.num_features]]
        node_states = tf.pad(node_states, padding)

        # message passing
        for _ in range(self.message_iterations):  # 4 from pseudocode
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
    def generate_readout_input(self, node_states):
        ls_mean = tf.reduce_mean(node_states, axis=0)
        ls_max = tf.reduce_max(node_states, axis=0)
        ls_min = tf.reduce_min(node_states, axis=0)
        ls_std = tf.math.reduce_std(node_states, axis=0)
        readout_input = tf.concat([ls_mean, ls_max, ls_min, ls_std], axis=0)
        readout_input = tf.expand_dims(readout_input, axis=0)
        return readout_input

    @tf.function
    def call(self, input):
        node_states = self.message_passing(input)
        readout_input = self.generate_readout_input(node_states)
        V = self.readout(readout_input)
        V = tf.reshape(V, [-1])
        return V


@gin.configurable
class DomainCritic(keras.Model):
    def __init__(self,
                 graph: nx.MultiDiGraph,
                 num_features,
                 first_hidden_layer_size=128,
                 dropout_rate=0.15,
                 final_hidden_layer_size=64,
                 activation_fn='tanh',
                 final_activation_fn='linear'):
        super(DomainCritic, self).__init__()
        self.num_features = num_features
        self.hidden_layer_initializer = tf.keras.initializers.Orthogonal(gain=np.sqrt(2))
        self.final_layer_initializer = tf.keras.initializers.Orthogonal(gain=1)
        self.activation_fn = activation_fn
        self.final_hidden_layer_size = final_hidden_layer_size
        self.first_hidden_layer_size = first_hidden_layer_size
        self.dropout_rate = dropout_rate
        self.final_activation_fn = final_activation_fn
        self.kernel_regularizer = None

        self.n_nodes = len([i for i in graph.nodes if i != 'graph_data'])
        self.input_size = 5 + self.n_nodes * self.num_features

        self.define_network()

    def define_network(self):
        # readout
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
        self.readout.add(keras.layers.Dense(1, kernel_initializer=self.final_layer_initializer,
                                            kernel_regularizer=self.kernel_regularizer,
                                            activation=self.final_activation_fn))

    def build(self, input_shape=None):
        # self.readout.build(input_shape=[None, 5 + self.n_nodes * self.num_features])
        self.readout.build()
        self.built = True

    @tf.function
    def call(self, state):
        input_tensor = tf.convert_to_tensor(state)
        input_tensor = tf.reshape(input_tensor, [1, -1])
        # input_tensor = tf.expand_dims(input_tensor, axis=1)
        V = self.readout(input_tensor)
        V = tf.reshape(V, [-1])
        return V
