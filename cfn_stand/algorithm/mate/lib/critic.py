import gin
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
from typing import List, Optional


def _apply_activation(x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "tanh":
        return torch.tanh(x)
    elif name == "relu":
        return F.relu(x)
    elif name == "linear" or name is None:
        return x
    else:
        raise ValueError(f"Unsupported activation '{name}'")


def _population_std(x: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """
    Эквивалент tf.math.reduce_std с population std:
    std = sqrt(E[(x - mean)^2]), без несмещённой поправки.
    """
    mean = torch.mean(x, dim=dim, keepdim=True)
    var = torch.mean((x - mean) ** 2, dim=dim)
    return torch.sqrt(var + 1e-8)


@gin.configurable
class Critic(nn.Module):
    """
    PyTorch-эквивалент исходной Keras-модели Critic.

    Интерфейс совместим с исходным кодом:
    - build()
    - _set_inputs()
    - call()
    """

    def __init__(
            self,
            graph: nx.MultiDiGraph,
            num_features: int = 2,
            node_state_size: int = 16,
            aggregation: str = "min_max",
            first_hidden_layer_size: int = 128,
            dropout_rate: float = 0.15,
            final_hidden_layer_size: int = 64,
            message_iterations: int = 8,
            activation_fn: str = "tanh",
            final_activation_fn: str = "linear",
    ):
        super().__init__()

        # -------------------------
        # ГИПЕРПАРАМЕТРЫ
        # -------------------------
        self.num_features = num_features
        self.n_nodes = len([i for i in graph.nodes if i != "graph_data"])
        self.node_state_size = node_state_size
        self.message_hidden_layer_size = final_hidden_layer_size
        self.aggregation = aggregation
        self.message_iterations = message_iterations

        # Critic агрегирует mean/max/min/std => 4 блока признаков
        self.num_readout_input_aggregations = 4

        # ТОПОЛОГИЯ ГРАФА (фиксированная структура связей)
        self.incoming_nodes: List[int] = graph.nodes()["graph_data"]["incoming_nodes"]
        self.outcoming_nodes: List[int] = graph.nodes()["graph_data"]["outcoming_nodes"]

        # Буферы индексов рёбер (для message passing)
        self.register_buffer(
            "incoming_nodes_tensor",
            torch.as_tensor(self.incoming_nodes, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "outcoming_nodes_tensor",
            torch.as_tensor(self.outcoming_nodes, dtype=torch.long),
            persistent=False,
        )

        # -------------------------
        # ПАРАМЕТРЫ СЕТЕЙ
        # -------------------------
        self.hidden_layer_gain = np.sqrt(2.0)
        self.final_layer_gain = 1.0  # для критика финальный слой инициализируется gain=1
        self.kernel_regularizer = None  # совместимость
        self.activation_fn = activation_fn
        self.final_hidden_layer_size = final_hidden_layer_size
        self.first_hidden_layer_size = first_hidden_layer_size
        self.dropout_rate = dropout_rate
        self.final_activation_fn = final_activation_fn

        # Размер входа в блок обновления узлов:
        #   sum: concat(node_state, agg_messages=node_state_size) -> 2 * node_state_size
        #   min_max: agg = concat(max, min) (2 * node_state_size),
        #            concat with node_state -> 3 * node_state_size
        if self.aggregation == "sum":
            self.node_update_input_dim = 2 * self.node_state_size
        elif self.aggregation == "min_max":
            self.node_update_input_dim = 3 * self.node_state_size
        else:
            raise ValueError(f"Unsupported aggregation '{self.aggregation}'")

        # -------------------------
        # ОПРЕДЕЛЕНИЕ СЕТЕЙ (аналог define_network)
        # -------------------------

        # 1. Формирование сообщений по рёбрам (create_message)
        self.msg_fc1 = nn.Linear(2 * self.node_state_size, self.message_hidden_layer_size)
        self.msg_fc2 = nn.Linear(self.message_hidden_layer_size, self.node_state_size)

        # 2. Обновление состояния узлов (node_update)
        self.update_fc1 = nn.Linear(self.node_update_input_dim, self.first_hidden_layer_size)
        self.update_fc2 = nn.Linear(self.first_hidden_layer_size, self.final_hidden_layer_size)
        self.update_fc3 = nn.Linear(self.final_hidden_layer_size, self.node_state_size)

        # 3. Readout головы ценности состояния:
        # вход readout_input имеет размер node_state_size * 4 (mean, max, min, std)
        self.read_fc1 = nn.Linear(
            self.node_state_size * self.num_readout_input_aggregations,
            self.first_hidden_layer_size,
        )
        self.read_fc2 = nn.Linear(
            self.first_hidden_layer_size,
            self.final_hidden_layer_size,
        )
        self.read_fc3 = nn.Linear(
            self.final_hidden_layer_size,
            1,
        )

        self.dropout1 = nn.Dropout(self.dropout_rate)
        self.dropout2 = nn.Dropout(self.dropout_rate)

        # Инициализация весов (ортогональная, как в исходном коде)
        self._init_weights()

        # Флаг совместимости с Keras
        self.built = False

    def _init_weights(self) -> None:
        """
        Orthogonal init:
        - скрытые слои: gain = sqrt(2)
        - финальный слой критика: gain = 1.0
        """
        # скрытые слои
        for layer in [
            self.msg_fc1,
            self.msg_fc2,
            self.update_fc1,
            self.update_fc2,
            self.update_fc3,
            self.read_fc1,
            self.read_fc2,
        ]:
            nn.init.orthogonal_(layer.weight, gain=float(self.hidden_layer_gain))
            nn.init.zeros_(layer.bias)

        # финальный слой на ценность
        nn.init.orthogonal_(self.read_fc3.weight, gain=float(self.final_layer_gain))
        nn.init.zeros_(self.read_fc3.bias)

    # ------------------------------------------------------------------
    # Эквиваленты tf.math.unsorted_segment_*
    # ------------------------------------------------------------------

    def _unsorted_segment_sum(
            self, data: torch.Tensor, segment_ids: torch.Tensor, num_segments: int
    ) -> torch.Tensor:
        """
        Сумма сообщений по сегментам (узлам-приёмникам).
        data        : [E, F]
        segment_ids : [E] (long)
        return      : [num_segments, F]
        """
        out = torch.zeros(
            (num_segments, data.size(1)),
            dtype=data.dtype,
            device=data.device,
        )
        out.index_add_(0, segment_ids, data)
        return out

    def _unsorted_segment_max(
            self, data: torch.Tensor, segment_ids: torch.Tensor, num_segments: int
    ) -> torch.Tensor:
        """
        Максимум сообщений по сегментам.
        return: [num_segments, F]
        """
        device = data.device
        feat_dim = data.size(1)
        out = torch.zeros((num_segments, feat_dim), dtype=data.dtype, device=device)
        for idx in range(num_segments):
            mask = segment_ids == idx
            if torch.any(mask):
                out[idx] = torch.max(data[mask], dim=0).values
        return out

    def _unsorted_segment_min(
            self, data: torch.Tensor, segment_ids: torch.Tensor, num_segments: int
    ) -> torch.Tensor:
        """
        Минимум сообщений по сегментам.
        return: [num_segments, F]
        """
        device = data.device
        feat_dim = data.size(1)
        out = torch.zeros((num_segments, feat_dim), dtype=data.dtype, device=device)
        for idx in range(num_segments):
            mask = segment_ids == idx
            if torch.any(mask):
                out[idx] = torch.min(data[mask], dim=0).values
        return out

    # ------------------------------------------------------------------
    # Message passing по графу
    # ------------------------------------------------------------------

    def message_aggregation(self, messages: torch.Tensor) -> torch.Tensor:
        if messages.dim() == 2:  # [E, F] — прежний путь
            if self.aggregation == "sum":
                return self._unsorted_segment_sum(messages, self.outcoming_nodes_tensor, self.n_nodes)
            elif self.aggregation == "min_max":
                mx = self._unsorted_segment_max(messages, self.outcoming_nodes_tensor, self.n_nodes)
                mn = self._unsorted_segment_min(messages, self.outcoming_nodes_tensor, self.n_nodes)
                return torch.cat([mx, mn], dim=1)
            else:
                raise ValueError(f"Unsupported aggregation '{self.aggregation}'")

        # Батчевый путь: [B, E, F]
        B, E, F = messages.shape
        idx = self.outcoming_nodes_tensor.view(1, E, 1).expand(B, E, F)

        if self.aggregation == "sum":
            out = messages.new_zeros((B, self.n_nodes, F))
            out.scatter_add_(1, idx, messages)
            return out

        elif self.aggregation == "min_max":
            max_chunks = []
            min_chunks = []
            for node_idx in range(self.n_nodes):
                node_mask = self.outcoming_nodes_tensor == node_idx
                if torch.any(node_mask):
                    node_messages = messages[:, node_mask, :]
                    max_chunks.append(torch.max(node_messages, dim=1).values)
                    min_chunks.append(torch.min(node_messages, dim=1).values)
                else:
                    empty = messages.new_zeros((B, F))
                    max_chunks.append(empty)
                    min_chunks.append(empty)
            out_max = torch.stack(max_chunks, dim=1)
            out_min = torch.stack(min_chunks, dim=1)

            return torch.cat([out_max, out_min], dim=-1)

        else:
            raise ValueError(f"Unsupported aggregation '{self.aggregation}'")

    def message_passing(self, state_input) -> torch.Tensor:
        """
        Итеративно распространяет сообщения по графу и возвращает
        состояния узлов размером [n_nodes, node_state_size].
        """

        device = self.msg_fc1.weight.device
        x = state_input if isinstance(state_input, torch.Tensor) \
            else torch.as_tensor(state_input, dtype=torch.float32, device=device)
        x = x.to(device=device, dtype=torch.float32)

        squeezed = False
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeezed = True

        B = x.size(0)
        node_states = x.view(B, self.n_nodes, self.num_features)

        padding_size = self.node_state_size - self.num_features
        if padding_size > 0:
            node_states = F.pad(node_states, (0, padding_size), "constant", 0.0)

        for _ in range(self.message_iterations):
            incoming_node_states = node_states.index_select(1, self.incoming_nodes_tensor)  # [B, E, F]
            outcoming_node_states = node_states.index_select(1, self.outcoming_nodes_tensor)  # [B, E, F]

            message_inputs = torch.cat([incoming_node_states, outcoming_node_states], dim=-1).to(torch.float32)
            m = _apply_activation(self.msg_fc1(message_inputs), self.activation_fn)
            m = _apply_activation(self.msg_fc2(m), self.activation_fn)  # [B, E, F]

            aggregated_messages = self.message_aggregation(m)  # [B, n_nodes, F] or [B, n_nodes, 2F]

            node_update_input = torch.cat([node_states, aggregated_messages], dim=-1).to(torch.float32)
            u = _apply_activation(self.update_fc1(node_update_input), self.activation_fn)
            u = _apply_activation(self.update_fc2(u), self.activation_fn)
            u = _apply_activation(self.update_fc3(u), self.activation_fn)
            node_states = u

        return node_states[0] if squeezed else node_states

    def generate_readout_input(self, node_states: torch.Tensor) -> torch.Tensor:
        # node_states: [n_nodes, F] или [B, n_nodes, F]
        if node_states.dim() == 2:
            ls_mean = torch.mean(node_states, dim=0)
            ls_max = torch.max(node_states, dim=0).values
            ls_min = torch.min(node_states, dim=0).values
            ls_std = _population_std(node_states, dim=0)
            return torch.cat([ls_mean, ls_max, ls_min, ls_std], dim=0).unsqueeze(0)  # [1, 4F]
        else:
            # Батч: агрегируем по размерности узлов (dim=1)
            ls_mean = torch.mean(node_states, dim=1)
            ls_max = torch.max(node_states, dim=1).values
            ls_min = torch.min(node_states, dim=1).values
            ls_std = _population_std(node_states, dim=1)
            return torch.cat([ls_mean, ls_max, ls_min, ls_std], dim=-1)  # [B, 4F]

    # ------------------------------------------------------------------
    # Прямой проход (оценка состояния)
    # ------------------------------------------------------------------

    def forward(self, state_input) -> torch.Tensor:
        """
        Эквивалент исходного Keras .call().
        Возвращает вектор V(s) формы [-1] (скалярная ценность состояния).
        """
        node_states = self.message_passing(state_input)  # [n_nodes, F] или [B, n_nodes, F]
        r_in = self.generate_readout_input(node_states)  # [1, 4F] или [B, 4F]

        r = self.read_fc1(r_in)
        r = _apply_activation(r, self.activation_fn)
        r = self.dropout1(r)
        r = self.read_fc2(r)
        r = _apply_activation(r, self.activation_fn)
        r = self.dropout2(r)
        r = self.read_fc3(r)  # [1, 1] или [B, 1]
        V = _apply_activation(r, self.final_activation_fn)

        return V.reshape(-1) if V.dim() == 2 else V.squeeze(-1)  # [1] или [B]

    # Совместимость с исходным кодом Keras
    def call(self, state_input):
        return self.forward(state_input)

    # Совместимость с Keras: no-op, но для PPOAgent важно наличие build()
    def build(self, input_shape: Optional[tuple] = None):
        self.built = True

    # Совместимость с кодом агента, который вызывает _set_inputs перед сохранением
    def _set_inputs(self, *args, **kwargs):
        return


@gin.configurable
class DomainCritic(nn.Module):
    """
    PyTorch-эквивалент исходной Keras-модели DomainCritic.
    Совместим по интерфейсу: build(), _set_inputs(), call().
    """

    def __init__(
            self,
            graph: nx.MultiDiGraph,
            num_features: int,
            first_hidden_layer_size: int = 128,
            dropout_rate: float = 0.15,
            final_hidden_layer_size: int = 64,
            activation_fn: str = "tanh",
            final_activation_fn: str = "linear",
    ):
        super().__init__()

        self.num_features = num_features
        self.hidden_layer_gain = np.sqrt(2.0)
        self.final_layer_gain = 1.0
        self.activation_fn = activation_fn
        self.final_hidden_layer_size = final_hidden_layer_size
        self.first_hidden_layer_size = first_hidden_layer_size
        self.dropout_rate = dropout_rate
        self.final_activation_fn = final_activation_fn
        self.kernel_regularizer = None  # совместимость

        self.n_nodes = len([i for i in graph.nodes if i != "graph_data"])
        # 4 глобальных признака + по num_features на каждый узел
        self.input_size = 4 + self.n_nodes * self.num_features

        # readout MLP
        self.read_fc1 = nn.Linear(self.input_size, self.first_hidden_layer_size)
        self.read_fc2 = nn.Linear(
            self.first_hidden_layer_size,
            self.final_hidden_layer_size,
        )
        self.read_fc3 = nn.Linear(
            self.final_hidden_layer_size,
            1,
        )

        self.dropout1 = nn.Dropout(self.dropout_rate)
        self.dropout2 = nn.Dropout(self.dropout_rate)

        self._init_weights()

        self.built = False

    def _init_weights(self) -> None:
        # скрытые слои
        for layer in [self.read_fc1, self.read_fc2]:
            nn.init.orthogonal_(layer.weight, gain=float(self.hidden_layer_gain))
            nn.init.zeros_(layer.bias)

        # финальный слой на ценность
        nn.init.orthogonal_(self.read_fc3.weight, gain=float(self.final_layer_gain))
        nn.init.zeros_(self.read_fc3.bias)

    def forward(self, state_input) -> torch.Tensor:
        device = self.read_fc1.weight.device
        x = state_input if isinstance(state_input, torch.Tensor) \
            else torch.as_tensor(state_input, dtype=torch.float32, device=device)
        x = x.to(device=device, dtype=torch.float32)

        squeezed = False
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeezed = True

        r = self.read_fc1(x)
        r = _apply_activation(r, self.activation_fn)
        r = self.dropout1(r)
        r = self.read_fc2(r)
        r = _apply_activation(r, self.activation_fn)
        r = self.dropout2(r)
        r = self.read_fc3(r)  # [B?, 1]
        V = _apply_activation(r, self.final_activation_fn)

        return V.reshape(-1) if squeezed else V.squeeze(-1)  # [1] или [B]

    # Совместимость с Keras
    def call(self, state_input):
        return self.forward(state_input)

    def build(self, input_shape: Optional[tuple] = None):
        self.built = True

    def _set_inputs(self, *args, **kwargs):
        return
