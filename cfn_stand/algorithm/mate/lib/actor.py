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


@gin.configurable
class Actor(nn.Module):
    """
    PyTorch-эквивалент исходной Keras-модели Actor.

    Внешний интерфейс сохранён:
    - атрибуты (num_actions, num_features, n_nodes, message_iterations, ...)
    - методы build(), _set_inputs(), call()
    """

    def __init__(
            self,
            graph: nx.MultiDiGraph,
            num_actions: int = 1,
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
        self.num_actions = num_actions
        self.num_features = num_features
        # число реальных узлов графа (кроме технического узла 'graph_data')
        self.n_nodes = len([i for i in graph.nodes if i != "graph_data"])
        self.node_state_size = node_state_size
        self.message_hidden_layer_size = final_hidden_layer_size
        self.aggregation = aggregation
        self.message_iterations = message_iterations

        # -------------------------
        # ТОПОЛОГИЯ ГРАФА
        # -------------------------
        # incoming_nodes[k] = индекс узла-источника для k-го ребра
        # outcoming_nodes[k] = индекс узла-приёмника для k-го ребра
        self.incoming_nodes: List[int] = graph.nodes()["graph_data"]["incoming_nodes"]
        self.outcoming_nodes: List[int] = graph.nodes()["graph_data"]["outcoming_nodes"]

        # Буферы для индексации в message passing (переносятся с .to(device))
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
        self.final_layer_gain = 0.01

        # Совместимость с исходным кодом
        self.kernel_regularizer = None
        self.activation_fn = activation_fn
        self.final_hidden_layer_size = final_hidden_layer_size
        self.first_hidden_layer_size = first_hidden_layer_size
        self.dropout_rate = dropout_rate
        self.final_activation_fn = final_activation_fn

        # Размер входа в блок обновления узлов зависит от схемы агрегации сообщений
        if self.aggregation == "sum":
            self.node_update_input_dim = 2 * self.node_state_size
        elif self.aggregation == "min_max":
            self.node_update_input_dim = 3 * self.node_state_size
        else:
            raise ValueError(f"Unsupported aggregation '{self.aggregation}'")

        # -------------------------
        # ОПРЕДЕЛЕНИЕ СЕТЕЙ
        # -------------------------

        # Сеть формирования сообщений (аналог create_message)
        self.msg_fc1 = nn.Linear(
            2 * self.node_state_size, self.message_hidden_layer_size
        )
        self.msg_fc2 = nn.Linear(
            self.message_hidden_layer_size, self.node_state_size
        )

        # Сеть обновления состояний узлов (аналог node_update)
        self.update_fc1 = nn.Linear(
            self.node_update_input_dim, self.first_hidden_layer_size
        )
        self.update_fc2 = nn.Linear(
            self.first_hidden_layer_size, self.final_hidden_layer_size
        )
        self.update_fc3 = nn.Linear(
            self.final_hidden_layer_size, self.node_state_size
        )

        # Сеть readout (голова политики). Возвращает логиты действий по узлам.
        self.read_fc1 = nn.Linear(
            self.node_state_size, self.first_hidden_layer_size
        )
        self.read_fc2 = nn.Linear(
            self.first_hidden_layer_size, self.final_hidden_layer_size
        )
        self.read_fc3 = nn.Linear(
            self.final_hidden_layer_size, self.num_actions
        )

        self.dropout1 = nn.Dropout(self.dropout_rate)
        self.dropout2 = nn.Dropout(self.dropout_rate)

        # Инициализация весов в соответствии с Orthogonal из Keras
        self._init_weights()

        # Аналог флага Keras-модели
        self.built = False

    def _init_weights(self) -> None:
        """
        Orthogonal init для всех полносвязных слоёв.
        Для внутренних слоёв gain = sqrt(2), для финального слоя политики gain = 0.01.
        """
        # Внутренние слои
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

        # Финальный слой политики
        nn.init.orthogonal_(self.read_fc3.weight, gain=float(self.final_layer_gain))
        nn.init.zeros_(self.read_fc3.bias)

    # ------------------------------------------------------------------
    # Эквиваленты tf.math.unsorted_segment_*
    # ------------------------------------------------------------------

    def _unsorted_segment_sum(
            self, data: torch.Tensor, segment_ids: torch.Tensor, num_segments: int
    ) -> torch.Tensor:
        """
        Суммирование сообщений по целевым узлам.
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
        Максимум сообщений по каждому целевому узлу.
        Возвращает тензор [num_segments, F].
        """
        device = data.device
        feat_dim = data.size(1)
        out = torch.full(
            (num_segments, feat_dim),
            -float("inf"),
            dtype=data.dtype,
            device=device,
        )
        for idx in range(num_segments):
            mask = segment_ids == idx
            if torch.any(mask):
                out[idx] = torch.max(data[mask], dim=0).values
        out[torch.isinf(out)] = 0.0
        return out

    def _unsorted_segment_min(
            self, data: torch.Tensor, segment_ids: torch.Tensor, num_segments: int
    ) -> torch.Tensor:
        """
        Минимум сообщений по каждому целевому узлу.
        Возвращает тензор [num_segments, F].
        """
        device = data.device
        feat_dim = data.size(1)
        out = torch.full(
            (num_segments, feat_dim),
            float("inf"),
            dtype=data.dtype,
            device=device,
        )
        for idx in range(num_segments):
            mask = segment_ids == idx
            if torch.any(mask):
                out[idx] = torch.min(data[mask], dim=0).values
        out[torch.isinf(out)] = 0.0
        return out

    # ------------------------------------------------------------------
    # Message passing по графу
    # ------------------------------------------------------------------

    def message_aggregation(self, messages: torch.Tensor) -> torch.Tensor:
        # Небатчевый путь (совместимость с существующим кодом)
        if messages.dim() == 2:  # [E, F]
            if self.aggregation == "sum":
                return self._unsorted_segment_sum(messages, self.outcoming_nodes_tensor, self.n_nodes)
            elif self.aggregation == "min_max":
                agg_max = self._unsorted_segment_max(messages, self.outcoming_nodes_tensor, self.n_nodes)
                agg_min = self._unsorted_segment_min(messages, self.outcoming_nodes_tensor, self.n_nodes)
                return torch.cat([agg_max, agg_min], dim=1)
            else:
                raise ValueError(f"Unsupported aggregation '{self.aggregation}'")

        # Батчевый путь: messages: [B, E, F]
        B, E, F = messages.shape
        idx = self.outcoming_nodes_tensor.view(1, E, 1).expand(B, E, F)

        if self.aggregation == "sum":
            out = messages.new_zeros((B, self.n_nodes, F))
            out.scatter_add_(1, idx, messages)  # суммирование по узлам
            return out

        elif self.aggregation == "min_max":
            out_max = messages.new_full((B, self.n_nodes, F), -float("inf"))
            out_max.scatter_reduce_(1, idx, messages, reduce='amax', include_self=True)

            out_min = messages.new_full((B, self.n_nodes, F), float("inf"))
            out_min.scatter_reduce_(1, idx, messages, reduce='amin', include_self=True)

            counts = messages.new_zeros((B, self.n_nodes, 1))
            counts.scatter_add_(1, idx[:, :, :1], messages.new_ones((B, E, 1)))
            has_messages = counts > 0
            out_max = torch.where(has_messages, out_max, torch.zeros_like(out_max))
            out_min = torch.where(has_messages, out_min, torch.zeros_like(out_min))

            return torch.cat([out_max, out_min], dim=-1)

        else:
            raise ValueError(f"Unsupported aggregation '{self.aggregation}'")

    def message_passing(self, state_input) -> torch.Tensor:
        device = self.msg_fc1.weight.device
        x = state_input if isinstance(state_input, torch.Tensor) \
            else torch.as_tensor(state_input, dtype=torch.float32, device=device)
        x = x.to(device=device, dtype=torch.float32)

        # Нормализация формы: [L] -> [1, L], [B, L] -> [B, L]
        squeezed = False
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeezed = True

        B = x.size(0)
        # [B, n_nodes * num_features] -> [B, n_nodes, num_features]
        node_states = x.view(B, self.n_nodes, self.num_features)

        # Дополнение до node_state_size по последней размерности
        padding_size = self.node_state_size - self.num_features
        if padding_size > 0:
            node_states = F.pad(node_states, (0, padding_size), "constant", 0.0)

        for _ in range(self.message_iterations):
            # Выборка по узлам вдоль dim=1
            incoming_node_states = node_states.index_select(1, self.incoming_nodes_tensor)  # [B, E, F]
            outcoming_node_states = node_states.index_select(1, self.outcoming_nodes_tensor)  # [B, E, F]

            # Формирование сообщений по рёбрам: [B, E, 2F] -> [B, E, F]
            message_inputs = torch.cat([incoming_node_states, outcoming_node_states], dim=-1).to(torch.float32)
            m = _apply_activation(self.msg_fc1(message_inputs), self.activation_fn)
            m = _apply_activation(self.msg_fc2(m), self.activation_fn)  # [B, E, F]

            # Батч-агрегация сообщений к узлам-получателям
            aggregated_messages = self.message_aggregation(m)  # [B, n_nodes, F] или [B, n_nodes, 2F]

            # Обновление состояний узлов
            node_update_input = torch.cat([node_states, aggregated_messages], dim=-1).to(
                torch.float32)  # [B, n_nodes, in]
            u = _apply_activation(self.update_fc1(node_update_input), self.activation_fn)
            u = _apply_activation(self.update_fc2(u), self.activation_fn)
            u = _apply_activation(self.update_fc3(u), self.activation_fn)
            node_states = u

        return node_states[0] if squeezed else node_states

    # ------------------------------------------------------------------
    # Прямой проход (политика)
    # ------------------------------------------------------------------

    def forward(self, state_input) -> torch.Tensor:
        """
        Эквивалент исходного Keras .call().
        Возвращает вектор логитов политики длиной n_nodes * num_actions.
        """
        node_states = self.message_passing(state_input)

        # Голова политики (readout): применяем по последней размерности
        r = self.read_fc1(node_states)  # [B?, n_nodes, H]
        r = _apply_activation(r, self.activation_fn)
        r = self.dropout1(r)
        r = self.read_fc2(r)
        r = _apply_activation(r, self.activation_fn)
        r = self.dropout2(r)
        r = self.read_fc3(r)  # [B?, n_nodes, num_actions]
        policy = _apply_activation(r, self.final_activation_fn)

        if policy.dim() == 2:  # [n_nodes, num_actions] -> как раньше
            return policy.reshape(-1)  # [-1]
        else:  # [B, n_nodes, num_actions]
            B = policy.size(0)
            return policy.reshape(B, -1)

    # Совместимость с исходным кодом Keras
    def call(self, state_input):
        return self.forward(state_input)

    # Совместимость с Keras-моделью; в текущем PyTorch-варианте это no-op
    def build(self, input_shape: Optional[tuple] = None):
        self.built = True

    # Совместимость с кодом агента, который перед сохранением вызывает _set_inputs
    def _set_inputs(self, *args, **kwargs):
        return


@gin.configurable
class DomainActor(nn.Module):
    """
    PyTorch-эквивалент исходной Keras-модели DomainActor.
    Интерфейс (build(), _set_inputs(), call()) сохранён.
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

        # Гиперпараметры
        self.num_features = num_features
        self.hidden_layer_gain = np.sqrt(2.0)
        self.final_layer_gain = 0.01
        self.activation_fn = activation_fn
        self.final_hidden_layer_size = final_hidden_layer_size
        self.first_hidden_layer_size = first_hidden_layer_size
        self.dropout_rate = dropout_rate
        self.final_activation_fn = final_activation_fn
        self.kernel_regularizer = None  # для совместимости

        # Размерности, зависящие от графа
        self.n_nodes = len([i for i in graph.nodes if i != "graph_data"])
        # как в исходном коде: 4 глобальных признака + по num_features на каждый узел
        self.input_size = 4 + self.n_nodes * self.num_features

        # Сеть readout (на уровне домена)
        self.read_fc1 = nn.Linear(self.input_size, self.first_hidden_layer_size)
        self.read_fc2 = nn.Linear(
            self.first_hidden_layer_size, self.final_hidden_layer_size
        )
        self.read_fc3 = nn.Linear(
            self.final_hidden_layer_size, self.n_nodes
        )

        self.dropout1 = nn.Dropout(self.dropout_rate)
        self.dropout2 = nn.Dropout(self.dropout_rate)

        # Инициализируем веса ортогонально
        self._init_weights()

        self.built = False

    def _init_weights(self) -> None:
        # скрытые слои
        for layer in [self.read_fc1, self.read_fc2]:
            nn.init.orthogonal_(layer.weight, gain=float(self.hidden_layer_gain))
            nn.init.zeros_(layer.bias)

        # финальный слой политики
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

        x = self.read_fc1(x)
        x = _apply_activation(x, self.activation_fn)
        x = self.dropout1(x)
        x = self.read_fc2(x)
        x = _apply_activation(x, self.activation_fn)
        x = self.dropout2(x)
        x = self.read_fc3(x)  # [B?, n_nodes]
        x = _apply_activation(x, self.final_activation_fn)

        if squeezed:
            return x.reshape(-1)  # как раньше: [-1]
        return x  # [B, n_nodes]

    # Совместимость с исходным кодом Keras
    def call(self, state_input):
        return self.forward(state_input)

    def build(self, input_shape: Optional[tuple] = None):
        self.built = True

    def _set_inputs(self, *args, **kwargs):
        return
