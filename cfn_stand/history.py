import os
import json
import copy
from collections import defaultdict

import numpy as np
import torch

from cfn_stand.config import Config


class TensorEncoder(json.JSONEncoder):
    def default(self, obj):
        # numpy arrays
        if isinstance(obj, np.ndarray):
            return obj.tolist()

        # numpy scalar types (иначе json падает на np.int64/np.float64)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)

        # torch tensors
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()

        # sets -> list
        if isinstance(obj, set):
            return list(obj)

        return super().default(obj)


class HistoryTracker:
    _result_folder = "."

    @classmethod
    def set_result_folder(cls, folder: str):
        cls._result_folder = folder

    def __init__(self):
        cfg = Config.config()
        self._plot_period = int(getattr(cfg, "plot_period", 1) or 1)
        self._iteration = 0
        self._history = defaultdict(list)
        self._enabled = True

    def set_plot_period(self, plot_period: int):
        self._plot_period = int(plot_period) if plot_period is not None else 0

    def disable(self):
        self._enabled = False

    def add_value(self, name: str, value):
        if not self._enabled:
            return
        self._history[name].append(copy.deepcopy(value))

    def _save_to_file(self, start: int, end: int):
        if not self._enabled:
            return

        os.makedirs(self._result_folder, exist_ok=True)

        for name, values in self._history.items():
            file_name = f"{name}_{start}-{end}.json"
            path = os.path.join(self._result_folder, file_name)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(values, f, cls=TensorEncoder)

        # очищаем буфер после успешного сохранения
        self._history = defaultdict(list)

    def end_iteration(self):
        # важно: инкрементируем итерацию всегда, чтобы диапазоны имен файлов были корректными
        self._iteration += 1
        if (not self._enabled) or self._plot_period <= 0:
            return

        if self._iteration % self._plot_period == 0:
            # сохраняем ровно блок plot_period эпизодов: [iteration-plot_period ... iteration-1]
            start = self._iteration - self._plot_period
            end = self._iteration - 1
            self._save_to_file(start, end)

    def flush(self):
        """Сохранить хвост, если эпизодов меньше plot_period."""
        if not self._enabled:
            return
        if not self._history:
            return
        n = max((len(v) for v in self._history.values()), default=0)
        if n <= 0:
            return
        start = self._iteration - n
        end = self._iteration - 1
        self._save_to_file(start, end)
