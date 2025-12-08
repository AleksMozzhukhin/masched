import multiprocessing as mp
import os
import logging
from cfn_stand.config import Config
from cfn_stand.phi_calculator import PhiCalculator
from cfn_stand.logger import init_logger  # Импортируем вашу функцию настройки логгера

# Commands
CMD_CALL = 1
CMD_CLOSE = 2
CMD_GET_ATTR = 3


class CloudpickleWrapper(object):
    def __init__(self, x):
        self.x = x

    def __getstate__(self):
        import cloudpickle
        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob):
        import pickle
        self.x = pickle.loads(ob)


def worker(remote, parent_remote, env_fn_wrapper, config_dict, worker_id, log_dir):
    # 1. Инициализация Config и PhiCalculator (статика)
    Config._config = config_dict
    PhiCalculator.init_from_config()

    # 2. Инициализация логгера для воркера
    log_filename = f"worker_{worker_id}.log"
    full_log_path = os.path.join(log_dir, log_filename)

    # === ИСПРАВЛЕНИЕ ЗДЕСЬ ===
    # Гарантируем, что папка существует, иначе logging упадет
    os.makedirs(os.path.dirname(full_log_path), exist_ok=True)
    # =========================

    # log_level берем из конфига
    log_level = config_dict.log_level
    init_logger(full_log_path, log_level, ['matplotlib'])

    logging.info(f"Worker {worker_id} started. PID: {os.getpid()}")

    parent_remote.close()
    env = env_fn_wrapper.x()
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == CMD_CALL:
                func_name, args, kwargs = data
                func = getattr(env, func_name)
                res = func(*args, **kwargs)
                remote.send(res)
            elif cmd == CMD_GET_ATTR:
                attr_name = data
                remote.send(getattr(env, attr_name))
            elif cmd == CMD_CLOSE:
                remote.close()
                break
    except KeyboardInterrupt:
        logging.info(f"Worker {worker_id} interrupted")
    except Exception as e:
        logging.exception(f"Worker {worker_id} crashed with error: {e}")
    finally:
        remote.close()


class CustomSubprocVecEnv:
    def __init__(self, env_fns):
        self.waiting = False
        self.closed = False
        self.num_envs = len(env_fns)

        # Получаем текущий конфиг
        current_config = Config.config()

        # Определяем папку для логов воркеров.
        # HistoryTracker хранит путь к результатам, используем его или текущую директорию
        # Самый надежный способ - взять директорию из логгера главного процесса,
        # но проще передать текущую рабочую директорию или путь из аргументов.
        # В main.py мы делаем os.chdir? Нет.
        # Мы можем взять путь из Config.log_path, но он относительный.
        # HACK: Возьмем абсолютный путь к папке логов через HistoryTracker (он инициализирован в main)
        from cfn_stand.history import HistoryTracker
        log_dir = HistoryTracker._result_folder

        self.remotes, self.work_remotes = zip(*[mp.Pipe() for _ in range(self.num_envs)])
        self.ps = [
            mp.Process(target=worker, args=(
                work_remote, remote, CloudpickleWrapper(env_fn),
                current_config, i, log_dir
            ))
            for i, (work_remote, remote, env_fn) in enumerate(zip(self.work_remotes, self.remotes, env_fns))
        ]

        for p in self.ps:
            p.daemon = True
            p.start()
        for remote in self.work_remotes:
            remote.close()

    def call_async(self, func_name, args_list=None, kwargs_list=None):
        if args_list is None:
            args_list = [()] * self.num_envs
        if kwargs_list is None:
            kwargs_list = [{}] * self.num_envs

        for remote, args, kwargs in zip(self.remotes, args_list, kwargs_list):
            remote.send((CMD_CALL, (func_name, args, kwargs)))
        self.waiting = True

    def call_wait(self):
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        return results

    def call(self, func_name, args_list=None, kwargs_list=None):
        self.call_async(func_name, args_list, kwargs_list)
        return self.call_wait()

    def call_all(self, func_name, *args, **kwargs):
        return self.call(func_name, [args] * self.num_envs, [kwargs] * self.num_envs)

    def get_attr(self, attr_name):
        for remote in self.remotes:
            remote.send((CMD_GET_ATTR, attr_name))
        return [remote.recv() for remote in self.remotes]

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                try:
                    remote.recv()
                except (OSError, EOFError):
                    pass  # Процесс уже мертв или канал закрыт

        for remote in self.remotes:
            try:
                remote.send((CMD_CLOSE, None))
            except (OSError, BrokenPipeError, EOFError):
                pass  # Процесс уже мертв, не нужно отправлять команду закрытия

        for p in self.ps:
            # Даем процессам время на завершение, если они еще живы
            try:
                p.join(timeout=1)
            except Exception:
                pass

        self.closed = True

    def __del__(self):
        self.close()