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
    """
    Subprocess worker: создаёт свою env и обрабатывает команды от главного процесса.
    Если воркер падает, отправляет структурированную ошибку обратно.
    """
    import traceback

    # Важно: воркеру не нужна "parent" сторона pipe
    try:
        parent_remote.close()
    except Exception:
        pass

    # 1) Инициализация глобальных синглтонов/конфига в subprocess
    try:
        Config._config = config_dict
        PhiCalculator.init_from_config()

        from cfn_stand.history import HistoryTracker
        if not log_dir:
            log_dir = os.getcwd()
        os.makedirs(log_dir, exist_ok=True)
        HistoryTracker.set_result_folder(log_dir)

        # 2) Логгер воркера
        log_filename = f"worker_{worker_id}.log"
        full_log_path = os.path.join(log_dir, log_filename)
        os.makedirs(os.path.dirname(full_log_path), exist_ok=True)

        log_level = getattr(config_dict, "log_level", "INFO")
        init_logger(full_log_path, log_level, ['matplotlib'])
        logging.getLogger(__name__).info(f"Worker[{worker_id}] initialized")
    except Exception:
        # Если упали ещё на инициализации — дальше работать невозможно
        try:
            remote.send({
                "__vecenv_exception__": True,
                "worker_id": worker_id,
                "where": "worker_init",
                "traceback": traceback.format_exc(),
            })
        except Exception:
            pass
        try:
            remote.close()
        except Exception:
            pass
        return

    # 3) Создаём env внутри subprocess
    try:
        env = env_fn_wrapper.x()
    except Exception:
        try:
            remote.send({
                "__vecenv_exception__": True,
                "worker_id": worker_id,
                "where": "env_create",
                "traceback": traceback.format_exc(),
            })
        except Exception:
            pass
        try:
            remote.close()
        except Exception:
            pass
        return

    # 4) Главный цикл команд
    try:
        while True:
            try:
                cmd, data = remote.recv()
            except EOFError:
                # главный процесс умер/закрыл pipe
                break

            if cmd == CMD_CALL:
                func_name, args, kwargs = data
                try:
                    result = getattr(env, func_name)(*args, **kwargs)
                    remote.send(result)
                except Exception:
                    remote.send({
                        "__vecenv_exception__": True,
                        "worker_id": worker_id,
                        "where": f"call:{func_name}",
                        "traceback": traceback.format_exc(),
                    })

            elif cmd == CMD_GET_ATTR:
                attr_name = data
                try:
                    remote.send(getattr(env, attr_name))
                except Exception:
                    remote.send({
                        "__vecenv_exception__": True,
                        "worker_id": worker_id,
                        "where": f"get_attr:{attr_name}",
                        "traceback": traceback.format_exc(),
                    })

            elif cmd == CMD_CLOSE:
                try:
                    if hasattr(env, "close"):
                        env.close()
                finally:
                    try:
                        remote.close()
                    except Exception:
                        pass
                    break

            else:
                remote.send({
                    "__vecenv_exception__": True,
                    "worker_id": worker_id,
                    "where": "unknown_cmd",
                    "traceback": f"Unknown cmd={cmd}",
                })

    except KeyboardInterrupt:
        pass
    except Exception:
        logging.getLogger(__name__).exception("Worker loop crashed")
    finally:
        try:
            remote.close()
        except Exception:
            pass


class CustomSubprocVecEnv:
    def __init__(self, env_fns):
        self.waiting = False
        self.closed = False
        self.num_envs = len(env_fns)

        # Получаем текущий конфиг
        current_config = Config.config()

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

        # гарантируем, что папка для логов существует (на всякий случай)
        os.makedirs(log_dir, exist_ok=True)

        for i, p in enumerate(self.ps):
            p.daemon = True
            p.start()
            logging.info(
                f"Started worker[{i}] pid={p.pid}"
            )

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

    def _raise_if_worker_error(self, obj):
        if isinstance(obj, dict) and obj.get("__vecenv_exception__"):
            wid = obj.get("worker_id", "?")
            where = obj.get("where", "?")
            tb = obj.get("traceback", "")
            raise RuntimeError(f"Subprocess env[{wid}] error at {where}:\n{tb}")

    def call_wait(self):
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        for r in results:
            self._raise_if_worker_error(r)
        return results

    def call(self, func_name, args_list=None, kwargs_list=None):
        self.call_async(func_name, args_list, kwargs_list)
        return self.call_wait()

    def call_all(self, func_name, *args, **kwargs):
        return self.call(func_name, [args] * self.num_envs, [kwargs] * self.num_envs)

    def get_attr(self, attr_name):
        for remote in self.remotes:
            remote.send((CMD_GET_ATTR, attr_name))
        results = [remote.recv() for remote in self.remotes]
        for r in results:
            self._raise_if_worker_error(r)
        return results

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
