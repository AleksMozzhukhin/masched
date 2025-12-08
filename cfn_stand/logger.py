import yaml
import logging
import logging.config


def _disable_loggers(loggers: list[str]) -> None:
    """
    Disable propagation and set warning level for chosen loggers
    """
    for l in loggers:
        try:
            logging.getLogger(l).propagate = False
            logging.getLogger(l).setLevel(logging.WARNING)
        except AttributeError:
            # no such logger exists
            pass


def init_logger(log_path: str, log_level: str, disable_list: list[str]):
    # Сбрасываем корневой логгер, удаляя все существующие хендлеры
    # Это предотвращает дублирование, если init_logger вызывается повторно
    # или если IDE/библиотеки уже добавили свои хендлеры.
    root = logging.getLogger()
    if root.handlers:
        for handler in root.handlers[:]:
            root.removeHandler(handler)

    yaml_config = f"""
      version: 1
      disable_existing_loggers: false
      formatters:
        simple:
          format: '%(asctime)s.%(msecs)03d| %(levelname)-8s| %(name)40s:%(lineno)-4s| %(funcName)-35s| %(message)s'
          datefmt: '%Y.%m.%d-%H:%M:%S'
        simplest:
          format: '%(levelname)-8s| %(message)s'
      handlers:
        stdout_console:
          class: logging.StreamHandler
          level: {log_level}
          formatter: simplest
          stream: ext://sys.stdout
        file:
          class: logging.FileHandler
          level: {log_level}
          formatter: simple
          filename: {log_path}
          encoding: utf8
      root:
        level: DEBUG
        handlers:
          - stdout_console
          - file
    """
    log_level_to_disable_var = {'debug': logging.NOTSET,
                                'info': logging.DEBUG,
                                'warning': logging.INFO,
                                'error': logging.WARNING,
                                'critical': logging.ERROR}
    dict_config = yaml.load(yaml_config, Loader=yaml.Loader)
    logging.captureWarnings(True)
    _disable_loggers(disable_list)
    logging.config.dictConfig(dict_config)
    logging.disable(log_level_to_disable_var[log_level.lower()])
