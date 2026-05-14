# Генератор нагрузки

Файл генератора: `generate_tasks_dataset.py`

Он создает набор задач для эксперимента и записывает результат в выбранную папку.

## Что получится

- `tasks.json` - задачи для запуска эксперимента
- `tasks_generation_schedule.json` - расписание, по которому задачи были собраны
- `tasks_generation_config.yaml` - параметры запуска генератора

## Запуск

Из корня репозитория:

`cd "/Users/nikiteslyuk/Documents/ВУЗ/Учеба/Диплом/masched"`

Базовый пример:

`.venv/bin/python generate_tasks_dataset.py generator/my_experiment --template-experiment data_examples/corner_exp6 --target-tasks 420 --cpu-load 0.92 --memory-load 0.90 --duration-min 380 --duration-max 520 --size-min 2000 --size-max 3400 --slack 1.15 --seed 333`

Если файлы уже есть и их нужно заменить:

`--overwrite`

## Главные параметры

- `experiment_folder` - куда сохранить результат
- `--template-experiment` - откуда взять топологию и конфиги
- `--target-tasks` - примерное число задач
- `--cpu-load` - целевая загрузка вычислителей
- `--memory-load` - целевая загрузка памяти
- `--duration-min`, `--duration-max` - длительность вычисления
- `--size-min`, `--size-max` - размер передачи по сети
- `--slack` - запас времени до дедлайна
- `--seed` - повторяемость генерации
- `--overwrite` - перезаписать старые файлы

## Как менять нагрузку

Для нагрузки на вычислители:

- увеличить `--cpu-load`
- увеличить `--duration-min` и `--duration-max`
- увеличить `--target-tasks`

Для нагрузки на сеть:

- увеличить `--size-min`
- увеличить `--size-max`
- уменьшить `--slack`, если нужны более жесткие дедлайны

## Готовые примеры

Тяжелая сеть, легкий CPU:

`.venv/bin/python generate_tasks_dataset.py generator/corner_exp6_net_heavy_cpu_light --template-experiment data_examples/corner_exp6 --preset base --target-tasks 420 --cpu-load 0.45 --memory-load 0.75 --duration-min 120 --duration-max 170 --size-min 2000 --size-max 3400 --slack 1.25 --seed 111 --overwrite`

Тяжелый CPU, легкая сеть:

`.venv/bin/python generate_tasks_dataset.py generator/corner_exp6_cpu_heavy_net_light --template-experiment data_examples/corner_exp6 --preset base --target-tasks 420 --cpu-load 0.92 --memory-load 0.82 --duration-min 380 --duration-max 520 --size-min 80 --size-max 350 --slack 1.20 --seed 222 --overwrite`

Тяжелая сеть и тяжелый CPU:

`.venv/bin/python generate_tasks_dataset.py generator/corner_exp6_heavy_balanced --template-experiment data_examples/corner_exp6 --preset base --target-tasks 420 --cpu-load 0.92 --memory-load 0.90 --duration-min 380 --duration-max 520 --size-min 2000 --size-max 3400 --slack 1.15 --seed 333 --overwrite`

## Ошибки

`ModuleNotFoundError: No module named 'yaml'`

Запусти через `.venv/bin/python`, а не через обычный `python3`.

`topology.gml was not found`

Укажи шаблон через `--template-experiment`.

Файлы уже существуют

Добавь `--overwrite`.

## Коротко

CPU: `--cpu-load`, `--duration-min`, `--duration-max`

Сеть: `--size-min`, `--size-max`, `--slack`

Повторяемость: `--seed`
