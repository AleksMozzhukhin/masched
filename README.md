# MASCHED

MASCHED -- экспериментальный программный комплекс для моделирования и
исследования алгоритмов назначения потока вычислительных работ на узлы
вычислительной сети. Проект включает дискретно-событийную среду моделирования,
базовые алгоритмы планирования, иерархическое обучение с подкреплением,
обучение с учителем, генерацию наборов работ, подбор гиперпараметров и средства
профилирования производительности.

Основная постановка: в систему поступает поток работ. Для каждой работы заданы
узел появления входных данных, момент поступления, относительный директивный
срок, вычислительная сложность, требование к оперативной памяти и объем входных
данных. До начала выполнения входные данные передаются на выбранный узел
исполнения. На каждом узле используется локальный планировщик EDF с вытеснением.
Работа отклоняется, если не существует узла, размещение на котором не нарушит
директивный срок этой работы и директивные сроки ранее размещенных, но еще не
завершенных работ.

## Реализованные Компоненты

- Дискретно-событийное моделирование поступления работ, передачи данных,
  выполнения под EDF, занятости ресурсов и нарушений директивных сроков.
- Загрузка сетевой топологии из GML-файлов с учетом вычислительной мощности,
  объема памяти, доменной принадлежности узлов и пропускных способностей
  каналов.
- Поиск маршрутов и расчет стоимости путей через
  `cfn_stand.paths.mcp_dijkstra.MCPCalculator`.
- Расчет целевой функции через
  `cfn_stand.phi_calculator.PhiCalculator`.
- Детерминированный жадный базовый алгоритм:
  `cfn_stand.algorithm.GreedyAlgorithm`.
- Иерархическое обучение с подкреплением на основе PPO:
  `cfn_stand.algorithm.MateAlgorithm`.
- Обучение с учителем и DAgger:
  `cfn_stand.algorithm.SLAlgorithm`.
- Модели обучения с учителем на основе MLP и гибридной GNN.
- Учителя для обучения с учителем: жадный алгоритм, контрольная точка RL,
  контрольная точка SL.
- Жесткие метки, мягкие метки и мягкие ранговые метки для имитационного
  обучения.
- Выбор лучшей модели по проверочному набору и досрочная остановка обучения с
  учителем.
- Параллельные среды моделирования для обучения с подкреплением.
- Встроенная телеметрия времени выполнения и внешние скрипты замера
  производительности.
- Подбор гиперпараметров с помощью Optuna.
- Генерация наборов работ по заданной топологии и целевой нагрузке.

## Структура Репозитория

```text
cfn_stand/                  Основная среда, алгоритмы, структуры данных
cfn_stand/algorithm/mate/   PPO-агенты и логика RL-среды
cfn_stand/algorithm/sl/     Наборы данных, модели и runner для SL
cfn_stand/paths/            Реализации расчета маршрутов
cfn_stand/data_structures/  Схемы работ, топологий и потоков
data_examples/              Папки экспериментов: конфиги, топологии, работы
generator/                  Вспомогательные средства генерации нагрузки
task_schedule/              Генератор работ через построение допустимого расписания
partition/                  Утилиты разбиения топологии на домены
scripts/                    Вспомогательные экспериментальные скрипты
main.py                     Основная точка входа для запуска экспериментов
optuna_tune.py              Запуск подбора гиперпараметров
benchmark_run.py            Запуск замеров производительности
generate_tasks_dataset.py   Обертка для воспроизводимой генерации наборов работ
requirements.txt            Зависимости для Linux/CUDA
requirements_mac.txt        Зависимости для macOS/CPU/MPS
```

## Требования

Рекомендуется Python 3.10 или новее. В коде используются аннотации типов
современного Python и модели Pydantic v2.

Установка для macOS, CPU или Apple Silicon MPS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements_mac.txt
```

Установка для Linux с CUDA 12.8-совместимыми сборками PyTorch:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Для анализа производительности дополнительно могут использоваться `cProfile`,
`py-spy`, NVIDIA Nsight Systems (`nsys`) и TensorBoard.

## Формат Папки Эксперимента

Каждый эксперимент запускается из отдельной директории с входными данными и
конфигурацией. Примеры таких директорий находятся в `data_examples/`.

Обязательные файлы:

- `config.yaml` -- конфигурация эксперимента и алгоритма.
- `topology.gml` -- ориентированный мультиграф в формате GML.
- `tasks.json` -- основной набор работ.
- `logging.yaml` -- конфигурация стандартного модуля `logging`.

Дополнительные файлы:

- `tasks_*.json` -- обучающие, проверочные, диагностические или тестовые наборы
  работ, подключаемые через `config.yaml`.
- `split_manifest.json` и метаданные генерации -- служебные файлы, описывающие
  разбиение или способ генерации наборов работ.

### Формат Топологии

`topology.gml` читается с помощью NetworkX. Каждый узел должен содержать:

- `label` -- идентификатор узла, используемый в файлах работ.
- `max_cpu` -- вычислительная мощность узла.
- `max_memory` -- объем оперативной памяти узла.
- `domain_id` -- идентификатор домена для иерархических агентов.

Каждое ребро может содержать:

- `bandwidth` -- пропускную способность канала.
- `current_bandwidth` -- начальную занятую пропускную способность, обычно `0`.

Если служебные поля `cpu`, `memory` и `link_traffic` отсутствуют, загрузчик
инициализирует их автоматически.

### Формат Работ

`tasks.json` представляет собой JSON-массив. Пример одной работы:

```json
{
  "start_node": "12",
  "start_time": 0,
  "max_response": 572,
  "cpu": 10880124,
  "memory": 3954,
  "size": 1695,
  "splittable": false,
  "task_id": "487",
  "forced_dst_node": "5"
}
```

Основные поля постановки:

- `start_node` -- узел появления входных данных.
- `start_time` -- момент поступления работы.
- `max_response` -- относительный директивный срок, отсчитываемый от
  `start_time`.
- `cpu` -- вычислительная сложность работы.
- `memory` -- требование к оперативной памяти во время выполнения.
- `size` -- объем входных данных, которые необходимо передать.

Служебные поля:

- `task_id` -- устойчивый идентификатор работы для журналов и диагностики.
- `forced_dst_node` -- метка узла исполнения, используемая при работе с
  заранее построенными расписаниями или mock-режимом.
- `forced_dst_node_split` -- метка разбиения для устаревшего режима делимых
  работ.
- `splittable` -- устаревшее поле; в актуальных экспериментах ВКР используются
  неделимые работы.

## Запуск Экспериментов

Общий вид команды:

```bash
python main.py <experiment_folder> -n <run_name> [options]
```

Быстрый проверочный запуск обучения с учителем:

```bash
python main.py data_examples/corner_hybrid_smoke -n sl_smoke --device cpu
```

Запуск жадного базового алгоритма:

```bash
python main.py data_examples/rhombus_greedy -n greedy_rhombus --device cpu
```

Запуск обучения с подкреплением:

```bash
python main.py data_examples/cave_man -n rl_cave_man --episodes 20 --device cpu --num-envs 1 --strict-test 5
```

Запуск обучения с учителем для MLP и hybrid GNN:

```bash
python main.py data_examples/corner -n sl_corner_mlp --device cpu
python main.py data_examples/corner_hybrid_gnn -n sl_corner_hybrid_gnn --device cpu
```

Запуск с загрузкой сохраненной модели:

```bash
python main.py data_examples/corner -n continue_from_checkpoint -m <path_to_saved_model_dir> --device cpu
```

Алгоритм выбирается полем `algorithm` в `config.yaml`. Поддерживаемые значения:

- `cfn_stand.algorithm.GreedyAlgorithm`
- `cfn_stand.algorithm.MateAlgorithm`
- `cfn_stand.algorithm.SLAlgorithm`
- `cfn_stand.algorithm.DummyAlgorithm`

## Флаги `main.py`

| Флаг | Назначение |
| --- | --- |
| `experiment_folder` | Папка с `config.yaml`, `tasks.json`, `topology.gml` и `logging.yaml`. |
| `-n`, `--name` | Префикс запуска. Результаты записываются в `<name>_<timestamp>`. |
| `-m`, `--model` | Папка с сохраненной моделью или контрольной точкой. |
| `--strict-test N` | Последовательная проверка на полном наборе каждые `N` эпизодов; `0` отключает проверку. |
| `--episodes N` | Переопределяет `mate.episodes` для RL-экспериментов. |
| `--detailed` | Включает подробный режим: проверка каждый эпизод и расширенное сохранение метрик. |
| `--device {auto,cpu,cuda,mps}` | Предпочитаемое устройство обучения. |
| `--num-envs VALUE` | Число параллельных сред; `none`, `null` или `default` оставляют значение из конфига. |
| `--telemetry` | Включает запись телеметрии времени выполнения. |

## Конфигурация

Основные поля верхнего уровня `config.yaml`:

| Поле | Назначение |
| --- | --- |
| `algorithm` | Import path класса алгоритма планирования. |
| `path_calculator` | Import path реализации расчета маршрутов. |
| `phi` | Import path функции расчета целевой функции. |
| `iterations` | Число итераций контроллера; в экспериментах ВКР используется `1`. |
| `plot_period` | Периодичность сохранения метрик. |
| `log_path` | Имя файла журнала внутри папки результатов. |
| `log_level` | Уровень логирования. |
| `mate` | Параметры RL/PPO и общие параметры моделирования. |
| `sl` | Параметры обучения с учителем. |
| `greedy` | Весовые коэффициенты жадного алгоритма. |
| `phi_calculator` | Коэффициенты целевой функции и режим учета штрафов. |

Важные поля секции `mate`:

| Поле | Назначение |
| --- | --- |
| `episode_duration` | Модельная длительность одного эпизода. |
| `episodes` | Число эпизодов обучения с подкреплением. |
| `gamma` | Коэффициент дисконтирования. |
| `gae_lambda` | Параметр GAE. |
| `reward` | Базовая величина вознаграждения, например `phi_decrement`. |
| `reward_computation` | Способ преобразования вознаграждения, например `value` или `change`. |
| `constraints` | Режим обработки ограничений. |
| `penalty`, `penalty_type`, `penalty_scaling` | Параметры расчета штрафов. |
| `domain_backbone` | Архитектура доменного агента: `mlp` или `gnn`. |
| `clip_param` | Параметр отсечения PPO. |
| `entropy_loss_factor` | Коэффициент энтропийной регуляризации. |
| `batch_size`, `epochs`, `max_grad_norm` | Параметры оптимизации PPO. |
| `num_envs` | Число параллельных сред моделирования. |
| `device_preference` | Предпочитаемое устройство: `auto`, `cpu`, `cuda` или `mps`. |
| `train_task_files`, `validation_task_files` | Файлы обучающих и проверочных наборов работ. |
| `phi_calculation_moment`, `phi_final_interval` | Правила выбора момента расчета целевой функции. |

Важные поля секции `sl`:

| Поле | Назначение |
| --- | --- |
| `model_type` | Тип модели обучения с учителем: `mlp` или `hybrid_gnn`. |
| `bc_epochs` | Число эпох поведенческого клонирования. |
| `dagger_rounds`, `dagger_epochs` | Число раундов DAgger и эпох обучения на каждом раунде. |
| `batch_size`, `learning_rate`, `weight_decay`, `dropout_rate` | Параметры оптимизации. |
| `domain_loss_weight`, `hg_loss_weight` | Веса функций потерь доменных и верхнеуровневого агентов. |
| `train_task_files`, `validation_task_files`, `diagnostic_task_files` | Файлы разбиений наборов работ. |
| `selection_metric` | Метрика выбора лучшей контрольной точки, обычно `phi`. |
| `evaluate_every_n_epochs` | Периодичность проверки модели. |
| `early_stopping_patience`, `early_stopping_min_delta` | Параметры досрочной остановки. |
| `teacher_source` | Источник учителя: `greedy`, `rl_checkpoint` или `sl_checkpoint`. |
| `teacher_model_dir` | Папка контрольной точки RL/SL-учителя. |
| `teacher_label_mode` | Режим меток учителя: `hard` или `soft`. |
| `teacher_top_k`, `teacher_temperature` | Параметры мягких меток. |
| `teacher_hg_label_mode` | Режим меток верхнеуровневого агента: `hard` или `soft_rank`. |
| `dagger_sampling_strategy` | Режим отбора примеров DAgger: `all`, `disagreement_only` или `prioritized`. |
| `dagger_hg_l1_threshold` | Порог расхождения распределений верхнеуровневого агента. |

## Структура Результатов

Каждый запуск создает папку результатов внутри папки эксперимента:

```text
<experiment_folder>/<run_name>_<YYYY-MM-DD,HH-MM-SS>/
```

В нее копируются входные файлы, записываются `experiment.log`, сериализованные
истории метрик и результаты конкретного алгоритма.

Типичные результаты обучения с учителем:

```text
iteration0/model/                 Сохраненные контрольные точки модели
iteration0/sl_training_history.json
iteration0/sl_validation_history.json
iteration0/sl_best_validation.json
iteration0/sl_eval_metrics.json
iteration0/sl_dataset_history.json
greedy_baseline/baseline_metrics.json
```

Для обучения с подкреплением сохраняются истории метрик, контрольные точки
политик в `iteration0/model/` и, при использовании `--telemetry`, записи
телеметрии.

Просмотр журнала текущего запуска:

```bash
tail -f <experiment_folder>/<run_name>_*/experiment.log
```

## Генерация Наборов Работ

Рекомендуемая обертка над генератором допустимого расписания --
`generate_tasks_dataset.py`.

Пример:

```bash
python generate_tasks_dataset.py data_examples/new_corner \
  --template-experiment data_examples/corner \
  --preset base \
  --target-tasks 1500 \
  --seed 42
```

Основные флаги:

| Флаг | Назначение |
| --- | --- |
| `--template-experiment` | Папка-источник для `topology.gml`, `config.yaml` и `logging.yaml`. |
| `--preset {light,base,heavy,stress}` | Базовый профиль нагрузки. |
| `--target-tasks N` | Приближенное число генерируемых работ. |
| `--time-horizon T` | Явное задание горизонта генерации вместо `--target-tasks`. |
| `--cpu-load`, `--memory-load` | Целевые уровни загрузки процессора и памяти. |
| `--duration-min`, `--duration-max` | Границы вычислительной длительности работ. |
| `--size-min`, `--size-max` | Границы объема входных данных. |
| `--slack` | Коэффициент расширения директивного интервала. |
| `--dirmode {random,symmetric}` | Режим генерации директивных интервалов. |
| `--overwrite` | Разрешает перезапись уже существующих файлов генерации. |

Низкоуровневый генератор можно вызвать напрямую:

```bash
python task_schedule/main.py <generation_folder> --dirmode random --seed 42
```

`generation_folder` должен содержать `topology.gml` и конфигурационный файл
генератора `config.yaml`.

## Подбор Гиперпараметров

Базовый запуск Optuna:

```bash
python optuna_tune.py <experiment_folder> --n-trials 20
```

Пример подбора параметров обучения с учителем по проверочному значению целевой
функции:

```bash
python optuna_tune.py data_examples/corner \
  --n-trials 30 \
  --metric sl_best_validation_phi \
  --output-dir data_examples/corner/optuna_runs_sl
```

Поддерживаемые целевые метрики:

- `phi`
- `penalty`
- `phi_minus_penalty`
- `sl_best_validation_phi`

Файл области поиска задается в YAML:

```yaml
search_space:
  sl.learning_rate:
    type: float
    low: 1.0e-5
    high: 1.0e-3
    log: true
  sl.batch_size:
    type: categorical
    choices: [64, 128, 256]
```

Результаты сохраняются в `optuna_runs/` или в папку, заданную флагом
`--output-dir`. Внутри создаются папки отдельных попыток, `best_config.yaml` и
`best_summary.json`.

## Замеры Производительности

Для измерения времени выполнения, получения cProfile-отчетов и разбора значений
целевой функции во времени используется `benchmark_run.py`.

Примеры:

```bash
python benchmark_run.py data_examples/cave_man -n perf_cpu --episodes 50 --device cpu
python benchmark_run.py data_examples/cave_man -n perf_12env --episodes 50 --num-envs 12 --device cpu --telemetry --parse-phi
python benchmark_run.py data_examples/cave_man -n perf_profile --episodes 10 --num-envs 1 --profile --top-n 30
```

Результаты замеров сохраняются в:

```text
<experiment_folder>/benchmark_<name>_<timestamp>/
```
