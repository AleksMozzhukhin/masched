import os

import yaml
from pydantic import BaseModel, PositiveInt, Field


class PhiConfig(BaseModel):
    cpu_coef: float = 0
    memory_coef: float = 0
    deviation_coef: float = 1
    use_cpu_in_deviation: bool = True
    use_memory_in_deviation: bool = True
    penalty_calculation: str = 'phi'  # 'phi', 'reward'


class MateConfig(BaseModel):
    strict_test_period: int = 0  # 0 means disabled
    detailed_mode: bool = False
    telemetry_enabled: bool = False
    num_envs: int | None = None
    device_preference: str = 'auto'  # 'auto', 'cpu', 'cuda', 'mps'
    episode_duration: int
    episodes: int
    gamma: float
    gae_lambda: float
    reward: str  # 'phi_decrement', 'phi', 'tasks', ...
    reward_computation: str
    constraints: str  # reward_penalty, zero_prob
    penalty: bool
    penalty_type: str = 'if_placed'  # 'if_placed', 'constraints', 'constraints_verbose', 'constraints_verbose_v2', 'legacy'
    penalty_scaling: float = 1.0
    mock_actor: bool = False
    domain_backbone: str = 'mlp'  # 'mlp', 'gnn'
    max_part_estimation_steps: int
    min_weight: float
    max_weight: float
    greedy_epsilon: float
    clip_param: float = 0.12
    entropy_loss_factor: float = 0.0005
    epsilon_decrease_period: int = 1
    epsilon_decrease_value: float = 0.0008
    epsilon_min: float = 0.05
    batch_size: int = 256
    partial_history_size: int = 0
    epochs: int = 3
    max_grad_norm: float = 1.0
    normalize_rewards: bool = False
    hg_use_greedy: bool = False
    device_preference: str = 'cpu'
    message_iterations: int = -1
    max_time_diff: int = 0
    memory_to_state: bool = True
    cpu_to_state: bool = True
    memory_deviation_to_state: bool = False
    cpu_deviation_to_state: bool = False
    normalize_state: bool = True
    reset_normalizers_each_episode: bool = False
    train_task_files: list[str] = Field(default_factory=list)
    train_task_sampling_strategy: str = 'single'  # 'single', 'round_robin', 'uniform', 'weighted'
    train_task_weights: list[float] = Field(default_factory=list)
    validation_task_files: list[str] = Field(default_factory=list)
    save_intermediate_checkpoints: bool = False
    checkpoint_every_n_episodes: int = 0  # 0 means use plot_period
    phi_calculation_moment: str = 'cur_tasks_finish'  # 'task_spawn', 'task_finish', 'cur_tasks_finish'
    phi_final_interval: str = 'last_deadline'  # 'last_deadline', 'last_finish_or_spawn', 'last_finish'
    state_time_diff: int = 0
    reward_time_diff: int = 0


class GreedyConfig(BaseModel):
    alpha: float = 0.5
    beta: float = 0.5


class SlConfig(BaseModel):
    model_type: str = 'mlp'  # 'mlp', 'hybrid_gnn'
    bc_epochs: int = 10
    dagger_rounds: int = 0
    dagger_epochs: int = 3
    batch_size: int = 256
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    dropout_rate: float = 0.15
    gradient_clip_norm: float = 1.0
    domain_loss_weight: float = 1.0
    hg_loss_weight: float = 1.0
    device_preference: str = 'auto'
    seed: int = 1437
    save_datasets: bool = True
    save_intermediate_checkpoints: bool = False
    checkpoint_every_n_epochs: int = 1
    train_task_files: list[str] = Field(default_factory=list)
    validation_task_files: list[str] = Field(default_factory=list)
    diagnostic_task_files: list[str] = Field(default_factory=list)
    selection_metric: str = 'phi'
    evaluate_every_n_epochs: int = 1
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0
    label_smoothing: float = 0.0
    keep_best_model: bool = True
    teacher_source: str = 'greedy'  # 'greedy', 'rl_checkpoint', 'sl_checkpoint'
    teacher_model_dir: str = ''
    teacher_label_mode: str = 'hard'  # 'hard', 'soft'
    teacher_strategy: str = 'greedy'  # 'greedy', 'stochastic'
    teacher_top_k: int = 1
    teacher_temperature: float = 1.0
    teacher_hg_label_mode: str = 'hard'  # 'hard', 'soft_rank'
    dagger_sampling_strategy: str = 'all'  # 'all', 'disagreement_only', 'prioritized'
    dagger_priority_bonus: int = 0
    dagger_hg_l1_threshold: float = 0.25


class YamlConfig(BaseModel):
    algorithm: str
    path_calculator: str
    phi: str
    iterations: PositiveInt
    plot_period: int
    log_path: str
    log_level: str
    debug_check_cycles: int
    store_hashweights: int
    store_nexthops: int
    mate: MateConfig
    greedy: GreedyConfig | None = None
    sl: SlConfig | None = None
    phi_calculator: PhiConfig


class Config:
    _config: YamlConfig | None = None

    @classmethod
    def load_config(cls, path_to_folder: str) -> None:
        with open(os.path.join(path_to_folder, 'config.yaml'), 'r') as f:
            config_dict = yaml.load(f, Loader=yaml.Loader)

        cls._config = YamlConfig.model_validate(config_dict)

    @classmethod
    def load_config_from_dict(cls, config_dict: dict) -> None:
        cls._config = YamlConfig.model_validate(config_dict)

    @classmethod
    def config(cls) -> YamlConfig | None:
        return cls._config
