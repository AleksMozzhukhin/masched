# Build and run

Usage of virtualenv is preferred:  

pip install virtualenv  
virtualenv -p python3.9 path_to_env  
source path_to_env/bin/activate    
pip install --upgrade pip  
pip install -r requirements.txt  
python main.py <path_to_folder> -n <name>

The folder must contain all input data for the experiment, detailed below. Examples of such folders are present in **data_examples**.

After the experiment finishes, the specified folder will contain a new folder, which is named as <name>_<experiment_start_time>. It contains all the outputs of the experiment as json files. They are named as **<parameter_name>_<episode1>-<episode2>.json** - this means all the values of the parameter "parameter name" for episodes in the interval [episode1 ; episode2] organized as a list of lists, one list per episode.

File plot.py can be used to display the results in various formats, but it is not automated and must be edited manually for each result and display format.

# Hyperparameter tuning (Optuna)

Optuna tuning runs multiple trials and searches for better hyperparameters for Mate/PPO.  
Default objective: minimize `phi` from the final schedule.

Basic usage:

python optuna_tune.py <path_to_folder> --n-trials 30

Optional search space file (YAML):

```yaml
search_space:
  mate.greedy_epsilon:
    type: float
    low: 0.05
    high: 0.6
  mate.clip_param:
    type: float
    low: 0.05
    high: 0.3
  mate.entropy_loss_factor:
    type: float
    low: 1e-5
    high: 1e-2
    log: true
  mate.epsilon_min:
    type: float
    low: 0.01
    high: 0.2
  mate.batch_size:
    type: int
    low: 128
    high: 512
    step: 128
```

Results are stored in `<path_to_folder>/optuna_runs`, with per-trial folders and a `best_config.yaml`.

# Input data format explanation

### topology.gml

Topology file is in gml format.

### tasks.json

This json is a list of all tasks present throughout the experiment.

### config.yaml

This file holds config for the experiment input data located in the folder. Values explanation:  
**plot_period** - the results are saved to disk with a period of this amount of episodes to not use too much memory  
**iterations** - amount of algorithm iterations (currently should always be 1) 
**log_path** - path to output file with log  
**log_level** - logging level  
**algorithm** - python import paths to implementation of the algorithm. These paths must be importable from main.py. This parameter is used to choose what algorithm to run without changing the source. Available algorithms: **cfn_stand.algorithm.GreedyAlgorithm**, **cfn_stand.algorithm.MateAlgorithm**.
**path_calculator** - python import paths to implementation of the path calculator. These paths must be importable from main.py. This parameter is used to choose what algorithm to run without changing the source. Available algorithms: **cfn_stand.paths.mcp_dijkstra.MCPCalculator**.
**phi** - python import path to phi function that should be used. These paths must be importable from main.py. There are two available: cfn_stand.phi_calculator.PhiCalculator.calculate_phi and cfn_stand.phi_calculator.PhiCalculator.calculate_max_value  

**mate** - section related to MateAlgorithm. Only essential parameters are listed, other parameters are unused  
 - **episodes** - number of episodes  
 - **gamma**, **gae_lambda** - reward estimation parameters  
 - **min_weight**, **max_weight** - minimum and maximum random weights the algorithm starts with  
 - **reward** - how to calculate reward. This parameter is passed to Environment's **base_reward** parameter. It can be 'phi', 'min_max' or anything else the algorithm supports (refer for **compute_reward_measure** function)  
 - **reward_computation** - how reward is assigned to the algorithm. It can be either 'change' (difference between previous reward and current reward) or 'value' (negative raw reward value)  
 - **constraints** - how the constraints are handled. Should always be **zero_prob**.  
 - **penalty** - true/false, whether the penalty is calculated at all  
 - **penalty_type** - how to calculate penalty. **if_placed** and **constraints_verbose_v2** are main ways to calculate it. Refer to function **calculate_penalty** in **domain_environment.py**.   
 - **penalty_scaling** - final value of the penalty is multiplied by this value  
 - **mock_actor** - special mode that can be used if the tasks.json file has fields "forced_dst_node". This mode will place each task on specified node  
 - **max_part_estimation_steps** - used for splittable tasks only  
 - **greedy_epsilon** - value of epsilon for epsilon-greedy strategy. When set to x, the algorithm has 1-x probability to immediately choose an action with the highest probability, instead of rolling a random value  
 - **clip_param** - PPO clipping parameter  
 - **entropy_loss_factor** - coefficient for entropy bonus  
 - **epsilon_decrease_period**, **epsilon_decrease_value**, **epsilon_min** - epsilon-greedy schedule  
 - **batch_size**, **partial_history_size**, **epochs**, **max_grad_norm**, **normalize_rewards**, **hg_use_greedy**, **device_preference** - PPO/agent settings  
 - **max_time_diff** - related to state calculation  
 - **memory_to_state**, **cpu_to_state**, **memory_deviation_to_state**, **cpu_deviation_to_state** - whether to add the specified parameter of the nodes into state  
 - **normalize_state** - if true, the values of the final state are normalized  
 - **phi_calculation_moment**, **phi_final_interval**, **state_time_diff**, **reward_time_diff** - related to phi and reward calculation  

**greedy** - section related to greedy algorithm. Specifies weight coefficients for the heuristic.  
**phi** - section related to phi calculation. Allows to choose what values to include into phi and their coefficients  

Note: greedy algorithm only supports "if_placed" penalty mode and uses mate's **penalty_scaling** parameter. Comparing the final phi values of algorithms using different penalty modes might be nonsensical, but algorithms record penalty values and they can be subtracted from the final result to get a measure that can be compared with.

File **data_examples/corner/config,yaml** has the latest version of config values

### logging.yaml

This file contains logging config. Refer to standard python module "logging", function "dictConfig" for format reference

# Task generation

## Generation by creating a valid schedule

In the same python environment as above, run:

python task_schedule/main.py <path_to_generation_folder>

the generation folder examples are located at task_schedule/data_examples. They must contain a topology and a config file.
Config file containts these values:  
 - **T** - schedule length  
 - **L**, **M** - targeted cpu and memory load (will not be matched exactly)
 - **G** - how free the directive interval is
 - **C_min, C_max** - minimum and maximum task length
 - **V_min, V_max** - minimum and maximum task size

after generation a new task json file will be present in the same folder

## Random generation

File generate_random.py can generate random sets of tasks. There are multiple modes but their selection is not automated and must be set to run manually.

Run it as: python generate_random.py <path_to_generation_folder>. The generation folder is the same as above, with the exception that it must contain a file **tasks.json** which can be empty and will not be used.

The results will be placed into a new file **tasks_random.json** in the same folder  
