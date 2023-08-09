# Build and run

Usage of virtualenv is preferred:  

pip install virtualenv  
virtualenv -p python3.9 path_to_env  
source path_to_env/bin/activate    
pip install --upgrade pip  
pip install -r requirements.txt  
python main.py data_examples/rhombus

# Input data format explanation

### topology

Topology file is in gml format. Current example is taken from topology zoo. Link parameter "bandwidth" and "current_bandwidth" were added by hand.

### tasks

This json is a list of all tasks present throughout the experiment. Each task has its arrival time (in model time, which is connected to episode_duration), arrival node, etc.

### config.yaml

This file holds config for the experiment input data located in the folder. Values explanation:  
**plot_period** - plot phi graph each time this amount of episodes passes  
**iterations** - amount of algorithm iterations  
**log_path** - path to output file with log  
**log_level** - logging level  
**algorithm, path_calculator** - python import paths to implementation of the related component. These paths must be importable from main.py.  
**phi** - python import path to phi function that should be used. These paths must be importable from main.py. There are two available: cfn_stand.phi_calculator.PhiCalculator.calculate_phi and cfn_stand.phi_calculator.PhiCalculator.calculate_max_value  

**mate** - section related to MateAlgorithm  
 - **episodes** - number of episodes
 - **episode_duration** - "duration of episode", ms: for each episode, the number of horizons (number of task deployment events, i.e. actions) is number of tasks arrived over a period of length episode_duration. 
 - **gamma**, **gae_lambda** - reward estimation parameters
 - **min_weight**, **max_weight** - minimum and maximum random weights the algorithm starts with
 - **reward** - how to calculate reward. This parameter is passed to Environment's **base_reward** parameter. It can be 'phi', 'min_max' or anything else the algorithm supports (refer for **compute_reward_measure** function)
 - **reward_computation** - how reward is assigned to the algorithm. It can be either 'change' (difference between previous reward and current reward) or 'value' (negative raw reward value)
 - **greedy_epsilon** - value of epsilon for epsilon-greedy strategy. Usually set as something around 0.8-0.95
 - **message_iterations** - how many iterations of message passing to do. If not given, defaults to graph's diameter

### logging.yaml

This file contains logging config. Refer to standard python module "logging", function "dictConfig" for format reference

# Module documentation

There are 2 replaceable components in the stand: algorithm itself and path calculator. They are located in corresponding folders inside the cfn_stand folder.    
Every folder has a base.py file which contains a base class for a component, and a dummy.py file which contains a simple example of component class's interfaces.  
In order to create a new component implementation, you need to inherit from the base class and implement abstract functions that exist in the base class.

There is also a central component called ResourceManager

Сomponents are described below.

### Resource Manager

Resoure Manager holds all graph representations in the stand:
1. **Global graph** - вся топология целиком в заданном эксперименте. У каждого узла есть параметр **domain_id**, означающий принадлежность узла к конкретному домену, и параметр **representative**, означающий, является ли этот узел представителем своего домена.
2. **Hyper graph** - граф, в котором узлы соответствуют доменам, а ребра - междоменным каналам. Имя узла соответствует имени домена.
3. **Transit graph** - расширенная версия **hyper graph**, где вершины соответствуют граничным узлам каждого домена, ребра между граничными узлами разных доменов соответствуют междоменным каналам, ребра между граничными узлами одного домена соответствуют некому пути внутри графа этого домена, соединяющего эти граничные узлы. Имена граничных узлов совпадают с соответствующими именами узлов в **Global graph**.
4. **Domain graph** - граф домена, в котором присутствуют только узлы и ребра, относящиеся к одному домену. У каждого узла есть параметр **domain_id**, означающий принадлежность узла к конкретному домену, и параметр **representative**, означающий, является ли этот узел представителем своего домена. Имена узлов совпадают с соответствующими именами узлов в **Global graph**.

Состояние ресурсов и другие параметры хранятся в параметрах узлов и ребер (в networkx graph.nodes[name] получает словарь параметров узла, graph.edges[start, end, index] получает словарь параметров ребра).  
В данный момент описана старая схема, где каналы всегда занимаются целиком, а вычислительные ресурсы можно разделять между несколькими задачами.  
Узлы имеют следующие параметры:
 - **max_cpu** - максимальное количество вычислительных ресурсов узлы
 - **max_memory** - максимальное количество памяти узла
 - **cpu** - количество занятых вычислительных ресурсов узла в данный момент
 - **memory** - количество занятой памяти узла в данный момент
Ребра имеют следующие параметры:
 - **link_traffic** - 0 или 1. 0 означает, что канал занят, 1 означает что канал свободен
 
Что означают данные параметры для каждого типа графа:
1. **link_traffic** для всех ребер всех типов графов всегда означает занятость канала
2. Параметры узла в **Global graph** и **Domain graph** означают соответствующие параметры данного узла
3. Параметры узлов в **Transit graph** отсутствуют, так как не имеют смысла
4. Параметры узлов в **Hyper graph** означают сумму соответствующих параметров всех узлов одного домена (это временный плохой вариант и его нужно заменить на что-то более адекватное)

Эти параметры в графах всегда актуальны. При любом обновлении количества ресурсов, это обновление делается в **Global graph** и с помощью параметра **references**, полученного при построении всех графов в функции **initialize_topology**, переносится во все остальные графы.  
Исключением являются **link_traffic** для **Transit graph** и параметры узла для **Hyper graph**. Эти параметры заполняются при выдаче соответсвующего графа (функции **get_transit_graph** и **get_hyper_graph**). Поэтому при необходимости получить состояние любого из графов из ResourceManager следует пользоваться соответсвующей функцией **get_xxx_graph()**, а не менять брать внутреннюю переменную напрямую.  
Также, для повышения скорости работы функции **get_xxx_graph** выдают не копию графа, а ссылку на сам внутренний объект. Поэтому графами, полученными из ResourceManager следует пользоваться исключительно в формате read-only.

### Algorithm

Algorithm has a single abstract function "step" which is expected to perform one iteration of the algorithm. This function gets topology and list of tasks as input parameters and has access to resource manager with self._resource_manager variable.

### Path calculator

This component is used to find paths to transfer a task's input data between nodes and to build the transit graph. It uses GraphPathElement objects to store paths from data_structures/paths.py   
Function calculate is used when we need to find a path to transfer the task between source and destination. It accepts global graph, transit graph and domain graphs as input. This function must return a list of GraphPathElement objects which represent the edges of the calculated path.  
Function calculate_transit_route is used to build the transit graph by creating an in-domain route between two domain nodes. It accepts domain graph as input and must return a path between the nodes in this graph. This function must return a list of GraphPathElement objects which represent the edges of the calculated path.  

# How to use converter

Converter does two things:
 - duplicates every link and orients them in different directions (A-B becomes A->B, B->A)
 - adds parameters "bandwidth" and "current_bandwidth" to links. current_bandwidth should always be 0 in topology file, bandwidth can be set later as you need. If link has "id" parameter (topology zoo topologies do), then one of the links will have "_r" suffix added.

converter accept 2 parameters - path to original file and path where to save the result