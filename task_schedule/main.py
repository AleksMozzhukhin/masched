import argparse
import random
import math
import json
from collections import defaultdict
from config import Config
from data_structures import InputData
from graph import Graph
import os


def create_task_schedule(Num_of_nodes, tasks, first_topology_index, config, graph, dirmode):
    T = config.T
    G = config.G
    L = [config.L] * Num_of_nodes
    schedule = [[0] for i in range(Num_of_nodes)]
    task_id = 0
    for i in range(Num_of_nodes):
        while schedule[i][-1] < T:
            schedule[i].append(schedule[i][-1] + random.uniform(config.C_min/L[i], config.C_max/L[i]))
            if schedule[i][-2] == schedule[i][-1]:
                schedule[i][-1] += 1
            if schedule[i][-1] >= T:
                schedule[i][-1] = T
            if (schedule[i][-1]-schedule[i][-2]) < config.C_min/L[i] and (len(schedule[i])-2) != 0:
                # spreading evenly among the intervals the time less than C_min 
                time_tail = (schedule[i][-1]-schedule[i][-2]) / (len(schedule[i])-2)
                for j in range(len(schedule[i])-2):
                    schedule[i][j+1] += time_tail * (j+1)
                schedule[i] = schedule[i][:-1]
                time_tail *= L[i]

        for j in range(len(schedule[i])-1):
            cur_task = dict()
            execution_interval = [schedule[i][j], (schedule[i][j+1]-schedule[i][j])*L[i] + schedule[i][j]]  # [start, end]
            execution_duration = execution_interval[1]-execution_interval[0]
            complexity = execution_duration*graph.G.nodes[str(first_topology_index+i)]['max_cpu']

            # value in [min(1, config.M_var), max(1, config.M_var)] interval.
            # these memory values will be re-scaled properly later
            memory = math.exp(random.uniform(0, math.log(config.M_var)))

            if dirmode == 'random':
                difference = int(execution_duration * (G - 1))
                x = random.randint(0, difference)  # placing directive_interval at a random point of the extended interval
                directive_interval = [execution_interval[0] - difference + x, execution_interval[1] + x]  # [start, end]
            elif dirmode == 'symmetric':
                difference = (execution_duration*G-execution_duration) / 2  # placing directive_interval in the middle of execution_interval
                directive_interval = [execution_interval[0] - difference, execution_interval[1] + difference]  # [start, end]
            else:
                print('dirmode must be "random" or "symmetric"')
                exit(1)

            cur_task['node'] = i
            cur_task['task_id'] = task_id
            cur_task['execution_interval'] = execution_interval
            cur_task['directive_interval'] = directive_interval
            cur_task['complexity'] = complexity
            cur_task['memory'] = memory
            tasks.append(cur_task)
            task_id += 1
    return tasks

def create_variables_to_combine_tasks(tasks, block_of_consecutive_tasks, num_of_tasks_to_combine, config):
    num_of_all_tasks_to_combine = math.floor(len(tasks)*config.Fraction)
    while num_of_all_tasks_to_combine > 1:
        cur_num_of_tasks_to_combine = random.randint(2, Parts)
        num_of_tasks_to_combine.append(cur_num_of_tasks_to_combine)
        num_of_all_tasks_to_combine -= cur_num_of_tasks_to_combine
    block_of_consecutive_tasks = math.floor(len(tasks)/len(num_of_tasks_to_combine))

    if config.Fraction == 1:
        # to ensure that all tasks are combined
        left_tasks = len(tasks) - sum(num_of_tasks_to_combine)
        j = 0
        while left_tasks != 0:
            if num_of_tasks_to_combine[j]+left_tasks > 1:
                num_of_tasks_to_combine[j] += left_tasks
                left_tasks = 0
            else:
                j += 1
    return block_of_consecutive_tasks, num_of_tasks_to_combine

def remove_nonconflicting_tasks(tasks, i, graph, path):
    for j in range(len(path)-1):
        cur_index = 0
        for num, allocated in graph.G[path[j]][path[j+1]][0]['current_tasks']:
            if tasks[num]['start_time'] > tasks[i]['directive_interval'][0]:
                graph.G[path[j]][path[j+1]][0]['free_bandwidth'] += allocated
                graph.G[path[j]][path[j+1]][0]['current_tasks'].pop(cur_index)
            cur_index += 1

def min_available_size(graph, path):
    free_bandwidth = []        
    for j in range(len(path)-1):
        free_bandwidth.append(graph.G[path[j]][path[j+1]][0]['free_bandwidth'])
    return min(free_bandwidth)

def shift_time(tasks):
    delta = 0
    for i in range(len(tasks)):
        if tasks[i]['start_time'] < delta:
            delta = tasks[i]['start_time']
    if delta < 0:
        delta = abs(delta)
        for i in range(len(tasks)):
            tasks[i]['execution_interval'][0] = tasks[i]['execution_interval'][0] + delta
            tasks[i]['execution_interval'][1] = tasks[i]['execution_interval'][1] + delta
            tasks[i]['directive_interval'][0] = tasks[i]['directive_interval'][0] + delta
            tasks[i]['directive_interval'][1] = tasks[i]['directive_interval'][1] + delta
            tasks[i]['start_time'] = tasks[i]['start_time'] + delta
    return tasks

def round_time(tasks):
    for i in range(len(tasks)):
        shift = 0
        tasks[i]['start_time'] = math.floor(tasks[i]['start_time'])
        tasks[i]['directive_interval'][0] = math.floor(tasks[i]['directive_interval'][0])
        if tasks[i]['directive_interval'][0] == tasks[i]['start_time']:
            tasks[i]['directive_interval'][0] += 1
            shift += 1

        tasks[i]['execution_interval'][0] = math.floor(tasks[i]['execution_interval'][0]) + shift
        if tasks[i]['execution_interval'][0] == tasks[i]['directive_interval'][0]:
            tasks[i]['execution_interval'][0] += 1
            shift += 1

        tasks[i]['execution_interval'][1] = math.ceil(tasks[i]['execution_interval'][1]) + shift
        if tasks[i]['execution_interval'][1] == tasks[i]['execution_interval'][0]:
            tasks[i]['execution_interval'][0] += 1
            shift += 1

        tasks[i]['directive_interval'][1] = math.ceil(tasks[i]['directive_interval'][1]) + shift
        if tasks[i]['directive_interval'][1] == tasks[i]['execution_interval'][1]:
            tasks[i]['directive_interval'][1] += 1

        tasks[i]['complexity'] = math.floor(tasks[i]['complexity'])
        tasks[i]['V'] = math.floor(tasks[i]['V'])
        tasks[i]['memory'] = math.floor(tasks[i]['memory'])
    return tasks

def combine_tasks(tasks, num_of_tasks_to_combine, block_of_consecutive_tasks, config, combined_tasks):
    num_index = 0
    cur_task = dict()
    max_directive_interval = []
    max_execution_interval = []
    min_directive_interval = []
    min_execution_interval = []
    complexity = []
    memory = []
    V = 0
    new_task_id = str()
    target_nodes = []
    j = 0
    for i in range(len(tasks)):
        if num_index < len(combined_tasks) and i in combined_tasks[num_index] and len(combined_tasks[num_index]) != 1:
            if j == 0:
                new_task_id += str(tasks[i]['task_id'])
            else:
                new_task_id += "+" + str(tasks[i]['task_id'])
            max_directive_interval.append(tasks[i]['directive_interval'][1])
            max_execution_interval.append(tasks[i]['execution_interval'][1])
            min_directive_interval.append(tasks[i]['directive_interval'][0])
            min_execution_interval.append(tasks[i]['execution_interval'][0])
            complexity.append(tasks[i]['complexity'])
            memory.append(tasks[i]['memory'])
            target_nodes.append(str(tasks[i]['forced_dst_node']))
            V += tasks[i]['V']
            j += 1
            if j == len(combined_tasks[num_index]):
                cur_task['task_id'] = str(new_task_id)
                cur_task['directive_interval'] = [min(min_directive_interval), max(max_directive_interval)]
                cur_task['execution_interval'] = [min(min_execution_interval), max(max_execution_interval)]
                cur_task['start_node'] = tasks[i]['start_node']
                cur_task['complexity'] = sum(complexity)
                cur_task['memory'] = min(memory)
                cur_task['V'] = V
                cur_task['splittable'] = True
                if config.Forced_destination:          
                    all_cpu_fractions = []
                    cur_forced_dst_node_split = dict()
                    for k, target_node in enumerate(target_nodes):
                        if k == len(target_nodes) - 1:
                            cur_cpu_fraction = 1-sum(all_cpu_fractions)
                        else:
                            cur_cpu_fraction = complexity[k]/sum(complexity)
                            all_cpu_fractions.append(cur_cpu_fraction)
                        cur_forced_dst_node_split[str(target_node)] = cur_cpu_fraction
                    cur_task['forced_dst_node_split'] = cur_forced_dst_node_split
                new_tasks.append(cur_task)

                cur_task = dict()
                directive_interval = []
                execution_interval = []
                start_times = []
                complexity = []
                memory = []
                V = 0
                new_task_id = str()
                target_nodes = []
                num_index += 1
                j = 0
        else:
            new_tasks.append(tasks[i])
    return new_tasks

def write_tasks(filename_tasks, new_tasks):
    with open(filename_tasks, "w") as outfile:
        outfile.write("[\n")
        for task in new_tasks:
            if new_tasks[0] != task:
                outfile.write(",\n")
            
            dictionary = {
                "start_node": str(task['start_node']),
                "start_time": int(task['start_time']),
                "max_response": int(task['directive_interval'][1]-task['start_time']),
                "cpu": int(task['complexity']),
                "memory": int(task['memory']),
                "size": int(task['V']),
                "splittable": task['splittable'],
                "task_id": str(task['task_id'])
            }
            if config.Forced_destination:
                if "forced_dst_node_split" in task:
                    dictionary["forced_dst_node_split"] = task['forced_dst_node_split']
                else:
                    dictionary["forced_dst_node"] = task['forced_dst_node']      
   
            # serializing json
            json_object = json.dumps(dictionary, indent=8)
            outfile.write(json_object)

        outfile.write("\n]\n")
    
def write_additional_information(filename_schedule, tasks):
    with open(filename_schedule, "w") as outfile:
        outfile.write("[\n")
        for task in tasks:
            if tasks[0] != task:
                outfile.write(",\n")
            route = str(task['path'][0])
            for num in range(1, len(task['path'])):
                route += " -> " + task['path'][num]
            dictionary = {
                "cpu": int(task['complexity']),
                "size": int(task['V']),
                "target_node": str(task['forced_dst_node']),
                "route": str(route),
                "arrival_time": int(task['directive_interval'][0]),
                "start_time_of_execution": int(task['execution_interval'][0]),
                "end_time_of_execution": int(task['execution_interval'][1]),
                "directive_time": int(task['directive_interval'][1]),
                "task_id": str(task['task_id'])
            }

            # serializing json
            json_object = json.dumps(dictionary, indent=10)
            outfile.write(json_object)

        outfile.write("\n]\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment_folder', type=str,
                        help='path to folder that contains experiment input data\n'
                        'data_examples in this repository is an example of the structure of this folder')
    parser.add_argument('-m', '--dirmode', type=str, default='random',
                        help='How to generate directive intervals for a task in a schedule.\n'
                             '"random" - directive interval is randomly expanded based on G parameter.\n'
                             '"symmetric" - directive interval is symmetrically expanded based on G parameter.')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducible task generation. '
                             'If not specified, a random seed is drawn.')
    args = parser.parse_args()

    Config.load_config(args.experiment_folder)
    config = Config.config()
    topology = InputData(args.experiment_folder).topology.get()
    graph = Graph(topology)

    Num_of_nodes = graph.n_nodes
    Splittable = config.Splittable
    Parts = config.Parts
    tasks = list()  # a list of dictionaries with tasks
    first_topology_index = int(list(graph.G.nodes)[0])  # first "label" in topology.gml: 0 or 1
    block_of_consecutive_tasks = int()  # the quotient of dividing the number of all tasks by the number of combined tasks to distribute them evenly
    num_of_tasks_to_combine = list()  # a list of numbers that shows how many tasks have to be combined in each block_of_consecutive_tasks
    start_node = str()

    # seed
    seed = args.seed if args.seed is not None else random.randint(0, 1000000)
    print("seed:", seed)
    random.seed(seed)

    # creating a task schedule
    tasks = create_task_schedule(Num_of_nodes, tasks, first_topology_index, config, graph, args.dirmode)

    # correcting the number of Parts for splitting tasks: it should be less than the number of all domains
    domain_list = []
    for j in range(Num_of_nodes):
        if not graph.G.nodes[str(j+first_topology_index)]['domain_id'] in domain_list:
            domain_list.append(graph.G.nodes[str(j+first_topology_index)]['domain_id'])
    if Parts > len(domain_list):
        Parts = len(domain_list)

    # setting auxiliary variables to combine tasks if they are splittable
    if (Splittable):
        block_of_consecutive_tasks, num_of_tasks_to_combine = create_variables_to_combine_tasks(tasks, block_of_consecutive_tasks, num_of_tasks_to_combine, config)     

    # sorting by non-increasing arrival time
    tasks = sorted(tasks, reverse=True, key=lambda x: x['directive_interval'][0])

    domains_of_cur_destinations = []  # a list of domain_ids that were chosen as destinations
    combined_tasks = [[] for _ in range(len(num_of_tasks_to_combine))]  # tasks' indexes to combine
 
    tasks_combine_index = 0
    for i in range(len(tasks)):
        # choosing a distinct start node for each group of combined tasks
        nodes = graph.nodes.copy()
        target_node = str(tasks[i]['node']+first_topology_index)

        if (Splittable):
            if tasks_combine_index > len(num_of_tasks_to_combine)-1:
                start_node = random.choice(nodes)
            
            elif len(combined_tasks[tasks_combine_index]) == 0 and i % block_of_consecutive_tasks == 0:
                domains_of_cur_destinations.clear()
                start_node = random.choice(nodes)
                domains_of_cur_destinations.append(graph.G.nodes[target_node]['domain_id'])   
                combined_tasks[tasks_combine_index].append(i)
            elif len(combined_tasks[tasks_combine_index]) != 0 and len(combined_tasks[tasks_combine_index]) < num_of_tasks_to_combine[tasks_combine_index] and not graph.G.nodes[target_node]['domain_id'] in domains_of_cur_destinations:
                start_node = tasks[combined_tasks[tasks_combine_index][0]]['start_node']
                domains_of_cur_destinations.append(graph.G.nodes[target_node]['domain_id'])
                combined_tasks[tasks_combine_index].append(i)
            else:
                start_node = random.choice(nodes)
            if tasks_combine_index < len(num_of_tasks_to_combine) and len(combined_tasks[tasks_combine_index]) == num_of_tasks_to_combine[tasks_combine_index]:
                tasks_combine_index += 1
        else:
            start_node = random.choice(nodes)
      
        # searching for all paths and choosing one of them if start_node and target_node are distinct
        if (start_node != target_node):
            paths = graph.shortest_paths(start_node=str(start_node), target_node=str(target_node))
            path = random.choice(paths)
        else:
            path = start_node

        # setting the task's volume
        V = random.randint(config.V_min, config.V_max)

        tasks[i]['start_node'] = start_node
        tasks[i]['forced_dst_node'] = target_node
        tasks[i]['path'] = path
        tasks[i]['V'] = V
        tasks[i]['splittable'] = False

    # combining tasks if they are splittable
    new_tasks = []  
    if (Splittable): 
        new_tasks = combine_tasks(tasks, num_of_tasks_to_combine, block_of_consecutive_tasks, config, combined_tasks)
    else:
        new_tasks = tasks
    
    # sorting by non-increasing arrival time
    new_tasks = sorted(new_tasks, reverse=True, key=lambda x: x['directive_interval'][0])

    # choosing start_node 
    for i in range(len(new_tasks)):
        if new_tasks[i]['splittable']:
            start_node = new_tasks[i]['start_node']
            task_parts = len(new_tasks[i]['forced_dst_node_split'])
            cur_task_ids = new_tasks[i]['task_id'].split("+")
            target_nodes = list(new_tasks[i]['forced_dst_node_split'].items())
        else:
            task_parts = 1
            start_node = new_tasks[i]['start_node']
            target_node = new_tasks[i]['forced_dst_node']
            path = new_tasks[i]['path']
            V = new_tasks[i]['V']
            split_part = 1

        actions_todo = []

        cur_task_parts = 0
        while (cur_task_parts < task_parts):
            if new_tasks[i]['splittable']:
                target_node = target_nodes[cur_task_parts][0]
                split_part = target_nodes[cur_task_parts][1]
                task = list(filter(lambda task: task['task_id'] == int(cur_task_ids[cur_task_parts]), tasks))[0]
                path = task['path']
                V = new_tasks[i]['V'] * split_part

            # allocating bandwidth
            if (start_node != target_node):      
                # removing tasks that can not conflict with the current one as they appear later
                remove_nonconflicting_tasks(new_tasks, i, graph, path)
                # searching for the link on the route with the lowest bandwidth to allocate space on other links of the path
                available_size = min_available_size(graph, path) * split_part

                # when there is no available bandwidth for the current moment           
                while available_size < 1:
                    start_times = []  # start times of the tasks that use links from the current path
                    for j in range(len(path)-1):
                        cur_index = 0
                        for num, allocated in graph.G[path[j]][path[j+1]][0]['current_tasks']:
                            start_times.append(new_tasks[num]['start_time'])

                    earliest_start = max(start_times) # the earliest time when the tasks begin to use the links 
                    index = start_times.index(earliest_start)
                    earliest_start -= 1
                 
                    new_tasks[i]['directive_interval'][0] = earliest_start 
                    remove_nonconflicting_tasks(new_tasks, i, graph, path)
                    available_size = min_available_size(graph, path) * split_part
                 
                else:
                    earliest_start = new_tasks[i]['directive_interval'][0]
                        
                # start time and reserved bandwidth
                if new_tasks[i]['splittable'] and cur_task_parts > 0:
                    new_tasks[i]['start_time'] = min(new_tasks[i]['start_time'], earliest_start - V / available_size)
                else:
                    new_tasks[i]['start_time'] = earliest_start - V / available_size

                actions_todo.append((path, available_size))
                    
            else:
                if new_tasks[i]['splittable'] and cur_task_parts > 0:
                    new_tasks[i]['start_time'] = min(new_tasks[i]['start_time'], new_tasks[i]['directive_interval'][0])
                else:
                    new_tasks[i]['start_time'] = new_tasks[i]['directive_interval'][0]

            cur_task_parts += 1

        for path, available_size in actions_todo:
            for j in range(len(path) - 1):
                graph.G[path[j]][path[j+1]][0]['current_tasks'].append([i, available_size])
                graph.G[path[j]][path[j+1]][0]['free_bandwidth'] -= available_size

    # corrections for splittable tasks
    for i in range(len(new_tasks)):
        if new_tasks[i]['splittable']:
            cur_task_ids = new_tasks[i]['task_id'].split("+")
            for task_id in cur_task_ids:
                index = tasks.index(next(filter(lambda task: task.get('task_id') == int(task_id), tasks)))
                target_nodes = list(new_tasks[i]['forced_dst_node_split'].items())
                for target_node, split_part in target_nodes:
                    if target_node == tasks[index]['forced_dst_node']:
                        tasks[index]['complexity'] = new_tasks[i]['complexity'] * split_part
                        tasks[index]['V'] = new_tasks[i]['V'] * split_part
                tasks[index]['start_time'] = new_tasks[i]['start_time'] 
                tasks[index]['directive_interval'] = new_tasks[i]['directive_interval'] 
                tasks[index]['execution_interval'] = new_tasks[i]['execution_interval']
        else:
            index = tasks.index(next(filter(lambda task: task.get('task_id') == new_tasks[i]['task_id'], tasks)))
            tasks[index]['start_time'] = new_tasks[i]['start_time']
            tasks[index]['directive_interval'] = new_tasks[i]['directive_interval'] 
            tasks[index]['execution_interval'] = new_tasks[i]['execution_interval']

    # time shifting
    new_tasks = shift_time(new_tasks)
    tasks = shift_time(tasks) 

    # rounding the times to int
    new_tasks = round_time(new_tasks)
    tasks = round_time(tasks)
    
    # Changing task memory requirements so that each node's memory is always utilized by no more than M

    # History of node's memory load in format [t, memory_increment_value]
    # (here 'usage' means memory load, a value in [0, max_memory of the node])
    nodes_memory_load_deltas = defaultdict(list)
    node_tasks = defaultdict(list)
    for task in new_tasks:
        if task['splittable']:
            task_parts = len(task['forced_dst_node_split'])
            cur_task_ids = task['task_id'].split("+")
            start_time = int(task['start_time'])
            finish_time = int(task['execution_interval'][1])
            memory = task['memory']
            cur_task_parts = 0
            while (cur_task_parts < task_parts):
                index = tasks.index(next(filter(lambda item: item.get('task_id') == int(cur_task_ids[cur_task_parts]), tasks)))
                node = str(tasks[index]['forced_dst_node'])
                node_tasks[node].append(tasks[index])

                nodes_memory_load_deltas[node].append((start_time, 1, memory))
                nodes_memory_load_deltas[node].append((finish_time, 0, -memory))

                cur_task_parts += 1
        else:
            start_time = int(task['start_time'])
            finish_time = int(task['execution_interval'][1])
            node = str(task['forced_dst_node'])
            node_tasks[node].append(task)
            memory = task['memory']

            nodes_memory_load_deltas[node].append((start_time, 1, memory))
            nodes_memory_load_deltas[node].append((finish_time, 0, -memory))

    # nodes_max_memory_load = {}
    for node, node_memory_load_deltas in nodes_memory_load_deltas.items():
        # Sort memory changing events so that all decrements within the same timestamp occur before all increments
        node_memory_load_deltas = sorted(node_memory_load_deltas, key=lambda x: (x[0], x[1]))
        nodes_memory_load_deltas[node] = node_memory_load_deltas
        max_memory_load = 0
        cur_memory_load = 0
        for t, _, delta in node_memory_load_deltas:
            # calculating memory load on node
            cur_memory_load += delta
            if cur_memory_load > max_memory_load:
                max_memory_load = cur_memory_load
        # nodes_max_memory_load[node] = max_memory_load

        # Rescale memory requirements of all tasks placed on this node by a factor, so that
        # max_memory_load * factor = config.M * graph.G.nodes[node]['max_memory'].
        # So max memory usage of each node (on the whole time interval)
        # would be config.M * graph.G.nodes[node]['max_memory'].
        factor = config.M * graph.G.nodes[node]['max_memory'] / max_memory_load
        for task in node_tasks[node]:
            task['memory'] = task['memory'] * factor
    
    # min memory for splittable tasks
    for i in range(len(new_tasks)):
        if new_tasks[i]['splittable']:
            cur_task_ids = new_tasks[i]['task_id'].split("+")
            memory = []
            for task_id in cur_task_ids:
                index = tasks.index(next(filter(lambda task: task.get('task_id') == int(task_id), tasks)))
                memory.append(tasks[index]['memory'])
            new_tasks[i]['memory'] = min(memory)
  
    # sorting by start time
    tasks = sorted(tasks, key=lambda x: x['start_time'])
    new_tasks = sorted(new_tasks, key=lambda x: x['start_time'])

    # creating output files
    filename_tasks = os.path.join(args.experiment_folder,
                                  "tasks_" + os.path.normpath(args.experiment_folder).split(os.sep)[-1] + ".json")
    filename_schedule = os.path.join(args.experiment_folder,
                                     "schedule_" + os.path.normpath(args.experiment_folder).split(os.sep)[-1] + ".json")

    # writing tasks to json file
    write_tasks(filename_tasks, new_tasks)

    # writing additional information about the schedule and parts of the combined tasks
    write_additional_information(filename_schedule, tasks)

    # printing the actual cpu usage L and the number of tasks
    used_cpu = sum(int(task['complexity']) for task in new_tasks)
    all_cpu = sum(graph.G.nodes[str(first_topology_index+i)]['max_cpu'] for i in range(Num_of_nodes))
    latest_time = max(task['directive_interval'][1] for task in new_tasks)
    if latest_time < config.T:
        latest_time = config.T    
 
    print(f"Actual cpu usage (L): {used_cpu/(all_cpu*latest_time):.4f}")
    print(f"{len(new_tasks)} tasks")
