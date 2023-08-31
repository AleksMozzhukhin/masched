import argparse
import random
import math
import json
from config import Config
from data_structures import InputData
from graph import Graph


parser = argparse.ArgumentParser()
parser.add_argument('experiment_folder', type=str,
                    help='path to folder that contains experiment input data\n'
                    'data_examples in this repository is an example of the structure of this folder')
args = parser.parse_args()

Config.load_config(args.experiment_folder)
config = Config.config()

topology = InputData(args.experiment_folder).topology.get()
graph = Graph(topology)

N = graph.n_nodes
T = config.T
G = config.G
L = config.L
schedule = [[0] for i in range(N)]
time_tail = [0 for i in range(N)]
tasks = []

# creating tasks' schedule
for i in range(N):
    while schedule[i][-1] < T:
        schedule[i].append(schedule[i][-1] + random.uniform(config.C_min/L[i], config.C_max/L[i]))
        if schedule[i][-2] == schedule[i][-1]:
            schedule[i][-1] += 1
        if schedule[i][-1] >= T:
            schedule[i][-1] = T
        if (schedule[i][-1]-schedule[i][-2]) < config.C_min/L[i]:
            time_tail[i] = (schedule[i][-1]-schedule[i][-2]) / (len(schedule[i])-2)
            for j in range(len(schedule[i])-2):
                schedule[i][j+1] += time_tail[i] * (j+1)
            schedule[i] = schedule[i][:-1]
            time_tail[i] *= L[i]

    for j in range(len(schedule[i])-1):
        cur_task = dict()
        execution_time = [schedule[i][j], (schedule[i][j+1]-schedule[i][j])*L[i] + schedule[i][j]]
        execution_duration = execution_time[1]-execution_time[0]
        complexity = execution_duration*graph.G.nodes[str(i+1)]['max_cpu']
        difference = (execution_duration*G-execution_duration) / 2
        directive_interval = [execution_time[0]-difference, execution_time[1]+difference]

        cur_task['node'] = i
        cur_task['number'] = j + 1
        cur_task['execution_time'] = execution_time
        cur_task['directive_interval'] = directive_interval
        cur_task['complexity'] = complexity
        tasks.append(cur_task)

# sorting by non-increasing arrival time
tasks = sorted(tasks, reverse=True, key=lambda x: x['directive_interval'][0])

for i in range(len(tasks)):

    # choosing a distinct start node
    nodes = graph.nodes.copy()
    target_node = str(tasks[i]['node']+1)
    nodes.remove(target_node)
    start_node = random.choice(nodes)

    # searching for all paths and choosing one of them
    paths = graph.shortest_paths(start_node=str(start_node), target_node=str(target_node))
    path = random.choice(paths)

    V = random.randint(config.V_min, config.V_max)

    tasks[i]['start_node'] = start_node
    tasks[i]['target_node'] = target_node
    tasks[i]['path'] = path
    tasks[i]['V'] = V

    # removing tasks that can not conflict with the current one as they appear later
    for j in range(len(path)-1):
        cur = 0
        for number, allocated in graph.G[path[j]][path[j+1]][0]['current_tasks']:
            if tasks[number]['start_time'] > tasks[i]['directive_interval'][0]:
                graph.G[path[j]][path[j+1]][0]['free_bandwidth'] += allocated
                graph.G[path[j]][path[j+1]][0]['current_tasks'].pop(cur)
            cur += 1

    # searching for the link on the route with the lowest bandwidth to allocate space on other links
    free_bandwidth = []
    for j in range(len(path)-1):
        free_bandwidth.append(graph.G[path[j]][path[j+1]][0]['free_bandwidth'])
    available_size = min(free_bandwidth)
    min_link = free_bandwidth.index(available_size)

    if available_size < V:
        path_parts = []
        for j in range(len(path)-1):
            cur_part = graph.G[path[j]][path[j+1]][0]['bandwidth'] / (len(graph.G[path[j]][path[j+1]][0]['current_tasks'])+1)
            path_parts.append(cur_part)
        available_size = min(path_parts)
        min_link = path_parts.index(available_size)

    # when there is enough bandwidth to transmit the entire task
    if available_size >= V:

        tasks[i]['start_time'] = tasks[i]['directive_interval'][0] - V / available_size
        for j in range(len(path)-1):
            graph.G[path[j]][path[j+1]][0]['current_tasks'].append([i, V])  # [task number, V allocated]
            graph.G[path[j]][path[j+1]][0]['free_bandwidth'] -= V

    # when it is necessary to distribute bandwidth between tasks
    else:
        tasks[i]['start_time'] = tasks[i]['directive_interval'][0] - V / available_size

        for j in range(len(path)-1):
            cur = 0
            for number, allocated in graph.G[path[j]][path[j+1]][0]['current_tasks']:
                if available_size < allocated:
                    cur_path = tasks[number]['path']
                    for k in range(len(cur_path)-1):
                        for count, cur_task in enumerate(graph.G[cur_path[k]][cur_path[k+1]][0]['current_tasks']):
                            if cur_task[0] == number and path[j] != cur_path[k]:
                                graph.G[cur_path[k]][cur_path[k+1]][0]['free_bandwidth'] += cur_task[1] - available_size
                                graph.G[cur_path[k]][cur_path[k+1]][0]['current_tasks'][count][1] = available_size

                    if tasks[i]['start_time'] > tasks[number]['start_time']:
                        tasks[number]['start_time'] -= (tasks[i]['directive_interval'][0] - tasks[i]['start_time'])*allocated/available_size - (tasks[i]['directive_interval'][0]-tasks[i]['start_time'])
                    else:
                        tasks[number]['start_time'] -= (tasks[i]['directive_interval'][0] - tasks[number]['start_time'])*allocated/available_size - (tasks[i]['directive_interval'][0] - tasks[number]['start_time'])

                    graph.G[path[j]][path[j+1]][0]['current_tasks'][cur][1] = available_size
                    graph.G[path[j]][path[j+1]][0]['free_bandwidth'] += allocated - available_size
                cur += 1

            graph.G[path[j]][path[j+1]][0]['free_bandwidth'] -= available_size
            graph.G[path[j]][path[j+1]][0]['current_tasks'].append([i, available_size])

# time shifting
delta = 0
for i in range(len(tasks)):
    if tasks[i]['start_time'] < delta:
        delta = tasks[i]['start_time']
if delta < 0:
    delta = abs(delta)
    for i in range(len(tasks)):
        tasks[i]['execution_time'][0] = tasks[i]['execution_time'][0] + delta
        tasks[i]['execution_time'][1] = tasks[i]['execution_time'][1] + delta
        tasks[i]['directive_interval'][0] = tasks[i]['directive_interval'][0] + delta
        tasks[i]['directive_interval'][1] = tasks[i]['directive_interval'][1] + delta
        tasks[i]['start_time'] = tasks[i]['start_time'] + delta

# rounding
for i in range(len(tasks)):
    shift = 0
    tasks[i]['start_time'] = math.floor(tasks[i]['start_time'])
    tasks[i]['directive_interval'][0] = math.floor(tasks[i]['directive_interval'][0])
    if tasks[i]['directive_interval'][0] == tasks[i]['start_time']:
        tasks[i]['directive_interval'][0] += 1
        shift += 1

    tasks[i]['execution_time'][0] = math.floor(tasks[i]['execution_time'][0]) + shift
    if tasks[i]['execution_time'][0] == tasks[i]['directive_interval'][0]:
        tasks[i]['execution_time'][0] += 1
        shift += 1

    tasks[i]['execution_time'][1] = math.ceil(tasks[i]['execution_time'][1]) + shift
    if tasks[i]['execution_time'][1] == tasks[i]['execution_time'][0]:
        tasks[i]['execution_time'][0] += 1
        shift += 1

    tasks[i]['directive_interval'][1] = math.ceil(tasks[i]['directive_interval'][1]) + shift
    if tasks[i]['directive_interval'][1] == tasks[i]['execution_time'][1]:
        tasks[i]['directive_interval'][1] += 1

    tasks[i]['complexity'] = math.floor(tasks[i]['complexity'])
    tasks[i]['V'] = math.floor(tasks[i]['V'])

# sorting by start time
tasks = sorted(tasks, key=lambda x: x['start_time'])

# creating output files
filename_tasks = "tasks_" + args.experiment_folder[14:] + ".json"
filename_schedule = "schedule_" + args.experiment_folder[14:] + ".json"

# writing tasks
with open(filename_tasks, "w") as outfile:
    outfile.write("[\n")
    for task in tasks:
        if tasks[0] != task:
            outfile.write(",\n")
        dictionary = {
            "start_node": str(task['start_node']),
            "start_time": int(task['start_time']),
            "max_response": int(task['directive_interval'][1]-task['start_time']),
            "cpu": int(task['complexity']),
            # "memory": 2000,
            "size": int(task['V']),
            # "splittable": false,
            # "task_id": "16cb8b17-11fd-4df4-be61-f9dd675a9d61"
        }

        # serializing json
        json_object = json.dumps(dictionary, indent=5)
        outfile.write(json_object)

    outfile.write("\n]\n")

# writing extra information about the schedule
with open(filename_schedule, "w") as outfile:
    outfile.write("[\n")
    for task in tasks:
        if tasks[0] != task:
            outfile.write(",\n")
        route = str(task['path'][0])
        for num in range(1, len(task['path'])):
            route += " -> " + task['path'][num]
        dictionary = {
            "target_node": str(task['target_node']),
            "route": str(route),
            "arrival_time": int(task['directive_interval'][0]),
            "start_time_of_execution": int(task['execution_time'][0]),
            "end_time_of_execution": int(task['execution_time'][1])
        }

        # serializing json
        json_object = json.dumps(dictionary, indent=5)
        outfile.write(json_object)

    outfile.write("\n]\n")
