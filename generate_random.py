import argparse
import random
import math
import json
from cfn_stand.data_structures import InputData, Task
from cfn_stand.data_structures.tasks import InputTasks
import os

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment_folder', type=str,
                        help='path to folder that contains experiment input data\n'
                        'data_examples in this repository is an example of the structure of this folder')
    args = parser.parse_args()

    topology = InputData(args.experiment_folder).topology.get()

    # schedule length
    T = 50000
    # min and max task execution time
    C_min = 2000
    C_max = 5000
    # min and max task size
    V_min = 100
    V_max = 1000
    # how "free" the max response time is
    G = 2.0
    # min and max interval between tasks
    I_min = 1
    I_max = 350
    # min and max memory requirements of a task
    M_min = 7000
    M_max = 17000

    tasks = []
    start_time = 0
    nodes = list(topology.nodes())
    while start_time < T:
        start_node = nodes[random.randint(0, len(nodes) - 1)]
        size = random.randint(V_min, V_max)

        length = random.randint(C_min, C_max)
        random_node_cpu = topology.nodes[start_node]['max_cpu']
        cpu = length * random_node_cpu
        memory = random.randint(M_min, M_max)
        max_response = length * G  # TODO count send time somehow

        tasks.append(Task(start_node=start_node, start_time=start_time, cpu=cpu, size=size, max_response=max_response, memory=memory))

        start_time += random.randint(I_min, I_max)

    all_used_cpu = sum((task.cpu for task in tasks))
    all_avail_cpu = sum(int(data['max_cpu']) for _, data in topology.nodes(data=True))
    print(f'Resulting cpu load: {all_used_cpu / (all_avail_cpu * T)}')

    max_mem_usage = 0
    for task in tasks:
        mem_usage = 0
        time = task.start_time
        for task_mem in tasks:
            if task_mem.start_time < time < task_mem.start_time + task_mem.max_response:
                mem_usage += task_mem.memory
        if mem_usage > max_mem_usage:
            max_mem_usage = mem_usage

    all_avail_mem = sum(int(data['max_memory']) for _, data in topology.nodes(data=True))
    print(f'Peak mem load: {max_mem_usage / all_avail_mem}')
    print(f'Number of tasks: {len(tasks)}')

    json_tasks = InputTasks(__root__=tasks)
    with open(os.path.join(args.experiment_folder, 'tasks_random.json'), 'w') as f:
        f.write(json_tasks.json())
