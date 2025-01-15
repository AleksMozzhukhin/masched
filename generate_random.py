import argparse
import random
import math
import json
import numpy
from cfn_stand.data_structures import InputData, Task
from cfn_stand.data_structures.tasks import InputTasks
import os


def generate_greedy_problem_sarov9(topology):
    # number of task cycles
    T = 1

    # execution time, size and memory of small tasks
    C_small = 10
    V_small = 100
    M_small = 100

    # execution time, size and memory of big tasks
    C_big = 300
    V_big = 100
    M_big = 3000

    # how "free" the max response time is
    G = 2.0
    # min and max interval between tasks
    I_min = 2
    I_max = 20

    # every 9th task is a big one
    tasks = []
    start_time = 0
    nodes = list(topology.nodes())
    for cycle_num in range(T):
        for k in range(9):
            start_node = nodes[random.randint(0, len(nodes) - 1)]
            random_node_cpu = topology.nodes[start_node]['max_cpu']
            cpu = C_big * random_node_cpu
            max_response = C_big * G  # TODO count send time somehow
            tasks.append(
                    Task(start_node=start_node, start_time=start_time, cpu=cpu, size=V_big, max_response=max_response,
                         memory=M_big)
            )
            start_time += random.randint(I_min, I_max)

            for i in range(8):
                start_node = nodes[random.randint(0, len(nodes) - 1)]
                random_node_cpu = topology.nodes[start_node]['max_cpu']
                cpu = C_small * random_node_cpu
                max_response = C_small * G  # TODO count send time somehow
                tasks.append(
                        Task(start_node=start_node, start_time=start_time, cpu=cpu, size=V_small, max_response=max_response,
                             memory=M_small)
                )
                start_time += random.randint(I_min, I_max)

    schedule_len = tasks[-1].start_time + tasks[-1].max_response
    all_used_cpu = sum((task.cpu for task in tasks))
    all_avail_cpu = sum(int(data['max_cpu']) for _, data in topology.nodes(data=True))
    print(f'Schedule length: {schedule_len}')
    print(f'Resulting cpu load: {all_used_cpu / (all_avail_cpu * schedule_len)}')

    return tasks


def generate_fully_random(topology):
    # schedule length
    T = 80000
    # min and max task execution time
    C_min = 500
    C_max = 1100
    # min and max task size
    V_min = 1500
    V_max = 2500
    # how "free" the max response time is
    G = 1.3
    # min and max interval between tasks
    I_min = 240
    I_max = 360
    # min and max memory requirements of a task
    M_min = 10500
    M_max = 12500

    tasks = []

    c_list = []
    v_list = []
    i_list = []
    m_list = []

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

        interval = random.randint(I_min, I_max)
        start_time += interval

        c_list.append(length)
        v_list.append(size)
        i_list.append(interval)
        m_list.append(memory)

    all_used_cpu = sum((task.cpu for task in tasks))
    all_avail_cpu = sum(int(data['max_cpu']) for _, data in topology.nodes(data=True))
    print(f'Resulting cpu load: {all_used_cpu / (all_avail_cpu * T)}')

    print(f'C deviation: {numpy.std(numpy.array(c_list))}')
    print(f'V deviation: {numpy.std(numpy.array(v_list))}')
    print(f'I deviation: {numpy.std(numpy.array(i_list))}')
    print(f'M deviation: {numpy.std(numpy.array(m_list))}')

    return tasks


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment_folder', type=str,
                        help='path to folder that contains experiment input data\n'
                        'data_examples in this repository is an example of the structure of this folder')
    args = parser.parse_args()

    topology = InputData(args.experiment_folder).topology.get()

    tasks = generate_fully_random(topology)
    # tasks = generate_greedy_problem_sarov9(topology)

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
