import argparse
import random
import math
import json
import numpy
from scipy.stats import pareto
from cfn_stand.data_structures import InputData, Task
from cfn_stand.data_structures.tasks import InputTasks
import matplotlib.pyplot as plt
import os

# alpha = 2.75
alpha = 1.5
scale = 120
avg_rate = 1.0/115
# x_min = (alpha - 1) / (alpha * avg_rate)
x_min = (alpha - 1) / (avg_rate)
total_time = 75000

def generate_greedy_problem_2nodes(topology):
    # number of task cycles
    T = 40

    cpu_slow = 1000
    cpu_fast = 10000

    # execution time, size and memory of small tasks
    C_small = 100
    V_small = 100
    M_small = 1000

    # execution time, size and memory of big tasks
    C_big = 2000
    V_big = 100
    M_big = 1000

    # how "free" the max response time is
    G = 3.0
    # interval between tasks for big and small tasks
    I_small = 101
    I_big = 5
    I_between_big_and_small = 200
    I_between_cycles = 5

    # every 9th task is a big one
    tasks = []
    start_time = 0
    nodes = list(topology.nodes())
    for cycle_num in range(T):
        # two big tasks
        for _ in range(2):
            start_node = nodes[random.randint(0, len(nodes) - 1)]
            cpu = C_big * cpu_slow
            max_response = int(C_big * G)  # TODO count send time somehow
            tasks.append(
                    Task(start_node=start_node, start_time=start_time, cpu=cpu, size=V_big, max_response=max_response,
                            memory=M_big)
            )
            start_time += I_big

        start_time += I_between_big_and_small

        # some small tasks
        for _ in range(17):
            start_node = nodes[random.randint(0, len(nodes) - 1)]
            cpu = C_small * cpu_fast
            max_response = int(C_small * G)  # TODO count send time somehow
            tasks.append(
                    Task(start_node=start_node, start_time=start_time, cpu=cpu, size=V_small, max_response=max_response,
                            memory=M_small)
            )
            start_time += I_small

        start_time = (cycle_num + 1) * (C_big + I_between_cycles)
        print(start_time)

    schedule_len = tasks[-1].start_time + tasks[-1].max_response
    all_used_cpu = sum((task.cpu for task in tasks))
    all_avail_cpu = sum(int(data['max_cpu']) for _, data in topology.nodes(data=True))
    print(f'Schedule length: {schedule_len}')
    print(f'Resulting cpu load: {all_used_cpu / (all_avail_cpu * schedule_len)}')

    return tasks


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
            max_response = int(C_big * G)  # TODO count send time somehow
            tasks.append(
                    Task(start_node=start_node, start_time=start_time, cpu=cpu, size=V_big, max_response=max_response,
                         memory=M_big)
            )
            start_time += random.randint(I_min, I_max)

            for i in range(8):
                start_node = nodes[random.randint(0, len(nodes) - 1)]
                random_node_cpu = topology.nodes[start_node]['max_cpu']
                cpu = C_small * random_node_cpu
                max_response = int(C_small * G)  # TODO count send time somehow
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


def generate_fully_random_uniform(topology):
    # schedule length
    T = total_time
    # min and max task execution time
    # C_min = 500  # low
    # C_max = 1200 # low
    # C_min = 300 # high
    # C_max = 3000 # high
    C_min = 100
    C_max = 100

    # min and max task size
    # V_min = 2500
    # V_max = 12000
    # V_min = 1500
    # V_max = 30000

    # channel bandwidth in the topology
    bw = 100
    # limits on how much smaller task send time should be compared to task length
    # V_time_min = 10
    # V_time_max = 20
    V_time_min = 10
    V_time_max = 10

    # how "free" the max response time is
    G = 2.0
    # min and max interval between tasks
    I_min = 150
    I_max = 150

    # min and max memory requirements of a task
    # M_min = 850  # low
    # M_max = 2000  # low
    # M_min = 500  # high
    # M_max = 5000  # high
    M_min = 5000
    M_max = 5000

    tasks = []

    c_list = []
    v_list = []
    i_list = []
    m_list = []

    start_time = 0
    nodes = list(topology.nodes())
    while start_time < T:
        start_node = nodes[random.randint(0, len(nodes) - 1)]
        # size = random.randint(V_min, V_max)

        length = random.randint(C_min, C_max)
        size = random.randint(int(float(length) / V_time_max * bw), int(float(length) / V_time_min * bw))
        random_node_cpu = topology.nodes[start_node]['max_cpu']
        cpu = length * random_node_cpu
        # memory = random.randint(M_min, M_max)
        memory_percent = (float(length) - C_min) / (C_max - C_min) if C_max > C_min else 0
        memory = int(M_min + (M_max - M_min) * memory_percent)
        max_response = int(length * G)  # TODO count send time somehow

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


def generate_fully_random_pareto(topology):
    # schedule length
    T = total_time
    # min and max task execution time
    # C_min = 500
    # C_max = 1200
    C_min = 300
    C_max = 3000
    # min and max task size
    # V_min = 2500
    # V_max = 12000
    # V_min = 1500
    # V_max = 30000
    # channel bandwidth in the topology
    bw = 100
    # limits on how much smaller task send time should be compared to task length
    V_time_min = 10
    V_time_max = 20
    # how "free" the max response time is
    G = 1.5
    # alpha (burstiness) pareto param and average rate of task spawn per time unit
    rng = numpy.random.default_rng()
    # min and max memory requirements of a task
    # M_min = 850
    # M_max = 2000
    M_min = 500
    M_max = 5000

    tasks = []

    c_list = []
    v_list = []
    i_list = []
    m_list = []

    start_time = 0
    nodes = list(topology.nodes())
    while start_time < T:
        start_node = nodes[random.randint(0, len(nodes) - 1)]
        # size = random.randint(V_min, V_max)

        length = random.randint(C_min, C_max)
        size = random.randint(int(float(length) / V_time_max * bw), int(float(length) / V_time_min * bw))
        random_node_cpu = topology.nodes[start_node]['max_cpu']
        cpu = length * random_node_cpu
        # memory = random.randint(M_min, M_max)
        memory_percent = (float(length) - C_min) / (C_max - C_min)
        memory = int(M_min + (M_max - M_min) * memory_percent)
        max_response = int(length * G)  # TODO count send time somehow

        tasks.append(Task(start_node=start_node, start_time=start_time, cpu=cpu, size=size, max_response=max_response, memory=memory))

        # interval = math.ceil(rng.pareto(alpha, size=1) * scale)
        interval = math.ceil(rng.pareto(alpha, size=1) * x_min)
        # interval = pareto.rvs(alpha, scale=x_min, size=1)
        start_time += interval

        c_list.append(length)
        v_list.append(size)
        i_list.append(interval)
        m_list.append(memory)

    print(f'C deviation: {numpy.std(numpy.array(c_list))}')
    print(f'V deviation: {numpy.std(numpy.array(v_list))}')
    print(f'I deviation: {numpy.std(numpy.array(i_list))}')
    print(f'M deviation: {numpy.std(numpy.array(m_list))}')

    return tasks


def burstiness_graph(window_size, step_size):
    all_num_tasks = []
    for start in range(0, total_time, step_size):
        num_tasks = 0
        for task_check in tasks:
            if (task_check.start_time <= start + window_size) and (start <= task_check.start_time + task_check.max_response):
                num_tasks += 1
        all_num_tasks.append(num_tasks)

    plt.rcParams.update({'font.size': 22})
    np_phi_values = numpy.array(all_num_tasks)
    np_linear = numpy.linspace(0, total_time, math.ceil(total_time/step_size))
    pixel = 1/plt.rcParams['figure.dpi']
    figure, ax = plt.subplots(figsize=(2400*pixel, 1200*pixel))
    ax.plot(np_linear, np_phi_values, label='phi')
    ax.set_xlabel("time")
    ax.set_ylabel(f"number of tasks inside the window of {window_size} with step {step_size}")
    plt.title(f"Burstiness graph with alpha = {alpha}, scale = {x_min}, average task interval = {1.0/avg_rate}")
    # ax.legend()
    plt.ylim(0, 80)
    # plt.yticks([0.02, 0.022, 0.024, 0.026, ])
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(args.experiment_folder, f'burtiness_window{window_size}_step{step_size}_alpha{alpha}_scale{x_min}.png'), format='png')
    plt.savefig(os.path.join(args.experiment_folder, f'burtiness_window{window_size}_step{step_size}_alpha{alpha}_scale{x_min}.eps'), format='eps')
    plt.close()



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('experiment_folder', type=str,
                        help='path to folder that contains experiment input data\n'
                        'data_examples in this repository is an example of the structure of this folder')
    args = parser.parse_args()

    topology = InputData(args.experiment_folder).topology.get()

    # tasks = generate_fully_random_pareto(topology)
    # tasks = generate_fully_random_uniform(topology)
    # tasks = generate_greedy_problem_sarov9(topology)
    tasks = generate_greedy_problem_2nodes(topology)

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

    all_used_cpu = sum((task.cpu for task in tasks))
    all_avail_cpu = sum(int(data['max_cpu']) for _, data in topology.nodes(data=True))
    print(f'Resulting cpu load: {all_used_cpu / (all_avail_cpu * total_time)}')

    # burstiness_graph(3000, 300)
    burstiness_graph(1500, 150)
    # burstiness_graph(300, 50)
    print(f'average interval between tasks: {total_time / len(tasks)}')

    json_tasks = InputTasks(tasks)
    with open(os.path.join(args.experiment_folder, f'tasks_random_mem{max_mem_usage / all_avail_mem}_cpu{all_used_cpu / (all_avail_cpu * total_time)}_rate{total_time / len(tasks)}_alpha{alpha}_scale{x_min}.json'), 'w') as f:
        f.write(json_tasks.model_dump_json())
