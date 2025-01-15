import itertools
import sys
import os
import re
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
import numpy as np
from collections import defaultdict
from math import ceil

from cfn_stand.data_structures import InputData


def find_convergence(phi_values):
    window = 100
    C = 0.01
    i = 0
    for i in range(int(len(phi_values) / window)):
        end = min((i + 1) * window, len(phi_values))
        phi_avg = sum(phi_values[i * window:end]) / window
        if phi_avg < C:
            return end
    return len(phi_values)


class ResultFolder:
    def __init__(self, path, parameter_name='phi_values'):
        self._folder_path = path
        self._results = defaultdict(lambda: [])
        self._results2 = []
        self._max_episode = 0
        self._parameter_name = parameter_name
        self._parse_folder()

    def _parse_file(self, file_obj, start):
        data_list = json.load(file_obj)
        episode_index = start
        for episode_data in data_list:
            self._results[episode_index] = episode_data
            episode_index += 1

        if episode_index > self._max_episode:
            self._max_episode = episode_index

    def _parse_folder(self, path=None):
        cur_path = path if path else self._folder_path
        with os.scandir(cur_path) as files:
            for file in files:
                if file.is_dir(follow_symlinks=False):
                    self._parse_folder(file.path)
                    continue
                if not file.is_file():
                    continue
                match = re.search(f'({self._parameter_name})_([0-9]+)-([0-9]+).json', file.name)
                if not match:
                    continue
                with open(file.path, 'r') as f:
                    self._parse_file(f, int(match[2]))
                print(f'parsed file {file.name}')

    def _parse_file2(self, file_obj):
        data_list = json.load(file_obj)
        for run_data in data_list:
            self._results2.append(run_data[0])

    def _parse_folder2(self, path=None):
        cur_path = path if path else self._folder_path
        with os.scandir(cur_path) as files:
            for file in files:
                if not file.is_file():
                    continue
                match = re.search('avg.json', file.name)
                if not match:
                    continue
                with open(file.path, 'r') as f:
                    self._parse_file2(f)
                print(f'parsed file {file.name}')

    def _plot(self, values: list, start: int, end: int, amount: int, x_name: str, filename: str):
        plt.rcParams.update({'font.size': 22})
        # plt.rc('xtick', labelsize=14)

        np_phi_values = np.array(values)
        np_linear = np.linspace(start, end, amount)
        pixel = 1/plt.rcParams['figure.dpi']
        figure, ax = plt.subplots(figsize=(1200*pixel, 800*pixel))
        ax.plot(np_linear, np_phi_values, label='phi')
        ax.set_xlabel(x_name)
        ax.set_ylabel(self._parameter_name)
        # ax.legend()
        # plt.ylim(0.01, 0.25)
        # plt.yticks([0.02, 0.022, 0.024, 0.026, ])
        plt.savefig(os.path.join(self._folder_path, filename), bbox_inches='tight')
        plt.close()

    def _boxplot(self, values: list, episodes_per_matrix: int, x_name: str, filename: str):
        box_values = []
        for matrix_num in range(0, len(values) // episodes_per_matrix):
            box_values.append(np.array(values[matrix_num * episodes_per_matrix:(matrix_num + 1) * episodes_per_matrix]))
        np_phi_values = np.transpose(np.array(box_values))
        pixel = 1/plt.rcParams['figure.dpi']
        figure, ax = plt.subplots(figsize=(1900*pixel, 800*pixel))
        ax.boxplot(np_phi_values)
        # ax.set_xlabel(x_name)
        # ax.set_ylabel('phi value')
        # ax.legend()
        plt.savefig(os.path.join(self._folder_path, filename), bbox_inches='tight')
        plt.close()

    def prepare_phi_values(self, max_episode=None):
        if max_episode:
            self._max_episode = max_episode

        # phi_values = [min(self._results[episode]) for episode in range(max_episode)]
        phi_values = [self._results[episode][-1] for episode in range(self._max_episode)]

        return phi_values

    def prepare_averaged_phi_values(self):
        # max_episode = min(self._max_episode, 1000)
        # phi_values = [min(self._results[episode]) for episode in range(max_episode)]
        plot_period = 5

        phi_values = [self._results[episode][-1] for episode in range(self._max_episode)]

        averaged_values = []
        number_of_points = (len(phi_values) // plot_period)
        if len(phi_values) % plot_period != 0:
            number_of_points += 1

        for i in range(number_of_points):
            start = i * plot_period
            end = min((i + 1) * plot_period, len(phi_values))
            averaged_values.append(sum(phi_values[start:end]) / (end - start))

        return averaged_values

    def plot_average_and_full(self, plot_period, parameter_name='phi_values', max_episode=None):
        if max_episode:
            self._max_episode = max_episode

        # phi_values = [min(self._results[episode]) for episode in range(self._max_episode)]
        phi_values = [self._results[episode][-1] for episode in range(self._max_episode)]

        averaged_values = []
        number_of_points = (len(phi_values) // plot_period)
        if len(phi_values) % plot_period != 0:
            number_of_points += 1

        for i in range(number_of_points):
            start = i * plot_period
            end = min((i + 1) * plot_period, len(phi_values))
            averaged_values.append(sum(phi_values[start:end]) / (end - start))

        # full graph
        self._plot(phi_values, 0, len(phi_values) - 1, len(phi_values), 'episode', f'{self._parameter_name}_0-{len(phi_values)}.png')

        # averaged graph
        self._plot(averaged_values, 0, len(averaged_values) - 1, len(averaged_values),
                   f'episode batch ({plot_period} per batch)', f'{self._parameter_name}_averaged_full.png')

def plot_multi(values_multi: list[list], legend: list[str], start: int, end: int, amount: int, x_name: str,
               filename: str, folder_path: str):
    # props = dict(linewidth=2.0)
    # plt.rcParams.update({'font.size': 30})
    plt.rcParams.update({'font.size': 26})
    # plt.rc('xtick', labelsize=14)

    # colors = ['black', 'magenta', 'red', 'green']  # 1-6
    # lw = [1, 1, 2, 3]  # 1-6
    # colors = ['green', 'blue', 'indigo', 'grey']  # 6-20
    # lw = [3, 2, 1, 1]  # 6-20

    # colors = ['black', 'magenta', 'red', 'green', 'blue']  # roedunet
    # lw = [1, 1, 2, 2, 2]  # roedunet

    np_linear = np.linspace(start, end, amount)
    pixel = 1/plt.rcParams['figure.dpi']
    figure, ax = plt.subplots(figsize=(1800*pixel, 800*pixel))
    # figure, ax = plt.subplots(figsize=(2600*pixel, 1400*pixel))
    i = 0
    # for values, label, color, lw in zip(values_multi, legend, colors, lw):
    for values, label in zip(values_multi, legend):
        np_values = np.array(values)
        # print(f"shape: {np_values.shape} -- {label}")
        ax.plot(np_linear, np_values / 137, label=label)  #, color=color, linewidth=lw)
        # ax.boxplot(
        #     np.transpose(np.array(values[0:-1])), positions=[i],
        #     widths=0.35, showfliers=False, boxprops=props, whiskerprops=props, medianprops=props)
        i += 1

    # np_phi_values_g = np.array([0.061396] * amount)
    # np_phi_values_g = np.array([0.07446713891430598] * 200)  # 262
    # np_phi_values_g = np.array([0.10947987090006955] * 200)  # 503
    # np_phi_values_g = np.array([0.05233189751429043] * 80)  # 1541 old
    # np_phi_values_g = np.array([0.10152568906633899] * 80)  # 1541 new
    # np_phi_values_g = np.array([0.6337778204121749] * 67)  # 2792
    # np_phi_values_g = np.array([0.23108045835677624] * 80)  # 1248 old
    # np_phi_values_g = np.array([0.39986568927815974] * 80)  # 1248 new
    # np_phi_values_g = np.array([500] * 200)  # 503
    # np_phi_values_g = np.array([1533] * 80)  # 1541
    # np_phi_values_g = np.array([0.14591096683885937] * amount)
    # np_linear_g = np.linspace(start, end, amount)
    # ax.plot(np_linear_g, np_phi_values_g, label='Heuristic algorithm')

    # np_phi_values_g = np.array([0.0183] * 200)  # 262
    # np_phi_values_g = np.array([0.0183] * 200)  # 262
    # np_phi_values_g = np.array([0.0153] * 200)  # 503
    # np_phi_values_g = np.array([0.0037] * 80)  # 1541
    # np_phi_values_g = np.array([0.0510] * 80)  # 1248
    # np_phi_values_g = np.array([0.1369] * 67)  # 2792
    # np_linear_g = np.linspace(0, 199, 200)
    # ax.plot(np_linear_g, np_phi_values_g, label='Ф, Reference value')

    ax.set_xlabel(x_name)
    # ax.set_ylabel('Number of placed tasks', rotation=0)
    # ax.set_ylabel('Objective function value', rotation=0)
    ax.set_ylabel('Tasks: SortedML vs ML, 16cpu, four_corners, G=1.1, Load=0.9, Random Gen, 137 tasks, gen3', rotation=0)
    ax.yaxis.set_label_coords(0.5, 1.01)
    ax.legend(fontsize=30, loc='upper right')
    # plt.ylim(0.0, 0.12)
    # plt.ylim(0.0, 0.35)
    plt.ylim(0.9, 1.01)
    # plt.xlim(-1, 162)
    plt.grid()
    # plt.yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    # plt.xticks([0, 1, 2, 3, 4], ['1 domain', '2 domains', '4 domains', '6 domains', '7 domains'])
    # plt.savefig(os.path.join(folder_path, filename), bbox_inches='tight')
    plt.tight_layout()
    plt.savefig(os.path.join(folder_path, filename))
    plt.savefig(os.path.join(folder_path, filename+'.eps'), format='eps')
    plt.close()

def plot_average_and_full_multi(plot_period, folders, max_episode=None):
    if max_episode is None:
        max_episode = folders[0]._max_episode
        assert(all(folder._max_episode == folders[0]._max_episode for folder in folders))

    folder_path = folders[0]._folder_path
    # assert(all(folder._folder_path == folders[0]._folder_path for folder in folders))

    # values_multi = []
    values_multi = [[folder._results[episode][-1] for episode in range(max_episode)] for folder in folders]
    # values_multi.append([folders[0]._results[episode][-1] - folders[-1]._results[episode][-1] for episode in range(max_episode)])
    # values_multi.append([folders[1]._results[episode][-1] for episode in range(max_episode)])
    # values_multi.append([folders[2]._results[episode][-1] for episode in range(max_episode)])

    averaged_values_multi = []
    for values in values_multi:
        averaged_values = []
        number_of_points = (len(values) // plot_period)
        if len(values) % plot_period != 0:
            number_of_points += 1
        averaged_values_multi.append(averaged_values)

    for values, averaged_values in zip(values_multi, averaged_values_multi):
        for i in range(number_of_points):
            start = i * plot_period
            end = min((i + 1) * plot_period, len(values))
            averaged_values.append(sum(values[start:end]) / (end - start))

    N = len(values_multi[0])
    # print(f"lenghts: {[len(values) for values in values_multi]}")
    assert(all(len(values) == len(values_multi[0]) for values in values_multi))

    N_averaged = len(averaged_values_multi[0])
    # print(f"lenghts: {[len(averaged_values) for averaged_values in averaged_values_multi]}")
    assert(all(len(averaged_values) == len(averaged_values_multi[0]) for averaged_values in averaged_values_multi))

    # parameter_names = [folder._parameter_name for folder in folders]
    parameter_names = ['Normal ML', 'Sorted ML']
    # parameter_names = ['1 domain', '2 domains', '4 domains', '6 domains', '10 domains', '15 domains', '20 domains']
    # parameter_names = ['1 domain', '2 domains', '4 domains', '6 domains']
    # parameter_names = ['6 domains', '10 domains', '15 domains', '20 domains']
    # parameter_names = ['1 domain', '2 domains', '4 domains', '6 domains', '7 domains']
    # parameter_names = ['N = 5', 'N = 10', 'N = 20', 'N = 40', 'N = 80']
    # parameter_names = ['Ф, DoTA algorithm', 'Memory deviation, DoTA algorithm', 'Cpu deviation, DoTA algorithm']
    # parameter_names = ['Main algorithm']
    parameter_names_str = ','.join(folder._parameter_name for folder in folders)

    # for values, averaged_values, parameter_name in zip(values_multi, averaged_values_multi, parameter_names):
    #     print(f"SHAPE: {np.array(values).shape}, {np.array(averaged_values).shape} -- {parameter_name}")

    # full graph
    plot_multi(values_multi, parameter_names, 0, N - 1, N,
               x_name='episode',
               filename=f'{parameter_names_str}_0-{N}.png',
               folder_path=folder_path)

    # averaged graph
    plot_multi(averaged_values_multi, parameter_names, 0, N_averaged - 1, N_averaged,
               x_name=f'Episode batch (average over {plot_period} episodes)',
               filename=f'{parameter_names_str}_averaged_full.png',
               folder_path=folder_path)



def K_experiment():
    result_path = input('Path to 1 iter result folder: ')
    folders = [ResultFolder(result_path+f'_{i}') for i in range(1, 10)]
    averages_for_1 = [find_convergence(folder.prepare_phi_values()) for folder in folders]

    result_path = input('Path to 2 iter result folder: ')
    folders = [ResultFolder(result_path+f'_{i}') for i in range(1, 8)]
    averages_for_2 = [find_convergence(folder.prepare_phi_values()) for folder in folders]

    result_path = input('Path to 3 iter result folder: ')
    folders = [ResultFolder(result_path+f'_{i}') for i in range(1, 12)]
    averages_for_3 = [find_convergence(folder.prepare_phi_values()) for folder in folders]

    result_path = input('Path to 4 iter result folder: ')
    folders = [ResultFolder(result_path+f'_{i}') for i in range(1, 10)]
    averages_for_4 = [find_convergence(folder.prepare_phi_values()) for folder in folders]

    result_path = input('Path to 5 iter result folder: ')
    folders = [ResultFolder(result_path+f'_{i}') for i in range(1, 9)]
    averages_for_5 = [find_convergence(folder.prepare_phi_values()) for folder in folders]

    pixel = 1 / plt.rcParams['figure.dpi']
    plt.rcParams.update({'font.size': 22})
    plt.rc('xtick', labelsize=14)
    figure, ax = plt.subplots(figsize=(1200 * pixel, 1200 * pixel))
    ax.set_ylabel('Episodes for convergence')

    ax.boxplot(np.transpose(np.array(averages_for_1)), positions=[-1], widths=0.35)
    ax.boxplot(np.transpose(np.array(averages_for_2)), positions=[0], widths=0.35)
    ax.boxplot(np.transpose(np.array(averages_for_3)), positions=[1], widths=0.35)
    ax.boxplot(np.transpose(np.array(averages_for_4)), positions=[2], widths=0.35)
    ax.boxplot(np.transpose(np.array(averages_for_5)), positions=[3], widths=0.35)
    plt.ylim(0, 2700)
    plt.yticks([0, 300, 600, 900, 1200, 1500, 1800, 2100, 2400])
    plt.xticks([-1, 0, 1, 2, 3], ['K = 1', 'K = 2', 'K = 3', 'K = 4', 'K = 5'])
    plt.savefig(os.path.join('./', 'different_k.png'), bbox_inches='tight')
    plt.close()


def multiple_model_experiment():
    result_path = input('Path to random result folder: ')
    folder = ResultFolder(result_path)
    res_random = folder.prepare_averaged_phi_values()

    result_path = input('Path to seq result folder: ')
    folder = ResultFolder(result_path)
    res_sequential = folder.prepare_averaged_phi_values()

    result_path = input('Path to empty result folder: ')
    folder = ResultFolder(result_path)
    res_empty = folder.prepare_averaged_phi_values()

    pixel = 1 / plt.rcParams['figure.dpi']
    plt.rcParams.update({'font.size': 22})
    plt.rc('xtick', labelsize=14)
    figure, ax = plt.subplots(figsize=(1800 * pixel, 1200 * pixel))
    ax.set_ylabel('Phi value')
    ax.set_xlabel('Episode batch (5 per episode)')

    # ax.boxplot(np.transpose(np.array(res_random)),  positions=[-1], widths=0.35)
    # ax.boxplot(np.transpose(np.array(res_sequential)),  positions=[0], widths=0.35)
    # ax.boxplot(np.transpose(np.array(res_empty)),  positions=[1], widths=0.35)
    np_linear = np.linspace(0, 500, 500)
    ax.plot(np_linear, res_random, label='random')
    ax.plot(np_linear, res_sequential, label='sequential')
    ax.plot(np_linear, res_empty, label='untrained')
    ax.legend()
    plt.ylim(0.03, 0.16)
    # plt.yticks([0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14])
    # plt.xticks([-1, 0, 1/], ['Random training', 'Sequential Training', 'Untrained'])
    plt.savefig(os.path.join(result_path, '3models_box.png'), bbox_inches='tight')
    plt.close()


def ecmp_experiment():
    result_path = input('Path to ecmp result folder: ')
    folder = ResultFolder(result_path)
    res_ecmp = folder.prepare_phi_values()

    result_path = input('Path to ucmp result folder: ')
    folder = ResultFolder(result_path)
    res_ucmp = folder.prepare_phi_values()

    # result_path = input('Path to centralized result folder: ')
    # folder = ResultFolder(result_path)
    # res_centralized = folder.prepare_phi_values()

    result_path = input('Path to mate result folder: ')
    folder = ResultFolder(result_path)
    res_mate = folder.prepare_phi_values()

    pixel = 1 / plt.rcParams['figure.dpi']
    plt.rcParams.update({'font.size': 22})
    plt.rc('xtick', labelsize=14)
    figure, ax = plt.subplots(figsize=(1200 * pixel, 1200 * pixel))
    ax.set_ylabel('Phi value')
    ax.boxplot(
            np.transpose(np.array(res_ecmp)),  positions=[-1],
            widths=0.5)
    ax.boxplot(
            np.transpose(np.array(res_ucmp)),  positions=[0],
            widths=0.5)
    # ax.boxplot(
    #         np.transpose(np.array(res_centralized)),  positions=[1],
    #         widths=0.5)
    ax.boxplot(
            np.transpose(np.array(res_mate)),  positions=[1],
            widths=0.5, showfliers=False)

    plt.ylim(0.02, 0.18)
    # plt.yticks([0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.15])
    plt.xticks([-1, 0, 1], ['ECMP-hashing', 'UCMP-hashing',  'MAROH'])
    plt.savefig(os.path.join(result_path, 'advantage_all.eps'), bbox_inches='tight', format='eps')
    plt.close()


def normal_plot():
    if len(sys.argv) < 2:
        print('Usage: python plot.py number [parameter_name]\n'
              'Number means plot period - the amount of episodes to aggregate into a single point on the graph\n'
              'parameter_name means which parameter to plot. Result folder has files xxx_N-NN.json files.\n'
              '  Put xxx name here (for example phi_values of tasks_placed) to use these files to produce a graph'
              '  If empty, assumes phi_values')
        exit(1)
    result_path = None
    argv = [] # argv without flags
    for arg in sys.argv[1:]:
        if arg.startswith('-'):
            if arg == '-y':
                result_path = '.'
        else:
            argv.append(arg)
    plot_period = int(argv[0])
    if len(argv) >= 2:
        parameter_names = argv[1:]
    else:
        parameter_names = ['phi_values']
    if result_path is None:
        result_path = input('Path to result folder: ')
    # folders = [ResultFolder(result_path, parameter_name=parameter_name)
    #            for parameter_name in parameter_names]
    # folders.append(ResultFolder(result_path, parameter_name='penalties'))

    # domains
    # folders = [
    #            ResultFolder('./result_seed7341_1dom_2023-12-06,09-56-34', parameter_name='phi_values'),
    #            ResultFolder('./result_seed7341_4dom_2023-12-05,12-04-28', parameter_name='phi_values'),
    #            ResultFolder('./result_seed7341_7dom_2023-12-05,12-03-28',parameter_name='phi_values'),
    #            ResultFolder('./result_seed7341_11dom_2023-12-05,12-06-25', parameter_name='phi_values'),
    #            ResultFolder('./result_seed7341_15dom_2023-12-05,15-09-07', parameter_name='phi_values')
    #            ]

    # ring
    # folders = [ResultFolder('./ring_5/seed7341_cpuscale1_statenorm_50_2023-11-22,18-24-09', parameter_name='phi_values'),
    #            ResultFolder('./ring_10/normalize_2023-11-24,01-42-03', parameter_name='phi_values'),
    #            ResultFolder('./ring_20/normalize_partial100_clip0.2_eps0.85_2023-11-25,04-43-06',parameter_name='phi_values'),
    #            ResultFolder('./ring_40/normalize_2023-11-24,02-23-45', parameter_name='phi_values'),
    #            ResultFolder('./ring_80/normalize_partial0_batch75_clip0.2_eps0.85_2023-11-26,06-15-45', parameter_name='phi_values')
    #            ]

    # medium_normalize
    # folders = [
    #            ResultFolder('./result_clip0.2_2792_3_2023-12-05,10-59-33', parameter_name='phi_values'),
    #            ResultFolder('./result_clip0.2_no_normalize_2792_2023-12-06,13-42-06', parameter_name='phi_values')
    #            ]

    # 56_normalize
    # folders = [
    #            ResultFolder('./result_batch75_1248_2_2023-11-24,15-13-44', parameter_name='phi_values'),
    #            ResultFolder('./result_no_normalize_1248_2023-12-04,02-02-27', parameter_name='phi_values')
    #            ]

    # corner_normalize
    # folders = [
    #            ResultFolder('./result_batch50_503_2_2023-11-25,13-15-37', parameter_name='phi_values'),
    #            ResultFolder('./result_no_normalize_503_2023-12-04,02-04-42', parameter_name='phi_values')
    #            ]

    # palmetto
    # folders = [
    #            # ResultFolder('./monetec_1dom_2024-06-10,16-37-58', parameter_name='phi_values'),
    #            # ResultFolder('./monetec_2dom_2024-06-10,17-33-40', parameter_name='phi_values'),
    #            # ResultFolder('./monetec_4dom_2024-06-10,01-20-08', parameter_name='phi_values'),
    #            ResultFolder('./monetec_6dom_2024-06-10,01-22-21', parameter_name='phi_values'),
    #            ResultFolder('./monetec_10dom_2024-06-11,00-23-34', parameter_name='phi_values'),
    #            ResultFolder('./monetec_15dom_2024-06-24,20-11-38', parameter_name='phi_values'),
    #            ResultFolder('./monetec_20dom_2024-06-24,17-09-13', parameter_name='phi_values')
    #            ]

    # roedunet
    # folders = [
    #            ResultFolder('./monetec_1dom_2024-06-13,02-24-44', parameter_name='phi_values'),
    #            ResultFolder('./monetec_2dom_2024-06-12,00-57-22', parameter_name='phi_values'),
    #            ResultFolder('./monetec_4dom_2024-06-12,00-56-26', parameter_name='phi_values'),
    #            ResultFolder('./monetec_6dom_2024-06-13,02-01-07', parameter_name='phi_values'),
    #            ResultFolder('./monetec_7dom_new_2024-06-25,14-17-33', parameter_name='phi_values'),
    #            ]

    folders = [
               ResultFolder('./random_0.9_g1.1_3_10000_2024-12-03,22-58-50', parameter_name='tasks_placed'),
               ResultFolder('./sorted_random_0.9_g1.1_3_10000_2024-12-02,12-26-21', parameter_name='tasks_placed'),
               ]

    plot_average_and_full_multi(plot_period=plot_period, folders=folders, max_episode=None)


class HandlerBoxPlot(HandlerBase):
    def __init__(self, linestyle, linewidth, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.my_linestyle = linestyle
        self.my_linewidth = linewidth

    def create_artists(self, legend, orig_handle,
                   xdescent, ydescent, width, height, fontsize,
                   trans):
        a_list = []
        a_list.append(Line2D(np.array([0, 0, 1, 1, 0])*width-xdescent,
                                              np.array([0.25, 0.75, 0.75, 0.25, 0.25])*height-ydescent, linewidth=self.my_linewidth, linestyle=self.my_linestyle)) # box

        a_list.append(Line2D(np.array([0.5,0.5])*width-xdescent,
                                              np.array([0.75,1])*height-ydescent, linewidth=self.my_linewidth, linestyle=self.my_linestyle)) # top vert line

        a_list.append(Line2D(np.array([0.5,0.5])*width-xdescent,
                                              np.array([0.25,0])*height-ydescent, linewidth=self.my_linewidth, linestyle=self.my_linestyle)) # bottom vert line

        a_list.append(Line2D(np.array([0.25,0.75])*width-xdescent,
                                              np.array([1,1])*height-ydescent, linewidth=self.my_linewidth, linestyle=self.my_linestyle)) # top whisker

        a_list.append(Line2D(np.array([0.25,0.75])*width-xdescent,
                                              np.array([0,0])*height-ydescent, linewidth=self.my_linewidth, linestyle=self.my_linestyle)) # bottom whisker

        a_list.append(Line2D(np.array([0,1])*width-xdescent,
                                              np.array([0.5,0.5])*height-ydescent, color='black', linewidth=self.my_linewidth, linestyle=self.my_linestyle)) # median
        for a in a_list:
            a.set_color(orig_handle.get_color())
        return a_list


def statistic_boxplot(p_name=None):
    if len(sys.argv) < 2:
        print('Usage: python plot.py number [parameter_name]\n'
              'Number means plot period - the amount of episodes to aggregate into a single point on the graph\n'
              'parameter_name means which parameter to plot. Result folder has files xxx_N-NN.json files.\n'
              '  Put xxx name here (for example phi_values of tasks_placed) to use these files to produce a graph'
              '  If empty, assumes phi_values')
        exit(1)
    plot_period = int(sys.argv[1])
    if p_name:
        parameter_name = p_name
    elif len(sys.argv) == 3:
        parameter_name = sys.argv[2]
    else:
        parameter_name = 'phi_values'

    paths = [
        './comp_sequence_schedule_613_2024-12-23,06-31-35',
        './comp_sorted_schedule_613_2024-12-22,16-21-51'
    ]

    # paths = [
    #         './result_batch75_1248_2_2023-11-24,15-13-44',
    #         './paper_gen2_2023-12-23,02-05-36',
    #         './paper_gen3_2023-12-23,02-10-36',
    #         './paper_gen4_2023-12-23,02-11-55',
    #         './paper_gen5_2023-12-06,22-56-47',
    #         './paper_gen6_2023-12-07,11-42-27',
    #         './paper_gen7_2023-12-23,02-16-34',
    #         './paper_gen8_2023-12-23,02-17-20',
    #         './paper_gen10_2023-12-08,05-27-13'
    # ]

    # paths = [
    #         './result_batch75_1248_2023-11-23,13-21-36',
    #         './result_batch75_1248_2_2023-11-24,15-13-44',
    #         './result_batch75_1248_3_2023-11-24,15-14-23',
    #         './result_batch75_1248_4_2023-11-24,15-15-09',
    #         './result_batch25_1248_2023-11-23,13-24-36'
    # ]

    # paths = [
    #         './result_batch50_503_1_2023-11-25,13-13-14',
    #         './result_batch50_503_2_2023-11-25,13-15-37',
    #         './result_batch50_503_3_2023-11-25,13-16-55',
    #         './result_batch50_503_4_2023-11-27,02-45-03',
    #         './result_batch50_503_5_2023-11-27,02-45-25'
    # ]

    # paths = [
    #         './result_clip0.2_2792_2023-12-04,02-16-39',
    #         './result_clip0.2_2792_1_2023-12-04,02-20-59',
    #         './result_clip0.2_2792_2_2023-12-05,10-59-53',
    #         './result_clip0.2_2792_3_2023-12-05,10-59-33',
    #         './result_clip0.2_2792_5_2023-12-06,13-40-20'
    # ]

    folders = [ResultFolder(result_path, parameter_name=parameter_name) for result_path in paths]
    penalty_folders = [ResultFolder(result_path, parameter_name='penalties') for result_path in paths]
    prepared_phi_values = [folder.prepare_phi_values() for folder in folders]
    prepared_penalties = [folder.prepare_phi_values() for folder in penalty_folders]
    # prepared_phi_values = [folder.prepare_averaged_phi_values() for folder in folders]

    pixel = 1 / plt.rcParams['figure.dpi']
    plt.rcParams.update({'font.size': 26})
    plt.rc('xtick', labelsize=26)
    figure, ax = plt.subplots(figsize=(2500 * pixel, 1200 * pixel))
    ax.set_ylabel(parameter_name)
    ax.set_xlabel(f'Episode batch (all values over {plot_period} episodes)')
    medianprops = dict(linestyle='-', linewidth=2, color='lightblue')
    boxprops = dict(linestyle='-', linewidth=2, color='blue')
    medianprops_greedy = dict(linestyle='-', linewidth=1, color='orange')
    boxprops_greedy = dict(linestyle='-', linewidth=1, color='red')

    mprops_dicts = [dict(), dict()]
    bprops_dicts = [dict(), dict()]
    mprops_dicts[0] = dict(linestyle='-', linewidth=2, color='lightblue')
    mprops_dicts[1] = dict(linestyle='-', linewidth=2, color='red')
    bprops_dicts[0] = dict(linestyle='-', linewidth=2, color='blue')
    bprops_dicts[1] = dict(linestyle='-', linewidth=2, color='orange')

    # xticks_array = list(range(20000 // plot_period))
    # xticks_array = []
    # xticks_lables = []
    # max_episode = 10000
    # for i in range((max_episode // plot_period)):
    # # for i in range((1000 // plot_period)):
    # # for i in range((400 // plot_period)):
    # # for i in range((198 // plot_period)):
    #     all_values = []
    #     for phi_values, penalties in zip(prepared_phi_values, prepared_penalties):
    #         all_values.extend(phi_values[plot_period * i:plot_period * (i + 1)])
    #         # all_values.extend([phi - pen for phi, pen in zip(phi_values[plot_period * i:plot_period * (i + 1)], penalties[plot_period * i:plot_period * (i + 1)])])
    #         # all_values.extend(phi_values[plot_period // 5 * i:plot_period // 5 * (i + 1)])
    #     ax.boxplot(
    #             np.transpose(np.array(all_values)),  positions=[i],
    #             widths=0.45, showfliers=False, medianprops=medianprops, boxprops=boxprops, whiskerprops=boxprops, capprops=boxprops)
    #     if i % 5 == 0:
    #         xticks_lables.append(str(i))
    #         xticks_array.append(i)

    # greedy_values = [0.39986568927815974, 0.38587037645530375, 0.44599104560331554, 0.3426077843911379,
    #                  0.40571727415537284, 0.3722125096711042, 0.41588142034084563, 0.38433335564972143,
    #                  0.47008670679876696]
    # ax.boxplot(
    #     np.transpose(np.array(greedy_values)), positions=[i + 1],
    #     widths=0.45, showfliers=False, medianprops=medianprops_greedy, boxprops=boxprops_greedy, whiskerprops=boxprops_greedy, capprops=boxprops_greedy)

    xticks_array = []
    xticks_lables = []
    max_episode = 2000
    # max_episode = 7400
    n_tasks = 613
    for i in range((max_episode // plot_period)):
        all_values = []
        for v in prepared_phi_values:
            all_values.append(v[plot_period * i:plot_period * (i + 1)])
        for num, all_v in enumerate(all_values):
            if parameter_name == 'tasks_placed':
                ax.boxplot(
                    np.transpose(np.array(all_v) / n_tasks), positions=[i + 0.3 * num],
                    widths=0.2, showfliers=True, medianprops=mprops_dicts[num], boxprops=bprops_dicts[num],
                    whiskerprops=bprops_dicts[num], capprops=bprops_dicts[num])
            else:
                ax.boxplot(
                    np.transpose(np.array(all_v)), positions=[i + 0.3 * num],
                    widths=0.2, showfliers=True, medianprops=mprops_dicts[num], boxprops=bprops_dicts[num],
                    whiskerprops=bprops_dicts[num], capprops=bprops_dicts[num])
        if i % 1 == 0:
            xticks_lables.append(str(i))
            xticks_array.append(i)

    # np_phi_values = np.array([0.39986568927815974] * 134)  # 1248
    # np_linear = np.linspace(0, 133, 134)  # 1248
    # np_phi_values = np.array([0.10947987090006955] * 200)  # 503
    # np_linear = np.linspace(0, 199, 200)  # 503
    # np_phi_values = np.array([0.6337778204121749] * 66)  # 2792
    # np_linear = np.linspace(0, 65, 66)  # 2792
    # ax.plot(np_linear, np_phi_values, label='Heuristic algorithm')

    # np_phi_values = np.array([0.051] * 134)  # 1248
    # np_linear = np.linspace(0, 133, 134)  # 1248
    # np_phi_values = np.array([0.0153] * 200)  # 503
    # np_linear = np.linspace(0, 199, 200)  # 503
    # np_phi_values = np.array([0.1369] * 66)  # 2792
    # np_linear = np.linspace(0, 65, 66)  # 2792
    # ax.plot(np_linear, np_phi_values, label='Reference value')

    ax.set_ylabel(f'{parameter_name}: SortedML vs ML, 16cpu, four_corners, G=1.3, Load=0.9, {n_tasks} tasks, Schedule gen', rotation=0)
    ax.yaxis.set_label_coords(0.5, 1.01)
    ax.yaxis.grid(True)

    handles, labels = ax.get_legend_handles_labels()
    # patch = mpatches.Patch(color='grey', label='Manual Label')
    # my_label = Line2D([0], [0], label='DoTA algorithm', color='black', linewidth=4, linestyle='-')
    my_label1 = Line2D([0], [0], label='Normal ML', color='blue', linewidth=4, linestyle='-')
    my_label2 = Line2D([0], [0], label='Sorted ML', color='orange', linewidth=4, linestyle='-')
    handles.append(my_label1)
    handles.append(my_label2)
    # ax.legend(handles=handles, fontsize=26, loc='upper right')
    if parameter_name == 'tasks_placed':
        ax.legend(handles=handles, handler_map={my_label1: HandlerBoxPlot('-', 2), my_label2: HandlerBoxPlot('-', 2)},
                  handleheight=3, fontsize=26, loc='lower right')
    else:
        ax.legend(handles=handles, handler_map={my_label1: HandlerBoxPlot('-', 2), my_label2: HandlerBoxPlot('-', 2)},
                  handleheight=3, fontsize=26, loc='upper right')

    # plt.ylim(0.0, 0.35)
    plt.ylim(0.0, 0.35)
    if parameter_name == 'tasks_placed':
        plt.ylim(0.8, 1.01)
    # plt.ylim(1.9, 8.5)
    # plt.ylim(60, 84)
    plt.xticks(xticks_array, xticks_lables)
    # plt.savefig('./statistic_all.eps', bbox_inches='tight', format='eps')
    # plt.savefig(f'./statistic_withgreedy_{parameter_name}_{len(paths)}_{plot_period}.png', bbox_inches='tight')
    plt.tight_layout()
    plt.savefig(f'{paths[1]}/boxplot_compare_{parameter_name}.png')
    plt.savefig(f'{paths[1]}/boxplot_compare_{parameter_name}.eps', format='eps')
    plt.close()


def just_boxplot():
    pixel = 1 / plt.rcParams['figure.dpi']
    plt.rcParams.update({'font.size': 32})
    plt.rc('xtick', labelsize=32)
    figure, ax = plt.subplots(figsize=(1600 * pixel, 1200 * pixel))
    medianprops_cen = dict(linestyle='-', linewidth=3)#, color='lightblue')
    boxprops_cen = dict(linestyle='-', linewidth=2)#, color='blue')
    medianprops_hybrid = dict(linestyle='-', linewidth=3)#, color='orange')
    boxprops_hybrid = dict(linestyle='-', linewidth=2)#, color='red')
    medianprops_dec = dict(linestyle='-', linewidth=3)#, color='lime')
    boxprops_dec = dict(linestyle='-', linewidth=2)#, color='green')

    ax.set_ylabel('Objective function value', rotation=0)
    ax.yaxis.set_label_coords(0.5, 1.01)
    ax.yaxis.grid(True)

    # 56
    hybrid_values = [0.3750272661654045, 0.4247702373250855, 0.36472272561091285, 0.35428435617716836,
                     0.4427135871592091, 0.39341957718081855, 0.46963443112086073, 0.40076638735731795,
                     0.33232455050225884, 0.36170601258927315]

    centralized_values = [0.2508482953880586, 0.23045904403303605, 0.26891048760878444, 0.30844902772135885,
                          0.2766469065837172, 0.28474740722400327, 0.25304044662094033, 0.28110537951911263,
                          0.2999728259395236, 0.2491276656575325]

    decentralized_values = [0.533538819544396, 0.6848912720333022, 0.4762955519933957, 0.462619324813671,
                            0.4748256697660553, 0.6573568061461013, 0.4779119401994185, 0.5160738648082155,
                            0.5108041805053732, 0.5419144787586239]

    decentralized_values_bfs = [0.25242411962344297, 0.2968883925393224, 0.3666025371856811, 0.33980310185884155,
                                0.2580025131719382, 0.32776711807929915, 0.3068194025581253, 0.2927129620157427,
                                0.32205599134209273, 0.28904414221381736]

    decentralized_values_bfs_distlim = [0.5242647626024151, 0.4404467059534792, 0.46432466178940734, 0.5114658025331393,
                                        0.42808295261553725, 0.5059248864960667, 0.5884169354542252, 0.49973555273262515,
                                        0.5176100605678455, 0.5456027312213322]

    # 123
    hybrid_values = [0.6973513743695554, 0.8160122860553286, 0.5882002748462805, 0.8180878336046191,
                     0.671211872938799, 0.6503197852130167, 0.7412174259003188, 0.741747257652037,
                     0.7003643428864748, 0.7003643428864748]

    centralized_values = [0.608689726722285, 0.6367807449327042, 0.5267357862547968, 0.5879679369027817,
                          0.5457098216786916, 0.5136564462534641, 0.6190500465531973, 0.608349884022712,
                          0.5078154297663252, 0.5078154297663252]

    decentralized_values = [0.8284562342366342, 1.039736232427633, 0.8785604252007526, 0.8327638452402131,
                            0.7800584424468442, 0.8874286913585662, 0.6910019131673848, 0.858422967974416,
                            1.150490682031789, 1.150490682031789]

    decentralized_values_bfs = [0.7720633936851603, 0.7952566391493363, 0.585995386006601, 0.6036129358810329,
                                0.7658724918811808, 0.719026367583289, 0.6719063768594771, 0.6882218411320982,
                                0.7775539360796101, 0.7367188520935174]

    decentralized_values_bfs_distlim = [1.517324015374344, 1.5437328417186418, 1.5063914493110357, 1.4854288230184074,
                                        1.5640414970240748, 1.4357769070598645, 1.5505440109676365, 1.5735538175068093,
                                        1.5149225971158944, 1.6634148450684987]

    print(sum(centralized_values) / 10)
    print(sum(hybrid_values) / 10)
    print(sum(decentralized_values_bfs_distlim) / 10)

    ax.boxplot(
        np.transpose(np.array(centralized_values)), positions=[-1],
        widths=0.35, showfliers=False, medianprops=medianprops_cen, boxprops=boxprops_dec, whiskerprops=boxprops_cen, capprops=boxprops_cen)
    ax.boxplot(
        np.transpose(np.array(hybrid_values)), positions=[0],
        widths=0.35, showfliers=False, medianprops=medianprops_hybrid, boxprops=boxprops_hybrid, whiskerprops=boxprops_hybrid, capprops=boxprops_hybrid)
    ax.boxplot(
        np.transpose(np.array(decentralized_values_bfs_distlim)), positions=[1],
        widths=0.35, showfliers=False, medianprops=medianprops_dec, boxprops=boxprops_dec, whiskerprops=boxprops_dec, capprops=boxprops_dec)

    plt.xticks([-1, 0, 1], ['Centralized', 'Hybrid',  'Decentralized'])
    plt.tight_layout()
    plt.savefig(f'./greedy_variants_56.png')
    plt.savefig(f'./greedy_variants_56.eps', format='eps')
    plt.close()


def many_boxplots():
    pixel = 1 / plt.rcParams['figure.dpi']
    plt.rcParams.update({'font.size': 28})
    plt.rc('xtick', labelsize=20)
    figure, ax = plt.subplots(figsize=(1200 * pixel, 800 * pixel))
    medianprops_old = dict(linestyle='--', linewidth=2, color='black')
    boxprops_old = dict(linestyle='--', linewidth=3)#, color='blue')
    medianprops_new = dict(linestyle='-', linewidth=2, color='black')
    boxprops_new = dict(linestyle='-', linewidth=3)#, color='red')

    ax.set_xlabel('Number of NPCR port failures')
    ax.set_ylabel('Overhead time, ms', rotation=0)
    # ax.set_ylabel('Objective function value', rotation=0)
    ax.yaxis.set_label_coords(0.5, 1.01)
    ax.yaxis.grid(True)

    old_domains = [
    ]
    new_domains = [
    ]
    # for i, old_val, new_val in zip(range(len(old_domains)), old_domains, new_domains):
    #     ax.boxplot(
    #         np.transpose(np.array(old_val)), positions=[float(i + 1) - 0.15],
    #         widths=0.25, showfliers=False, medianprops=medianprops_old, boxprops=boxprops_old, whiskerprops=boxprops_old, capprops=boxprops_old)
    #     ax.boxplot(
    #         np.transpose(np.array(new_val)), positions=[float(i + 1) + 0.15],
    #         widths=0.25, showfliers=False, medianprops=medianprops_new, boxprops=boxprops_new, whiskerprops=boxprops_new, capprops=boxprops_new)

    period = 5
    for i in range(0, len(old_domains), period):
        old_val = list(itertools.chain(*old_domains[i:i + period]))
        new_val = list(itertools.chain(*new_domains[i:i + period]))
        ax.boxplot(
            np.transpose(np.array(old_val)), positions=[float(i/period + 1) - 0.18],
            widths=0.25, showfliers=False, medianprops=medianprops_old, boxprops=boxprops_old, whiskerprops=boxprops_old, capprops=boxprops_old)
        ax.boxplot(
            np.transpose(np.array(new_val)), positions=[float(i/period + 1) + 0.18],
            widths=0.25, showfliers=False, medianprops=medianprops_new, boxprops=boxprops_new, whiskerprops=boxprops_new, capprops=boxprops_new)

    handles, labels = ax.get_legend_handles_labels()
    my_label1 = Line2D([0], [0], label='Static partitioning', color='black', linewidth=2, linestyle='--')
    my_label2 = Line2D([0], [0], label='Dynamic partitioning', color='black', linewidth=3, linestyle='-')
    handles.append(my_label1)
    handles.append(my_label2)
    ax.legend(handles=handles, handler_map={my_label1: HandlerBoxPlot('--', 2), my_label2: HandlerBoxPlot('-', 3)},
              handleheight=3, fontsize=26, loc='upper left')

    # plt.xticks(np.arange(1, 11, 1), np.arange(5, 51, 5))
    # plt.ylim(6.6, 11)
    plt.xticks([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], ['1-5', '6-10', '11-15', '16-20', '21-25', '26-30', '31-35', '36-40', '41-45', '46-50'])
    plt.tight_layout()
    plt.savefig(f'./overhead.png')
    plt.savefig(f'./overhead.eps', format='eps')
    plt.close()


def just_graphs():
    del_link = []
    new_dom = []

    plot_multi([del_link, new_dom], ['old partitioning', 'new_partitioning'], 1, 49, 50,
               x_name='number of deleted links',
               filename=f'deleted_links_123.png',
               folder_path='./')


def column_placement_plot():
    result_path = input('Path to result folder: ')
    rl_folder = ResultFolder(result_path, parameter_name='chosen_nodes')
    rl_folder_phi_values = ResultFolder(result_path, parameter_name='phi_deviation_cpu')
    greedy_folder = ResultFolder(result_path, parameter_name='greedy_placements')

    node_max_cpu = 20000
    episodes_to_look = 200
    max_episode = rl_folder_phi_values._max_episode
    v_max, episode_with_max = max([(rl_folder_phi_values._results[episode][-1], episode)
                               for episode in range(max_episode - episodes_to_look, max_episode)])
    v_min, episode_with_min = min([(rl_folder_phi_values._results[episode][-1], episode)
                               for episode in range(max_episode - episodes_to_look, max_episode)])

    print(v_max, v_min)
    return

    rl_values_max = rl_folder._results[episode_with_max]
    rl_values_min = rl_folder._results[episode_with_min]
    greedy_values = greedy_folder._results[0]

    tasks = InputData(result_path).tasks.get_all()
    total_duration = sum(ceil(task.cpu / node_max_cpu) for task in tasks)

    rl_exec_time_per_node_min = defaultdict(lambda: 0)
    rl_exec_time_per_node_max = defaultdict(lambda: 0)
    greedy_exec_time_per_node = defaultdict(lambda: 0)
    for greedy_node, rl_node_min, rl_node_max, task in zip(greedy_values, rl_values_min, rl_values_max, tasks):
        rl_exec_time_per_node_min[int(rl_node_min)] += ceil(task.cpu / node_max_cpu)
        rl_exec_time_per_node_max[int(rl_node_max)] += ceil(task.cpu / node_max_cpu)
        if greedy_node:
            greedy_exec_time_per_node[int(greedy_node)] += ceil(task.cpu / node_max_cpu)

    rl_exec_time_per_node_min = {k: v / total_duration for k, v in rl_exec_time_per_node_min.items()}
    rl_exec_time_per_node_max = {k: v / total_duration for k, v in rl_exec_time_per_node_max.items()}
    greedy_exec_time_per_node = {k: v / total_duration for k, v in greedy_exec_time_per_node.items()}

    plt.rcParams.update({'font.size': 26})
    pixel = 1/plt.rcParams['figure.dpi']
    figure, ax = plt.subplots(figsize=(1200*pixel, 800*pixel))
    ax.bar(rl_exec_time_per_node_min.keys(), rl_exec_time_per_node_min.values())

    plt.ylim(0.0, 0.2)
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(result_path, 'rl_placements_min'))
    plt.savefig(os.path.join(result_path, 'rl_placements_min.eps'), format='eps')
    plt.close()

    plt.rcParams.update({'font.size': 26})
    pixel = 1/plt.rcParams['figure.dpi']
    figure, ax = plt.subplots(figsize=(1200*pixel, 800*pixel))
    ax.bar(rl_exec_time_per_node_max.keys(), rl_exec_time_per_node_max.values())

    plt.ylim(0.0, 0.2)
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(result_path, 'rl_placements_max'))
    plt.savefig(os.path.join(result_path, 'rl_placements_max.eps'), format='eps')
    plt.close()

    plt.rcParams.update({'font.size': 26})
    pixel = 1/plt.rcParams['figure.dpi']
    figure, ax = plt.subplots(figsize=(1200*pixel, 800*pixel))
    ax.bar(greedy_exec_time_per_node.keys(), greedy_exec_time_per_node.values())

    plt.ylim(0.0, 0.2)
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(result_path, 'greedy_placements'))
    plt.savefig(os.path.join(result_path, 'greedy_placements.eps'), format='eps')
    plt.close()


if __name__ == '__main__':
    # many_boxplots()
    # just_graphs()
    # just_boxplot()
    statistic_boxplot()
    statistic_boxplot(p_name='tasks_placed')
    # normal_plot()
    # column_placement_plot()
    # ecmp_experiment()
    # multiple_model_experiment()
