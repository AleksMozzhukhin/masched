import sys
import os
import re
import json
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict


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

        phi_values = [min(self._results[episode]) for episode in range(self._max_episode)]
        # phi_values = [self._results[episode][-1] for episode in range(self._max_episode)]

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
    plot_period = int(sys.argv[1])
    if len(sys.argv) == 3:
        parameter_name = sys.argv[2]
    else:
        parameter_name = 'phi_values'
    result_path = input('Path to result folder: ')
    folder = ResultFolder(result_path, parameter_name=parameter_name)
    folder.plot_average_and_full(plot_period=plot_period, max_episode=None)


if __name__ == '__main__':
    normal_plot()
    # ecmp_experiment()
    # multiple_model_experiment()
