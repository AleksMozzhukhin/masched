import os
import re
import json
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict


class ResultFolder:
    def __init__(self, path):
        self._folder_path = path
        self._results = defaultdict(lambda: [])
        self._max_episode = 0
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
                match = re.search('(phi_values)_([0-9]+)-([0-9]+).json', file.name)
                if not match:
                    continue
                with open(file.path, 'r') as f:
                    self._parse_file(f, int(match[2]))
                print(f'parsed file {file.name}')

    def _plot(self, values: list, start: int, end: int, amount: int, x_name: str, filename: str):
        np_phi_values = np.array(values)
        np_linear = np.linspace(start, end, amount)
        pixel = 1/plt.rcParams['figure.dpi']
        figure, ax = plt.subplots(figsize=(1200*pixel, 800*pixel))
        ax.plot(np_linear, np_phi_values, label='phi')
        ax.set_xlabel(x_name)
        ax.set_ylabel('phi value')
        ax.legend()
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

    def plot_average_best_horizon(self):
        plot_period = 10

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

        return phi_values
        # return self._boxplot(phi_values, 100, 'traffic matrix number', 'boxplot.png')

        # full graph
        self._plot(phi_values, 0, len(phi_values) - 1, len(phi_values), 'episode', f'replot_0-{len(phi_values)}.png')

        # averaged graph
        self._plot(averaged_values, 0, len(averaged_values) - 1, len(averaged_values),
                   f'episode batch ({plot_period} per batch)', 'replot_averaged_full.png')


if __name__ == '__main__':
    print('This tool allows to view result data from any episode.\n'
          'First enter the path to result folder, the one which contains graphs and json files.\n'
          'Then enter number of episode you want to explore\n'
          'Exit with ctrl+c.')
    result_path = input('Path to random result folder: ')
    folder = ResultFolder(result_path)
    res_random = folder.plot_average_best_horizon()

    result_path = input('Path to single result folder: ')
    folder = ResultFolder(result_path)
    res_single = folder.plot_average_best_horizon()

    result_path = input('Path to seq result folder: ')
    folder = ResultFolder(result_path)
    res_sequential = folder.plot_average_best_horizon()

    result_path = input('Path to empty result folder: ')
    folder = ResultFolder(result_path)
    res_empty = folder.plot_average_best_horizon()

    box_values_random = []
    for matrix_num in range(0, len(res_random) // 100):
        box_values_random.append(np.array(res_random[matrix_num * 100:(matrix_num + 1) * 100]))
    np_phi_values_random = np.transpose(np.array(box_values_random))

    box_values_single = []
    for matrix_num in range(0, len(res_single) // 100):
        box_values_single.append(np.array(res_single[matrix_num * 100:(matrix_num + 1) * 100]))
    np_phi_values_single = np.transpose(np.array(box_values_single))

    box_values_sequential = []
    for matrix_num in range(0, len(res_sequential) // 100):
        box_values_sequential.append(np.array(res_sequential[matrix_num * 100:(matrix_num + 1) * 100]))
    np_phi_values_seq = np.transpose(np.array(box_values_sequential))

    box_values_empty = []
    for matrix_num in range(0, len(res_empty) // 100):
        box_values_empty.append(np.array(res_empty[matrix_num * 100:(matrix_num + 1) * 100]))
    np_phi_values_empty = np.transpose(np.array(box_values_empty))

    labels = []
    combined_values = []
    index = 1
    for rv, sv, sqv, ev in zip(box_values_random, box_values_single, box_values_sequential, box_values_empty):
        combined_values.append(rv)
        combined_values.append(sv)
        combined_values.append(sqv)
        combined_values.append(ev)
        labels.extend((f'{index}rand', f'{index}singl', f'{index}seq', f'{index}learn'))
        index += 1

    np_combined_values = np.transpose(np.array(combined_values))

    positions_base = list(range(1, 51, 1))
    positions1 = [x - 0.3 for x in positions_base]
    positions2 = [x - 0.1 for x in positions_base]
    positions3 = [x + 0.1 for x in positions_base]
    positions4 = [x + 0.3 for x in positions_base]

    pixel = 1 / plt.rcParams['figure.dpi']
    figure, ax = plt.subplots(figsize=(1200 * pixel, 800 * pixel))
    c = 'red'
    ax.boxplot(
            # np_phi_values_random, positions=positions1, patch_artist=True,
            np.transpose(np.array(res_random)),  positions=[0.5], patch_artist=True,
            boxprops=dict(facecolor=c, color=c),
            capprops=dict(color=c),
            whiskerprops=dict(color=c),
            flierprops=dict(color=c, markeredgecolor=c),
            medianprops=dict(color='orange'), widths=0.5)
    c = 'green'
    ax.boxplot(
            # np_phi_values_single, positions=positions2, patch_artist=True,
            np.transpose(np.array(res_single)),  positions=[0], patch_artist=True,
            boxprops=dict(facecolor=c, color=c),
            capprops=dict(color=c),
            whiskerprops=dict(color=c),
            flierprops=dict(color=c, markeredgecolor=c),
            medianprops=dict(color='grey'), widths=0.5)
    c = 'blue'
    ax.boxplot(
            # np_phi_values_seq, positions=positions3, patch_artist=True,
            np.transpose(np.array(res_sequential)), positions=[-0.5], patch_artist=True,
            boxprops=dict(facecolor=c, color=c),
            capprops=dict(color=c),
            whiskerprops=dict(color=c),
            flierprops=dict(color=c, markeredgecolor=c),
            medianprops=dict(color='cyan'), widths=0.5)
    c = 'black'
    ax.boxplot(
            # np_phi_values_empty, positions=positions4, patch_artist=True,
            np.transpose(np.array(res_empty)),  positions=[-1], patch_artist=True,
            boxprops=dict(facecolor=c, color=c),
            capprops=dict(color=c),
            whiskerprops=dict(color=c),
            flierprops=dict(color=c, markeredgecolor=c),
            medianprops=dict(color='yellow'), widths=0.5)
    # plt.xlim(0, 51)
    # plt.xticks(positions_base, positions_base)
    plt.savefig(os.path.join(result_path, 'all_models_box.png'), bbox_inches='tight')
    plt.close()

    # np_phi_values_random = np.array(res_random)
    # np_phi_values_single = np.array(res_single)
    # np_phi_values_seq = np.array(res_sequential)
    # np_phi_values_empty = np.array(res_empty)
    # np_linear = np.linspace(0, 499, 500)
    # pixel = 1 / plt.rcParams['figure.dpi']
    # figure, ax = plt.subplots(figsize=(1200 * pixel, 800 * pixel))
    # ax.plot(np_linear, np_phi_values_random, label='random')
    # ax.plot(np_linear, np_phi_values_single, label='single')
    # ax.plot(np_linear, np_phi_values_seq, label='sequential')
    # ax.plot(np_linear, np_phi_values_empty, label='no model')
    # ax.set_xlabel('episode batch (10 per batch)')
    # ax.set_ylabel('phi value')
    # ax.legend()
    # plt.savefig(os.path.join(result_path, 'all_models.png'), bbox_inches='tight')
    # plt.close()
