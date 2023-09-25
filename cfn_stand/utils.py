import numpy as np

import copy
from math import ceil
from cfn_stand.data_structures import Task
from typing import Optional

from logging import getLogger
LOG = getLogger(__name__)

def divide_int(value: int, fractions: list[float]):
    """
    divide integer value by fractions (sum(fractions) == 1.0), so that the slices add up to this value
    """
    parts = []
    unallocated = value
    for frac in fractions:
        part = round(value * frac)
        part = min(unallocated, part)
        unallocated -= part
        parts.append(part)
    if unallocated > 0:
        for i, frac in enumerate(fractions):
            if frac > 0:
                parts[i] += unallocated
                unallocated = 0
                break
    return parts


def get_task_fraction(task: Task, fraction: float):
    task_alt = copy.deepcopy(task)
    task_alt.cpu = ceil(task.cpu * fraction)
    task_alt.size = ceil(task.size * fraction)
    return task_alt


def fit_task_fractions(fractions, max_fractions):
    """
    modify fractions, so fractions will be <= max_fractions.
    such an algorithm would possibly preserve the initial weighting by some extent
    (no evaluation of this aspect were done though).
    """
    # algorithm:
    # sort nodes by key = max_fractions - fractions
    # for i = 0,1,len(fractions)-2:
    #   remove such part of i-st node's fraction that it would be less or equal to max_fraction
    #   distribute this part evenly over nodes i+1, i+2, ...
    # if last node's fraction is now more than max_fraction, we remove the difference from it, and distribute
    # this difference among the other nodes with weights = max_fraction - fraction
    s = sum(max_fractions)
    if s < 1.0:
        return None
    if 1.0 <= s <= 1.0 + 1e-6:
        return np.array(max_fractions) / s
    max_fractions = np.array(max_fractions)
    fractions = np.array(fractions)
    fractions /= fractions.sum()
    idx_sorted = (max_fractions - fractions).argsort()
    n = len(fractions)
    for ii, i in list(enumerate(idx_sorted))[:-1]:
        diff = fractions[i] - max_fractions[i]
        # LOG.debug(f"diff {ii} {i}: {diff}")
        if diff > 0:
            fractions[i] = max_fractions[i]
            fractions[idx_sorted[ii + 1:]] += diff / (n - ii - 1)
            # LOG.debug(f"diff / {n - ii - 1} -> {ii} {i}")
    i = idx_sorted[-1]
    diff = fractions[i] - max_fractions[i]
    if diff > 0:
        fractions[i] = max_fractions[i]
        free_weights = (max_fractions - fractions)
        free_weights /= free_weights.sum()
        fractions += free_weights * diff
    fractions /= fractions.sum() # re-normalize after possible float errors
    return fractions