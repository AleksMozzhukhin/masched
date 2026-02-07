from collections import defaultdict
from typing import Optional

try:
    import numba as nb
    _NUMBA_AVAILABLE = True
except Exception:
    nb = None
    _NUMBA_AVAILABLE = False


def make_schedule(schedule_start_time: int, tasks_data: list[tuple[str, int, int, int]], lazy: bool = False)\
        -> tuple[Optional[dict[str, list[tuple[int, int]]]], bool]:
    """
    build uniprocessor schedule of non-repeating tasks execution with EDF priorities and preemption
    tasks_data list of (task_id, arrival_timestamp, execution_duration, deadline_timestamp)]
    each task can begin executing not earlier than its arrival_time and schedule_start_time
    """
    tasks_intervals = defaultdict(list) # Resultant schedule dictionary
    tasks_data = list(tasks_data) # copy

    # Sort tasks based on their deadlines
    tasks_data.sort(key=lambda task_data: task_data[3])
    schedulable = True # Whether all tasks are schedulable

    k = 0 # index (i.e. priority) of first not fully scheduled task in tasks array (tasks_data)

    # Time pointer, which is always later than all placed execution intervals,
    # and each execution interval will be placed not earlier than t.
    t = schedule_start_time

    while k < len(tasks_data):
        # We'll schedule tasks execution by the following rules:
        # Tasks with later deadline than task j, can be executed
        # when j is either done or not ready
        non_ready_until = None # the earliest arrival of a task with number (priority) > j
        for j in range(k, len(tasks_data)):
            task_id, arrival_time, exec_dur, deadline = tasks_data[j]
            if arrival_time <= t:
                # task j is ready by t
                if exec_dur > 0:
                    # schedule task j in [t, non_ready_until]
                    interval_dur = min(exec_dur, non_ready_until - t) if non_ready_until is not None else exec_dur
                    tasks_intervals[task_id].append((t, t + interval_dur))
                    if t + interval_dur > deadline:
                        schedulable = False
                        if lazy:
                            return None, schedulable
                    t += interval_dur
                    tasks_data[j] = task_id, arrival_time, exec_dur - interval_dur, deadline
                    if non_ready_until is not None and t >= non_ready_until:
                        break
                else:
                    # task j is fully scheduled
                    assert(len(tasks_intervals[task_id]) > 0)
                    if tasks_intervals[task_id][-1][-1] > deadline:
                        schedulable = False
                        if lazy:
                            return None, schedulable
                    if j == k:
                        k = j + 1
            else:
                if exec_dur > 0:
                    # task j is not ready (haven't arrived) by t
                    # we'll be scheduling next task (by EDF order) for a period from t until arrival of any task in 1..j
                    if non_ready_until is None or arrival_time < non_ready_until:
                        non_ready_until = arrival_time
        if non_ready_until is not None and t < non_ready_until:
            # We have to insert an idle interval in the schedule, because by t all tasks are
            # either done or not ready.
            t = non_ready_until

    return dict(tasks_intervals), schedulable


def _edf_is_schedulable_py(arrivals, exec_durs, deadlines, schedule_start_time: int) -> bool:
    exec_rem = list(exec_durs)
    n = len(exec_rem)
    t = schedule_start_time
    k = 0

    while k < n:
        non_ready_until = None
        for j in range(k, n):
            arrival = arrivals[j]
            rem = exec_rem[j]
            deadline = deadlines[j]

            if arrival <= t:
                if rem > 0:
                    if non_ready_until is not None:
                        interval_dur = min(rem, non_ready_until - t)
                    else:
                        interval_dur = rem

                    t += interval_dur
                    rem -= interval_dur
                    exec_rem[j] = rem

                    if rem <= 0 and t > deadline:
                        return False

                    if non_ready_until is not None and t >= non_ready_until:
                        break
                else:
                    if j == k:
                        k = j + 1
            else:
                if rem > 0 and (non_ready_until is None or arrival < non_ready_until):
                    non_ready_until = arrival

        if non_ready_until is not None and t < non_ready_until:
            t = non_ready_until

        while k < n and exec_rem[k] <= 0:
            k += 1

    return True


if _NUMBA_AVAILABLE:
    @nb.njit(cache=True)
    def _edf_is_schedulable_nb(arrivals, exec_durs, deadlines, schedule_start_time: int) -> bool:
        exec_rem = exec_durs.copy()
        n = len(exec_rem)
        t = schedule_start_time
        k = 0

        while k < n:
            non_ready_until = -1
            for j in range(k, n):
                arrival = arrivals[j]
                rem = exec_rem[j]
                deadline = deadlines[j]

                if arrival <= t:
                    if rem > 0:
                        if non_ready_until >= 0:
                            interval_dur = rem
                            gap = non_ready_until - t
                            if gap < interval_dur:
                                interval_dur = gap
                        else:
                            interval_dur = rem

                        t += interval_dur
                        rem -= interval_dur
                        exec_rem[j] = rem

                        if rem <= 0 and t > deadline:
                            return False

                        if non_ready_until >= 0 and t >= non_ready_until:
                            break
                    else:
                        if j == k:
                            k = j + 1
                else:
                    if rem > 0 and (non_ready_until < 0 or arrival < non_ready_until):
                        non_ready_until = arrival

            if non_ready_until >= 0 and t < non_ready_until:
                t = non_ready_until

            while k < n and exec_rem[k] <= 0:
                k += 1

        return True


def edf_is_schedulable(arrivals, exec_durs, deadlines, schedule_start_time: int) -> bool:
    if _NUMBA_AVAILABLE:
        return _edf_is_schedulable_nb(arrivals, exec_durs, deadlines, schedule_start_time)
    return _edf_is_schedulable_py(arrivals, exec_durs, deadlines, schedule_start_time)
