import unittest
from unittest.mock import MagicMock
from cfn_stand.algorithm.mate.environment.scheduler import make_schedule

class TestMakeSchedule(unittest.TestCase):

    def test1(self):
        tasks_data = [
            ('a', 20, 30, 50),
        ]
        current_time = 10
        schedule, schedulable = make_schedule(current_time, tasks_data)

        expected_schedule = {
            'a': [(20, 50)],
        }

        self.assertEqual(schedule, expected_schedule, msg='result = {0}'.format(
            '\n'.join(map(str, schedule.items()))
        ))
        self.assertTrue(schedulable)

    def test2(self):
        tasks_data = [
            ('1', -10, 30, 40),
            ('2', -30, 20, 60),
            ('3', 80, 20, 100),
            ('4', 20, 10, 102),
            ('5', 50, 15, 104),
            ('06', 0, 15, 110),
            ('7', 90, 10, 121),
            ('8', 90, 10, 130),
            ('9', 170, 30, 200),
            ('10', 0, 5, 209),
            ('11', 150, 10, 210),
            ('b12', 155, 40, 240),
            ('a13', 120, 5, 245),
        ]

        current_time = 0
        schedule1, schedulable1 = make_schedule(current_time, tasks_data)
        tasks_data2 = list(tasks_data)
        tasks_data2[-2] = ('b12', 155, 40, 220)
        schedule2, schedulable2 = make_schedule(current_time, tasks_data2)

        # Verify the results
        expected_schedule = {
            '1': [(0, 30)],
            '2': [(30, 50)],
            '3': [(80, 100)],
            '4': [(50, 60)],
            '5': [(60, 75)],
            '06': [(75, 80), (100, 110)],
            '7': [(110, 120)],
            '8': [(120, 130)],
            '9': [(170, 200)],
            '10': [(130, 135)],
            '11': [(150, 160)],
            'b12': [(160, 170), (200, 230)],
            'a13': [(135, 140)],
        }

        self.assertEqual(schedule1, expected_schedule, msg='result = {0}'.format(
            '\n'.join(map(str, schedule1.items()))
        ))
        self.assertTrue(schedulable1)

        self.assertEqual(schedule2, expected_schedule, msg='result = {0}'.format(
            '\n'.join(map(str, schedule2.items()))
        ))
        self.assertFalse(schedulable2)

    def test3(self):
        # checking if deadline of the last task (which is last placed task as well) is checked
        tasks_data = [
            ('1', -10, 30, 40),
            ('2', -30, 20, 60),
            ('3', 80, 20, 100),
            ('4', 20, 10, 102),
            ('5', 50, 15, 104),
            ('06', 0, 15, 110),
            ('7', 90, 10, 121),
            ('8', 90, 10, 130),
            ('9', 170, 30, 200),
            ('10', 0, 5, 209),
            ('11', 150, 10, 210),
            ('b12', 155, 40, 240),
        ]

        current_time = 0
        schedule1, schedulable1 = make_schedule(current_time, tasks_data)
        tasks_data2 = list(tasks_data)
        tasks_data2[-1] = ('b12', 155, 40, 220)
        schedule2, schedulable2 = make_schedule(current_time, tasks_data2)

        # Verify the results
        expected_schedule = {
            '1': [(0, 30)],
            '2': [(30, 50)],
            '3': [(80, 100)],
            '4': [(50, 60)],
            '5': [(60, 75)],
            '06': [(75, 80), (100, 110)],
            '7': [(110, 120)],
            '8': [(120, 130)],
            '9': [(170, 200)],
            '10': [(130, 135)],
            '11': [(150, 160)],
            'b12': [(160, 170), (200, 230)],
        }

        self.assertEqual(schedule1, expected_schedule, msg='result = {0}'.format(
            '\n'.join(map(str, schedule1.items()))
        ))
        self.assertTrue(schedulable1)

        self.assertEqual(schedule2, expected_schedule, msg='result = {0}'.format(
            '\n'.join(map(str, schedule2.items()))
        ))
        self.assertFalse(schedulable2)

    def test_worstcase_num_iter(self):
        tasks_data = [
            ('1', 60, 5, 105),
            ('2', 50, 5, 106),
            ('3', 40, 5, 107),
            ('4', 30, 5, 108),
            ('5', 20, 5, 109),
        ]

        current_time = 10
        schedule, schedulable = make_schedule(current_time, tasks_data)

        # Verify the results
        expected_schedule = {
            '1': [(60, 65)],
            '2': [(50, 55)],
            '3': [(40, 45)],
            '4': [(30, 35)],
            '5': [(20, 25)],
        }

        self.assertEqual(schedule, expected_schedule, msg='result = {0}'.format(
            '\n'.join(map(str, schedule.items()))
        ))
        self.assertTrue(schedulable)

    def test_worstcase_num_iter2(self):
        tasks_data = [
            ('1', 60, 5, 55),
            ('2', 50, 5, 56),
            ('3', 40, 5, 57),
            ('4', 30, 5, 58),
            ('5', 20, 5, 59),
        ]

        current_time = 10
        schedule, schedulable = make_schedule(current_time, tasks_data)

        # Verify the results
        expected_schedule = {
            '1': [(60, 65)],
            '2': [(50, 55)],
            '3': [(40, 45)],
            '4': [(30, 35)],
            '5': [(20, 25)],
        }

        self.assertEqual(schedule, expected_schedule, msg='result = {0}'.format(
            '\n'.join(map(str, schedule.items()))
        ))
        self.assertFalse(schedulable)

if __name__ == "__main__":
    unittest.main()
