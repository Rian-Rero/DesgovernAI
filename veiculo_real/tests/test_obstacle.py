"""Parada pelo ultrassom em curva (fva_car/obstacle.py) e a ligacao no main.py."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fva_car.corridor import CorridorEstimate  # noqa: E402
from fva_car.obstacle import (border_echo, curve_echo, real_cone_echo, remembered_border_echo,  # noqa: E402
                              resume_border_echo)
import test_mission  # noqa: E402  (modulo, nao a classe: senao o unittest roda os testes dela de novo)
mission = test_mission.mission

WIDTH = 1.4


def observation(vector, state='SO_EXTERNA', valid=True, timestamp=10.):
    estimate = CorridorEstimate(valid, state, tuple(vector[:3]), WIDTH, state_vector=tuple(vector))
    return SimpleNamespace(corridor=estimate, timestamp=timestamp)


def first_echo(vector, side):
    """Menor distancia em que a borda `side` entra no feixe do ultrassom."""
    for distance in np.arange(.15, 1.5, .01):
        if border_echo(distance, vector) == side:
            return float(distance)
    return None


class CurveEchoTests(unittest.TestCase):
    # Curva a esquerda de raio 2 m, carro no centro, virando 12 graus para a esquerda.
    LEFT_CURVE = (0., .15, .5, 0., WIDTH)

    def test_outer_cone_ahead_in_a_curve_is_ignored(self):
        distance = first_echo(self.LEFT_CURVE, 'direita')
        self.assertIsNotNone(distance)
        ignore, reason = curve_echo(distance, observation(self.LEFT_CURVE), math.radians(12), .8, 10.1)
        self.assertTrue(ignore, reason)
        self.assertIn('direita', reason)

    def test_curve_entry_before_the_wheel_turns_is_also_ignored(self):
        # Stanley e pure pursuit vao virar: a roda ainda reta nao trava o carro.
        distance = first_echo(self.LEFT_CURVE, 'direita')
        for steer in (0., math.radians(3)):
            with self.subTest(steer=steer):
                self.assertTrue(curve_echo(distance, observation(self.LEFT_CURVE), steer, .8, 10.1)[0])

    def test_obstacle_in_the_middle_of_the_lane_still_stops(self):
        # Eco a 0,3 m: nenhuma borda passa no feixe tao perto.
        self.assertIsNone(border_echo(.3, self.LEFT_CURVE))
        ignore, reason = curve_echo(.3, observation(self.LEFT_CURVE), math.radians(12), .8, 10.1)
        self.assertFalse(ignore)
        self.assertIn('meio da faixa', reason)

    def test_still_stops_on_straights_without_steering_or_without_vision(self):
        distance = first_echo(self.LEFT_CURVE, 'direita')
        cases = {
            'reta': (observation((0., 0., 0., 0., WIDTH)), math.radians(12), 10.1),
            'virando para fora': (observation(self.LEFT_CURVE), math.radians(-12), 10.1),
            'sem corredor': (observation(self.LEFT_CURVE, state='PERDIDO'), math.radians(12), 10.1),
            'invalido': (observation(self.LEFT_CURVE, valid=False), math.radians(12), 10.1),
            'visao velha': (observation(self.LEFT_CURVE), math.radians(12), 11.),
            'perto da borda': (observation((.6, .15, .5, 0., WIDTH)), math.radians(12), 10.1),
            'sem visao': (SimpleNamespace(timestamp=10.), math.radians(12), 10.1),
        }
        for name, (obs, steer, now) in cases.items():
            with self.subTest(name):
                self.assertFalse(curve_echo(distance, obs, steer, .8, now)[0])


class RememberedBorderEchoTests(unittest.TestCase):
    """Ensaio 191739 (01/12): eco do cone de fora aceito ate 7,72 s (0,74 m) e,
    com a curva achatada pelo estimador, travado como obstaculo em 7,81 s (0,63 m)."""
    def test_same_echo_stays_ignored_for_a_moment(self):
        self.assertTrue(remembered_border_echo((7.72, .74), .63, 7.81, .85))

    def test_memory_expires(self):
        self.assertFalse(remembered_border_echo((7.72, .74), .63, 8.2, .85))
        self.assertFalse(remembered_border_echo(None, .63, 7.81, .85))

    def test_echo_closing_faster_than_the_car_or_too_close_still_stops(self):
        self.assertFalse(remembered_border_echo((7.72, .74), .45, 7.81, .85))   # 2,1 m/s > v
        self.assertFalse(remembered_border_echo((7.72, .40), .28, 7.81, .85))   # perto demais


class StraightBorderEchoTests(unittest.TestCase):
    """24/11: a ~1 m/s a parada comeca a ~1 m, e ali os cones das bordas de uma reta
    de 1,3 m estao a ~33 graus, no feixe: 4 de 13 voltas pararam assim."""
    STRAIGHT = (0., 0., 0., 0., 1.3)

    def straight(self, cones=(), map_cones=()):
        obs = observation(self.STRAIGHT, state='AMBAS')
        obs.debug = {'detection': {'green': {'m': [list(c) for c in cones]}}, 'map_cones': [list(c) for c in map_cones]}
        return obs

    def test_real_border_cone_at_the_echo_is_ignored(self):
        # cone visto a 0,95 m e 0,55 m a esquerda na foto; o carro andou 0,27 m desde entao
        ignore, reason = curve_echo(.80, self.straight(cones=[(.95, .55)]), 0., 1., 10.27)
        self.assertTrue(ignore, reason)
        self.assertIn('esquerda na reta', reason)
        # cone ja fora da imagem, so no mapa (ensaio 203313)
        self.assertTrue(curve_echo(.74, self.straight(map_cones=[(.85, -.45)]), 0., .77, 10.27)[0])

    def test_obstacle_in_the_lane_on_a_straight_still_stops(self):
        # Nenhum cone real na distancia do eco (a borda continua nao conta na reta).
        for distance in (.5, 1., 1.5, 2.):
            with self.subTest(distance=distance):
                self.assertFalse(curve_echo(distance, self.straight(cones=[(2.6, .65)]), 0., .8, 10.27)[0])

    def test_cone_on_the_axis_does_not_count(self):
        self.assertIsNone(real_cone_echo(1., self.straight(cones=[(1.05, .1)]), 0., 0.))


class ResumeBorderEchoTests(unittest.TestCase):
    def test_echo_must_match_a_cone_outside_the_swept_path(self):
        obs = observation((.22, .08, .65, 0., 1.3), state='SO_EXTERNA')
        side = (.52, -.39)
        distance = math.hypot(*side)
        check = lambda steer, stamp=10.05: resume_border_echo(distance, obs, steer, stamp, .36, .07)[0]
        self.assertFalse(check(.24))   # nenhuma associacao com o corredor desenhado sozinho
        obs.debug = {'map_cones': [side]}
        self.assertTrue(check(.24))
        self.assertFalse(check(-.30))  # virando para o cone
        self.assertFalse(check(.24, 10.55))  # quadro antigo
        obs.debug['map_cones'].append((distance, 0.))
        self.assertFalse(check(.24))   # segundo eco possivel no meio


class MissionWiringTests(unittest.TestCase):
    # So os auxiliares do teste da missao (sem herdar e repetir os testes dela).
    setUp = test_mission.MissionTests.setUp
    fake_thread = test_mission.MissionTests.fake_thread
    run_fake = test_mission.MissionTests.run_fake

    def run_cones(self, ignore):
        self.car.distances = iter([(.1, True), (.1, True)])
        follower = Mock()
        with patch.object(mission, 'RealConeDetector', return_value=Mock(classifier=None)), \
                patch.object(mission, 'cone_calibration_warnings', return_value=[]), \
                patch.object(mission, 'RealStanleyFollower', return_value=follower), \
                patch.object(mission, 'curve_echo', return_value=(ignore, 'teste')) as check:
            self.run_fake(dict(self.settings, navigation_mode='cones', save=False, vision_process=False))
        logs = [call.kwargs for call in self.car.log.call_args_list if 'obstacle_stop' in call.kwargs]
        return follower, logs, check

    def test_echo_explained_by_the_curve_does_not_latch_the_stop(self):
        follower, logs, check = self.run_cones(True)
        self.assertTrue(check.called)
        self.assertFalse(any(call.kwargs['obstacle_detected'] for call in follower.apply.call_args_list))
        self.assertEqual([(log['obstacle_ignored'], log['obstacle_stop']) for log in logs], [(1, 0), (1, 0)])

    def test_unexplained_echo_still_latches(self):
        follower, logs, _ = self.run_cones(False)
        # Confirmado na 2a leitura seguida (obstacle_confirm_s).
        self.assertEqual([call.kwargs['obstacle_detected'] for call in follower.apply.call_args_list],
                         [False, True])
        self.assertEqual([log['obstacle_stop'] for log in logs], [0, 1])


if __name__ == '__main__':
    unittest.main()
