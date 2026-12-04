"""Perda de cones pela distancia do caminho ja visto (fva_car/lateral.py, 01/12).

Ensaios de 26/11 a noite: uma estimativa incerta por 3 quadros desligava o
controle por 0,25 s, com acelerador e DIRECAO em zero no meio da curva, embora o
caminho a frente ja estivesse tracado. Agora o carro segue o caminho ja visto,
levado pela odometria, enquanto ele cobrir o carro; a velocidade so e limitada
para conseguir parar dentro dele.
"""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import main as mission  # noqa: E402
from fva_car.cones import ConeObservation  # noqa: E402
from fva_car.corridor import CorridorEstimator, CorridorSettings, sample_centerline  # noqa: E402
from fva_car.lateral import SPEED_REASONS, RealStanleyFollower  # noqa: E402
from fva_car.odometry import PoseHistory  # noqa: E402
from test_lateral import fake_car  # noqa: E402

KAPPA = .8      # curva a esquerda de raio 1,25 m (velocidade de curva)
SPEED = .6
OFFSET = (.1, 0., 0.)   # caminho reto 10 cm a esquerda: o Stanley esterca para ele


def follower(**changes):
    settings = mission.follower_config({'velocity_reference': 1.5, 'speed_filter_s': 0, **changes}, 'cones', None)
    result = RealStanleyFollower(settings)
    result.odometry = PoseHistory()
    return result


class Drive:
    """Carro andando reto (verdade), com o historico de poses; quadros a 15 q/s."""
    def __init__(self, follow, known=2.5):
        self.follow, self.known = follow, known
        self.car = fake_car()
        self.car.v, self.car.w = SPEED, 0.
        self.t, self.pose = 10., np.zeros(3)
        self.next_frame = 10.

    def step(self, seen=True, errors=OFFSET, sign_hold=False, **fields):
        self.t += .02
        self.car.t = self.t
        self.pose = self.pose + [self.car.v*.02, 0., 0.]
        self.follow.odometry.append(self.t, *self.pose)
        if self.t >= self.next_frame - 1e-9:
            self.next_frame += 1./15
            if seen:
                self.observation = ConeObservation(self.t, errors=errors, path_dkappa=0., path_known_m=self.known,
                                                   **fields)
            else:
                self.observation = ConeObservation(self.t, reason='sem cones', **fields)
        return self.follow.apply(self.car, self.observation, self.t, sign_hold=sign_hold)

    @property
    def steer(self):
        return self.car.st*self.follow.steering_sign  # esterco geometrico (esquerda +)


class LossByDistanceTests(unittest.TestCase):
    def test_keeps_speed_and_path_while_the_seen_path_lasts(self):
        drive = Drive(follower())
        for _ in range(25):
            self.assertTrue(drive.step())
        cruise = drive.car.vref
        held = 0
        for _ in range(50):   # 1 s sem cones: 15 quadros (o hold antigo desligava em 6)
            self.assertTrue(drive.step(seen=False))
            if drive.observation.errors is not None:
                continue      # ainda o quadro anterior (o novo chega a 15 q/s)
            held += 1
            self.assertTrue(drive.follow.last_state['hold'])
            self.assertAlmostEqual(drive.car.vref, cruise, places=3)   # sem rampa por quadros
        self.assertGreater(held, 40)
        lateral, heading, curvature = drive.follow.line_memory
        self.assertAlmostEqual(lateral, .1, delta=.01)   # caminho paralelo levado pela odometria
        self.assertAlmostEqual(heading, 0., delta=.01)
        self.assertIn('caminho ja visto', drive.follow.status)

    def test_curve_speed_is_kept_during_the_loss(self):
        drive = Drive(follower())
        for _ in range(10):
            drive.step(errors=(0., 0., KAPPA))
        cruise = drive.car.vref
        self.assertAlmostEqual(cruise, math.sqrt(drive.follow.lateral_accel/KAPPA), places=3)
        for _ in range(20):
            drive.step(seen=False)
        self.assertTrue(drive.follow.last_state['hold'])
        self.assertLessEqual(drive.car.vref, cruise + 1e-9)
        self.assertGreater(drive.car.vref, .9*cruise)

    def test_end_of_the_seen_path_cuts_throttle_but_keeps_steering_until_stopped(self):
        drive = Drive(follower(), known=.9)
        for _ in range(10):
            drive.step()
        before = None
        for _ in range(100):  # o carro de teste nao freia: anda alem do caminho visto
            steer = drive.steer
            if not drive.step(seen=False):
                before = steer
                break
        self.assertIsNotNone(before, 'o caminho visto nao acabou')
        self.assertEqual(drive.car.vref, 0.)
        self.assertGreater(abs(before), .02)
        self.assertAlmostEqual(drive.steer, before, places=6)   # nao zera a direcao andando
        self.assertIn('esgotado', drive.follow.status)
        drive.car.v = 0.
        drive.step(seen=False)
        self.assertEqual(drive.car.st, 0.)   # parado: agora sim neutraliza

    def test_race_keeps_throttle_and_steering_when_the_seen_path_ends(self):
        """Provas 3/4 (03/12): sem cones o carro segue andando ate alguem pegar."""
        drive = Drive(follower(keep_running_on_loss=True), known=.9)
        for _ in range(10):
            drive.step()
        for _ in range(100):
            steer = drive.step(seen=False) and drive.steer
        self.assertGreater(drive.car.vref, .5)
        self.assertIn('Corrida: sem cones', drive.follow.status)
        self.assertGreater(abs(drive.steer), .02)

    def test_old_frame_policy_still_available(self):
        drive = Drive(follower(loss_policy='quadros'))
        for _ in range(10):
            drive.step()
        results = [drive.step(seen=False) for _ in range(40)]
        self.assertFalse(all(results))
        self.assertEqual(drive.car.st, 0.)

    def test_curvature_jump_is_rejected_while_the_seen_path_lasts(self):
        drive = Drive(follower())
        for _ in range(25):
            drive.step(errors=(0., 0., KAPPA))
        rejected = 0
        for _ in range(12):   # o estimador reiniciou no corredor errado (curva para o outro lado)
            self.assertTrue(drive.step(errors=(0., 0., -.5)))
            rejected += drive.follow.last_state['outlier']
            self.assertGreater(drive.follow.line_memory[2], .5)   # segue a curva ja vista
        self.assertGreater(rejected, 10)

    def test_speed_reason_is_logged(self):
        drive = Drive(follower())
        for _ in range(5):
            drive.step(errors=(0., 0., KAPPA))
        code = drive.car.log.call_args.kwargs['speed_limit_code']
        self.assertEqual(SPEED_REASONS[int(code)], 'curva')
        self.assertAlmostEqual(drive.car.log.call_args.kwargs['known_path_m'], drive.follow.known_now)


class ReturningFrameTests(unittest.TestCase):
    """Zip 10 (01/12): curva fechada a esquerda, uma pessoa tapando cones. Um
    quadro sem cones e o seguinte (mapa/SVM) dizia curva a DIREITA; era aceito
    sem conferir e o carro saia da curva."""
    FLIPPED = (.1, -.5, -.9)

    def test_frame_after_a_gap_is_checked_against_the_seen_path(self):
        drive = Drive(follower(), known=3.)
        for _ in range(30):
            drive.step(errors=(0., 0., KAPPA))
        before = drive.steer
        self.assertGreater(before, .1)
        for _ in range(4):                      # um quadro sem cones
            drive.step(seen=False)
        for _ in range(12):                     # quadros com a curva invertida
            drive.step(errors=self.FLIPPED)
            self.assertGreater(drive.steer, .5*before)
        self.assertIn('salto', drive.follow.status)

    def test_without_seen_path_the_returning_frame_is_accepted(self):
        drive = Drive(follower(), known=.35)    # caminho visto ja no fim
        for _ in range(30):
            drive.step(errors=(0., 0., KAPPA))
        for _ in range(4):
            drive.step(seen=False)
        for _ in range(40):
            drive.step(errors=self.FLIPPED)
        self.assertNotIn('salto', drive.follow.status)
        self.assertLess(drive.steer, 0.)        # sem caminho visto: a visao manda


class RoundaboutArcTests(unittest.TestCase):
    """Zip 13 (01/12): rotatoria. Curva ja identificada e os cones somem: segue
    o MESMO raio (arco) pela odometria em vez de parar no fim do caminho visto."""
    def test_lost_cones_in_a_curve_keep_the_identified_radius(self):
        drive = Drive(follower(), known=1.)
        for _ in range(30):
            drive.step(errors=(0., 0., KAPPA))
        before = drive.steer
        for k in range(125):                    # 2,5 s sem cones (1,5 m a 0,6 m/s)
            self.assertTrue(drive.step(seen=False), f'passo {k}')
            self.assertGreater(drive.steer, .7*before)
        self.assertIn('mantendo o raio', drive.follow.status)
        self.assertAlmostEqual(drive.follow.line_memory[2], KAPPA)

    def test_straight_loss_is_unchanged(self):
        drive = Drive(follower(), known=1.)
        for _ in range(30):
            drive.step(errors=(0., 0., 0.))
        for _ in range(10):
            drive.step(seen=False)
        self.assertNotIn('mantendo o raio', drive.follow.status)


class ShortFrameTests(unittest.TestCase):
    def test_short_but_consistent_frame_keeps_the_longer_seen_path(self):
        # Zip 10 (01/12): "Corredor pela memoria" com caminho curto no meio da curva.
        drive = Drive(follower(), known=2.)
        for _ in range(20):
            drive.step(errors=(0., 0., KAPPA))
        drive.known = .2
        for _ in range(10):
            self.assertTrue(drive.step(errors=(0., 0., KAPPA)))
        self.assertGreater(drive.follow.known_now, 1.)
        self.assertNotIn('esgotado', drive.follow.status)


class SignStopInCurveTests(unittest.TestCase):
    """ArUco PARE numa curva fechada (ensaios de 01/12, zips 7-9): parado, o rumo
    estimado derivava para fora (-0,6 a -2 rad) e a roda virava para FORA da
    curva durante os 5 s; ao sair, ia a 0 / para fora antes de corrigir."""
    DRIFTED = (-.1, -.9, -1.)   # o que o estimador passa a dizer com o carro parado

    def test_wheel_keeps_pointing_into_the_curve_during_and_after_the_stop(self):
        drive = Drive(follower())
        for _ in range(30):
            drive.step(errors=(0., 0., KAPPA))
        before = drive.steer
        self.assertGreater(before, .1)          # curva a esquerda
        drive.car.v = 0.
        for _ in range(250):                    # 5 s parado na placa, visao derivando
            self.assertTrue(drive.step(errors=self.DRIFTED, sign_hold=True))
            self.assertGreater(drive.steer, .5*before)
        self.assertIn('antes da parada', drive.follow.status)
        drive.car.v = .5                        # saida: a visao ainda deriva por alguns quadros
        for _ in range(20):
            drive.step(errors=self.DRIFTED)
            self.assertGreater(drive.steer, .5*before)
        self.assertTrue(drive.follow.last_state['active'])

    def test_wheel_does_not_flip_when_the_car_starts_moving_again(self):
        # Zip 12 (01/12, volta 204207): parado em curva a esquerda com +0,27 de
        # roda; ao liberar, com v ~ 0 a roda foi a -0,35 (batente para fora).
        drive = Drive(follower())
        for _ in range(30):
            drive.step(errors=(-.1, .3, KAPPA))
        drive.car.v = 0.
        for _ in range(60):
            drive.step(errors=(-.1, .3, KAPPA), sign_hold=True)
        held = drive.steer
        self.assertGreater(held, .1)
        for k in range(80):                     # saindo: 0 -> 0,5 m/s em 1,6 s
            drive.car.v = .5*k/80
            # 1o quadro depois de liberar: estimador derivado na parada, perto o
            # bastante do caminho antigo para o limite antigo "concordar".
            drive.step(errors=(-.2, .13, .57))
            self.assertGreater(drive.steer, .5*held, f'passo {k}')

    def test_vision_takes_over_when_it_agrees_with_the_path(self):
        # Caminho reto (o carro de teste anda reto): o caminho de antes da parada,
        # levado pela odometria, e o da visao nova concordam de verdade.
        drive = Drive(follower(), known=4.)
        for _ in range(30):
            drive.step(errors=(.05, 0., 0.))
        drive.car.v = 0.
        for _ in range(20):
            drive.step(errors=self.DRIFTED, sign_hold=True)
        drive.car.v = .5
        for _ in range(8):                      # 0,08 m: cedo demais para a visao retomar
            drive.step(errors=(.05, 0., 0.))
        self.assertGreater(drive.follow.sign_trust_left, 0.)
        for _ in range(30):                     # passou de 0,2 m: 2 quadros que concordam
            drive.step(errors=(.05, 0., 0.))
        self.assertEqual(drive.follow.sign_trust_left, 0.)
        self.assertNotIn('antes da parada', drive.follow.status)

    def test_trust_ends_after_the_resume_distance(self):
        drive = Drive(follower(sign_resume_trust_m=.3), known=5.)
        for _ in range(30):
            drive.step(errors=(0., 0., 0.))
        drive.car.v = 0.
        for _ in range(10):
            drive.step(errors=(.3, 0., 0.), sign_hold=True)   # salto que nao concorda
        drive.car.v = .5
        for _ in range(60):                     # 0,6 m andados > 0,3 m de confianca
            drive.step(errors=(.3, 0., 0.))
        self.assertFalse(drive.follow.sign_trusting)
        self.assertAlmostEqual(drive.follow.line_memory[0], .3, delta=.05)


class MaxSpeedPolicyTests(unittest.TestCase):
    """speed_policy 'distancia' (--politica-velocidade distancia, caixa da GUI)."""
    def test_speed_drops_only_to_stop_within_the_seen_path(self):
        drive = Drive(follower(speed_policy='distancia', velocity_reference=3., curve_lateral_accel=50.,
                               known_path_end_speed=0.), known=1.2)
        for _ in range(5):
            drive.step(path_sigma_m=.05)
        follow = drive.follow
        self.assertEqual(follow.speed_reason, 'caminho_conhecido')
        v = drive.car.vref
        self.assertAlmostEqual(v, follow._known_speed(follow.known_now), places=6)
        # Cabe parar: v*reacao + v^2/(2a) = restante - margem.
        self.assertAlmostEqual(v*follow.known_reaction + v*v/(2*follow.known_deceleration),
                               follow.known_now - follow.known_margin, places=6)

    def test_with_vision_the_end_of_the_seen_path_is_the_tightest_curve_speed(self):
        # Zip 12 (01/12): exigir PARAR em 1,2-2,4 m vistos segurava a reta.
        follow = RealStanleyFollower(mission.follower_config(
            dict(mission.parameters, speed_policy='distancia', velocity_reference=3.), 'cones', {}))
        end = follow._known_end()
        self.assertAlmostEqual(end, math.sqrt(follow.lateral_accel/follow.sight_curvature))
        self.assertGreater(end, .5)
        v = follow._known_speed(1.6, end)
        room = 1.6 - follow.known_margin
        self.assertAlmostEqual(v*follow.known_reaction + (v*v - end*end)/(2*follow.known_deceleration), room)
        self.assertGreater(v, follow._known_speed(1.6) + .15)
        drive = Drive(follower(speed_policy='distancia', velocity_reference=3., curve_lateral_accel=50.,
                               known_path_end_speed=.85), known=1.6)
        for _ in range(5):
            drive.step(path_sigma_m=.05)
        self.assertAlmostEqual(drive.car.vref, drive.follow._known_speed(drive.follow.known_now, .85), places=6)
        for _ in range(4):              # visao perdida: volta a exigir parar no caminho visto
            drive.step(seen=False)
        self.assertLessEqual(drive.car.vref, drive.follow._known_speed(drive.follow.known_now) + 1e-6)

    def test_engine_is_cut_only_for_a_seen_curve(self):
        # Zip 12 (01/12): o serrote do caminho visto cortava o motor na reta.
        settings = dict(mission.parameters, speed_policy='distancia', velocity_reference=3.)
        follow = RealStanleyFollower(mission.follower_config(settings, 'cones', {}))
        follow.odometry = PoseHistory()
        drive = Drive(follow, known=1.6)
        for _ in range(10):
            drive.step(errors=(0., 0., 0.), path_sigma_m=.05)
        self.assertIn(follow.speed_reason, ('caminho_conhecido', 'previa', 'rampa'))
        self.assertFalse(drive.car.coast_allowed)        # reta: so visibilidade
        drive.known = 3.
        for k in range(40):                              # curva fechada vista (sem salto)
            drive.step(errors=(0., 0., min(.9, .05*k)), path_sigma_m=.05)
        self.assertIn(follow.speed_reason, ('previa', 'curva'))
        self.assertTrue(drive.car.coast_allowed)

    def test_caution_is_an_absolute_speed_not_a_fraction_of_the_reference(self):
        drive = Drive(follower(speed_policy='distancia', velocity_reference=3., curve_lateral_accel=50.), known=4.)
        for _ in range(5):
            drive.step(path_slow=True, path_sigma_m=.05)
        self.assertAlmostEqual(drive.car.vref, .5)
        self.assertEqual(drive.follow.speed_reason, 'incerteza')

    def test_vision_caps_and_state_factors_are_ignored(self):
        drive = Drive(follower(speed_policy='distancia', velocity_reference=1., curve_lateral_accel=50.), known=4.)
        for _ in range(5):
            drive.step(speed_limit=.35, speed_factor=.8, path_sigma_m=.05)
        self.assertGreater(drive.car.vref, .6)
        self.assertNotIn(drive.follow.speed_reason, ('teto_visao', 'fator_estado'))
        antigo = Drive(follower(velocity_reference=1., curve_lateral_accel=50.), known=4.)
        for _ in range(5):
            antigo.step(speed_limit=.35, speed_factor=.8, path_sigma_m=.05)
        self.assertAlmostEqual(antigo.car.vref, .35)


class EstimatorFieldsTests(unittest.TestCase):
    def cones(self, width=1.3):
        state = np.array([0., 0., 0., 0., width])
        arcs = np.arange(.8, 2.81, .5)
        return sample_centerline(state, arcs, width/2), sample_centerline(state, arcs, -width/2)

    def test_known_path_is_the_farthest_accepted_cone(self):
        est = CorridorEstimator(CorridorSettings(track_width_m=1.3))
        left, right = self.cones()
        for k in range(5):
            estimate = est.step(.1*k, left, right, (0., 0., 0.) if k else None, pose_frame=False)
        self.assertTrue(estimate.valid)
        self.assertAlmostEqual(estimate.known_m, 2.8, delta=.05)
        self.assertTrue(math.isfinite(estimate.path_sigma_m))
        self.assertIsNone(estimate.uncertain_errors)
        # Andando sem cones, o caminho visto encolhe pelo andado.
        estimate = est.step(.5, [], [], (.3, 0., 0.), pose_frame=False)
        self.assertAlmostEqual(estimate.known_m, 2.5, delta=.06)

    def test_only_lateral_uncertainty_keeps_usable_errors(self):
        est = CorridorEstimator(CorridorSettings(track_width_m=1.3, max_sigma_lateral=1e-4))
        left, right = self.cones()
        for k in range(5):
            estimate = est.step(.1*k, left, right, (0., 0., 0.) if k else None, pose_frame=False)
        self.assertFalse(estimate.valid)
        self.assertIsNotNone(estimate.uncertain_errors)
        self.assertAlmostEqual(estimate.uncertain_errors[0], 0., delta=.05)


class SimulatorAndBenchmarkTests(unittest.TestCase):
    def test_burst_loss_hides_all_cones_for_the_burst(self):
        from types import SimpleNamespace
        from fva_car.lateral import GroundCalibration
        from tools import pista_virtual as pv
        camera = pv.SimCamera(GroundCalibration.from_file(pv.CALIBRATION), np.random.default_rng(0), miss=0.,
                              far_miss=0., false_rate=0., blackout=(3., .3))
        track = pv.build_track([('reta', 6.)], 1.3, rng=np.random.default_rng(1))
        car = SimpleNamespace(X=0., Y=0., th=0., front=np.array([.36, 0.]), t=2.)
        self.assertGreater(sum(len(side) for side in camera.observe(car, track)), 2)
        car.t = 4.1   # 3,1 s depois do inicio das rajadas (1 s): dentro de uma
        self.assertEqual(sum(len(side) for side in camera.observe(car, track)), 0)

    def test_benchmark_comparison_flags_only_regressions(self):
        from tools import benchmark_controle as bench
        before = {'2 m/s': {'voltas': 20, 'toques': 0, 'pedaladas': 3, 'rms_cm': 5., 'v_media': .9}}
        same = {'2 m/s': {'voltas': 20, 'toques': 0, 'pedaladas': 5, 'rms_cm': 5.9, 'v_media': 1.}}
        worse = {'2 m/s': {'voltas': 19, 'toques': 1, 'pedaladas': 6, 'rms_cm': 6.1, 'v_media': 1.}}
        self.assertEqual(bench.compare(same, before), [])
        self.assertEqual(len(bench.compare(worse, before)), 4)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'x.json'
            path.write_text(json.dumps({'resumo': before}))
            self.assertEqual(json.loads(path.read_text())['resumo'], before)


class LapReportTests(unittest.TestCase):
    def test_report_finds_limiter_loss_and_deactivation(self):
        from tools import relatorio_volta as relatorio
        t = np.arange(0., 4., .02)
        n = len(t)
        active = np.ones(n)
        active[150:160] = 0.                      # desligou andando (t = 3,0 s)
        hold = np.zeros(n)
        hold[100:110] = 1.
        codes = np.full(n, float(SPEED_REASONS.index('curva')))
        codes[:50] = SPEED_REASONS.index('caminho_conhecido')
        header = ['t', 'v', 'vref', 'u', 'lateral_active', 'obstacle_stop', 'line_hold', 'speed_limit_code',
                  'steer_cmd_rad', 'aruco_state']
        rows = np.column_stack([t, np.full(n, .8), np.full(n, .8), np.full(n, .2), active, np.zeros(n), hold,
                                codes, np.zeros(n), np.zeros(n)])
        with tempfile.TemporaryDirectory() as folder:
            np.savetxt(Path(folder)/'car.csv', rows, delimiter=',', header=','.join(header), comments='')
            result = relatorio.report(Path(folder))
        self.assertEqual(result['perdas']['quantas'], 1)
        self.assertEqual(result['perdas']['desligou_andando'], 1)
        self.assertAlmostEqual(result['perdas']['desligou_andando_s'][0], 3.0, places=2)
        self.assertGreater(result['limitou_vref']['curva'], result['limitou_vref']['caminho_conhecido'])
        self.assertIn('limitou a vref', relatorio.text(result))


if __name__ == '__main__':
    unittest.main()
