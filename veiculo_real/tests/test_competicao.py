"""Copa FVA 2026/2 (fva_car/competition.py): largada, ramo, faixas, rotatoria e provas no simulador."""
import math
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import main as mission  # noqa: E402
from fva_car.competition import (CompetitionController, LocalGuidance, RoundaboutModel, SharedGuidance,  # noqa: E402
                                 StripCounter, UltrasonicStart, YellowStripDetector, circle_pursuit,
                                 path_crossing, select_branch)
from fva_car.lateral import GroundCalibration  # noqa: E402

CALIBRATION = ROOT / "calibracao" / "camera_lateral.json"


class UltrasonicStartTests(unittest.TestCase):
    def run_readings(self, readings, dt=.05, **kwargs):
        start = UltrasonicStart(**kwargs)
        states = []
        for k, reading in enumerate(readings):
            distance, valid = reading if isinstance(reading, tuple) else (reading, True)
            states.append(start.update(k*dt, distance, valid)[0])
        return start, states

    def test_never_starts_without_seeing_the_obstacle(self):
        _, states = self.run_readings([4.0]*100)
        self.assertNotIn("LARGOU", states)

    def test_starts_only_after_the_obstacle_is_removed(self):
        _, states = self.run_readings([.25]*20 + [4.0]*10)
        self.assertEqual(states[19], "PRONTO")
        self.assertNotIn("LARGOU", states[:25])
        self.assertEqual(states[-1], "LARGOU")

    def test_single_spike_does_not_start(self):
        # Sensor pulando para 4 m por uma leitura (ensaio de 10/11) nao e retirada.
        readings = [.25]*20 + [4.0]*3 + [.25]*20
        _, states = self.run_readings(readings)
        self.assertNotIn("LARGOU", states)

    def test_zero_glitch_and_stale_are_ignored(self):
        start = UltrasonicStart()
        for k in range(20):
            start.update(k*.05, .3, True)
        self.assertEqual(start.state, "PRONTO")
        for k in range(20, 40):
            start.update(k*.05, 0.0, True)               # falha do sensor: 0,00 m
            start.update(k*.05 + .01, 4.0, False, stale=True)
        self.assertEqual(start.state, "PRONTO")

    def test_cones_ahead_after_removal_still_count_as_clear(self):
        # Prova 2: tirado o obstaculo (25 cm), o sensor pode ver a ilha a ~1,1 m.
        _, states = self.run_readings([.25]*20 + [1.1]*10)
        self.assertEqual(states[-1], "LARGOU")


def fork_view(front_x, keep):
    from tools.pista_competicao import fork_track

    track = fork_track(rng=np.random.default_rng(3))
    visible = lambda p: p[(p[:, 0] > .75) & (p[:, 0] < 3.) & (np.abs(p[:, 1]) < .9*p[:, 0])]
    green, red = visible(track.left - (front_x, 0.)), visible(track.right - (front_x, 0.))
    return green, red, select_branch(green, red, keep, .9)


class SelectBranchTests(unittest.TestCase):
    def test_keeps_the_corridor_of_the_chosen_side_at_the_fork(self):
        for keep, sign in (("esquerda", 1.), ("direita", -1.)):
            for front_x in (1.4, 1.8):
                green, red, (left, right, info) = fork_view(front_x, keep)
                self.assertTrue(len(left) or len(right), (keep, front_x, info))
                far = lambda points: points[points[:, 0] > 1.6]
                # Nenhum cone do ramo errado: todos ficam do lado escolhido do divisor.
                for points in (far(left), far(right)):
                    if len(points):
                        self.assertTrue(np.all(sign*points[:, 1] > -.55), (keep, front_x, points))

    def test_divider_green_is_dropped_for_the_left_branch(self):
        green, red, (left, right, _) = fork_view(1.8, "esquerda")
        divider = green[(green[:, 1] < 0.) & (green[:, 0] > 1.3)]
        self.assertTrue(len(divider))
        for point in divider:
            self.assertFalse(np.any(np.all(np.isclose(left, point), axis=1)))

    def test_straight_corridor_is_untouched(self):
        x = np.arange(1., 3., .5)
        left, right = np.c_[x, np.full_like(x, .45)], np.c_[x, np.full_like(x, -.45)]
        for keep in ("esquerda", "direita"):
            new_left, new_right, _ = select_branch(left, right, keep, .9)
            self.assertEqual(len(new_left), len(left))
            self.assertEqual(len(new_right), len(right))

    def test_no_keep_returns_everything(self):
        left, right = np.ones((3, 2)), -np.ones((2, 2))
        new_left, new_right, info = select_branch(left, right, None, .9)
        self.assertEqual((len(new_left), len(new_right), info["keep"]), (3, 2, None))


class GuidanceTests(unittest.TestCase):
    def test_local_and_shared_guidance(self):
        for guidance in (LocalGuidance(), SharedGuidance()):
            self.assertEqual(guidance.read(), (None, 0))
            guidance.set("direita", 3)
            self.assertEqual(guidance.read(), ("direita", 3))
            guidance.set(None)
            self.assertEqual(guidance.read(), (None, 3))


class YellowStripTests(unittest.TestCase):
    def setUp(self):
        self.calibration = GroundCalibration.from_file(CALIBRATION)
        self.homography = np.asarray(self.calibration.homography, float)
        self.size = self.calibration.image_size

    def render(self, corners):
        """Quadro BGR com piso cinza e um retangulo amarelo no chao (cantos em m)."""
        width, height = self.size
        frame = np.full((height, width, 3), (110, 120, 125), np.uint8)
        dense = []
        corners = np.asarray(corners, float)
        for a, b in zip(corners, np.roll(corners, -1, axis=0)):
            dense.extend(a + (b - a)*s for s in np.linspace(0, 1, 30))
        dense = np.asarray(dense)
        q = np.c_[dense, np.ones(len(dense))] @ np.linalg.inv(self.homography).T
        pixels = (q[:, :2]/q[:, 2:3]).round().astype(np.int32)
        cv2.fillPoly(frame, [pixels], (20, 200, 230))  # BGR amarelo
        return frame

    def test_detects_transverse_strip_position_and_angle(self):
        detector = YellowStripDetector(self.homography, self.size)
        strips = detector.detect(self.render([(1.2, -.4), (1.2, .4), (1.27, .4), (1.27, -.4)]))
        self.assertEqual(len(strips), 1)
        strip = strips[0]
        self.assertAlmostEqual(strip.x, 1.235, delta=.06)
        self.assertLess(abs(abs(strip.angle) - math.pi/2), math.radians(10.))
        self.assertGreater(strip.length, .3)

    def test_ignores_floor_and_round_blobs(self):
        detector = YellowStripDetector(self.homography, self.size)
        frame = self.render([(1.5, -.1), (1.5, .1), (1.7, .1), (1.7, -.1)])  # quadrado: nao e faixa
        self.assertEqual(detector.detect(frame), ())
        width, height = self.size
        self.assertEqual(detector.detect(np.full((height, width, 3), (110, 120, 125), np.uint8)), ())


class StripCounterTests(unittest.TestCase):
    def test_counts_a_crossing_strip_once_and_not_a_parallel_one(self):
        counter = StripCounter()
        transverse = (1.2, 0., math.pi/2, .8, .05, 80.)
        parallel = (1.2, .1, 0., .8, .05, 80.)
        for frame in range(3):
            counter.observe((transverse, parallel), frame*.1, (0., 0., 0.), .36, 0.)
        counts = []
        for step in range(40):  # carro anda 2 m em linha reta
            pose = (step*.05, 0., 0.)
            counted, ahead = counter.update(pose, .36, 0., 1. + step*.05, step*.05)
            counts.append(counter.count)
        self.assertEqual(counts[-1], 1)

    def test_path_crossing_on_a_curve(self):
        # Faixa radial de uma rotatoria (centro a 1,3 m a esquerda): o caminho a corta.
        crossing = path_crossing(((1.0, 0.2), (1.0, 1.0)), 1/1.3)
        self.assertIsNotNone(crossing)
        self.assertGreater(crossing, 0.)


class RoundaboutModelTests(unittest.TestCase):
    def test_fits_outer_circle_despite_access_rows(self):
        rng = np.random.default_rng(1)
        center, radius = np.array([.3, -.2]), 1.75
        angles = np.radians(np.arange(-60, 120, 14))
        circle = center + radius*np.c_[np.cos(angles), np.sin(angles)] + rng.normal(0, .02, (len(angles), 2))
        access = center + np.c_[np.arange(1.8, 3.2, .35)[:4], np.full(4, -.45)]   # fileira radial do acesso
        model = RoundaboutModel()
        model.add(np.empty((0, 2)), np.vstack([circle, access]))
        pose = (center[0] + 1.3, center[1], math.pi/2)   # na faixa, anti-horario
        self.assertTrue(model.fit(pose))
        self.assertLess(np.linalg.norm(model.center - center), .06)
        self.assertAlmostEqual(model.outer, radius, delta=.06)

    def test_circle_pursuit_steers_left_on_the_lane(self):
        steer = circle_pursuit((1.3, 0., math.pi/2), np.zeros(2), 1.3, .6, .36)
        self.assertGreater(steer, 0.)
        self.assertAlmostEqual(math.tan(steer)/.36, 1/1.3, delta=.12)


class ControllerTests(unittest.TestCase):
    def test_prova1_drives_straight_until_the_first_cones_appear(self):
        controller = CompetitionController({"prova": 1})
        t, pose = 0., (0., 0., 0.)
        for _ in range(20):
            controller.update(t, pose, 0., .02, .25, True)
            t += .05
        lost = SimpleNamespace(errors=None)
        for _ in range(10):
            command = controller.update(t, pose, .5, .05, 4., True, observation=lost)
            t += .05
        self.assertEqual(command.override, (0., controller.settings.start_blind_speed))
        command = controller.update(t, pose, .5, .05, 4., True, observation=SimpleNamespace(errors=(0., 0.)))
        self.assertIsNone(command.override)
        command = controller.update(t, pose, .5, .05, 4., True, observation=lost)
        self.assertIsNone(command.override)   # ja viu o corredor: nao volta a andar cego

    def test_prova1_heading_lock_steers_back_to_the_chosen_side(self):
        controller = CompetitionController({"prova": 1})
        controller.phase, controller.decision, controller.odometer = "PERCURSO", "esquerda", 4.
        controller.heading = math.radians(-12.)
        command = controller._wrong_way("esquerda", [])
        self.assertGreater(command.override[0], 0.)          # esterca para a esquerda
        controller.heading = math.radians(1.)
        self.assertIsNone(controller._wrong_way("esquerda", []))
        controller.odometer = 1.   # largada: centralizacao nao dispara a trava
        controller.heading = math.radians(-15.)
        self.assertIsNone(controller._wrong_way("esquerda", []))

    def test_prova1_speed_caps_leave_the_straights_fast(self):
        settings = CompetitionController({"prova": 1}).settings
        self.assertGreaterEqual(settings.fork_approach_speed, 1.5)
        self.assertGreaterEqual(settings.branch_speed, 1.2)

    def test_prova1_waits_for_start_then_chooses_branch_and_arms_stop(self):
        controller = CompetitionController({"prova": 1, "default_branch": "esquerda"})
        t, pose = 0., (0., 0., 0.)
        for _ in range(20):
            command = controller.update(t, pose, 0., .02, .25, True)
            t += .05
            self.assertTrue(command.hold)
        sign = SimpleNamespace(markers=((2, 0, 0, 0, 2., -.6, .1, .1, ""),), marker_scan=1)
        sign2 = SimpleNamespace(markers=((2, 0, 0, 0, 1.9, -.6, .1, .1, ""),), marker_scan=2)
        for k in range(10):
            command = controller.update(t, pose, 0., .02, 4., True, markers=(sign, sign2) if k == 0 else ())
            t += .05
        self.assertFalse(command.hold)
        self.assertEqual(command.keep, "direita")
        self.assertEqual(controller.armed_sign_ids, {0})   # PARE valendo desde a largada (stop_armed_from_start)
        th = 0.
        for _ in range(40):   # vira para a direita (ramo tomado)
            th -= .02
            command = controller.update(t, (0., 0., th % (2*math.pi)), .5, .02, 4., True)
            t += .02
        self.assertTrue(controller.locked)
        self.assertEqual(controller.armed_sign_ids, {0})

    def test_prova1_drives_blind_to_the_located_stop_sign_when_the_cones_end(self):
        """Cones acabam antes da placa ID 0 (CoppeliaSim, simulador_prova1): segue reto
        ate a placa parar o carro, em vez de parar 0,8 m depois do ultimo cone."""
        controller = CompetitionController({"prova": 1, "final_blind_m": 1.})
        controller.phase, controller.locked, controller.last_th = "PERCURSO", True, 0.
        lost = SimpleNamespace(errors=None)
        seeing = SimpleNamespace(errors=(0., 0., 0.))
        t, pose = 0., (0., 0., 0.)
        command = controller.update(t, pose, .5, .02, 4., False, observation=seeing, sign_state="APROXIMANDO")
        self.assertIsNone(command.override)          # com cones: o seguidor
        command = controller.update(t, pose, .5, .02, 4., False, observation=lost, sign_state="LIVRE")
        self.assertIsNone(command.override)          # placa ainda nao localizada: nao anda as cegas
        command = controller.update(t, pose, .3, .02, 4., False, observation=lost, sign_state="APROXIMANDO")
        self.assertEqual(command.override, (0., .3))
        self.assertTrue(any("cones acabaram" in m for m in command.messages))
        for _ in range(200):                         # 0,3 m/s x 0,02 s: passa de 1 m
            t += .02
            command = controller.update(t, pose, .3, .02, 4., False, observation=lost, sign_state="APROXIMANDO")
        self.assertIsNone(command.override)          # limite final_blind_m
        self.assertIn("esgotada", command.status)
        command = controller.update(t, pose, .3, .02, 4., False, observation=lost, sign_state="PARADO")
        self.assertEqual(controller.phase, "PARADA_FINAL")
        self.assertIsNone(command.override)
        with self.assertRaises(ValueError):
            CompetitionController({"prova": 1, "final_blind_m": -1.})

    def test_prova2_follows_the_access_until_its_cones_end(self):
        """Regra 4.6: o tempo para quando o carro cruza INTEIRO a chegada, no fim do
        acesso. Segue os cones do acesso e anda past_cones_m depois que eles acabam
        (antes parava 1 m depois da manobra, no meio do acesso)."""
        controller = CompetitionController({"prova": 2, "default_exit": 1})
        controller.phase, controller.last_th = "POS_SAIDA", 0.
        seeing, lost = SimpleNamespace(errors=(0., 0., 0.)), SimpleNamespace(errors=None)
        t, pose = 0., (0., 0., 0.)
        for _ in range(250):                          # 0,6 m/s x 5 s = 3 m vendo os cones
            command = controller.update(t, pose, .6, .02, 4., False, observation=seeing)
            t += .02
        self.assertEqual(controller.phase, "POS_SAIDA")
        self.assertIsNone(controller.access_end)
        travelled = []
        for _ in range(200):
            command = controller.update(t, pose, .6, .02, 4., False, observation=lost)
            t += .02
            if controller.phase != "POS_SAIDA":
                break
            travelled.append(controller.odometer)
        self.assertEqual(controller.phase, "PARANDO")
        self.assertAlmostEqual(travelled[-1] - controller.access_end, controller.settings.past_cones_m, delta=.03)
        self.assertTrue(any("fim dos cones" in m for m in command.messages) or controller.access_end is not None)
        cap = CompetitionController({"prova": 2, "after_exit_m": 2.})
        cap.phase, cap.last_th = "POS_SAIDA", 0.
        for _ in range(250):                          # sem fim dos cones: para no maximo
            cap.update(t, pose, .6, .02, 4., False, observation=seeing)
        self.assertEqual(cap.phase, "PARANDO")
        with self.assertRaises(ValueError):
            CompetitionController({"prova": 2, "past_cones_m": -1.})

    def test_prova2_uses_default_exit_and_enters_turning_right(self):
        controller = CompetitionController({"prova": 2, "default_exit": 3})
        t = 0.
        for _ in range(20):
            controller.update(t, (0., 0., math.pi/2), 0., .02, .25, True)
            t += .05
        command = controller.update(t, (0., 0., math.pi/2), 0., .02, 4., True)
        for _ in range(10):
            command = controller.update(t, (0., 0., math.pi/2), .6, .02, 4., True)
            t += .05
        self.assertIsNotNone(command.override)
        self.assertEqual(controller.target, 3)
        self.assertIn(controller.phase, ("ENTRADA_RETA", "ENTRADA_CURVA"))


class MainCompetitionTests(unittest.TestCase):
    def parsed(self, command):
        argv = shlex.split(command)
        with patch.object(sys, "argv", argv), patch.object(mission, "run_mission") as run:
            mission.main()
        return run.call_args[0][0]

    def test_cli_builds_competition_settings(self):
        settings = self.parsed("main.py --prova 2 --saida-padrao 3 --contagem faixa --largura-faixa 0.8"
                               " --saida-raio 1.2 --vel-manobra 0.5")
        self.assertEqual(settings["competition"]["prova"], 2)
        self.assertEqual(settings["competition"]["default_exit"], 3)
        self.assertEqual(settings["competition"]["count_mode"], "faixa")
        self.assertEqual(settings["competition"]["lane_width_m"], .8)
        self.assertEqual(settings["competition"]["entry_speed"], .5)
        self.assertFalse(settings["obstacle_stop"])

    def test_competition_config_sets_sign_actions(self):
        config, settings = mission.competition_config(dict(mission.parameters, competition={"prova": 1}))
        self.assertEqual(config["aruco"]["actions"]["0"], "pare")
        self.assertEqual(config["aruco"]["actions"]["1"], "ignorar")
        self.assertIsNone(config["aruco"]["hold_s"])
        config, _ = mission.competition_config(dict(mission.parameters, competition={"prova": 2}))
        self.assertTrue(all(action == "ignorar" for action in config["aruco"]["actions"].values()))
        self.assertEqual(mission.aruco_zoom_ids(config), (0, 1, 2, 3, 4))

    def test_unknown_setting_is_rejected(self):
        with self.assertRaises(ValueError):
            mission.competition_config(dict(mission.parameters, competition={"prova": 2, "nada": 1}))


class SimulatorTests(unittest.TestCase):
    """Uma tentativa de cada prova no simulador (tools/pista_competicao.py)."""

    def test_prova1_left_branch(self):
        from tools import pista_competicao as sim

        result = sim.run(1, sim.fork_track(rng=np.random.default_rng(100)), 1, seed=0)
        self.assertTrue(result["finished"])
        self.assertEqual(result["branch"], "esquerda")
        self.assertTrue(result["inside_area"])
        self.assertEqual(result["hits"], 0)

    def test_prova2_third_exit(self):
        from tools import pista_competicao as sim

        result = sim.run(2, sim.roundabout_track(rng=np.random.default_rng(100)), 3, seed=0)
        self.assertTrue(result["finished"])
        self.assertEqual(result["exit"], 3)



class EntryStraightTests(unittest.TestCase):
    def test_entry_straight_follows_the_measured_start_gap(self):
        from fva_car.competition import CompetitionSettings
        self.assertAlmostEqual(CompetitionSettings(prova=2).entry_straight, .10)
        self.assertAlmostEqual(CompetitionSettings(prova=2, start_gap_m=.6).entry_straight, .45)
        self.assertAlmostEqual(CompetitionSettings(prova=2, start_gap_m=.05).entry_straight, 0.)
        self.assertAlmostEqual(CompetitionSettings(prova=2, start_gap_m=.6, entry_straight_m=.2).entry_straight, .2)
        with self.assertRaises(ValueError):
            CompetitionSettings.from_value({"prova": 2, "start_gap_m": -1})

    def test_simulator_optimizer_recommends_a_clean_setting(self):
        import tools.pista_competicao as sim
        lines = []
        with patch.object(sim, "_evaluate", wraps=sim._evaluate) as evaluate:
            best, row = sim.optimize({}, {"velocity_reference": 1.2},
                                     dict(width=.9, island=.85, spacing=.42, gap=.25), seeds=1, workers=2,
                                     log=lines.append)
        self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(set(best), {"entry_straight_m", "entry_turn_deg", "exit_lead_m"})
        self.assertEqual(row["right"], row["total"])
        self.assertTrue(lines[-1].startswith("RECOMENDADO"))


if __name__ == "__main__":
    unittest.main()


class FakeCompetitionCar:
    """Carro falso para o laco do main.py: obstaculo a 25 cm ate o passo `remove_at`."""

    def __init__(self, remove_at=90, steps=160):
        self.t, self.dt, self.v, self.vref, self.u, self.st = 0., .02, 0., 0., 0., 0.
        self.a = self.w = self.th = 0.
        self.p = np.zeros(2)
        self.gear, self.emergencia, self.vel_error_integral = "forward", False, 0.
        self.traj, self.logfile = [], None
        self.steps, self.remove_at, self.step_count = steps, remove_at, 0
        self.speed_commands = []
        self.bz = SimpleNamespace(beep=lambda *a, **k: True)
        self.us = SimpleNamespace(status="DETECTED")
        self.encoder_valid = True
        self.frame = np.full((480, 640, 3), (110, 120, 125), np.uint8)

    def start_mission(self):
        pass

    def step(self):
        import time
        if self.step_count >= self.steps:
            return False
        self.step_count += 1
        time.sleep(.01)
        self.t += self.dt
        return True

    def get_distance(self):
        return (.25, True) if self.step_count < self.remove_at else (4., True)

    def get_image(self, gray=False):
        import time
        time.sleep(.03)
        return self.frame.copy()

    def _set_ref(self, value):
        self.vref = value

    def set_u(self, value):
        self.u = value

    def set_vel(self, value):
        self.vref = value
        self.speed_commands.append((self.step_count, float(value)))

    def set_steer(self, value):
        self.st = value

    def set_steer_trim(self, trim):
        return trim

    def log(self, **values):
        pass

    def save(self):
        pass

    def close(self):
        pass


class MissionLoopTests(unittest.TestCase):
    def run_prova(self, prova):
        import contextlib
        import io

        car = FakeCompetitionCar()
        output = io.StringIO()
        settings = {"competition": {"prova": prova}, "obstacle_stop": False, "save": False, "ts": 30.,
                    "cone_classifier": None, "health_monitor": False, "cone_debug": False,
                    "mission_commands": False}
        with contextlib.redirect_stdout(output):
            mission.run_mission(settings, car_factory=lambda _: car)
        return car, output.getvalue()

    def test_loop_never_moves_before_removal_and_starts_after(self):
        for prova in (1, 2):
            car, text = self.run_prova(prova)
            early = [value for step, value in car.speed_commands if step < car.remove_at]
            self.assertFalse(any(value > 0 for value in early), (prova, early[:5]))
            self.assertIn(f"PROVA {prova}: Largada: obstaculo retirado", text)
            self.assertIn(f"PROVA {prova}: resumo", text)
