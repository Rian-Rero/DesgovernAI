#!/usr/bin/env python3
"""Provas da Copa FVA 2026/2 no CoppeliaSim com o codigo do CARRO REAL.

Liga a cena do CoppeliaSim (simulador_prova1.ttt / simulador_prova2.ttt) ao
mesmo codigo que roda no carrinho: visao (RealConeDetector: cones, ArUco e
faixas amarelas na imagem renderizada), estimador do corredor, filtro de ramo,
Stanley/pure pursuit, placas (SignController) e o CompetitionController. A
fisica e a camera sao as do CoppeliaSim; so a calibracao camera -> chao e
calculada aqui pela pose e pelo angulo de visao da camera da cena.

Abrir o CoppeliaSim com a cena (janela oculta, camera renderizando):

    sleep infinity | QT_QPA_PLATFORM=xcb /opt/CoppeliaSim/coppeliaSim.sh -h ~/Downloads/simulador_prova1.ttt

Rodar (na pasta veiculo_real):

    python3 tools/coppelia_competicao.py --prova 1 --placa 1
    python3 tools/coppelia_competicao.py --prova 2 --placa 3 --video prova2.mp4

A placa de decisao (ID 1/2 na prova 1, 1-4 na prova 2) e a textura que ja
esta na cena; --placa so diz qual resultado esperar (o carro decide sozinho).
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fva_car.lateral import GroundCalibration  # noqa: E402

FAR_GROUND_M = 3.5   # pontos do chao usados para a homografia (ate onde a visao usa)


########################################
# Carro do CoppeliaSim (simulador/fva_car) com a interface do Car real
########################################
def _load_sim_package():
    """simulador/fva_car como pacote 'sim_fva_car' (o veiculo_real tem outro fva_car)."""
    if "sim_fva_car" in sys.modules:
        return sys.modules["sim_fva_car"]
    folder = REPO / "simulador" / "fva_car"
    spec = importlib.util.spec_from_file_location("sim_fva_car", folder / "__init__.py",
                                                  submodule_search_locations=[str(folder)])
    package = importlib.util.module_from_spec(spec)
    sys.modules["sim_fva_car"] = package
    spec.loader.exec_module(package)
    return package


class CoppeliaCar:
    """Interface do Car real (a que o RealStanleyFollower e o laco da prova usam)
    sobre o carro da cena. Pose `odo`: eixo traseiro (x, y, rumo), pela pose da cena
    (odometria perfeita; o carro real usa encoder + IMU)."""

    def __init__(self, port=23000, sample_time=.02):
        package = _load_sim_package()
        car_module = sys.modules.get("sim_fva_car.car") or __import__("sim_fva_car.car").car
        speed = sys.modules["sim_fva_car.speed_controller"]
        parameters = {"port": port, "sample_time": sample_time, "explicit_vision": True, "save": False,
                      "logfile": str(Path("/tmp") / "fva_coppelia_logs"), "beep": False}
        self.sim_car = car_module.Car(parameters)
        self.sim = self.sim_car.sim
        self.wheelbase = float(car_module.CAR["L"])
        self.max_steer = float(car_module.CAR["STEERMAX"])
        self.vref = 0.
        self.st = 0.
        self.v = 0.
        self.w = 0.
        self.dt = sample_time
        self.t = 0.
        self.odo = [0., 0., 0.]
        self.emergencia = False
        self.encoder_valid = True
        self.sel_tracao = self.sel_direcao = 1
        self.gear = None
        self.u = 0.
        self.trim = 0.
        self.last_log = {}
        del package, speed

    # ---- comandos (convencao do carro real: esterco positivo = esquerda)
    def _set_ref(self, vref):
        self.vref = float(np.clip(vref, 0., 2.5))

    def set_vel(self, vref):
        self._set_ref(vref)

    def set_u(self, u):
        self.u = u

    def set_steer(self, steer):
        self.st = float(np.clip(steer, -self.max_steer, self.max_steer))

    def set_steer_trim(self, trim):
        self.trim = float(trim)
        return self.trim

    def log(self, **values):
        self.last_log.update(values)

    # ---- simulacao
    def start(self):
        self.sim_car.start_mission()
        self._read()

    def advance(self):
        car = self.sim_car
        # Juntas positivas da cena viram para a DIREITA (simulador/main.py: steering_sign -1).
        car.set_steer(-self.st)
        if self.vref <= 0. and abs(car.v) < .05:
            car.set_coast()
        else:
            car.set_vel(self.vref)
        car.step()
        self._read()

    def _read(self):
        car = self.sim_car
        self.t, self.dt = float(car.t), float(car.dt) if car.dt > 0 else self.dt
        self.v = max(0., float(car.v))
        self.w = float(car.w)
        th = float(getattr(car, "heading_forward", car.th))
        center = np.asarray(car.p, float)
        rear = center - .5*self.wheelbase*np.array([math.cos(th), math.sin(th)])
        self.odo = [float(rear[0]), float(rear[1]), th]

    @property
    def front(self):
        return np.array([self.odo[0] + self.wheelbase*math.cos(self.odo[2]),
                         self.odo[1] + self.wheelbase*math.sin(self.odo[2])])

    def image_bgr(self):
        return cv2.cvtColor(np.ascontiguousarray(self.sim_car.get_image()), cv2.COLOR_RGB2BGR)

    def distance(self):
        return self.sim_car.get_distance()

    def stop(self):
        try:
            self.sim_car.set_coast()
            self.sim.stopSimulation()
        except Exception:
            pass


########################################
# Calibracao camera -> chao da cena
########################################
def _ground_frame(sim, axle_name="/Car/axis_F", car_name="/Car"):
    """(eixo dianteiro no chao, rumo) do carro na cena."""
    car = np.array(sim.getObjectMatrix(sim.getObject(car_name), -1)).reshape(3, 4)
    heading = math.atan2(car[1, 2], car[0, 2])   # o eixo Z local do Car aponta para a frente
    axle = np.array(sim.getObjectPosition(sim.getObject(axle_name), -1), float)
    axle[2] = 0.
    return axle, heading


def camera_in_ground(sim, camera_name="/Car/Vision_sensor", axle_name="/Car/axis_F", car_name="/Car"):
    """Matriz 3x4 da camera no referencial do chao do eixo dianteiro (x frente, y esquerda)."""
    matrix = np.array(sim.getObjectMatrix(sim.getObject(camera_name), -1)).reshape(3, 4)
    axle, heading = _ground_frame(sim, axle_name, car_name)
    c, s = math.cos(heading), math.sin(heading)
    ground_from_world = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
    return np.c_[ground_from_world @ matrix[:, :3], ground_from_world @ (matrix[:, 3] - axle)]


def _camera_intrinsics(sim, camera_name="/Car/Vision_sensor"):
    camera = sim.getObject(camera_name)
    width, height = sim.getVisionSensorRes(camera)
    angle = sim.getObjectFloatParam(camera, sim.visionfloatparam_perspective_angle)
    return int(width), int(height), (max(width, height)/2)/math.tan(angle/2)


def calibration_from_camera(camera, width, height, focal):
    """(GroundCalibration, CameraPose) da camera (matriz 3x4 no referencial do chao).
    Projecao da imagem que simulador/fva_car/car.get_image entrega (ja virada na
    vertical): u = w/2 - f X/Z, v = h/2 - f Y/Z no referencial da camera da cena."""
    from fva_car.camera_pose import CameraPose

    rotation, origin = camera[:, :3], camera[:, 3]
    ground, pixels = [], []
    for x in np.linspace(.3, FAR_GROUND_M, 8):
        for y in np.linspace(-1.5, 1.5, 7):
            local = rotation.T @ (np.array([x, y, 0.]) - origin)
            if local[2] <= .05:
                continue
            u = width/2 - focal*local[0]/local[2]
            v = height/2 - focal*local[1]/local[2]
            if -width <= u <= 2*width and -height <= v <= 2*height:
                ground.append((x, y))
                pixels.append((u, v))
    homography, _ = cv2.findHomography(np.asarray(pixels, float), np.asarray(ground, float))
    # A decomposicao da homografia (fva_car/camera_pose.camera_pose) fica mal
    # condicionada com a camera sem rolagem nem guinada (foco 677 px em vez de 576
    # nesta cena) e a placa ArUco, acima do chao, sairia perto demais: pose exata.
    flip = np.diag([-1., -1., 1.])
    pose_rotation = flip @ rotation.T
    translation = -pose_rotation @ origin
    pose = CameraPose(focal, (width/2, height/2), pose_rotation, translation, origin.copy())
    return GroundCalibration((width, height), homography), pose


def scene_calibration(sim, camera_name="/Car/Vision_sensor", axle_name="/Car/axis_F", car_name="/Car"):
    """GroundCalibration (pixel -> chao do eixo dianteiro) pela pose ATUAL da camera."""
    width, height, focal = _camera_intrinsics(sim, camera_name)
    return calibration_from_camera(camera_in_ground(sim, camera_name, axle_name, car_name), width, height,
                                   focal)[0]


def scene_camera_pose(sim, camera_name="/Car/Vision_sensor", axle_name="/Car/axis_F", car_name="/Car"):
    """CameraPose exata da cena (pose atual), no referencial do eixo dianteiro."""
    width, height, focal = _camera_intrinsics(sim, camera_name)
    return calibration_from_camera(camera_in_ground(sim, camera_name, axle_name, car_name), width, height,
                                   focal)[1]


def _wait_stopped(sim, timeout=10.):
    deadline = time.monotonic() + timeout
    while sim.getSimulationState() != sim.simulation_stopped and time.monotonic() < deadline:
        time.sleep(.05)


def cruise_calibration(port=23000, speed=.6, seconds=2.2, settle_s=1.0, log=print):
    """Calibracao com o carro ANDANDO reto: o carro da cena "agacha" na suspensao
    em movimento (camera ~1,6 graus menos inclinada que parado: cones a 3 m saem
    ate 1 m perto demais com a calibracao parada). Anda reto, faz a media da pose
    da camera depois de settle_s e reinicia a cena. Equivale a calibrar a camera
    do carro no estado em que ele anda."""
    car = CoppeliaCar(port=port)
    sim = car.sim
    width, height, focal = _camera_intrinsics(sim)
    car.start()
    resting = camera_in_ground(sim)
    samples = []
    while car.t < seconds:
        car.set_steer(0.)
        car.set_vel(speed)
        car.advance()
        if car.t >= settle_s:
            samples.append(camera_in_ground(sim))
    car.stop()
    _wait_stopped(sim)
    mean = np.mean(samples, axis=0)
    u, _, vt = np.linalg.svd(mean[:, :3])
    camera = np.c_[u @ vt, mean[:, 3]]
    tilt = lambda m: math.degrees(math.asin(-m[2, 2]))   # noqa: E731 - inclinacao do eixo otico
    log(f"Calibracao andando a {speed:.1f} m/s: camera inclinada {tilt(camera):.2f} graus"
        f" (parada {tilt(resting):.2f}), altura {100*camera[2, 3]:.1f} cm")
    return calibration_from_camera(camera, width, height, focal)


########################################
# Verdade da cena (cones, areas de parada, placas)
########################################
def scene_objects(sim, prefix):
    """{alias: (x, y)} dos objetos da cena cujo nome comeca com prefix."""
    found = {}
    for handle in sim.getObjectsInTree(sim.handle_scene):
        alias = sim.getObjectAlias(handle, 0)
        if alias.startswith(prefix):
            found[f"{alias}#{handle}"] = (handle, np.array(sim.getObjectPosition(handle, -1)[:2]))
    return found


def stop_areas(sim):
    """Quadrados das faixas FVA_fita (4 tiras cada): lista de (centro, meia largura)."""
    strips = sorted(scene_objects(sim, "FVA_fita").values(), key=lambda item: item[0])
    points = np.array([p for _, p in strips])
    areas = []
    for k in range(0, len(points) - len(points) % 4, 4):
        group = points[k:k + 4]
        center = group.mean(axis=0)
        areas.append((center, float(np.max(np.abs(group - center)))))
    return areas


def footprint_gap(rear, th, cones, wheelbase, half_width=.13, rear_overhang=.08, front_overhang=.1,
                  cone_radius=.05):
    """Folga minima (m) carroceria-cone; negativa = encostou."""
    if not len(cones):
        return math.inf
    c, s = math.cos(th), math.sin(th)
    d = cones - rear
    along = c*d[:, 0] + s*d[:, 1]
    side = -s*d[:, 0] + c*d[:, 1]
    gap_along = np.maximum(0., np.maximum(-rear_overhang - along, along - wheelbase - front_overhang))
    gap_side = np.maximum(0., np.abs(side) - half_width)
    return float(np.min(np.hypot(gap_along, gap_side)) - cone_radius)


########################################
# Prova com o codigo do carro
########################################
def mission_config(prova, track_width_cm, wheelbase, marker_m, marker_height_m, stop_before=.15, changes=None):
    import main as vehicle_main

    config = dict(vehicle_main.parameters)
    config.update({"steering_trim_deg": 0., "steering_trim_learning": False, "obstacle_stop": False,
                   "wheelbase": wheelbase, "competition": {"prova": prova}})
    config["cone_settings"] = {**config["cone_settings"], "track_width_cm": track_width_cm}
    # Como main.py --prova: para stop_before m antes da placa (--parar-antes, padrao 0,15).
    config["aruco"] = {**config["aruco"], "marker_m": marker_m, "marker_height_m": marker_height_m,
                       "stop_at_m": -stop_before}
    for key, value in (changes or {}).items():
        if key.startswith("competition."):
            config["competition"] = {**config["competition"], key.split(".", 1)[1]: value}
        else:
            config[key] = value
    return vehicle_main.competition_config(config)


def run(prova, port=23000, track_width_cm=186, marker_m=.14, marker_height_m=None, fps=15., latency=.15,
        start_remove_s=1., duration=60., stop_before=.15, changes=None, video=None, plot=None, log=print,
        verbose=False, keep_objects=False, on_frame=None, calibrate="auto"):
    import main as vehicle_main
    from fva_car.competition import CompetitionController, LocalGuidance
    from fva_car.cones import RealConeDetector
    from fva_car.lateral import RealStanleyFollower
    from fva_car.odometry import PoseHistory

    if calibrate == "auto":
        # Prova 1 sai seguindo os cones parado: calibracao parada (com a andando, os
        # cones parados saem fora do lugar, o corredor fica incerto e o carro nao
        # larga). Prova 2 larga por manobra fixa e depende do circulo: andando.
        calibrate = "parado" if prova == 1 else "andando"
    if calibrate == "andando":
        calibration, camera_pose = cruise_calibration(port=port, log=log)
    car = CoppeliaCar(port=port)
    sim = car.sim
    if calibrate != "andando":
        width, height, focal = _camera_intrinsics(sim)
        car.start()                     # parado, depois de a suspensao assentar
        for _ in range(int(.5/car.dt)):
            car.advance()
        calibration, camera_pose = calibration_from_camera(camera_in_ground(sim), width, height, focal)
        car.stop()
        _wait_stopped(sim)
        car = CoppeliaCar(port=port)
        sim = car.sim
    config, comp_settings = mission_config(prova, track_width_cm, car.wheelbase, marker_m, marker_height_m,
                                           stop_before, changes)
    corridor = vehicle_main.corridor_settings(config)
    detector = RealConeDetector(
        calibration, settings=config.get("cone_settings"), render_preview=bool(video),
        processing_width=config.get("vision_width", 0), classifier=None, corridor=corridor,
        refine_bases=bool(config.get("cone_refine_bases", True)), cone_map=config.get("cone_map", False),
        aruco_every=vehicle_main.aruco_every(config), aruco_marker_m=vehicle_main.aruco_marker_m(config),
        aruco_marker_height_m=vehicle_main.aruco_marker_height_m(config),
        aruco_zoom_ids=vehicle_main.aruco_zoom_ids(config),
        strips=vehicle_main.strip_settings(config, comp_settings))
    follower = RealStanleyFollower(vehicle_main.with_safety_speed(
        vehicle_main.follower_config(config, "cones", corridor)))
    poses = PoseHistory()
    follower.odometry = detector.odometry = poses
    guidance = LocalGuidance()
    detector.guidance = guidance
    controller = CompetitionController(comp_settings, wheelbase=car.wheelbase,
                                       steering_response=float(config.get("steering_response", 1.)))
    signs = vehicle_main.sign_controller(config, "cones")
    if signs is not None:
        signs.armed_ids = set(controller.armed_sign_ids)
    detector.camera_pose = camera_pose

    cones = scene_objects(sim, "FVA_cone")
    cone_start = {name: point for name, (_, point) in cones.items()}
    cone_points = np.array(list(cone_start.values()))
    areas = stop_areas(sim) if prova == 1 else []   # prova 2: as fitas sao as faixas das saidas
    strips = np.array([p for _, p in scene_objects(sim, "FVA_fita").values()])
    writer = None
    car.start()
    start_front = car.front.copy()
    log(f"PROVA {prova} no CoppeliaSim | L={car.wheelbase:.2f} m | pista {track_width_cm} cm | "
        f"{len(cone_points)} cones | {len(areas)} areas de parada")
    pending, observation, frames = [], None, 0
    next_capture = 0.
    rows, messages, min_gap, touches, touching = [], [], math.inf, [], False
    sign, comp, maneuver_steer, start_t, stopped_since = None, None, 0., None, None
    last_print = -math.inf
    started = time.monotonic()
    try:
        while car.t < duration:
            car.advance()
            now = car.t
            poses.append(now, *car.odo)
            if now >= next_capture:
                frame = car.image_bgr()
                seen = detector.observe_frame(frame, now)
                if on_frame is not None:
                    on_frame(car, now, seen, controller)
                pending.append((now + latency, seen))
                frames += 1
                next_capture = now + 1./fps
                if video:
                    if writer is None:
                        writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                                 (frame.shape[1], frame.shape[0]))
                    shown = getattr(seen, "preview", None)
                    shown = shown if isinstance(shown, np.ndarray) and shown.shape == frame.shape else frame.copy()
                    text = f"t={now:4.1f}s {controller.phase} v={car.v:.2f}"
                    cv2.putText(shown, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 3)
                    cv2.putText(shown, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
                    writer.write(shown)
            samples = []
            while pending and pending[0][0] <= now:
                observation = pending.pop(0)[1]
                if observation.markers and observation.marker_timestamp == observation.timestamp:
                    samples.append(observation)
            distance, valid = (.25, True) if now < start_remove_s else (4., False)
            pose_now = tuple(car.odo)
            if signs is not None:
                sign = signs.update(observation, now, pose_now, poses.pose_at, float(car.v), samples)
                if sign.message:
                    messages.append((round(now, 2), sign.message))
                    log(f"  {now:5.2f}s  {sign.message}")
            curvature = car.w/car.v if car.v > .15 else math.tan(car.st)/car.wheelbase
            comp = controller.update(now, pose_now, float(car.v), car.dt, distance, valid, observation, samples,
                                     poses.pose_at, sign_state=sign.state if sign is not None else "LIVRE",
                                     curvature=float(np.clip(curvature, -1.5, 1.5)))
            guidance.set(comp.keep, controller.resets)
            if signs is not None:
                signs.armed_ids = set(controller.armed_sign_ids)
            for message in comp.messages:
                messages.append((round(now, 2), message))
                log(f"  {now:5.2f}s  {message}")
            if start_t is None and comp.phase != "LARGADA":
                start_t = now
            if comp.reset_follower:
                follower.reset(restart_steering=False)
                follower.controller.steer = maneuver_steer
            if comp.hold:
                car._set_ref(0.)
                car.set_steer(0.)
                follower.reset(restart_steering=False)
            elif comp.override is not None:
                maneuver_steer, speed = comp.override
                car.set_vel(speed)
                car.set_steer(maneuver_steer)
            else:
                follower.external_speed_limit = min(sign.speed_limit if sign is not None else math.inf,
                                                    comp.speed_limit)
                sign_hold = sign is not None and sign.state == "PARADO"
                coast = sign is not None and sign.state == "APROXIMANDO" and car.v > sign.speed_limit + .06
                follower.apply(car, observation, now, sign_hold=sign_hold, coast=coast)
                maneuver_steer = float(follower.controller.steer)
            rear = np.array(car.odo[:2])
            gap = footprint_gap(rear, car.odo[2], cone_points, car.wheelbase)
            min_gap = min(min_gap, gap)
            if gap < 0 and not touching:
                touches.append((round(now, 2), controller.phase, *np.round(car.front, 2)))
            touching = gap < 0
            rows.append((now, *car.odo, *car.front, car.v, car.st, controller.phase))
            if now - last_print >= (.5 if verbose else 1.):
                last_print = now
                log(f"  {now:5.2f}s  {controller.phase:<14} v={car.v:4.2f} st={math.degrees(car.st):+5.1f}"
                    f"  frente=({car.front[0]:+.2f}, {car.front[1]:+.2f})  {comp.status}"
                    + (f" | placa {sign.state} faltam {sign.remaining_m:.2f} m" if sign is not None
                       and sign.state != "LIVRE" else "")
                    + (f" | circulo c=({controller.model.center[0]:+.2f}, {controller.model.center[1]:+.2f})"
                       f" R={controller.model.outer:.2f} ilha={controller.model.inner:.2f}"
                       if verbose and prova == 2 and controller.model.center is not None else "")
                    + (f" | visao: {observation.reason}" if observation is not None
                       and getattr(observation, "reason", "") else ""))
            if comp.finished:
                break
            moving = car.v > .03 or car.vref > 0
            if start_t is not None and now - start_t > 2. and not moving:
                stopped_since = stopped_since if stopped_since is not None else now
                if now - stopped_since > 6.:
                    break
            else:
                stopped_since = None
    finally:
        final = {name: np.array(sim.getObjectPosition(handle, -1)[:2]) for name, (handle, _) in cones.items()}
        car.stop()
        if writer is not None:
            writer.release()
    moved = sorted(name.split("#")[0] for name, point in final.items()
                   if np.hypot(*(point - cone_start[name])) > .02)
    front = car.front
    inside = [k for k, (center, half) in enumerate(areas)
              if np.all(np.abs(front - center) <= half + .02)]
    exit_taken = None
    if prova == 2 and len(strips):
        # Rotatoria: centro = media das faixas; saidas no sentido anti-horario a partir
        # do acesso da largada (1 = primeira, 4 = o proprio acesso da largada).
        center = strips.mean(axis=0)
        entry = math.atan2(*(start_front - center)[::-1])
        leaving = math.atan2(*(front - center)[::-1])
        if np.hypot(*(front - center)) > float(np.mean(np.hypot(*(strips - center).T))) + .5:
            exit_taken = int(round(((leaving - entry) % (2*math.pi))/(math.pi/2))) % 4 or 4
    result = {"prova": prova, "saida": exit_taken, "tempo_s": round(car.t - (start_t or 0.), 2), "fase": controller.phase,
              "frente": np.round(front, 2).tolist(), "areas": [(np.round(c, 2).tolist(), round(h, 2)) for c, h in areas],
              "dentro_da_area": inside, "parado": car.v < .05, "folga_min_cm": round(100*min_gap, 1),
              "encostou": touches, "cones_deslocados": moved, "quadros": frames,
              "tempo_real_s": round(time.monotonic() - started, 1), "mensagens": messages}
    if plot:
        _plot(plot, rows, cone_points, areas, result)
    if keep_objects:
        result["_controller"], result["_rows"] = controller, rows
    return result


def _plot(path, rows, cones, areas, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.array([r[:8] for r in rows], float)
    figure, axis = plt.subplots(figsize=(9, 7))
    axis.plot(cones[:, 0], cones[:, 1], "k^", ms=4, label="cones")
    for center, half in areas:
        axis.add_patch(plt.Rectangle(center - half, 2*half, 2*half, fill=False, ec="gold", lw=2))
    axis.plot(data[:, 4], data[:, 5], "b-", lw=1.5, label="eixo dianteiro")
    axis.plot(data[-1, 4], data[-1, 5], "bo")
    axis.set_aspect("equal")
    axis.set_title(f"Prova {result['prova']}: {result['fase']} | folga min {result['folga_min_cm']} cm | "
                   f"{len(result['cones_deslocados'])} cones deslocados")
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(path, dpi=110)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prova", type=int, choices=(1, 2), required=True)
    parser.add_argument("--porta", type=int, default=23000)
    parser.add_argument("--largura-cm", type=int, default=186, help="largura da pista da cena (centros dos cones)")
    parser.add_argument("--marcador", type=float, default=.14, help="lado do quadrado preto do ArUco da cena (m)")
    parser.add_argument("--altura-marcador", type=float, default=None,
                        help="altura do centro do ArUco (m; padrao: posicao pelo tamanho, como no carro)")
    parser.add_argument("--tempo", type=float, default=60.)
    parser.add_argument("--parar-antes", type=float, default=.15, help="como no main.py: m antes da placa PARE")
    parser.add_argument("--set", action="append", default=[], metavar="CHAVE=VALOR",
                        help="ajuste do config (competition.exit_lead_m=0.2, velocity_reference=0.6 ...)")
    parser.add_argument("--calibracao", choices=("auto", "andando", "parado"), default="auto",
                        help="camera calibrada com o carro andando reto ou parado; auto: parado na"
                             " prova 1 (larga seguindo cones), andando na prova 2 (circulo)")
    parser.add_argument("--video")
    parser.add_argument("--plot")
    parser.add_argument("--json")
    args = parser.parse_args(argv)
    changes = {}
    for item in args.set:
        key, value = item.split("=", 1)
        try:
            changes[key] = json.loads(value)
        except ValueError:
            changes[key] = value
    result = run(args.prova, port=args.porta, track_width_cm=args.largura_cm, marker_m=args.marcador,
                 marker_height_m=args.altura_marcador, duration=args.tempo, stop_before=args.parar_antes, changes=changes, calibrate=args.calibracao, video=args.video,
                 plot=args.plot)
    print(json.dumps({k: v for k, v in result.items() if k != "mensagens"}, ensure_ascii=False, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
