#!/usr/bin/env python3
"""Simulador das provas da Copa FVA 2026/2 (bifurcacao e rotatoria).

Roda o MESMO codigo do carro (CompetitionController, select_branch,
StripCounter, SignController, CorridorEstimator, RealStanleyFollower e os
ajustes do main.py) com o carro cinematico e a camera simulada de
tools/pista_virtual.py, em pistas montadas como as figuras do caderno de
regras. Serve para conferir a logica e para escolher os ajustes da prova 2
(antecipacao e raio da saida, entrada) com as medidas da pista de verdade.

    python3 tools/pista_competicao.py --prova 1                  # ID 1 e ID 2, varias sementes
    python3 tools/pista_competicao.py --prova 2                  # saidas 1 a 4
    python3 tools/pista_competicao.py --prova 2 --largura 0.8 --raio-ilha 0.7 --saida 3 --plot r.png
    python3 tools/pista_competicao.py --prova 2 --set exit_lead_m=0.4 --set exit_radius_m=1.1
    python3 tools/pista_competicao.py --prova 2 --largada-borda 0.5 --raio-ilha 1.0 --otimizar

Medidas da pista (meca na hora!): --largura (pista/faixa da rotatoria, m),
--raio-ilha (raio dos cones verdes do centro, m), --espacamento (entre cones).
"""
import argparse
from dataclasses import replace
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fva_car.competition import (CompetitionController, LocalGuidance, Strip,  # noqa: E402
                                 select_branch)
from fva_car.cones import ConeObservation, SideTracker, corridor_fields, handle_side_flip  # noqa: E402
from fva_car.corridor import CorridorEstimator, CorridorSettings  # noqa: E402
from fva_car.lateral import GroundCalibration, RealStanleyFollower  # noqa: E402
from fva_car.odometry import PoseHistory  # noqa: E402
from tools.pista_virtual import (CALIBRATION, WHEELBASE, SimCamera, SimCar, base_config,  # noqa: E402
                                 body_clearance, build_track, parse_value)


########################################
# Pistas
########################################
def _filter_outside(points, center, half_width):
    """Cones fora do corredor de outra pista (centro Nx2): os de dentro sao duplicados."""
    if not len(points):
        return points
    keep = [np.min(np.hypot(*(center - p).T)) > half_width + .06 for p in points]
    return points[np.asarray(keep, bool)]


def fork_track(width=.9, straight=2.2, radius=1.0, spacing=.45, rng=None):
    """Prova 1 (figura 1): reta, Y com ramos a 45 graus e trecho final reto com a area de parada."""
    rng = rng or np.random.default_rng(0)
    branches = {}
    for name, sign in (("esquerda", 1.), ("direita", -1.)):
        segments = [("reta", straight), ("curva", sign*radius, 45.), ("reta", .9), ("curva", -sign*radius, 45.),
                    ("reta", 1.5)]
        branches[name] = build_track(segments, width=width, spacing=spacing, cone_noise=.02, rng=rng,
                                     clear_crossings=False)
    a, b = branches["esquerda"], branches["direita"]
    green = np.vstack([a.left, _filter_outside(b.left, a.center, width/2)])
    red = np.vstack([b.right, _filter_outside(a.right, b.center, width/2)])
    track = SimpleNamespace(left=green, right=red, decoys=None, decoy_color=None, branches=branches,
                            width=width, kind="fork")
    track.markers = []
    # Placa da direcao: ao lado direito, antes da bifurcacao (figura 1).
    track.direction_marker = np.array([straight - .4, -(width/2 + .25)])
    for name, branch in branches.items():
        end, heading = branch.center[-1], branch.heading[-1]
        track.markers.append((0, end + .15*np.array([math.cos(heading), math.sin(heading)])))
        # Area de parada: os ultimos 0,8 m do ramo.
        branch.stop_area = (branch.s[-1] - .8, branch.s[-1])
    return track


ACCESS_ANGLES = {1: 0., 2: 90., 3: 180., 4: 270.}  # saida k, anti-horario a partir do leste (entrada no sul)


def roundabout_track(width=.9, island=.85, spacing=.4, access_length=1.6, rng=None, noise=.02):
    """Prova 2 (figura 3): ilha de cones verdes, borda de fora vermelha, quatro acessos
    com faixa amarela radial. Origem no centro; a entrada e o acesso sul."""
    rng = rng or np.random.default_rng(0)
    outer = island + width
    gap = math.asin(min(.99, (width/2)/outer))
    green, red, strips = [], [], []
    for radius, color, gaps in ((island, green, False), (outer, red, True)):
        count = max(8, int(round(2*math.pi*radius/spacing)))
        for k in range(count):
            angle = 2*math.pi*k/count
            if gaps and any(abs(math.atan2(math.sin(angle - math.radians(a)), math.cos(angle - math.radians(a))))
                            < gap + .04 for a in ACCESS_ANGLES.values()):
                continue
            color.append((radius*math.cos(angle), radius*math.sin(angle)))
    for number, degrees in ACCESS_ANGLES.items():
        angle = math.radians(degrees)
        direction = np.array([math.cos(angle), math.sin(angle)])
        left = np.array([-math.sin(angle), math.cos(angle)])   # esquerda de quem SAI
        start = math.sqrt(max(outer**2 - (width/2)**2, 0.))
        for along in np.arange(start + .05, outer + access_length, spacing):
            green.append(tuple(along*direction + width/2*left))
            red.append(tuple(along*direction - width/2*left))
        strips.append((number, (island + .07)*direction, (outer + .03)*direction))
    green = np.asarray(green) + rng.normal(0., noise, (len(green), 2))
    red = np.asarray(red) + rng.normal(0., noise, (len(red), 2))
    island_count = max(8, int(round(2*math.pi*island/spacing)))
    track = SimpleNamespace(left=green, right=red, decoys=None, decoy_color=None, width=width, island=island,
                            outer=outer, strips=strips, kind="roundabout", island_count=island_count)
    return track


########################################
# Sensores simulados alem dos cones
########################################
def _local(points, front, th):
    c, s = math.cos(th), math.sin(th)
    d = np.asarray(points, float).reshape(-1, 2) - front
    return np.c_[c*d[:, 0] + s*d[:, 1], -s*d[:, 0] + c*d[:, 1]]


def visible(camera, local, near=.75, far=3.):
    """Pontos do chao que caem na imagem (como os cones) entre near e far m."""
    local = np.asarray(local, float).reshape(-1, 2)
    ok = (local[:, 0] >= near) & (local[:, 0] <= far)
    if not np.any(ok):
        return ok
    pixels, _ = camera._to_pixels(local)
    inside = ((pixels[:, 0] >= 0) & (pixels[:, 0] < camera.size[0]) & (pixels[:, 1] >= 0)
              & (pixels[:, 1] < camera.size[1]))
    return ok & inside


def observe_strips(camera, car, track, rng, miss=.15, noise=.02):
    """Faixas como o YellowStripDetector entrega: o trecho visivel de cada uma."""
    if track.kind != "roundabout":
        return ()
    result = []
    for _, a, b in track.strips:
        samples = np.linspace(a, b, 40)
        local = _local(samples, car.front, car.th)
        seen = visible(camera, local, near=.75, far=2.6)
        if np.count_nonzero(seen) < 6 or rng.random() < miss:
            continue
        part = local[seen] + rng.normal(0., noise, (np.count_nonzero(seen), 2))
        start, end = part[0], part[-1]
        center = part.mean(axis=0)
        angle = math.atan2(end[1] - start[1], end[0] - start[0])
        if angle > math.pi/2:
            angle -= math.pi
        elif angle <= -math.pi/2:
            angle += math.pi
        length = float(np.linalg.norm(end - start))
        if length < .18:
            continue
        result.append(Strip(float(center[0]), float(center[1]), angle, length, .05, 80.).to_tuple())
    return tuple(result)


def observe_markers(camera, car, markers, rng, miss=.3):
    """Placas ArUco visiveis: tuplas como fva_car.aruco.Marker.to_tuple (posicao no chao)."""
    found = []
    for marker_id, position in markers:
        local = _local(position, car.front, car.th)
        if not visible(camera, local, near=.4, far=3.5)[0] or rng.random() < miss:
            continue
        x, y = local[0] + rng.normal(0., .04, 2)
        found.append((int(marker_id), 320., 200., 20., float(x), float(y), .15, .1, "tamanho"))
    return tuple(found)


########################################
# Uma tentativa
########################################
def run(prova, track, aruco_id, settings=None, config_changes=None, seed=0, fps=15., latency=(.12, .18),
        start_remove_s=1.0, duration=40., trace=False, steer_response=.89, start_gap=.25, hide_island=False):
    """hide_island (prova 2): a camera nunca ve os cones verdes da ilha, so a borda de fora
    e os acessos (pior caso da camera estreita)."""
    import main as vehicle_main

    rng = np.random.default_rng(seed)
    competition = {"prova": prova, **(settings or {})}
    if prova == 2:
        competition.setdefault("start_gap_m", start_gap)  # a medida da pista vai para o carro
    config = base_config({"competition": competition, "obstacle_stop": False, **(config_changes or {})})
    if prova == 1:
        config["aruco"] = {**config["aruco"], "stop_at_m": -.15}
    config, comp_settings = vehicle_main.competition_config(config)
    calibration = GroundCalibration.from_file(CALIBRATION)
    camera = SimCamera(calibration, rng)
    corridor = vehicle_main.corridor_settings(config)
    corridor_settings = CorridorSettings.from_value(
        corridor, track_width_m=config['cone_settings'].get('track_width_cm', 90)/100, max_range_m=3.)
    estimator = CorridorEstimator(corridor_settings, calibration.homography)
    sides = SideTracker()
    follower = RealStanleyFollower(vehicle_main.follower_config(config, "cones", corridor))
    poses = PoseHistory()
    follower.odometry = poses
    controller = CompetitionController(comp_settings, wheelbase=WHEELBASE,
                                       steering_response=float(config.get("steering_response", 1.)))
    signs = vehicle_main.sign_controller(config, "cones")
    guidance = LocalGuidance()
    resets_seen = 0
    if track.kind == "fork":
        pose = (-WHEELBASE, 0., 0.)
        markers = [(aruco_id, track.direction_marker)] + list(track.markers)
    else:
        start_front = -(track.outer + start_gap)
        pose = (0., start_front - WHEELBASE, math.pi/2)
        markers = [(aruco_id, np.array([.5, start_front + 1.0]))]
    car = SimCar(pose, rng, coast=.75, steer_response=steer_response, model_response=float(
        config.get("steering_response", 1.)), gyro=True, steer_delay=.16)
    all_cones = np.vstack([track.left, track.right])
    seen_track = track
    island_frames = circling_frames = 0
    if track.kind == "roundabout":
        island_cones = track.left[:track.island_count]
        if hide_island:
            seen_track = SimpleNamespace(**{**vars(track), "left": track.left[track.island_count:]})
    pending, observation = [], None
    next_capture, last_capture, scan = 0., None, 0
    rows, hits, last_hit, hit_phases = [], 0, False, []
    sign = None
    maneuver_steer = 0.
    finished_at = None
    comp = None
    messages = []
    min_gap = math.inf
    while car.t < duration:
        car.advance()
        now = car.t
        poses.append(now, *car.odo)
        if now >= next_capture:
            motion = poses.delta(last_capture, now) if last_capture is not None else None
            green, red = camera.observe(car, seen_track)
            if track.kind == "roundabout" and controller.phase == "CIRCULANDO":
                circling_frames += 1
                island_frames += bool(np.any(visible(camera, _local(island_cones, car.front, car.th), near=.2)))
            cone_ground = (tuple(map(tuple, green)), tuple(map(tuple, red)))
            green_left, info, flipped = sides.update(green, red, estimator, True)
            if flipped:
                handle_side_flip(estimator, info, None)
            left, right = (green, red) if green_left else (red, green)
            keep, resets = guidance.read()
            if resets != resets_seen:
                resets_seen = resets
                estimator.reset()
                sides = SideTracker()
            if keep:
                left, right, _ = select_branch(left, right, keep, estimator.nominal_width)
            estimate = estimator.step(now, left, right, motion, pose_frame=True)
            last_capture = now
            scan += 1
            found = observe_markers(camera, car, markers, rng)
            one_border = estimate.valid and estimate.reference_state in ('SO_EXTERNA', 'SO_INTERNA', 'UMA_BORDA_RETA')
            fields = dict(speed_factor=estimate.speed_factor if estimate.valid else 1.,
                          one_border_curve=estimate.valid and estimate.state in ('SO_EXTERNA', 'SO_INTERNA'),
                          path_dkappa=float(estimate.state_vector[3]) if estimate.valid else math.nan,
                          speed_limit=corridor_settings.one_border_speed if one_border else math.inf)
            if not estimate.valid and estimate.uncertain_errors is not None:
                fields['path_dkappa'] = float(estimate.state_vector[3])
            observation_now = ConeObservation(
                now, errors=estimate.errors, reason=estimate.reason,
                corridor_width_m=estimate.width_m if estimate.valid else math.nan,
                lateral_sigma_m=float(estimate.sigma[0]) if estimate.valid else math.nan,
                markers=found, marker_timestamp=now, marker_scan=scan,
                strips=observe_strips(camera, car, track, rng), branch_keep=keep, cone_ground=cone_ground,
                **fields, **corridor_fields(estimate))
            pending.append((now + rng.uniform(*latency), observation_now))
            next_capture = now + rng.normal(1./fps, .006)
        samples = []
        while pending and pending[0][0] <= now:
            observation = pending.pop(0)[1]
            if observation.markers:
                samples.append(observation)
        # Ultrassom: o obstaculo da largada fica a 25 cm ate ser retirado.
        distance, valid = (.25, True) if now < start_remove_s else (4., False)
        pose_now = tuple(car.odo)
        if signs is not None:
            sign = signs.update(observation, now, pose_now, poses.pose_at, float(car.v), samples)
            if sign.message:
                messages.append((round(now, 2), sign.message))
        curvature = car.w/car.v if car.v > .15 else math.tan(car.st)/WHEELBASE
        comp = controller.update(now, pose_now, float(car.v), car.dt, distance, valid, observation, samples,
                                 poses.pose_at, sign_state=sign.state if sign is not None else "LIVRE",
                                 curvature=float(np.clip(curvature, -1.5, 1.5)))
        guidance.set(comp.keep, controller.resets)
        if signs is not None:
            signs.armed_ids = set(controller.armed_sign_ids)
        messages.extend((round(now, 2), m) for m in comp.messages)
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
            follower.external_speed_limit = min(sign.speed_limit if sign is not None else math.inf, comp.speed_limit)
            sign_hold = sign is not None and sign.state == "PARADO"
            coast = sign is not None and sign.state == "APROXIMANDO" and car.v > sign.speed_limit + .06
            follower.apply(car, observation, now, sign_hold=sign_hold, coast=coast)
            maneuver_steer = float(follower.controller.steer)
        gap, _ = body_clearance(car.X, car.Y, car.th, all_cones)
        min_gap = min(min_gap, gap)
        hit = gap < 0
        if hit and not last_hit:
            hit_phases.append((controller.phase, round(car.X, 2), round(car.Y, 2), round(math.degrees(car.th) % 360)))
        hits += hit and not last_hit
        last_hit = hit
        rows.append((now, car.X, car.Y, car.front[0], car.front[1], car.v_true, car.st, len(controller.phase)))
        if comp.finished and finished_at is None:
            finished_at = now
            break
    data = np.asarray(rows, float)
    result = dict(prova=prova, aruco=aruco_id, seed=seed, finished=finished_at is not None,
                  time_s=(finished_at or car.t) - start_remove_s, hits=hits, min_gap_m=float(min_gap),
                  phase=controller.phase, decision=controller.decision, strips=controller.counter.count,
                  trigger=controller.exit_trigger, messages=messages, hit_phases=hit_phases,
                  island_seen=(island_frames/circling_frames if circling_frames else math.nan))
    if track.kind == "fork":
        result.update(_fork_result(track, car))
    else:
        result.update(_roundabout_result(track, car, data))
    if trace:
        result["trace"] = data
    return result


def _fork_result(track, car):
    """Ramo em que o carro terminou e se ficou dentro da area de parada (carroceria inteira)."""
    best, inside = None, False
    for name, branch in track.branches.items():
        d = np.hypot(*(branch.center - car.front).T)
        index = int(np.argmin(d))
        if d[index] > track.width/2:
            continue
        best = name
        heading = branch.heading[index]
        normal = np.array([-math.sin(heading), math.cos(heading)])
        lateral = float(np.dot(car.front - branch.center[index], normal))
        front_s = branch.s[index]
        rear_s = front_s - (WHEELBASE + .12)
        start, end = branch.stop_area
        inside = start <= rear_s and front_s + .07 <= end + .02 and abs(lateral) + .13 <= track.width/2
    return dict(branch=best, inside_area=inside)


def _roundabout_result(track, car, data):
    """Saida usada (pelo ultimo ponto fora do anel) e o tempo ao cruzar a boca dela."""
    radius = np.hypot(data[:, 3], data[:, 4])
    outside = np.flatnonzero((radius > track.outer + .35) & (data[:, 0] > 2.))
    if not len(outside):
        return dict(exit=None, exit_time_s=math.nan)
    angle = math.degrees(math.atan2(data[outside[-1], 4], data[outside[-1], 3])) % 360.
    exit_number = min(ACCESS_ANGLES, key=lambda k: abs((angle - ACCESS_ANGLES[k] + 180.) % 360. - 180.))
    crossing = outside[0]
    return dict(exit=exit_number, exit_time_s=float(data[crossing, 0]))


########################################
# Otimizador da prova 2 (medidas da pista de verdade)
########################################
def _trial(job):
    """Uma tentativa da prova 2: (certa, toques, folga minima m, tempo ate a saida s)."""
    settings, changes, geometry, aruco_id, seed = job
    track = roundabout_track(width=geometry["width"], island=geometry["island"], spacing=geometry["spacing"],
                             rng=np.random.default_rng(100 + seed))
    result = run(2, track, aruco_id, settings, changes, seed=seed, start_gap=geometry["gap"],
                 hide_island=geometry.get("hide_island", False))
    right = bool(result["finished"] and result["exit"] == aruco_id)
    elapsed = result["exit_time_s"] - 1.0 if math.isfinite(result["exit_time_s"]) else 99.
    return right, int(result["hits"]), float(result["min_gap_m"]), float(elapsed)


def _evaluate(candidates, base, changes, geometry, exits, seeds, workers):
    from concurrent.futures import ProcessPoolExecutor

    jobs = [({**base, **candidate}, changes, geometry, exit_id, seed)
            for candidate in candidates for exit_id in exits for seed in range(seeds)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_trial, jobs, chunksize=1))
    per = len(exits)*seeds
    rows = []
    for index, candidate in enumerate(candidates):
        chunk = results[index*per:(index + 1)*per]
        rows.append(dict(candidate=candidate, right=sum(r[0] for r in chunk), total=per,
                         hits=sum(r[1] for r in chunk), gap=min(r[2] for r in chunk),
                         time=float(np.mean([r[3] for r in chunk]))))
    # Mais saidas certas, menos toques, mais folga dos cones (arredondada) e so entao o tempo.
    rows.sort(key=lambda r: (-r["right"], r["hits"], -round(r["gap"], 2), r["time"]))
    return rows


def _describe(row):
    values = " ".join(f"{k}={v:g}" for k, v in row["candidate"].items())
    return (f"{values:<55} {row['right']}/{row['total']} certas, {row['hits']} toques,"
            f" folga min {100*row['gap']:.0f} cm, {row['time']:.1f} s")


def optimize(base, changes, geometry, seeds=2, workers=None, log=print):
    """Escolhe a entrada (reta e quanto virar) e a antecipacao da saida para a pista
    medida: 1) entrada, com as saidas 1 e 3; 2) antecipacao, com as 4 saidas.
    Devolve o dicionario recomendado (chaves do CompetitionSettings)."""
    auto = max(0., geometry["gap"] - .15)
    straights = sorted({round(max(0., auto + d), 2) for d in (-.1, -.05, 0., .05, .1)})
    turns = sorted({50., 60., 70., float(base.get("entry_turn_deg", 60.))})
    entries = [dict(entry_straight_m=a, entry_turn_deg=b) for a in straights for b in turns]
    log(f"Etapa 1/2: entrada ({len(entries)} combinacoes x saidas 1 e 3 x {seeds} sementes)")
    rows = _evaluate(entries, base, changes, geometry, (1, 3), seeds, workers)
    for row in rows[:5]:
        log("  " + _describe(row))
    entry = rows[0]["candidate"]
    leads = sorted({0., .05, .1, .15, .2, .3, float(base.get("exit_lead_m", .1))})
    exits = [dict(entry, exit_lead_m=lead) for lead in leads]
    log(f"Etapa 2/2: antecipacao da saida ({len(exits)} valores x saidas 1 a 4 x {seeds} sementes)")
    rows = _evaluate(exits, base, changes, geometry, (1, 2, 3, 4), seeds, workers)
    for row in rows[:5]:
        log("  " + _describe(row))
    best = rows[0]
    log(f"RECOMENDADO {' '.join(f'{k}={v:g}' for k, v in best['candidate'].items())}"
        f" | {best['right']}/{best['total']} certas, {best['hits']} toques, folga min {100*best['gap']:.0f} cm")
    return best["candidate"], best


def plot(track, results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 8))
    axis.plot(track.left[:, 0], track.left[:, 1], "g^", ms=4)
    axis.plot(track.right[:, 0], track.right[:, 1], "r^", ms=4)
    if track.kind == "roundabout":
        for _, a, b in track.strips:
            axis.plot([a[0], b[0]], [a[1], b[1]], color="gold", lw=4)
    for result in results:
        data = result["trace"]
        axis.plot(data[:, 3], data[:, 4], lw=1.2,
                  label=f"ID {result['aruco']} s{result['seed']}: {result.get('exit') or result.get('branch')}")
    axis.set_aspect("equal")
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=120)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prova", type=int, choices=(1, 2), required=True)
    parser.add_argument("--sementes", type=int, default=5)
    parser.add_argument("--saida", type=int, nargs="*", help="Prova 2: saidas a testar (padrao 1 2 3 4)")
    parser.add_argument("--largura", type=float, default=.9, help="Largura da pista (m)")
    parser.add_argument("--raio-ilha", type=float, default=.85, help="Prova 2: raio da ilha (m)")
    parser.add_argument("--espacamento", type=float, default=.42, help="Distancia entre cones (m)")
    parser.add_argument("--largada-borda", type=float, default=.25,
                        help="Prova 2: da frente do carro na largada ate a borda da rotatoria (m)")
    parser.add_argument("--speed", type=float, default=1.2, help="velocity_reference (m/s)")
    parser.add_argument("--set", action="append", default=[], metavar="CHAVE=VALOR",
                        help="Ajuste de CompetitionSettings (ex.: exit_lead_m=0.4)")
    parser.add_argument("--config", action="append", default=[], metavar="CHAVE=VALOR",
                        help="Ajuste do main.parameters (ex.: stanley_gain=2.0)")
    parser.add_argument("--sem-ilha", action="store_true",
                        help="Prova 2: a camera nunca ve a ilha (so a borda de fora e os acessos)")
    parser.add_argument("--otimizar", action="store_true",
                        help="Prova 2: procura a entrada e a antecipacao da saida para esta pista")
    parser.add_argument("--plot", help="Figura com as trajetorias (PNG)")
    parser.add_argument("--verbose", action="store_true", help="Mensagens da prova de cada tentativa")
    args = parser.parse_args(argv)
    settings = dict(item.split("=", 1) for item in args.set)
    settings = {key: parse_value(value) for key, value in settings.items()}
    changes = {key: parse_value(value) for key, value in (item.split("=", 1) for item in args.config)}
    changes.setdefault("velocity_reference", args.speed)
    if args.otimizar:
        if args.prova != 2:
            parser.error("--otimizar e so para a prova 2")
        geometry = dict(width=args.largura, island=args.raio_ilha, spacing=args.espacamento,
                        gap=args.largada_borda, hide_island=args.sem_ilha)
        _, best = optimize(settings, changes, geometry, seeds=max(1, min(args.sementes, 3)))
        return 0 if best["right"] == best["total"] else 1
    results = []
    ids = (1, 2) if args.prova == 1 else tuple(args.saida or (1, 2, 3, 4))
    for aruco_id in ids:
        for seed in range(args.sementes):
            rng = np.random.default_rng(100 + seed)
            track = (fork_track(width=args.largura, spacing=args.espacamento, rng=rng) if args.prova == 1
                     else roundabout_track(width=args.largura, island=args.raio_ilha, spacing=args.espacamento,
                                           rng=rng))
            result = run(args.prova, track, aruco_id, settings, changes, seed=seed, trace=bool(args.plot),
                         start_gap=args.largada_borda, hide_island=args.sem_ilha)
            results.append(result)
            if args.prova == 1:
                expected = {1: "esquerda", 2: "direita"}[aruco_id]
                ok = result["finished"] and result["branch"] == expected and result["inside_area"]
                print(f"ID {aruco_id} semente {seed}: {'OK ' if ok else 'FALHA'} ramo={result['branch']}"
                      f" na area={result['inside_area']} tempo={result['time_s']:.1f}s toques={result['hits']}"
                      f" folga min={100*result['min_gap_m']:.0f}cm fase={result['phase']}")
            else:
                ok = result["finished"] and result["exit"] == aruco_id
                print(f"saida {aruco_id} semente {seed}: {'OK ' if ok else 'FALHA'} saiu por={result['exit']}"
                      f" tempo={result['exit_time_s'] - 1.0:.1f}s toques={result['hits']}"
                      f" folga min={100*result['min_gap_m']:.0f}cm faixas={result['strips']}"
                      f" gatilho='{result['trigger']}' fase={result['phase']}"
                      f" ilha vista={100*result['island_seen']:.0f}%"
                      + (f" toques em {result['hit_phases']}" if result['hit_phases'] else ""))
            if args.verbose or not ok:
                for when, message in result["messages"]:
                    print(f"    {when:6.2f}s {message}")
            result["ok"] = ok
    total = sum(r["ok"] for r in results)
    print(f"\n{total}/{len(results)} tentativas corretas; toques no total: {sum(r['hits'] for r in results)}")
    if args.plot:
        plot(track, [r for r in results if "trace" in r], args.plot)
        print(f"Figura: {args.plot}")
    return 0 if total == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
