# -*- coding: utf-8 -*-
# Disciplina: Fundamentos de Veiculos Autonomos - 2026/2
# Parte 3: navegacao visual entre cones com parada no ArUco de chegada.
#
# O controlador so usa a imagem da camera do carro (fva_car/cone_vision.py):
# cones vermelhos/verdes por HSV -> projecao no chao -> mapa de cones ->
# corredor central -> Stanley + PI de velocidade. No fim do percurso le o
# ArUco (DICT_5X5_100, IDs 0-24), para a ~1,2 m da placa e emite o beep.
# A posicao verdadeira dos cones e lida da cena SOMENTE para avaliar (erro em
# relacao ao centro verdadeiro, folga ate os cones, precisao do mapa).
#
# A cena simulador_cones.ttt nao tem ArUco: este script cria a placa (plano
# texturizado) no ponto de chegada e a remove no final. A cena nunca e salva;
# a pose original do carro e restaurada.
#
# Uso (CoppeliaSim aberto com simulador_cones.ttt e simulacao parada, na raiz):
#   venv/bin/python simulador/navegacao_visual.py --vref 1.5 --aruco-id 7
# Saida: <saida>/<data>/{car.csv,mapa.csv,resumo.json} e quadros da camera.
########################################
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fva_car import Car  # noqa: E402
from fva_car.cone_vision import CONE_RADIUS, VisionConeNavigator  # noqa: E402
from fva_car.cones import ConeCenterPath, scene_cones  # noqa: E402
from controle_lateral import place_car  # noqa: E402
from main import parameters as MAIN_PARAMETERS  # noqa: E402

START_POSE = (2.0, -8.43, 0.)          # x, y, yaw [graus]: largada da Fig. 2
FINISH = (23.53, -0.64)                # fim do corredor (Chegada), sentido -y
MARKER_XY = (23.53, -2.6)              # placa ~2 m depois do ultimo par de cones
MARKER_HEIGHT = .30                    # m: centro do marcador acima do chao
# Retangulo do carro no referencial dele (frente = eixo Z local), em metros.
CAR_FRONT, CAR_REAR, CAR_HALF_WIDTH = .235, -.224, .1735
TILT_LIMIT = math.radians(45.)
SNAPSHOT_TIMES = (1., 20., 40.)        # s: quadros da camera salvos para o relatorio


########################################
# placa ArUco (plano texturizado), criada so durante o ensaio
def create_aruco(sim, marker_id, marker_m=.3, xy=MARKER_XY, height=MARKER_HEIGHT):
    pixels, border = 280, 56  # borda branca de 1 celula (7 celulas no marcador)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
    marker = cv2.aruco.generateImageMarker(dictionary, int(marker_id), pixels)
    image = cv2.copyMakeBorder(marker, border, border, border, border,
                               cv2.BORDER_CONSTANT, value=255)
    path = Path(tempfile.mkdtemp(prefix='aruco_')) / f'aruco_{marker_id}.png'
    cv2.imwrite(str(path), image)
    side = marker_m*image.shape[0]/pixels
    handle, _, _ = sim.createTexture(str(path), 0, [side, side])
    sim.setObjectAlias(handle, f'ArUco_{marker_id}')
    sim.setObjectInt32Param(handle, sim.shapeintparam_static, 1)
    sim.setObjectInt32Param(handle, sim.shapeintparam_respondable, 0)
    # Normal do plano (+Z local) apontando para +y: de frente para o carro que chega.
    sim.setObjectOrientation(handle, -1, [-math.pi/2, 0., 0.])
    sim.setObjectPosition(handle, -1, [xy[0], xy[1], height])
    return handle


########################################
# avaliacao com a verdade da cena
def clearance(xy, heading, cones):
    """Menor folga [m] entre o retangulo do carro e a borda dos cones."""
    forward = np.array([math.cos(heading), math.sin(heading)])
    left = np.array([-forward[1], forward[0]])
    relative = cones - xy
    along, side = relative @ forward, relative @ left
    center, half = (CAR_FRONT + CAR_REAR)/2, (CAR_FRONT - CAR_REAR)/2
    dx = np.maximum(np.abs(along - center) - half, 0.)
    dy = np.maximum(np.abs(side) - CAR_HALF_WIDTH, 0.)
    return float(np.min(np.hypot(dx, dy))) - CONE_RADIUS


def map_quality(navigator, red, green, trajectory, near=4.):
    """Precisao/revocacao do mapa de cones e erro de posicao dos acertos."""
    matched, false_positive, errors, seen = 0, 0, [], 0
    rows = []
    for color, truth in (('red', red), ('green', green)):
        estimate = navigator.map.confirmed(color)
        used = set()
        for point in estimate:
            d = np.hypot(*(truth - point).T)
            i = int(np.argmin(d))
            ok = d[i] <= .5 and i not in used
            if ok:
                used.add(i)
                matched += 1
                errors.append(float(d[i]))
            else:
                false_positive += 1
            rows.append((color, *point, float(d[i]), int(ok)))
        # Cones que passaram a menos de `near` metros do carro: deveriam estar no mapa.
        close = [i for i, c in enumerate(truth)
                 if np.min(np.hypot(*(trajectory - c).T)) <= near]
        seen += len(close)
        navigator_recall = sum(i in used for i in close)
        rows.append((color + '_revocados', navigator_recall, len(close), math.nan, -1))
    total = matched + false_positive
    recalled = sum(r[1] for r in rows if r[0].endswith('_revocados'))
    return dict(cones_mapeados=total, acertos=matched, falsos_positivos=false_positive,
                precisao=matched/total if total else math.nan,
                revocacao_4m=recalled/seen if seen else math.nan,
                erro_posicao_medio_m=float(np.mean(errors)) if errors else math.nan,
                erro_posicao_max_m=float(np.max(errors)) if errors else math.nan), \
        [r for r in rows if not r[0].endswith('_revocados')]


def summarize(car, navigator, args, cones_true, marker_xy, start_time):
    red, green = cones_true
    all_cones = np.vstack((red, green))
    rows = [s for s in car.traj if 'x_front' in s]
    xy = np.array([(s['x'], s['y']) for s in rows])
    front = np.array([(s['x_front'], s['y_front']) for s in rows])
    heading = np.array([s['heading_rad'] for s in rows])
    t = np.array([s['t'] for s in rows])
    v = np.array([s['v'] for s in rows])
    truth = ConeCenterPath(red, green, front[0], [math.cos(heading[0]), math.sin(heading[0])])
    lateral = []
    for f, h in zip(front, heading):
        e = truth.errors(f, [math.cos(h), math.sin(h)])
        lateral.append(e[0] if e is not None else math.nan)
    for s, e in zip(rows, lateral):
        s['gt_error_m'] = e
    lateral = np.asarray(lateral)
    inside = np.isfinite(lateral)
    gaps = np.array([clearance(p, h, all_cones) for p, h in zip(xy, heading)])
    for s, g in zip(rows, gaps):
        s['clearance_m'] = g
    quality, landmarks = map_quality(navigator, red, green, front)
    finish_distance = np.hypot(*(front - np.asarray(FINISH)).T)
    reached = np.flatnonzero(finish_distance <= .5)
    stop_gap = math.nan
    if navigator.state == 'PARADO':
        stop_gap = float(np.hypot(*(front[-1] - np.asarray(marker_xy))))
    confirmed = [s['t'] for s in rows if 1 <= s['state'] <= 3]
    summary = dict(
        vref=args.vref, aruco_id_real=args.aruco_id, aruco_id_lido=navigator.aruco.confirmed_id,
        aruco_correto=navigator.aruco.confirmed_id == args.aruco_id,
        estado_final=navigator.state, falha=navigator.failure,
        parou_e_bipou=navigator.beep_time is not None,
        t_identificacao_s=confirmed[0] if confirmed else math.nan,
        distancia_identificacao_m=float(np.hypot(*(front[t == confirmed[0]][0]
                                                   - np.asarray(marker_xy))))
        if confirmed else math.nan,
        t_chegada_s=float(t[reached[0]]) if len(reached) else math.nan,
        t_parada_s=navigator.stop_time if navigator.stop_time is not None else math.nan,
        distancia_parada_placa_m=stop_gap,
        velocidade_media_m_s=float(np.mean(v[:reached[0]])) if len(reached) else math.nan,
        velocidade_max_m_s=float(np.max(v)),
        erro_lateral_rms_m=float(np.sqrt(np.mean(lateral[inside]**2))) if inside.any() else math.nan,
        erro_lateral_max_m=float(np.max(np.abs(lateral[inside]))) if inside.any() else math.nan,
        folga_minima_m=float(np.min(gaps)), cones_tocados=int(np.sum(gaps <= 0.) > 0),
        amostras_com_corredor=float(np.mean([s['line_valid'] for s in rows])),
        tempo_parede_s=float(rows[-1]['wall_time_s']) if rows else math.nan,
        **quality)
    return summary, landmarks


def run(args):
    config = dict(MAIN_PARAMETERS, ts=args.ts, save=True, logfile=args.saida,
                  beep=not args.sem_beep, real_time=False, port=args.port,
                  explicit_vision=True, velocity_reference=args.vref)
    car = Car(config)
    sim = car.sim
    original = place_car(sim, car.robot, args.pose)
    marker = create_aruco(sim, args.aruco_id, args.marcador)
    cones_true = scene_cones(sim)
    navigator = VisionConeNavigator(car, vref=args.vref, marker_m=args.marcador,
                                    stop_distance=args.parada, gain=args.ganho)
    summary = None
    try:
        car.start_mission()
        snapshots = list(SNAPSHOT_TIMES)
        tilt_failure = False
        while car.t < args.ts:
            if not car.step():
                break
            running = navigator(car)
            if snapshots and car.t >= snapshots[0] and navigator.image is not None:
                cv2.imwrite(str(Path(car.logfile, f'camera_{snapshots.pop(0):.0f}s.png')),
                            cv2.cvtColor(navigator.image, cv2.COLOR_RGB2BGR))
            matrix = np.asarray(sim.getObjectMatrix(car.robot, -1)).reshape(3, 4)
            if math.acos(float(np.clip(matrix[2, 0], -1, 1))) > TILT_LIMIT:
                tilt_failure = True
                navigator.failure = 'capotou'
                break
            if navigator.state in ('APROXIMANDO', 'FREANDO') and navigator.image is not None \
                    and not Path(car.logfile, 'camera_aruco.png').exists() \
                    and navigator.aruco.last is not None:
                image = cv2.cvtColor(navigator.image, cv2.COLOR_RGB2BGR)
                quad = navigator.aruco.last[2].astype(np.int32)
                cv2.polylines(image, [quad], True, (0, 255, 0), 2)
                text = f'ID {navigator.aruco.last[0]}  d={navigator.aruco.last[1]:.2f} m'
                width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .6, 2)[0][0]
                corner = (int(min(quad[:, 0].min(), image.shape[1] - width - 4)),
                          int(max(quad[:, 1].min() - 8, 20)))
                cv2.putText(image, text, corner, cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
                cv2.imwrite(str(Path(car.logfile, 'camera_aruco.png')), image)
            if not running:
                break
        if navigator.state not in ('PARADO',) and navigator.failure is None and not tilt_failure:
            navigator.failure = 'tempo esgotado'
        summary, landmarks = summarize(car, navigator, args, cones_true,
                                       sim.getObjectPosition(marker, -1)[:2], car.t)
        car.save()
        np.savetxt(Path(car.logfile, 'mapa.csv'),
                   np.array([(0 if c == 'red' else 1, x, y, d, ok)
                             for c, x, y, d, ok in landmarks], float),
                   delimiter=',', header='cor_verde,x,y,erro_m,acerto', comments='')
        np.savez(Path(car.logfile, 'cones_cena.npz'), red=cones_true[0], green=cones_true[1])
        np.save(Path(car.logfile, 'reconstrucoes.npy'),
                np.array(navigator.rebuilds, dtype=object), allow_pickle=True)
        Path(car.logfile, 'resumo.json').write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    finally:
        car.close()
        sim.setObjectMatrix(car.robot, original, -1)
        sim.removeObjects([marker])
    return car.logfile, summary


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vref', type=float, default=1.5, help='velocidade nominal [m/s]')
    p.add_argument('--aruco-id', type=int, default=7, choices=range(25), metavar='0..24')
    p.add_argument('--marcador', type=float, default=.3, help='lado do marcador [m]')
    p.add_argument('--parada', type=float, default=1.2, help='distancia de parada [m]')
    p.add_argument('--ganho', type=float, default=1.5, help='Stanley: k [1/s]')
    p.add_argument('--pose', type=float, nargs=3, default=START_POSE, metavar=('X', 'Y', 'YAW'))
    p.add_argument('--ts', type=float, default=150., help='duracao maxima [s]')
    p.add_argument('--saida', default='logs/navegacao_visual/')
    p.add_argument('--port', type=int, default=23000)
    p.add_argument('--sem-beep', action='store_true')
    return p.parse_args(argv)


if __name__ == '__main__':
    run(parse())
