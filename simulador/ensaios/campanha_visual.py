# -*- coding: utf-8 -*-
"""Campanha de ensaios da Parte 3 (navegacao visual) no CoppeliaSim.

Grupos:
  velocidade  percurso completo, largada -> ArUco, em 1,0 / 1,5 / 2,0 / 2,5 m/s,
              cada um com um ID diferente da Fig. 3 (sorteados uma vez, fixos);
  ids         os 25 IDs (0-24) lidos com o carro parado a 1,5 / 3 / 4,5 m da
              placa (teste da leitura isolado do controle).
Cada ensaio de percurso grava <saida>/<id>/<data>/{car.csv,mapa.csv,resumo.json}.

Uso (na raiz; CoppeliaSim aberto com simulador_cones.ttt, simulacao parada):
  venv/bin/python simulador/ensaios/campanha_visual.py --grupo velocidade
  venv/bin/python simulador/ensaios/campanha_visual.py --grupo ids
Ensaios ja concluidos (com resumo.json) sao pulados; use --refazer para repetir.
"""
import argparse
import csv
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from navegacao_visual import MARKER_XY, create_aruco, parse, place_car, run  # noqa: E402

SAIDA = Path('simulador/ensaios/dados/visual_20261203')
# IDs sorteados uma vez (random.Random(3).sample(range(25), 4)) e fixados.
VELOCIDADES = {1.0: 7, 1.5: 19, 2.0: 4, 2.5: 22}
DISTANCIAS_IDS = (1.5, 3.0, 4.5)  # m entre a camera e a placa


def velocidade(a):
    for v, marker in VELOCIDADES.items():
        name = f'percurso_{v}'
        folder = a.saida / name
        if not a.refazer and list(folder.glob('*/resumo.json')):
            print(f'{name}: ja concluido', flush=True)
            continue
        print(f'== {name} (ID {marker})', flush=True)
        run(parse(['--vref', str(v), '--aruco-id', str(marker), '--saida', str(folder) + '/',
                   '--port', str(a.port), '--sem-beep']))


def ids(a):
    """Le cada ID com o carro parado de frente para a placa."""
    from coppeliasim_zmqremoteapi_client import RemoteAPIClient
    import cv2
    from fva_car.cone_vision import ArucoReader

    out = a.saida / 'ids.csv'
    if out.exists() and not a.refazer:
        print('ids: ja concluido', flush=True)
        return
    a.saida.mkdir(parents=True, exist_ok=True)
    client = RemoteAPIClient(port=a.port)
    sim = client.getObject('sim')
    car = sim.getObject('/Car')
    cam = sim.getObject('/Car/Vision_sensor')

    def stop():
        sim.stopSimulation()
        while sim.getSimulationState() != sim.simulation_stopped:
            time.sleep(.01)

    stop()
    original, handling = sim.getObjectMatrix(car, -1), sim.getExplicitHandling(cam)
    angle = sim.getObjectFloatParam(cam, sim.visionfloatparam_perspective_angle)
    client.setStepping(True)
    rows = []
    try:
        for marker_id in range(25):
            marker = create_aruco(sim, marker_id)
            try:
                for distance in DISTANCIAS_IDS:
                    stop()
                    # Camera ~0,2 m a frente da origem do carro; carro de frente (-y).
                    place_car(sim, car, (MARKER_XY[0], MARKER_XY[1] + distance + .2, -90.))
                    sim.setExplicitHandling(cam, 1)
                    sim.startSimulation()
                    client.step()
                    sim.handleVisionSensor(cam)
                    raw, resolution = sim.getVisionSensorImg(cam)
                    image = np.flipud(np.frombuffer(raw, np.uint8).reshape(resolution[1], resolution[0], 3))
                    focal = max(image.shape[:2]) / (2*math.tan(angle/2))
                    reader = ArucoReader(.3, focal, ids=range(100), max_distance=50.)
                    result = reader.read(image)
                    camera = np.asarray(sim.getObjectPosition(cam, -1)[:2])
                    true = float(np.hypot(*(camera - np.asarray(MARKER_XY))))
                    rows.append(dict(id=marker_id, distancia_real_m=round(true, 3),
                                     id_lido=-1 if result is None else result[0],
                                     distancia_estimada_m=math.nan if result is None else round(result[1], 3)))
                    print(rows[-1], flush=True)
                    if marker_id == 0 and distance == DISTANCIAS_IDS[1]:
                        cv2.imwrite(str(a.saida / 'aruco_3m.png'), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            finally:
                stop()
                sim.removeObjects([marker])
    finally:
        stop()
        sim.setObjectMatrix(car, original, -1)
        sim.setExplicitHandling(cam, handling)
        client.setStepping(False)
    with open(out, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--grupo', choices=('velocidade', 'ids', 'todos'), default='todos')
    p.add_argument('--port', type=int, default=23000)
    p.add_argument('--saida', type=Path, default=SAIDA)
    p.add_argument('--refazer', action='store_true')
    a = p.parse_args()
    if a.grupo in ('ids', 'todos'):
        ids(a)
    if a.grupo in ('velocidade', 'todos'):
        velocidade(a)


if __name__ == '__main__':
    main()
