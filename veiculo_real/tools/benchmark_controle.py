#!/usr/bin/env python3
"""Bateria de regressao do controle na pista virtual, com sementes fixas.

Roda as pistas de tools/pista_virtual.py nas condicoes do carro real:
- atraso real da direcao (STEER_DELAY_S);
- imagem com 0,2-0,3 s de atraso a 15 q/s;
- giroscopio, roda fazendo 90% da curva, 2 graus de vies e ruido de camera dos ensaios;
- desaceleracao rolando de 0,9 m/s2 (--coast; medida no carro: 0,9-2).

Cada cenario e uma velocidade de referencia, com e sem rajadas de perda (nenhum
cone por algum tempo). Grava um JSON por versao do codigo e compara com outro:

    python3 tools/benchmark_controle.py                         # logs/benchmark_<versao>.json
    python3 tools/benchmark_controle.py --comparar logs/benchmark_abc.json
    python3 tools/benchmark_controle.py --set speed_policy=antigo --saida /tmp/antigo.json

Criterios da comparacao (por cenario):
- voltas nao diminuem;
- toques da carroceria nao aumentam;
- pedaladas <= antes + 2;
- erro RMS <= antes + 1 cm.
A velocidade media e so informada. Sai com codigo 1 se algum criterio piorar.
"""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')  # um processo por nucleo
ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT/'tools')):
    if path not in sys.path:
        sys.path.insert(0, path)

import numpy as np  # noqa: E402

import pista_virtual as pv  # noqa: E402

TRACKS = ('oval', 's', 'chicane', 'retas', 'fechada')
SPEEDS = (1.5, 2.0, 3.0)
BLACKOUT = (3., .3)   # 0,3 s sem cones a cada 3 s
CAMERA = dict(pixel_sigma=3., pitch_sigma=6.)


def parse_value(text):
    try:
        return json.loads(text)
    except ValueError:
        return text


def run_one(job):
    """Uma volta: (cenario, pista, semente, ajustes, blackout) -> metricas."""
    scenario, name, seed, changes, blackout, coast = job
    speed = scenario[0]
    config = pv.base_config({'steering_law': 'stanley', 'sim_gyro': True, 'velocity_reference': speed, **changes})
    track = pv.build_track(pv.TRACKS[name], 1.3, None, 1., rng=np.random.default_rng(100 + seed))
    result = pv.run(track, config, seed=seed, fps=15, latency=(.2, .3), steer_response=.9, steer_bias_deg=2.,
                    camera_kwargs=dict(CAMERA, blackout=blackout), coast=coast)
    return {'cenario': f'{speed:g} m/s' + (' rajadas' if blackout else ''), 'pista': name, 'semente': seed,
            'volta': bool(result['finished']), 'rms_m': float(result['rms_m']),
            'toques': int(result['body_hits']), 'pedaladas': int(result['steer_reversals']),
            'v_media': float(result['mean_speed']), 'tempo_s': float(result['time_s']),
            'paradas': int(result['stops'])}


def summarize(rows):
    out = {}
    for name in dict.fromkeys(row['cenario'] for row in rows):
        group = [row for row in rows if row['cenario'] == name]
        out[name] = {'voltas': sum(row['volta'] for row in group), 'corridas': len(group),
                     'rms_cm': round(100*float(np.mean([row['rms_m'] for row in group])), 2),
                     'toques': sum(row['toques'] for row in group),
                     'pedaladas': sum(row['pedaladas'] for row in group),
                     'v_media': round(float(np.mean([row['v_media'] for row in group])), 3),
                     'paradas': sum(row['paradas'] for row in group)}
    return out


def compare(now, before):
    """Lista de pioras (vazia: aprovado)."""
    problems = []
    for name, current in now.items():
        old = before.get(name)
        if old is None:
            continue
        if current['voltas'] < old['voltas']:
            problems.append(f"{name}: voltas {old['voltas']} -> {current['voltas']}")
        if current['toques'] > old['toques']:
            problems.append(f"{name}: toques {old['toques']} -> {current['toques']}")
        if current['pedaladas'] > old['pedaladas'] + 2:
            problems.append(f"{name}: pedaladas {old['pedaladas']} -> {current['pedaladas']}")
        if current['rms_cm'] > old['rms_cm'] + 1.:
            problems.append(f"{name}: RMS {old['rms_cm']} -> {current['rms_cm']} cm")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sementes', type=int, default=4)
    parser.add_argument('--velocidades', type=float, nargs='+', default=list(SPEEDS))
    parser.add_argument('--pistas', nargs='+', default=list(TRACKS), choices=list(pv.TRACKS))
    parser.add_argument('--sem-rajadas', action='store_true', help='so os cenarios sem perda em rajada')
    parser.add_argument('--set', action='append', default=[], metavar='AJUSTE=VALOR')
    parser.add_argument('--saida', type=Path, help='JSON de saida (padrao logs/benchmark_<versao>.json)')
    parser.add_argument('--comparar', type=Path, help='JSON de uma rodada anterior')
    parser.add_argument('--coast', type=float, default=.9,
                        help='desaceleracao do carro simulado rolando, m/s2 (carro de 26/11: 0,9-2)')
    parser.add_argument('--processos', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args(argv)
    changes = {}
    for item in args.set:
        key, _, value = item.partition('=')
        changes[key] = parse_value(value)
    blackouts = [None] if args.sem_rajadas else [None, BLACKOUT]
    jobs = [((speed,), name, seed, changes, blackout, args.coast)
            for speed, blackout in itertools.product(args.velocidades, blackouts)
            for name in args.pistas for seed in range(args.sementes)]
    from multiprocessing import Pool
    with Pool(args.processos) as pool:
        rows = pool.map(run_one, jobs)
    summary = summarize(rows)
    from fva_car.version import code_version
    version = code_version()
    for name, values in summary.items():
        print(f"{name:18s} voltas {values['voltas']}/{values['corridas']} | RMS {values['rms_cm']:5.2f} cm"
              f" | toques {values['toques']} | pedaladas {values['pedaladas']:3d}"
              f" | v media {values['v_media']:.2f} m/s | paradas {values['paradas']}", flush=True)
    output = args.saida or ROOT/'logs'/f'benchmark_{version}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({'versao': version, 'ajustes': changes, 'resumo': summary, 'corridas': rows},
                                 indent=1), encoding='utf-8')
    print(f'Gravado em {output}')
    if args.comparar:
        before = json.loads(args.comparar.read_text(encoding='utf-8'))['resumo']
        for name, values in summary.items():
            if name in before:
                ratio = values['v_media']/max(before[name]['v_media'], 1e-9)
                print(f"{name:18s} velocidade media x{ratio:.2f}")
        problems = compare(summary, before)
        if problems:
            print('PIOROU:\n  ' + '\n  '.join(problems))
            return 1
        print('Nenhum criterio piorou.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
