#!/usr/bin/env python3
"""Relatorio de cada volta gravada: o que segurou o carro e o que deu errado.

    python3 tools/relatorio_volta.py ~/fva_experimentos/archive_0112/2026*
    python3 tools/relatorio_volta.py logs/2026* --json relatorio.json

Por volta, do car.csv (+ cones_summary.json e cones_debug.jsonl):
- velocidade media e fracao do tempo ativo na referencia pedida;
- o que limitou a vref (speed_limit_code; logs antigos: reconstruido pelas colunas);
- perdas de cones: quantas, duracao, e se o controle DESLIGOU com o carro andando;
- engasgo: segundos com o acelerador e a velocidade oscilando juntos (> 0,25);
- pedaladas: o esterco indo e voltando (mais de 8 graus em 0,5 s);
- ArUco: buscas, quadros com placa e confirmacoes;
- idade da imagem ao chegar ao controle, por etapa (camera/USB, deteccao,
  geometria, fila entre processos, espera ate o controle usar);
- laco de controle: periodo mediano e p99 (com 2 auxiliares da visao o
  controle fica num nucleo so: confira que nao atrasou).
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT/'tools')):
    if path not in sys.path:
        sys.path.insert(0, path)

from fva_car.corridor import STATES  # noqa: E402
from fva_car.lateral import SPEED_REASONS  # noqa: E402


def load_csv(path):
    """car.csv -> dict de colunas (numpy); a gravacao usa np.savetxt com cabecalho."""
    with open(path, encoding='utf-8') as handle:
        header = handle.readline().strip().split(',')
    data = np.genfromtxt(path, delimiter=',', skip_header=1)
    data = data.reshape(-1, len(header)) if data.size else np.empty((0, len(header)))
    return {name: data[:, index] for index, name in enumerate(header)}


def column(data, name):
    return data.get(name, np.full(len(data['t']), np.nan))


def legacy_reason(row, reference):
    """Motivo do limite em logs sem speed_limit_code (antes de 01/12)."""
    vref, state = row['vref'], row['state']
    if row['hold'] < .99:
        return 'perda'
    if row['aruco'] == 1:
        return 'externo'
    if abs(vref - .35) < .015:
        return 'teto_visao'
    if abs(vref - .9) < .015 and state in ('SO_EXTERNA', 'SO_INTERNA', 'UMA_BORDA_RETA'):
        return 'teto_visao'
    if row['factor'] < .99 and state not in ('AMBAS', 'LINHA'):
        return 'fator_estado'
    if min(row['curve'], row['preview']) <= vref + .02:
        return 'curva' if row['curve'] <= row['preview'] else 'previa'
    if vref >= reference - .02:
        return 'referencia'
    return 'rampa'


def steer_reversals(t, steer, threshold=math.radians(8.), window=.5):
    """Trocas de sentido do esterco com amplitude > threshold em < window s."""
    count, last_peak, last_sign = 0, None, 0
    for k in range(1, len(steer) - 1):
        if not (np.isfinite(steer[k-1]) and np.isfinite(steer[k]) and np.isfinite(steer[k+1])):
            continue
        rising, falling = steer[k] > steer[k-1] and steer[k] >= steer[k+1], steer[k] < steer[k-1] and steer[k] <= steer[k+1]
        if not (rising or falling):
            continue
        sign = 1 if rising else -1
        if last_peak is not None and sign != last_sign and abs(steer[k] - last_peak[1]) > threshold \
                and t[k] - last_peak[0] < window:
            count += 1
        last_peak, last_sign = (t[k], steer[k]), sign
    return count


def episodes(mask, t):
    """[(inicio, fim)] dos trechos com mask verdadeiro."""
    out, start = [], None
    for k, value in enumerate(mask):
        if value and start is None:
            start = k
        elif not value and start is not None:
            out.append((start, k - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return [(t[a], t[b], a, b) for a, b in out]


def report(folder):
    folder = Path(folder)
    data = load_csv(folder/'car.csv')
    t = data['t'] - data['t'][0]
    dt = np.clip(np.diff(t, append=t[-1]), 0, .1)
    summary = {}
    if (folder/'cones_summary.json').exists():
        summary = json.loads((folder/'cones_summary.json').read_text(encoding='utf-8'))
    reference = float((summary.get('options') or {}).get('velocity_reference', np.nanmax(column(data, 'vref'))))
    active = (column(data, 'lateral_active') == 1) & (column(data, 'obstacle_stop') != 1)
    v, vref, u = column(data, 'v'), column(data, 'vref'), column(data, 'u')
    result = {'volta': folder.name, 'versao': summary.get('code_version'),
              'duracao_s': round(float(t[-1]), 1), 'tempo_ativo_s': round(float(np.sum(dt[active])), 1),
              'v_media_ativa': round(float(np.nanmean(v[active])), 2) if np.any(active) else None,
              'v_max': round(float(np.nanmax(v)), 2), 'vref_pedida': reference,
              'na_referencia': round(float(np.sum(dt[active & (vref >= min(reference, 2.8) - .02)])
                                     / max(np.sum(dt[active]), 1e-9)), 3)}
    # O que limitou a vref.
    codes = column(data, 'speed_limit_code')
    limits = {}
    states = column(data, 'corridor_state')
    for k in np.flatnonzero(active):
        if np.isfinite(codes[k]):
            reason = SPEED_REASONS[int(codes[k])]
        else:
            state = STATES[int(states[k])] if np.isfinite(states[k]) and states[k] < len(STATES) else '?'
            reason = legacy_reason({'vref': vref[k], 'state': state, 'hold': column(data, 'hold_speed_factor')[k],
                                    'aruco': column(data, 'aruco_state')[k],
                                    'factor': column(data, 'corridor_speed_factor')[k],
                                    'curve': column(data, 'curve_speed_raw_m_s')[k],
                                    'preview': column(data, 'preview_speed_m_s')[k]}, reference)
        limits[reason] = limits.get(reason, 0.) + dt[k]
    total = max(sum(limits.values()), 1e-9)
    result['limitou_vref'] = {key: round(value/total, 3) for key, value in sorted(limits.items(), key=lambda kv: -kv[1])}
    # Perdas e desligamentos com o carro andando.
    # Seguindo o caminho de antes da parada da placa (sign_trust) nao e perda.
    hold = (column(data, 'line_hold') == 1) & (column(data, 'sign_trust') != 1)
    losses = episodes(hold, t)
    off = episodes((column(data, 'lateral_active') == 0) & (v > .2) & (column(data, 'obstacle_stop') != 1)
                   & (t > 1.), t)
    result['perdas'] = {'quantas': len(losses),
                        'duracao_max_s': round(max((b - a for a, b, _, _ in losses), default=0.), 2),
                        'desligou_andando': len(off),
                        'desligou_andando_s': [round(float(a), 2) for a, _, _, _ in off][:10]}
    # Engasgo: janelas de 1 s com acelerador e velocidade oscilando.
    stutter = 0
    for second in range(int(t[-1])):
        window = active & (t >= second) & (t < second + 1)
        if np.count_nonzero(window) > 30:
            u_amp = np.nanpercentile(u[window], 90) - np.nanpercentile(u[window], 10)
            v_amp = np.nanpercentile(v[window], 90) - np.nanpercentile(v[window], 10)
            stutter += u_amp > .25 and v_amp > .25
    result['engasgo_s'] = int(stutter)
    result['pedaladas'] = steer_reversals(t[active], column(data, 'steer_cmd_rad')[active])
    # ArUco.
    aruco = column(data, 'aruco_state')
    confirmations = int(np.sum((aruco[1:] == 1) & (aruco[:-1] == 0)))
    scans = frames = 0
    timing = {key: [] for key in ('idade', 'camera', 'deteccao', 'geometria', 'processamento')}
    debug = folder/'cones_debug.jsonl'
    if debug.exists():
        with debug.open(encoding='utf-8') as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                vision = record.get('vision') or {}
                scans = max(scans, vision.get('aruco_scan') or 0)
                frames += bool(vision.get('aruco'))
                stamps = record.get('timing') or {}
                age = (record.get('control') or {}).get('compensated_s')
                values = (age, stamps.get('capture_s'), stamps.get('detection_s'), stamps.get('geometry_s'),
                          stamps.get('processing_s'))
                if all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
                    for key, value in zip(timing, values):
                        timing[key].append(1e3*value)
    result['aruco'] = {'buscas': scans, 'quadros_com_placa': frames, 'confirmacoes': confirmations,
                       'desligado': bool(np.all(aruco < 0)) if np.any(np.isfinite(aruco)) else None}
    if timing['idade']:
        median = {key: float(np.median(values)) for key, values in timing.items()}
        result['atraso_imagem_ms'] = {
            'idade': round(median['idade']), 'p90': round(float(np.percentile(timing['idade'], 90))),
            'camera': round(median['camera']), 'deteccao': round(median['deteccao']),
            'geometria': round(median['geometria']),
            'fila': round(max(0., median['processamento'] - median['deteccao'] - median['geometria'])),
            'ate_controle': round(max(0., median['idade'] - median['camera'] - median['processamento']))}
    period = np.diff(data['t'])
    period = period[np.isfinite(period) & (period > 0)]
    result['laco_controle_ms'] = {'mediana': round(1e3*float(np.median(period)), 1) if len(period) else None,
                                  'p99': round(1e3*float(np.percentile(period, 99)), 1) if len(period) else None,
                                  'acima_40ms': round(float(np.mean(period > .04)), 4) if len(period) else None}
    options = summary.get('options') or {}
    result['visao'] = {'fps': summary.get('vision_fps'), 'auxiliares': options.get('vision_workers'),
                       'nucleos': options.get('cpu_cores'), 'numba': options.get('numba'),
                       'ganho_stanley': options.get('stanley_gain', (summary.get('config') or {}).get('stanley_gain'))}
    result['eventos'] = summary.get('events', {})
    return result


def text(result):
    lines = [f"== {result['volta']} (codigo {result['versao']}) | {result['duracao_s']} s, ativo {result['tempo_ativo_s']} s",
             f"   velocidade media {result['v_media_ativa']} m/s (max {result['v_max']}) com {result['vref_pedida']} pedidos;"
             f" na referencia {100*result['na_referencia']:.0f}% do tempo ativo",
             '   limitou a vref: ' + ', '.join(f'{k} {100*v:.0f}%' for k, v in result['limitou_vref'].items() if v >= .01)]
    losses = result['perdas']
    lines.append(f"   perdas de cones: {losses['quantas']} (maior {losses['duracao_max_s']} s);"
                 f" controle desligou com o carro andando: {losses['desligou_andando']}"
                 + (f" (t = {losses['desligou_andando_s']})" if losses['desligou_andando'] else ''))
    lines.append(f"   engasgo: {result['engasgo_s']} s | pedaladas: {result['pedaladas']}")
    aruco = result['aruco']
    lines.append('   ArUco: desligado (--sem-aruco)' if aruco['desligado'] else
                 f"   ArUco: {aruco['buscas']} buscas, {aruco['quadros_com_placa']} quadros com placa,"
                 f" {aruco['confirmacoes']} confirmacao(oes)")
    loop, vision = result['laco_controle_ms'], result['visao']
    lines.append(f"   laco de controle: {loop['mediana']} ms (p99 {loop['p99']} ms;"
                 f" {100*(loop['acima_40ms'] or 0):.1f}% acima de 40 ms) | visao {vision['fps']} q/s,"
                 f" auxiliares {vision['auxiliares']}, nucleos {vision['nucleos']},"
                 f" numba {'?' if vision['numba'] is None else ('sim' if vision['numba'] else 'nao')},"
                 f" ganho Stanley {vision['ganho_stanley']}")
    delay = result.get('atraso_imagem_ms')
    if delay:
        budget = 'teto pela latencia ~{:.1f} m/s'.format(.5e3/max(delay['idade'], 1))
        lines.append(f"   idade da imagem {delay['idade']} ms (p90 {delay['p90']}): camera {delay['camera']},"
                     f" deteccao {delay['deteccao']}, geometria {delay['geometria']}, fila {delay['fila']},"
                     f" ate o controle {delay['ate_controle']} ms | {budget}")
    if result['eventos']:
        lines.append('   eventos: ' + ', '.join(f'{k} {v}' for k, v in result['eventos'].items()))
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('voltas', nargs='+', type=Path)
    parser.add_argument('--json', type=Path, help='grava os resultados em JSON')
    args = parser.parse_args(argv)
    results = []
    for folder in args.voltas:
        if not (folder/'car.csv').exists():
            continue
        result = report(folder)
        results.append(result)
        print(text(result), flush=True)
    if args.json:
        args.json.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding='utf-8')
    return 0 if results else 1


if __name__ == '__main__':
    raise SystemExit(main())
