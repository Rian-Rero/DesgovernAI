# -*- coding: utf-8 -*-
"""Figuras e tabelas da Parte 3 (navegacao visual) a partir dos logs.

Simulador (dados de campanha_visual.py):
  fig_mapa.png         cones verdadeiros x mapa percebido e trajetorias por velocidade
  fig_tempo.png        velocidade, erro lateral verdadeiro e distancia ate o ArUco
  fig_cadeia.png       quadro da camera com os cones detectados e leitura do ArUco
  metricas_sim.csv     uma linha por ensaio de percurso
  metricas_ids.csv     leitura dos 25 IDs por distancia
Carro real (logs compactados por --extrair-real):
  fig_real.png         uma volta: velocidade, cones por quadro, distancia ate a placa
  metricas_real.csv    uma linha por volta

Uso (na raiz):
  venv/bin/python simulador/ensaios/figuras_visual.py --saida figuras
  venv/bin/python simulador/ensaios/figuras_visual.py --extrair-real ~/fva_experimentos/archive_0112_*/2026*
"""
import argparse
import csv
import glob
import json
import math
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fva_car.cone_vision import ArucoReader, detect_cones  # noqa: E402
from navegacao_visual import FINISH, MARKER_XY, START_POSE  # noqa: E402

DADOS = Path('simulador/ensaios/dados/visual_20261203')
REAL = Path('veiculo_real/ensaios/cones_aruco_20261201')
REAL_COLUMNS = ('t', 'v', 'vref', 'steer_cmd_rad', 'cross_track_m', 'heading_error_rad',
                'line_valid', 'cone_red_count', 'cone_green_count', 'corridor_state',
                'corridor_width_m', 'aruco_state', 'aruco_id', 'aruco_remaining_m',
                'obstacle_stop', 'vision_age_s')
ARUCO_STATES = ('LIVRE', 'APROXIMANDO', 'PARADO', 'SAINDO')
plt.rcParams.update({'font.size': 10, 'axes.grid': True, 'savefig.dpi': 200,
                     'savefig.bbox': 'tight'})


def load_csv(path):
    import gzip
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        header = handle.readline().strip().split(',')
    data = np.genfromtxt(path, delimiter=',', skip_header=1)
    data = data.reshape(-1, len(header))
    return {name: data[:, i] for i, name in enumerate(header)}


def runs(dados):
    """{vref: (pasta, resumo)} do ultimo ensaio de cada velocidade."""
    found = {}
    for summary in sorted(Path(dados).glob('percurso_*/*/resumo.json')):
        result = json.loads(summary.read_text(encoding='utf-8'))
        found[result['vref']] = (summary.parent, result)
    return dict(sorted(found.items()))


########################################
# simulador
def scene_cones(folder):
    """Cones verdadeiros salvos pelo ensaio (mapa.csv so tem os percebidos)."""
    data = np.load(folder / 'cones_cena.npz')
    return data['red'], data['green']


def fig_mapa(found, saida):
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    folder = next(iter(found.values()))[0]
    red, green = scene_cones(folder)
    ax.plot(*red.T, 'o', mfc='none', mec='tab:red', ms=6, label='cones vermelhos (cena)')
    ax.plot(*green.T, 'o', mfc='none', mec='tab:green', ms=6, label='cones verdes (cena)')
    best = found.get(1.5, next(iter(found.values())))[0]
    landmarks = load_csv(best / 'mapa.csv')
    green_mapped = landmarks['cor_verde'] == 1
    ax.plot(landmarks['x'][~green_mapped], landmarks['y'][~green_mapped], '.', color='darkred', ms=5,
            label='mapa percebido (1,5 m/s)')
    ax.plot(landmarks['x'][green_mapped], landmarks['y'][green_mapped], '.', color='darkgreen', ms=5)
    colors = plt.cm.viridis(np.linspace(0, .9, len(found)))
    for color, (vref, (folder, _)) in zip(colors, found.items()):
        data = load_csv(folder / 'car.csv')
        ok = np.isfinite(data['x_front'])
        ax.plot(data['x_front'][ok], data['y_front'][ok], '-', color=color, lw=1.2,
                label=f'trajetória {vref:.1f} m/s'.replace('.', ','))
    ax.plot(*START_POSE[:2], 'k>', ms=9, label='largada')
    ax.plot(*FINISH, 'k*', ms=10, label='fim do corredor')
    ax.plot(*MARKER_XY, 's', color='k', ms=8, mfc='w', mew=2, label='placa ArUco')
    ax.set(xlabel='x (m)', ylabel='y (m)', aspect='equal')
    ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(.5, -.12), ncol=4)
    fig.savefig(saida / 'fig_mapa.png')
    plt.close(fig)


def fig_tempo(found, saida):
    chosen = [v for v in (1.0, 2.5) if v in found] or list(found)[:2]
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.4), sharex=True)
    for vref, style in zip(chosen, ('-', '--')):
        data = load_csv(found[vref][0] / 'car.csv')
        ok = np.isfinite(data['x_front'])
        t = data['t'][ok]
        label = f'{vref:.1f} m/s'.replace('.', ',')
        axes[0].plot(t, data['v'][ok], style, label=f'v medida ({label})')
        axes[0].plot(t, data['vref'][ok], style, lw=.8, alpha=.7, label=f'referência ({label})')
        axes[1].plot(t, 100*data['gt_error_m'][ok] if 'gt_error_m' in data else t*np.nan,
                     style, label=label)
        axes[2].plot(t, data['aruco_distance_m'][ok], style, label=label)
        state = data['state'][ok]
        stopped = np.flatnonzero(state == 3)
        if len(stopped):
            axes[2].axvline(t[stopped[0]], color='k', ls=style, lw=.8)
    axes[0].set(ylabel='velocidade (m/s)')
    axes[0].legend(fontsize=7, ncol=2)
    axes[1].set(ylabel='erro lateral\nverdadeiro (cm)')
    axes[1].legend(fontsize=7)
    axes[2].set(ylabel='distância estimada\naté a placa (m)', xlabel='tempo (s)', ylim=(0, 6))
    axes[2].legend(fontsize=7)
    fig.savefig(saida / 'fig_tempo.png')
    plt.close(fig)


def fig_cadeia(found, saida):
    folder = found.get(1.5, next(iter(found.values())))[0]
    frame = cv2.cvtColor(cv2.imread(str(folder / 'camera_1s.png')), cv2.COLOR_BGR2RGB)
    shown = frame.copy()
    for blob in detect_cones(frame):
        color = (255, 0, 0) if blob.color == 'red' else (0, 160, 0)
        x0, y0 = int(blob.u - blob.width/2), int(blob.v - blob.height + .5)
        cv2.rectangle(shown, (x0 - 1, y0 - 1), (x0 + blob.width, y0 + blob.height), color, 1)
        cv2.circle(shown, (int(blob.u), int(blob.v)), 2, (255, 255, 0), -1)
    aruco = cv2.cvtColor(cv2.imread(str(folder / 'camera_aruco.png')), cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.9))
    for ax, image, title in ((axes[0], shown, '(a) cones detectados (base em ciano)'),
                             (axes[1], aruco, '(b) ArUco confirmado e distância')):
        ax.imshow(image[80:300])  # faixa do horizonte, onde estao cones e placa
        ax.set_title(title, fontsize=9)
        ax.axis('off')
    fig.savefig(saida / 'fig_cadeia.png')
    plt.close(fig)


def metricas_sim(found, saida):
    keys = ('vref', 'aruco_id_real', 'aruco_id_lido', 'aruco_correto', 'estado_final',
            't_chegada_s', 't_parada_s', 'velocidade_media_m_s', 'velocidade_max_m_s',
            'erro_lateral_rms_m', 'erro_lateral_max_m', 'folga_minima_m', 'cones_tocados',
            'amostras_com_corredor', 'cones_mapeados', 'precisao', 'revocacao_4m',
            'erro_posicao_medio_m', 'erro_posicao_max_m', 'distancia_identificacao_m',
            'distancia_parada_placa_m', 'tempo_parede_s')
    with open(saida / 'metricas_sim.csv', 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(keys)
        for _, result in found.values():
            writer.writerow([result.get(k) for k in keys])
            print({k: result.get(k) for k in keys})


def metricas_ids(dados, saida):
    path = Path(dados) / 'ids.csv'
    if not path.exists():
        return
    rows = list(csv.DictReader(open(path)))
    with open(saida / 'metricas_ids.csv', 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('distancia_real_m', 'lidos', 'corretos', 'total', 'erro_distancia_medio_m',
                         'erro_distancia_max_m'))
        groups = {}
        for row in rows:
            groups.setdefault(round(float(row['distancia_real_m']), 1), []).append(row)
        for distance, group in sorted(groups.items()):
            read = [r for r in group if int(r['id_lido']) >= 0]
            correct = [r for r in read if int(r['id_lido']) == int(r['id'])]
            error = [abs(float(r['distancia_estimada_m']) - float(r['distancia_real_m'])) for r in read]
            line = (distance, len(read), len(correct), len(group),
                    np.mean(error) if error else math.nan, np.max(error) if error else math.nan)
            writer.writerow(line)
            print('ids', line)


########################################
# carro real
def extrair_real(sources, destino):
    """Copia so as colunas usadas, em csv.gz, das voltas com a placa confirmada."""
    destino.mkdir(parents=True, exist_ok=True)
    for source in sources:
        source = Path(source)
        path = source / 'car.csv'
        if not path.exists():
            continue
        data = load_csv(path)
        if 'aruco_state' not in data or not np.any(data['aruco_state'] == 2):
            continue
        columns = [c for c in REAL_COLUMNS if c in data]
        table = np.column_stack([data[c] for c in columns])
        name = f'{source.parent.name}_{source.name}'
        np.savetxt(destino / f'{name}.csv.gz', table, delimiter=',', header=','.join(columns),
                   comments='', fmt='%.5g')
        summary = source / 'cones_summary.json'
        if summary.exists():
            info = json.loads(summary.read_text(encoding='utf-8'))
            keep = {k: info.get(k) for k in ('frames', 'duration_s', 'vision_fps', 'mean_detection_s',
                                              'mean_processing_s', 'corridor_states',
                                              'cones_per_frame_median', 'code_version')}
            (destino / f'{name}.json').write_text(json.dumps(keep, indent=1) + '\n')
        print('extraido', name, flush=True)


def real_run_metrics(path):
    data = load_csv(path)
    t, v = data['t'], data['v']
    dt = np.diff(t, prepend=t[0])
    active = (data['vref'] > 0) | (np.abs(v) > .05)
    moving = v > .1
    state = data['aruco_state']
    confirm = np.flatnonzero(state == 1)
    stop_state = np.flatnonzero(state == 2)
    row = dict(volta=path.name.replace('.csv.gz', ''), duracao_ativa_s=float(np.sum(dt[active])),
               distancia_m=float(np.sum(np.abs(v)*dt)),
               v_media_m_s=float(np.mean(v[moving])) if moving.any() else math.nan,
               v_max_m_s=float(np.max(v)),
               referencia_valida=float(np.mean(data['line_valid'][active])),
               cones_por_amostra=float(np.median((data['cone_red_count'] + data['cone_green_count'])[active])),
               idade_visao_s=float(np.nanmedian(data['vision_age_s'])))
    if len(confirm):
        i = confirm[0]
        row.update(t_confirmacao_s=float(t[i]), distancia_confirmacao_m=float(data['aruco_remaining_m'][i]),
                   v_confirmacao_m_s=float(v[i]))
        after = np.flatnonzero((t > t[i]) & (np.abs(v) < .05))
        if len(after):
            j = after[0]
            row.update(t_ate_parar_s=float(t[j] - t[i]),
                       restante_na_parada_m=float(data['aruco_remaining_m'][j]),
                       percorrido_ate_parar_m=float(np.sum((np.abs(v)*dt)[i:j+1])))
        if len(stop_state):
            held = state == 2
            row.update(tempo_parado_s=float(np.sum(dt[held])),
                       retomou=int(np.any(state[stop_state[0]:] == 3)))
    return row, data


def metricas_real(origem, saida):
    files = sorted(Path(origem).glob('*.csv.gz'))
    if not files:
        return
    rows = []
    for path in files:
        row, _ = real_run_metrics(path)
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(saida / 'metricas_real.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    numeric = {k: np.array([r.get(k, math.nan) for r in rows], float) for k in keys if k != 'volta'}
    print('real:', len(rows), 'voltas')
    for k, values in numeric.items():
        print(f'  {k}: media {np.nanmean(values):.3f} min {np.nanmin(values):.3f} max {np.nanmax(values):.3f}')
    # Figura: volta com a maior velocidade na confirmacao.
    best = max(rows, key=lambda r: r.get('v_confirmacao_m_s', -1))
    _, data = real_run_metrics(Path(origem) / f"{best['volta']}.csv.gz")
    t = data['t'] - data['t'][0]
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.6), sharex=True)
    axes[0].plot(t, data['v'], label='v medida')
    axes[0].plot(t, data['vref'], '--', label='referência')
    axes[0].set(ylabel='velocidade (m/s)')
    axes[0].legend(fontsize=7)
    axes[1].plot(t, data['cone_red_count'], color='tab:red', lw=.8, label='vermelhos')
    axes[1].plot(t, data['cone_green_count'], color='tab:green', lw=.8, label='verdes')
    axes[1].set(ylabel='cones no quadro')
    axes[1].legend(fontsize=7)
    axes[2].plot(t, data['aruco_remaining_m'], color='k', label='distância estimada até a parada')
    for k, name in enumerate(ARUCO_STATES[1:], start=1):
        mask = data['aruco_state'] == k
        if mask.any():
            axes[2].fill_between(t, 0, 4.5, where=mask, alpha=.15, step='mid', label=name.lower())
    axes[2].set(ylabel='placa (m)', xlabel='tempo (s)', ylim=(0, 4.5))
    axes[2].legend(fontsize=7, ncol=2)
    fig.savefig(saida / 'fig_real.png')
    plt.close(fig)
    print('figura real:', best['volta'])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dados', type=Path, default=DADOS)
    p.add_argument('--real', type=Path, default=REAL)
    p.add_argument('--saida', type=Path, default=Path('figuras'))
    p.add_argument('--extrair-real', nargs='+', metavar='PASTA',
                   help='pastas de logs do carrinho (com car.csv) para compactar em --real')
    a = p.parse_args()
    if a.extrair_real:
        extrair_real(sorted(set(sum((glob.glob(s) for s in a.extrair_real), []))), a.real)
        return
    a.saida.mkdir(parents=True, exist_ok=True)
    found = runs(a.dados)
    if found:
        fig_mapa(found, a.saida)
        fig_tempo(found, a.saida)
        fig_cadeia(found, a.saida)
        metricas_sim(found, a.saida)
    metricas_ids(a.dados, a.saida)
    metricas_real(a.real, a.saida)


if __name__ == '__main__':
    main()
