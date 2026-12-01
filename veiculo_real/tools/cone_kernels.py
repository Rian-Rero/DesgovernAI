"""Partes quentes da deteccao de cones compiladas com numba (opcional).

`contact` e `_apexes` (tools/cone_path.py) rodam dezenas de vezes por quadro
sobre manchas pequenas: em numpy, o custo e o overhead de ~15 chamadas por
mancha, e no Pi o Python pesa ~12x mais que no notebook. Aqui a mesma conta,
na MESMA ordem (resultado bit a bit identico, conferido nos quadros reais),
compilada e lendo direto a imagem de rotulos do connectedComponents (sem criar
a mascara booleana de cada mancha).

Sem numba instalado (ou com FVA_SEM_NUMBA=1) KERNELS e None e cone_path usa o
caminho numpy de sempre. A compilacao fica em cache em disco (__pycache__) e
warm_up() a faz antes de o carro andar.
"""
import math
import os

import numpy as np

try:
    if os.environ.get('FVA_SEM_NUMBA'):
        raise ImportError('desligado por FVA_SEM_NUMBA')
    from numba import njit
except ImportError:  # sem numba: cone_path segue em numpy
    njit = None

# Codigos de saida de contact (0: cone; o resto e o motivo da recusa).
REASONS = (None, 'pequeno', 'tamanho', 'cortado_borda', 'proporcao', 'nao_triangular', None)
EMPTY = 6


def _contact(labels, label, x0, y0, w0, h0, ox, oy, height, width, roi, px_rows, min_rows,
             partial_cones, size_check, cone_h, cone_w, partial_fraction,
             foot_max, foot_min, height_min, height_max):
    """Mesma conta de contact() em cone_path._bases, sobre labels[y0:y0+h0, x0:x0+w0] == label.

    (ox, oy): posicao na imagem do canto (0, 0) de `labels`. Devolve
    (codigo, x da base, y da base)."""
    # Caixa da mancha (cv2.boundingRect da mascara).
    top, bottom, left, right = -1, -1, w0, -1
    for r in range(h0):
        for c in range(w0):
            if labels[y0 + r, x0 + c] == label:
                if top < 0:
                    top = r
                bottom = r
                if c < left:
                    left = c
                if c > right:
                    right = c
    if top < 0:
        return EMPTY, 0., 0.
    h = bottom - top + 1
    w = right - left + 1
    ry, rx = y0 + top, x0 + left          # canto da caixa em `labels`
    x, y = ox + x0 + left, oy + y0 + top  # canto da caixa na imagem
    if h >= 8:
        # Piso brilhante: a base e a linha mais larga mais baixa; abaixo e reflexo.
        widths = np.zeros(h, np.int64)
        for r in range(h):
            n = 0
            for c in range(w):
                if labels[ry + r, rx + c] == label:
                    n += 1
            widths[r] = n
        widest = widths.max()
        base_row = 0
        for r in range(h):
            if widths[r] >= .85*widest:
                base_row = r
        if base_row <= h-3 and base_row >= 4:
            new_left, new_right = w, -1
            for r in range(base_row + 1):
                for c in range(w):
                    if labels[ry + r, rx + c] == label:
                        if c < new_left:
                            new_left = c
                        if c > new_right:
                            new_right = c
            rx += new_left
            x += new_left
            w = new_right - new_left + 1
            h = base_row + 1
    area = 0
    for r in range(h):
        for c in range(w):
            if labels[ry + r, rx + c] == label:
                area += 1
    row = min(max(y + h - 1, 0), len(px_rows) - 1)
    px, local_min = px_rows[row], min_rows[row]
    finite = math.isfinite(px)
    smallest = 4. if finite else max(5., height/100)
    if area < local_min or h < smallest or w < 3:
        return 1, 0., 0.
    # Colunas com pixel nas `rows` linhas de baixo (np.any(component[-rows:], axis=0)).
    rows = max(2, h//10)
    first = max(0, h - rows)
    foot_min_col, foot_max_col, foot_sum, foot_count = w, -1, 0, 0
    for c in range(w):
        hit = False
        for r in range(first, h):
            if labels[ry + r, rx + c] == label:
                hit = True
                break
        if hit:
            if c < foot_min_col:
                foot_min_col = c
            foot_max_col = c
            foot_sum += c
            foot_count += 1
    at_left = x + foot_min_col <= 0
    at_right = x + foot_max_col >= width - 1
    partial = (partial_cones and (at_left != at_right) and finite
               and y > roi and y + h < height and h >= .6*cone_h*px)
    if size_check and finite:
        rows = max(2, h//3)
        first = max(0, h - rows)
        low_min, low_max = w, -1
        for c in range(w):
            for r in range(first, h):
                if labels[ry + r, rx + c] == label:
                    if c < low_min:
                        low_min = c
                    low_max = c
                    break
        foot_m = (low_max - low_min + 1)/px
        foot_ok = foot_m <= foot_max*cone_w and (partial or foot_m >= foot_min*cone_w)
        if not foot_ok or not (height_min*cone_h*px <= h <= height_max*cone_h*px):
            return 2, 0., 0.
    if (at_left or at_right) and not partial or y <= roi or y + h >= height:
        return 3, 0., 0.
    if partial:
        half = .5*cone_w*px*partial_fraction
        if at_left:
            return 0, x + foot_max_col - half, float(y + h - 1)
        return 0, x + foot_min_col + half, float(y + h - 1)
    if not .18 <= w/h <= 1.5 or w > .2*width:
        return 4, 0., 0.
    quarter = max(1, h//4)
    top_width = 0
    bottom_width = 0
    for c in range(w):
        for r in range(quarter):
            if labels[ry + r, rx + c] == label:
                top_width += 1
                break
        for r in range(h - quarter, h):
            if labels[ry + r, rx + c] == label:
                bottom_width += 1
                break
    if top_width >= .85*bottom_width or area < .25*w*h:
        return 5, 0., 0.
    # x + np.mean(foot): soma de inteiros (exata em float) / quantidade.
    return 0, x + foot_sum/foot_count, float(y + h - 1)


def _apexes(component):
    """Mesma conta de cone_path._apexes (picos do topo do blob)."""
    h, w = component.shape
    top = np.empty(w, np.float64)
    filled = 0
    for c in range(w):
        top[c] = h
        for r in range(h):
            if component[r, c]:
                top[c] = r
                filled += 1
                break
    if filled < 3:
        return 1
    prominence = max(3., .12*h)
    count, low, high, seeking_low = 0, top[0], top[0], True
    for k in range(1, w):
        value = top[k]
        if seeking_low:
            if value < low:
                low = value
            elif value - low >= prominence:
                count += 1
                seeking_low, high = False, value
        else:
            if value > high:
                high = value
            elif high - value >= prominence:
                seeking_low, low = True, value
    if seeking_low and high - low >= prominence:
        count += 1
    return max(count, 1)


if njit is not None:
    contact_kernel = njit(cache=True, nogil=True)(_contact)
    apexes_kernel = njit(cache=True, nogil=True)(_apexes)
    KERNELS = True
else:
    contact_kernel = apexes_kernel = None
    KERNELS = None


def _main():
    """python3 tools/cone_kernels.py: compila uma vez (no Pi ~segundos) e mostra o tempo."""
    import time
    started = time.perf_counter()
    if warm_up():
        print(f'numba: deteccao compilada em {time.perf_counter() - started:.1f} s (cache em __pycache__)')
    else:
        print('numba nao instalado (ou FVA_SEM_NUMBA): a deteccao usa numpy. Instale: pip install numba')


def warm_up():
    """Compila (ou carrega do cache) antes do primeiro quadro; devolve True se ha numba."""
    if not KERNELS:
        return False
    labels = np.zeros((12, 8), np.int32)
    labels[2:10, 2:6] = 1
    table = np.full(12, 50., np.float64)
    contact_kernel(labels, 1, 0, 0, 8, 12, 0, 0, 480, 640, 0, table, table, True, True, .2, .15, 1.,
                   4., .4, .3, 3.5)
    apexes_kernel(labels[:, :] == 1)
    return True


if __name__ == '__main__':
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import tools.cone_kernels as module  # o mesmo modulo (e cache) que a deteccao usa
    module._main()
