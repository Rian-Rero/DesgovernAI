"""Copa FVA 2026/2: provas 1 (bifurcacao) e 2 (rotatoria) do caderno de regras.

Tudo o que e especifico da competicao fica aqui; o main.py so liga as pecas.

    UltrasonicStart      largada pelo ultrassom (regra 3.4/4.4): espera o obstaculo
                         aparecer, depois espera ele SAIR, e so entao libera o carro.
    select_branch        escolha de caminho pelos cones (bifurcacao, saida da
                         rotatoria): segura a borda de fora do ramo escolhido e so
                         aceita a outra borda a uma largura de pista dela.
    YellowStripDetector  faixas amarelas no chao (vista de cima), no processo da visao.
    StripCounter         conta as faixas cruzadas pela odometria (saidas da rotatoria).
    CompetitionController  maquina de estados das provas; diz ao laco de controle o
                         que fazer a cada passo (parar, manobra, ramo, velocidade).
    SharedGuidance       memoria compartilhada controle -> visao (ramo e reinicio do
                         estimador), como o historico de poses.

Convencoes (as do resto do codigo): referencial do eixo DIANTEIRO, x para a
frente e y para a esquerda (m); esterco positivo = esquerda; pose (x, y, th) do
eixo traseiro na odometria.
"""
from collections import Counter, deque
from dataclasses import dataclass, field, replace
import math

import numpy as np

KEEP_CODES = {None: 0, "esquerda": 1, "direita": 2}
KEEP_NAMES = {code: name for name, code in KEEP_CODES.items()}


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


########################################
# Canal controle -> visao
########################################
class SharedGuidance:
    """Ramo pedido (0 nenhum, 1 esquerda, 2 direita) e contador de reinicios do
    estimador, em memoria compartilhada (o processo da visao le a cada quadro)."""

    def __init__(self, context=None):
        import multiprocessing

        context = context or multiprocessing.get_context("spawn")
        self.values = context.RawArray("i", 2)

    def set(self, keep=None, resets=None):
        self.values[0] = KEEP_CODES.get(keep, 0)
        if resets is not None:
            self.values[1] = int(resets)

    def read(self):
        return KEEP_NAMES.get(int(self.values[0])), int(self.values[1])


class LocalGuidance:
    """Mesma interface sem multiprocessamento (testes, simulador, visao em thread)."""

    def __init__(self):
        self.keep, self.resets = None, 0

    def set(self, keep=None, resets=None):
        self.keep = keep if keep in KEEP_CODES else None
        if resets is not None:
            self.resets = int(resets)

    def read(self):
        return self.keep, self.resets


########################################
# Escolha de ramo pelos cones
########################################
def _chains(points, link_m, turn_limits, outward=0., inward_cost=1.5):
    """Cadeias de cones (indices ordenados do perto para o longe).

    Cada cadeia comeca no cone livre mais proximo do carro e cresce para a
    frente: o proximo cone e, entre os ate link_m cujo segmento dobra dentro de
    turn_limits (rad, (min, max), esquerda +) em relacao ao anterior, o de menor
    distancia x (1 + inward_cost x dobra para dentro). outward (+1 esquerda, -1
    direita, 0 sem preferencia) e o lado de fora do ramo: a borda de fora
    prefere seguir em frente ou abrir, e nao "pula" para o divisor da
    bifurcacao, que fica do lado de dentro."""
    points = np.asarray(points, float).reshape(-1, 2)
    free = np.ones(len(points), bool)
    chains = []
    order = np.argsort(np.hypot(points[:, 0], points[:, 1]))
    for start in order:
        if not free[start]:
            continue
        chain = [int(start)]
        free[start] = False
        direction = 0.  # rumo do carro: a cadeia comeca seguindo para a frente
        while True:
            last = points[chain[-1]]
            candidates = np.flatnonzero(free)
            if not len(candidates):
                break
            delta = points[candidates] - last
            distance = np.hypot(delta[:, 0], delta[:, 1])
            turn = np.array([_wrap(math.atan2(dy, dx) - direction) for dx, dy in delta])
            limit_low, limit_high = turn_limits if len(chain) > 1 else (-1.2, 1.2)
            ok = (distance <= link_m) & (distance > 1e-6) & (turn >= limit_low) & (turn <= limit_high)
            if not np.any(ok):
                break
            inward = np.maximum(-outward*turn, 0.) if outward else 0.
            cost = distance*(1. + inward_cost*inward)
            best = candidates[ok][int(np.argmin(cost[ok]))]
            step = points[best] - last
            direction = math.atan2(step[1], step[0])
            chain.append(int(best))
            free[best] = False
        chains.append(chain)
    return chains


def _polyline_offsets(polyline, points, extend_m=1.0):
    """(distancia com sinal, esquerda +) de cada ponto a polilinha prolongada nas pontas."""
    polyline = np.asarray(polyline, float).reshape(-1, 2)
    points = np.asarray(points, float).reshape(-1, 2)
    if not len(points):
        return np.empty(0)
    if len(polyline) == 1:
        polyline = np.vstack([polyline[0] - (extend_m, 0.), polyline[0] + (extend_m, 0.)])
    else:
        head = polyline[1] - polyline[0]
        tail = polyline[-1] - polyline[-2]
        head = head/max(np.linalg.norm(head), 1e-9)
        tail = tail/max(np.linalg.norm(tail), 1e-9)
        polyline = np.vstack([polyline[0] - extend_m*head, polyline, polyline[-1] + extend_m*tail])
    start, end = polyline[:-1], polyline[1:]
    segment = end - start
    length2 = np.maximum(np.einsum("ij,ij->i", segment, segment), 1e-12)
    result = np.empty(len(points))
    for k, point in enumerate(points):
        ratio = np.clip(np.einsum("ij,ij->i", point - start, segment)/length2, 0., 1.)
        nearest = start + ratio[:, None]*segment
        gap = np.hypot(*(point - nearest).T)
        index = int(np.argmin(gap))
        cross = segment[index, 0]*(point[1] - start[index, 1]) - segment[index, 1]*(point[0] - start[index, 0])
        result[k] = math.copysign(gap[index], cross) if gap[index] > 1e-9 else 0.
    return result


def _beside(points, others, side, dx_m, dy_m):
    """Mascara dos `points` que tem algum de `others` do lado `side` (+1 esquerda,
    -1 direita), a mais de dy_m de lado e a menos de dx_m de distancia a frente."""
    points = np.asarray(points, float).reshape(-1, 2)
    others = np.asarray(others, float).reshape(-1, 2)
    if not len(points) or not len(others):
        return np.zeros(len(points), bool)
    dx = np.abs(others[None, :, 0] - points[:, None, 0])
    dy = side*(others[None, :, 1] - points[:, None, 1])
    return np.any((dx <= dx_m) & (dy > dy_m), axis=1)


def select_branch(left, right, keep, width, link_m=1.05, max_inward_turn=.75, max_outward_turn=1.1,
                  pair_range=(.35, 1.45), beside_dx_m=.6):
    """Cones do caminho escolhido numa bifurcacao (ou saida de rotatoria).

    left/right: cones (Nx2, referencial do eixo dianteiro) ja separados pelo lado
    decidido (verde a esquerda, normalmente). keep: "esquerda" ou "direita".
    Escolher um ramo e ficar no corredor MAIS A ESQUERDA (ou mais a direita) do
    que a camera ve. Para "esquerda" (espelhado para "direita"):

    1. Borda esquerda: sai todo cone da esquerda (verde) que tenha um cone da
       direita (vermelho) a sua esquerda, a menos de beside_dx_m a frente: ele e
       a borda esquerda de um corredor mais a direita (o divisor do Y, o acesso
       de saida visto da rotatoria). Na bifurcacao a camera quase nao ve a borda
       de fora (sai do campo de visao) e ve sobretudo o divisor: sem esta regra a
       borda "mais a esquerda" seria o proprio divisor.
    2. Borda direita: sai todo vermelho com outro vermelho bem a sua esquerda
       (meia pista): e a borda de fora do outro ramo.
    3. Com borda esquerda, da direita ficam so os cones do lado de dentro dela, a
       uma distancia entre pair_range x largura (ancora = a cadeia mais longa da
       borda esquerda; a cadeia prefere seguir em frente ou abrir, sem pular
       para dentro).

    Sem nenhum cone restante de um lado, o estimador segue com uma borda (ou
    pela memoria): nunca com o corredor do ramo errado. Retorna (left, right, info)."""
    left = np.asarray(left, float).reshape(-1, 2)
    right = np.asarray(right, float).reshape(-1, 2)
    width = float(np.clip(width if width and math.isfinite(width) else 1., .5, 2.))
    if keep not in ("esquerda", "direita"):
        return left, right, {"keep": None}
    sign = 1. if keep == "esquerda" else -1.   # lado de fora do ramo (esquerda +)
    outer, inner = (left, right) if keep == "esquerda" else (right, left)
    # 1 e 2: o que pertence a um corredor mais para dentro (o outro ramo).
    outer_kept = outer[~_beside(outer, inner, sign, beside_dx_m, .15)]
    inner_kept = inner[~_beside(inner, inner, sign, beside_dx_m, .45*width)]
    info = {"keep": keep, "anchor": int(len(outer_kept)), "paired": int(len(inner_kept))}
    if len(outer_kept) >= 2 and len(inner_kept):
        # 3: a outra borda a uma largura da ancora, do lado de dentro.
        limits = ((-max_inward_turn, max_outward_turn) if sign > 0 else (-max_outward_turn, max_inward_turn))
        chains = _chains(outer_kept, link_m, limits, outward=sign)
        polyline = outer_kept[max(chains, key=len)]
        inside = -sign*_polyline_offsets(polyline, inner_kept, extend_m=1.)
        inner_kept = inner_kept[(inside >= pair_range[0]*width) & (inside <= pair_range[1]*width)]
        info["paired"] = int(len(inner_kept))
    new_left, new_right = (outer_kept, inner_kept) if keep == "esquerda" else (inner_kept, outer_kept)
    info["dropped"] = int(len(left) + len(right) - len(new_left) - len(new_right))
    return new_left, new_right, info


########################################
# Faixas amarelas (visao)
########################################
@dataclass(frozen=True)
class Strip:
    """Faixa amarela vista num quadro (chao, eixo dianteiro)."""
    x: float          # centro do trecho visivel
    y: float
    angle: float      # direcao do eixo maior (rad, -pi/2..pi/2)
    length: float     # comprimento visivel (m)
    width: float      # largura (m)
    saturation: float

    def endpoints(self):
        c, s = math.cos(self.angle), math.sin(self.angle)
        half = self.length/2
        return (self.x - half*c, self.y - half*s), (self.x + half*c, self.y + half*s)

    def to_tuple(self):
        return tuple(round(float(v), 3) for v in (self.x, self.y, self.angle, self.length, self.width,
                                                   self.saturation))


class YellowStripDetector:
    """Faixas amarelas pintadas/coladas no chao, na vista de cima.

    Com a camera alta, uma faixa transversal aparece achatada perto do
    horizonte; na vista de cima (homografia) ela volta a ser um retangulo com o
    tamanho real, e o teste de forma (comprido e fino) separa a faixa de
    reflexos e de objetos amarelos. A vista cobre near..far m a frente e
    +-half_width m (resolution m/px): ~120x100 px, barato (cerca de 1 ms)."""

    def __init__(self, homography, image_size, near=.6, far=2.6, half_width=1.2, resolution=.02,
                 hue=(16, 40), s_min=45, v_min=60, min_length=.18, max_width=.3, min_elongation=2.,
                 edge_px=3):
        import cv2

        self.cv2 = cv2
        self.resolution = float(resolution)
        self.near, self.far, self.half_width = float(near), float(far), float(half_width)
        self.size = (int(round(2*half_width/resolution)), int(round((far - near)/resolution)))
        ground_to_view = np.array([[0., -1/resolution, half_width/resolution],
                                   [-1/resolution, 0., far/resolution],
                                   [0., 0., 1.]])
        self.matrix = ground_to_view @ np.asarray(homography, float)
        width, height = image_size
        seen = cv2.warpPerspective(np.full((height, width), 255, np.uint8), self.matrix, self.size,
                                   flags=cv2.INTER_NEAREST)
        self.valid = cv2.erode(seen, np.ones((edge_px, edge_px), np.uint8)) if edge_px else seen
        self.hue = (int(hue[0]), int(hue[1]))
        self.s_min, self.v_min = int(s_min), int(v_min)
        self.min_length, self.max_width = float(min_length), float(max_width)
        self.min_elongation = float(min_elongation)
        self.kernel = np.ones((3, 3), np.uint8)
        self.image_size = tuple(image_size)

    def detect(self, frame):
        """Faixas do quadro BGR na resolucao calibrada (tupla de Strip)."""
        cv2 = self.cv2
        frame = np.asarray(frame)
        if frame.ndim != 3 or frame.shape[1::-1] != self.image_size:
            return ()
        view = cv2.warpPerspective(frame, self.matrix, self.size, flags=cv2.INTER_LINEAR)
        hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (self.hue[0], self.s_min, self.v_min), (self.hue[1], 255, 255))
        mask[self.valid == 0] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        min_area = max(6, int(self.min_length*.03/self.resolution**2))
        strips = []
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] < min_area:
                continue
            rows, cols = np.nonzero(labels == label)
            x = self.far - (rows + .5)*self.resolution
            y = self.half_width - (cols + .5)*self.resolution
            points = np.c_[x, y]
            center = points.mean(axis=0)
            covariance = np.cov((points - center).T) if len(points) > 2 else np.eye(2)*1e-6
            values, vectors = np.linalg.eigh(covariance)
            major = vectors[:, 1]
            length = math.sqrt(max(12.*values[1], 0.)) + self.resolution
            thickness = math.sqrt(max(12.*values[0], 0.)) + self.resolution
            if length < self.min_length or thickness > self.max_width or length < self.min_elongation*thickness:
                continue
            angle = math.atan2(major[1], major[0])
            if angle > math.pi/2:
                angle -= math.pi
            elif angle <= -math.pi/2:
                angle += math.pi
            saturation = float(np.median(hsv[rows, cols, 1]))
            strips.append(Strip(float(center[0]), float(center[1]), angle, length, thickness, saturation))
        return tuple(strips)


def path_crossing(strip_points, curvature, s_range=(-1.5, 4.), step=.02):
    """Arco (m) do eixo dianteiro ate onde a reta da faixa corta o caminho do carro.

    O caminho e o circulo de curvatura `curvature` que sai do eixo dianteiro para
    a frente (reta se ~0). strip_points: as duas pontas da faixa no referencial
    atual. None se a reta nao corta o caminho no intervalo."""
    (x1, y1), (x2, y2) = strip_points
    normal = np.array([-(y2 - y1), x2 - x1])
    norm = float(np.hypot(*normal))
    if norm < 1e-6:
        return None
    normal /= norm
    s = np.arange(s_range[0], s_range[1] + step/2, step)
    if abs(curvature) < 1e-4:
        path = np.c_[s, np.zeros_like(s)]
    else:
        path = np.c_[np.sin(curvature*s)/curvature, (1. - np.cos(curvature*s))/curvature]
    side = (path - (x1, y1)) @ normal
    changes = np.flatnonzero(np.sign(side[:-1]) != np.sign(side[1:]))
    if not len(changes):
        return None
    # A travessia mais perto de s = 0 (a da frente; o circulo pode cortar de novo).
    index = changes[int(np.argmin(np.abs(s[changes])))]
    a, b = side[index], side[index + 1]
    ratio = a/(a - b) if a != b else 0.
    return float(s[index] + ratio*step)


@dataclass
class TrackedStrip:
    ends: np.ndarray            # 2x2, mundo (odometria)
    hits: int = 1
    first_seen: float = 0.
    last_seen: float = 0.
    crossing_votes: int = 0     # quadros em que ela cruzava o caminho do carro
    counted: bool = False
    counted_odometer: float = math.nan
    index: int = 0


class StripCounter:
    """Conta as faixas amarelas que o carro cruza (saidas da rotatoria).

    Cada faixa vista vira um segmento no referencial da odometria (pela pose do
    instante da foto) e e combinada com as leituras seguintes. Ela e contada
    quando o eixo dianteiro passa por ela, pelo caminho que o carro esta fazendo
    (circulo pela guinada atual): a camera so ve a partir de ~0,75 m, entao a
    travessia em si e acompanhada pela odometria.

    So faixas que CORTAM o caminho contam (direcao entre 50 e 130 graus do
    caminho previsto naquele ponto). A faixa do acesso de entrada fica ao longo
    do caminho na entrada e nao conta; voltando a ela pela rotatoria, ela corta
    o caminho e e a quarta (regra 4.5)."""

    def __init__(self, confirm_hits=2, merge_m=.45, min_crossing_cos=.64, expire_m=3., forget_s=4.):
        self.strips = []
        self.count = 0
        self.confirm_hits = int(confirm_hits)
        self.merge_m = float(merge_m)
        self.min_crossing_cos = float(min_crossing_cos)
        self.expire_m = float(expire_m)
        self.forget_s = float(forget_s)
        self.last_stamp = None
        self.events = []

    @staticmethod
    def _front(pose, wheelbase):
        x, y, th = pose
        return x + wheelbase*math.cos(th), y + wheelbase*math.sin(th), th

    @staticmethod
    def _to_world(points, front):
        fx, fy, th = front
        c, s = math.cos(th), math.sin(th)
        points = np.asarray(points, float).reshape(-1, 2)
        return np.c_[fx + c*points[:, 0] - s*points[:, 1], fy + s*points[:, 0] + c*points[:, 1]]

    @staticmethod
    def _to_local(points, front):
        fx, fy, th = front
        c, s = math.cos(th), math.sin(th)
        d = np.asarray(points, float).reshape(-1, 2) - (fx, fy)
        return np.c_[c*d[:, 0] + s*d[:, 1], -s*d[:, 0] + c*d[:, 1]]

    def observe(self, strips, stamp, capture_pose, wheelbase, curvature, enabled=True):
        """Faixas de um quadro novo (capture_pose: pose da odometria na foto)."""
        if stamp is None or capture_pose is None or (self.last_stamp is not None and stamp <= self.last_stamp):
            return
        self.last_stamp = stamp
        if not enabled:
            return
        front = self._front(capture_pose, wheelbase)
        for strip in strips:
            if not isinstance(strip, Strip):
                strip = Strip(*strip[:6])
            local = np.asarray(strip.endpoints())
            crossing = self._crosses(local, curvature)
            world = self._to_world(local, front)
            center = world.mean(axis=0)
            match = None
            for tracked in self.strips:
                if (np.linalg.norm(tracked.ends.mean(axis=0) - center) <= self.merge_m
                        and abs(self._angle_gap(tracked.ends, world)) <= math.radians(35.)):
                    match = tracked
                    break
            if match is None:
                self.strips.append(TrackedStrip(world, 1, stamp, stamp, int(crossing)))
                continue
            if match.counted:
                continue
            # Mantem o trecho mais comprido visto (a faixa pode estar cortada pela imagem).
            ends = self._orient(world, match.ends)
            if np.linalg.norm(ends[1] - ends[0]) > np.linalg.norm(match.ends[1] - match.ends[0]):
                match.ends = .5*match.ends + .5*ends if match.hits > 2 else ends
            else:
                match.ends = .8*match.ends + .2*ends
            match.hits += 1
            match.last_seen = stamp
            match.crossing_votes += int(crossing)

    @staticmethod
    def _orient(ends, reference):
        ends = np.asarray(ends, float)
        direct = np.linalg.norm(ends - reference)
        flipped = np.linalg.norm(ends[::-1] - reference)
        return ends if direct <= flipped else ends[::-1]

    @staticmethod
    def _angle_gap(a, b):
        da, db = a[1] - a[0], b[1] - b[0]
        gap = _wrap(math.atan2(db[1], db[0]) - math.atan2(da[1], da[0]))
        if gap > math.pi/2:
            gap -= math.pi
        elif gap < -math.pi/2:
            gap += math.pi
        return gap

    def _crosses(self, local, curvature):
        """A faixa corta o caminho previsto? (angulo com a tangente do caminho)."""
        crossing = path_crossing(local, curvature)
        if crossing is None:
            return False
        s = crossing
        tangent = curvature*s  # rumo do caminho naquele ponto
        direction = local[1] - local[0]
        angle = math.atan2(direction[1], direction[0])
        if abs(math.cos(angle - tangent)) > self.min_crossing_cos:
            return False
        # O ponto de corte deve ficar na faixa (ou perto da ponta visivel).
        if abs(curvature) < 1e-4:
            point = np.array([s, 0.])
        else:
            point = np.array([math.sin(curvature*s)/curvature, (1. - math.cos(curvature*s))/curvature])
        a, b = local
        ab = b - a
        ratio = float(np.clip(np.dot(point - a, ab)/max(np.dot(ab, ab), 1e-9), 0., 1.))
        return float(np.linalg.norm(a + ratio*ab - point)) <= .45

    def update(self, pose_now, wheelbase, curvature, now, odometer):
        """Conta as faixas confirmadas que o eixo dianteiro acabou de passar.

        Devolve (faixas contadas agora, distancia ate a proxima faixa confirmada
        a frente pelo caminho, ou inf)."""
        front = self._front(pose_now, wheelbase)
        counted, ahead = [], math.inf
        keep = []
        for strip in self.strips:
            if strip.counted:
                if odometer - strip.counted_odometer <= self.expire_m:
                    keep.append(strip)
                continue
            if now - strip.last_seen > self.forget_s:
                continue  # nunca confirmada (ruido) ou ja ficou para tras sem contar
            keep.append(strip)
            confirmed = strip.hits >= self.confirm_hits and strip.crossing_votes >= max(1, strip.hits//2)
            if not confirmed:
                continue
            local = self._to_local(strip.ends, front)
            crossing = path_crossing(local, curvature)
            if crossing is None:
                continue
            if crossing <= 0.:
                strip.counted, strip.counted_odometer = True, odometer
                self.count += 1
                strip.index = self.count
                counted.append(strip)
                self.events.append((now, self.count))
            else:
                ahead = min(ahead, crossing)
        self.strips = keep
        return counted, ahead


########################################
# Modelo da rotatoria
########################################
def _circle3(a, b, c):
    """Circulo pelos tres pontos (centro, raio) ou None (quase colineares)."""
    (ax, ay), (bx, by), (cx, cy) = a, b, c
    d = 2.*(ax*(by - cy) + bx*(cy - ay) + cx*(ay - by))
    if abs(d) < 1e-6:
        return None
    a2, b2, c2 = ax*ax + ay*ay, bx*bx + by*by, cx*cx + cy*cy
    ux = (a2*(by - cy) + b2*(cy - ay) + c2*(ay - by))/d
    uy = (a2*(cx - bx) + b2*(ax - cx) + c2*(bx - ax))/d
    return np.array([ux, uy]), math.hypot(ax - ux, ay - uy)


def _circle_fit(points):
    """Ajuste algebrico (Kasa) por minimos quadrados: (centro, raio) ou None."""
    points = np.asarray(points, float)
    if len(points) < 3:
        return None
    matrix = np.c_[2*points, np.ones(len(points))]
    rhs = np.einsum("ij,ij->i", points, points)
    try:
        (cx, cy, c), *_ = np.linalg.lstsq(matrix, rhs, rcond=None)
    except np.linalg.LinAlgError:
        return None
    radius2 = c + cx*cx + cy*cy
    if radius2 <= 0:
        return None
    return np.array([cx, cy]), math.sqrt(radius2)


class RoundaboutModel:
    """Circulo da rotatoria no referencial da odometria, pelos cones ja vistos.

    Numa rotatoria apertada a camera quase nunca ve a ilha (ela fica a esquerda,
    perto demais e fora do campo de visao); a frente aparece a borda vermelha
    de fora, interrompida nos acessos, e os cones dos acessos. Os cones vistos
    vao para o mundo pela odometria e um RANSAC acha o circulo da borda de fora
    (os acessos ficam de fora como pontos espurios); a ilha, quando aparece,
    da o raio de dentro (circulo concentrico). Com o circulo o carro segue o meio
    da faixa (pure pursuit) e sabe em que angulo esta cada saida."""

    def __init__(self, max_points=260, inlier_m=.09, min_radius=.6, max_radius=4., seed=7):
        self.red = deque(maxlen=max_points)
        self.green = deque(maxlen=max_points)
        self.inlier_m = float(inlier_m)
        self.min_radius, self.max_radius = float(min_radius), float(max_radius)
        self.rng = np.random.default_rng(seed)
        self.center = None
        self.outer = math.nan
        self.inner = math.nan
        self.inliers = 0
        self.coverage = 0
        self.fits = 0
        self.locked = False   # ja achou um circulo bom: so o refina (rastreamento)
        # Reta da largada (ponto, rumo): o acesso de entrada e radial, entao o
        # centro fica nela, alem da borda (prior_tolerance_m de folga lateral).
        self.prior = None
        self.prior_tolerance_m = .35
        # Faixas amarelas (ponto, rumo): sao radiais, a reta de cada uma passa pelo centro.
        self.radial_lines = []

    def add(self, green, red):
        for store, points in ((self.green, green), (self.red, red)):
            for point in np.asarray(points, float).reshape(-1, 2):
                if np.all(np.isfinite(point)):
                    store.append(point.copy())

    def fit(self, pose, iterations=150, outside=False):
        """Reajusta com a pose atual (eixo traseiro) como restricao: o carro esta
        DENTRO do circulo de fora, a no maximo uma faixa dele, e o centro fica a
        sua ESQUERDA (anti-horario).

        A nota de cada circulo e a COBERTURA ANGULAR dos pontos que caem nele
        (setores de 10 graus ocupados), nao o numero de pontos: as fileiras dos
        acessos sao retas radiais com muitos cones no mesmo angulo e nao podem
        ganhar da borda. Depois de um circulo bom (>= 9 setores), os proximos
        ficam perto dele (rastreamento) em vez de comecar do zero.

        outside: o carro ainda esta FORA do circulo (largada, reta de entrada):
        vale so a reta da largada como restricao."""
        points = np.asarray(self.red, float).reshape(-1, 2)
        if len(points) < 5 or pose is None:
            return False
        x, y, th = pose
        car = np.array([x, y])
        heading = np.array([math.cos(th), math.sin(th)])
        tracking = self.locked

        def plausible(center, radius):
            if not self.min_radius <= radius <= self.max_radius:
                return False
            offset = center - car
            inside = radius - np.linalg.norm(offset)
            if outside:
                if inside > -.05:
                    return False
            elif not .12 <= inside <= 1.4:
                return False
            elif heading[0]*offset[1] - heading[1]*offset[0] <= 0.:  # centro a esquerda
                return False
            if tracking and (np.linalg.norm(center - self.center) > .35 or abs(radius - self.outer) > .3):
                return False
            if self.prior is not None:
                origin, direction = self.prior
                along = (center[0] - origin[0])*math.cos(direction) + (center[1] - origin[1])*math.sin(direction)
                across = -(center[0] - origin[0])*math.sin(direction) + (center[1] - origin[1])*math.cos(direction)
                if abs(across) > self.prior_tolerance_m or along < radius - .1:
                    return False
            return True

        def coverage(center, radius):
            residual = np.abs(np.hypot(*(points - center).T) - radius)
            inliers = residual <= self.inlier_m
            if not np.any(inliers):
                return 0, inliers
            angles = np.arctan2(points[inliers, 1] - center[1], points[inliers, 0] - center[0])
            return len(np.unique(np.floor(np.degrees(angles)/10.))), inliers

        best, best_score, best_mask = None, 0, None
        n = len(points)
        candidates = [] if not tracking else [(self.center, self.outer)]
        radial = self._radial_candidate(points, car)
        if radial is not None:
            candidates.append(radial)
        for _ in range(iterations):
            sample = points[self.rng.choice(n, 3, replace=False)]
            circle = _circle3(*sample)
            if circle is not None:
                candidates.append(circle)
        for circle in candidates:
            if not plausible(*circle):
                continue
            score, mask = coverage(*circle)
            if radial is not None and circle is radial:
                score += 3   # centro pela geometria das faixas: vale mais que 3 cones
            if score > best_score:
                best, best_score, best_mask = circle, score, mask
        if best is None or best_score < 4:
            return False
        refined = _circle_fit(points[best_mask])
        if refined is not None and plausible(*refined) and coverage(*refined)[0] >= best_score:
            best = refined
            best_score, best_mask = coverage(*refined)
        center, radius = best
        if self.center is not None and np.linalg.norm(center - self.center) < .5:
            weight = .8 if self.locked else .6       # suaviza entre quadros
            center = weight*self.center + (1. - weight)*center
            radius = weight*self.outer + (1. - weight)*radius
        self.center, self.outer = center, float(radius)
        self.inliers, self.coverage = int(np.count_nonzero(best_mask)), int(best_score)
        self.locked = self.locked or (self.coverage >= 9 and not outside)
        self.fits += 1
        greens = np.asarray(self.green, float).reshape(-1, 2)
        if len(greens):
            distance = np.hypot(*(greens - center).T)
            island = distance[(distance < self.outer - .35) & (distance > .2)]
            if len(island) >= 3:
                self.inner = float(np.median(island))
        return True

    def _radial_center(self):
        """Centro pela intersecao das retas radiais (largada + faixas), ou None."""
        lines = list(self.radial_lines)
        if self.prior is not None:
            lines.append(self.prior)
        if len(lines) < 2:
            return None
        directions = [direction for _, direction in lines]
        spread = max(abs(math.sin(a - b)) for a in directions for b in directions)
        if spread < math.sin(math.radians(25.)):
            return None   # retas quase paralelas: o cruzamento nao e confiavel
        matrix, rhs = np.zeros((2, 2)), np.zeros(2)
        for point, direction in lines:
            normal = np.array([-math.sin(direction), math.cos(direction)])
            matrix += np.outer(normal, normal)
            rhs += normal*float(normal @ np.asarray(point, float))
        try:
            return np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            return None

    def _radial_candidate(self, points, car):
        """(centro, raio de fora) com o centro pelas faixas e o raio que cobre mais
        angulos da borda vermelha; None sem faixas suficientes."""
        center = self._radial_center()
        if center is None:
            return None
        distance = np.hypot(*(points - center).T)
        car_distance = float(np.linalg.norm(car - center))
        best, best_score = None, 0
        for radius in np.arange(max(self.min_radius, car_distance + .12), min(self.max_radius, car_distance + 1.4),
                                .02):
            inliers = np.abs(distance - radius) <= self.inlier_m
            if not np.any(inliers):
                continue
            angles = np.arctan2(points[inliers, 1] - center[1], points[inliers, 0] - center[0])
            score = len(np.unique(np.floor(np.degrees(angles)/10.)))
            if score > best_score:
                best, best_score = radius, score
        if best is None:
            return None
        inliers = np.abs(distance - best) <= self.inlier_m
        return center, float(np.median(distance[inliers]))

    @property
    def ready(self):
        return self.center is not None

    def lane_radius(self, width):
        """Raio do meio da faixa: entre a ilha e a borda (se a faixa entre elas
        tiver largura plausivel, 0,45-1,8 m), ou meia largura para dentro da borda."""
        if math.isfinite(self.inner) and .45 <= self.outer - self.inner <= 1.8:
            return (self.inner + self.outer)/2
        return self.outer - float(np.clip(width, .5, 2.2))/2

    def angle_of(self, point):
        return math.atan2(point[1] - self.center[1], point[0] - self.center[0])


def line_pursuit(pose, origin, direction, lookahead, wheelbase, response=1., max_steer=math.radians(20.)):
    """Esterco (rad, esquerda +) do pure pursuit numa reta (origem, direcao em rad)."""
    x, y, th = pose
    unit = np.array([math.cos(direction), math.sin(direction)])
    along = float(np.dot(np.array([x, y]) - origin, unit))
    target = origin + (along + lookahead)*unit
    dx, dy = target[0] - x, target[1] - y
    c, s = math.cos(th), math.sin(th)
    local_x, local_y = c*dx + s*dy, -s*dx + c*dy
    distance = max(math.hypot(local_x, local_y), .1)
    curvature = 2.*math.sin(math.atan2(local_y, local_x))/distance
    return float(np.clip(math.atan(wheelbase*curvature/max(response, .3)), -max_steer, max_steer))


def circle_pursuit(pose, center, radius, lookahead, wheelbase, response=1., max_steer=math.radians(20.)):
    """Esterco (rad, esquerda +) do pure pursuit no circulo (sentido anti-horario).

    pose: eixo traseiro (x, y, th). O alvo fica lookahead m adiante no circulo a
    partir do ponto do circulo mais proximo do carro. response: fracao da curva
    pedida que a roda faz (steering_response)."""
    x, y, th = pose
    phi = math.atan2(y - center[1], x - center[0])
    target_phi = phi + lookahead/max(radius, .1)
    target = center + radius*np.array([math.cos(target_phi), math.sin(target_phi)])
    dx, dy = target[0] - x, target[1] - y
    c, s = math.cos(th), math.sin(th)
    local_x, local_y = c*dx + s*dy, -s*dx + c*dy
    distance = max(math.hypot(local_x, local_y), .1)
    alpha = math.atan2(local_y, local_x)
    curvature = 2.*math.sin(alpha)/distance
    steer = math.atan(wheelbase*curvature/max(response, .3))
    return float(np.clip(steer, -max_steer, max_steer))


########################################
# Largada pelo ultrassom
########################################
class UltrasonicStart:
    """Largada pela retirada do obstaculo (regras 3.4 e 4.4).

    ARMANDO   : ainda nao viu o obstaculo a frente (a organizacao vai coloca-lo).
    PRONTO    : obstaculo a ate present_m por present_s seguidos; carro parado.
    LARGOU    : a leitura ficou acima de (obstaculo + clear_margin_m), e no minimo
                clear_m, ou sem eco, por clear_s seguidos.

    O carro NUNCA sai antes de ver o obstaculo (queima de largada: +10 s). Uma
    leitura isolada (o sensor da 0,0 ou pula para 4 m de vez em quando) nao
    basta: a retirada precisa durar clear_s. Sem leitura nenhuma (sensor
    parado, "STALE") o carro espera."""

    def __init__(self, present_m=.6, present_s=.5, clear_m=.45, clear_margin_m=.25, clear_s=.25,
                 min_valid_m=.03):
        self.present_m, self.present_s = float(present_m), float(present_s)
        self.clear_m, self.clear_margin_m, self.clear_s = float(clear_m), float(clear_margin_m), float(clear_s)
        self.min_valid_m = float(min_valid_m)
        self.state = "ARMANDO"
        self.present_since = None
        self.clear_since = None
        self.readings = deque(maxlen=40)
        self.obstacle_m = math.nan
        self.released_at = None

    def update(self, now, distance, valid, stale=False):
        """Devolve (estado, mensagem ou '')."""
        message = ""
        if self.state == "LARGOU":
            return self.state, message
        distance = float(distance) if distance is not None else math.nan
        glitch = valid and math.isfinite(distance) and distance < self.min_valid_m
        if stale or glitch:
            return self.state, message  # leitura sem informacao: nao muda nada
        present = bool(valid) and math.isfinite(distance) and distance <= self.present_m
        if self.state == "ARMANDO":
            if present:
                self.present_since = now if self.present_since is None else self.present_since
                self.readings.append(distance)
                if now - self.present_since >= self.present_s:
                    self.state = "PRONTO"
                    self.obstacle_m = float(np.median(self.readings))
                    message = (f"Largada: obstaculo a {100*self.obstacle_m:.0f} cm; esperando a retirada"
                               " (o carro nao se move antes)")
            else:
                self.present_since = None
                self.readings.clear()
            return self.state, message
        # PRONTO: acompanha o obstaculo e espera sumir.
        threshold = max(self.clear_m, self.obstacle_m + self.clear_margin_m)
        clear = (not valid) or not math.isfinite(distance) or distance > threshold
        if present and not clear:
            self.readings.append(distance)
            self.obstacle_m = float(np.median(self.readings))
        if clear:
            self.clear_since = now if self.clear_since is None else self.clear_since
            if now - self.clear_since >= self.clear_s:
                self.state = "LARGOU"
                self.released_at = self.clear_since
                text = "sem eco" if not valid else f"{distance:.2f} m"
                message = f"Largada: obstaculo retirado ({text}); carro liberado"
        else:
            self.clear_since = None
        return self.state, message


########################################
# Ajustes e maquina de estados das provas
########################################
@dataclass
class CompetitionSettings:
    prova: int = 1
    # Largada (ultrassom)
    start_present_m: float = .6
    start_present_s: float = .5
    start_clear_m: float = .45
    start_clear_margin_m: float = .25
    start_clear_s: float = .25
    # Placas
    sign_votes: int = 2          # leituras do mesmo ID para decidir o ramo / a saida
    # Prova 1
    default_branch: str = "esquerda"   # sem placa vista ate a bifurcacao
    fork_turn_deg: float = 25.   # giro para o lado escolhido que confirma o ramo (trava e arma o PARE)
    final_hold_s: float = 3.5    # parado na area antes de encerrar (regra: 3 s)
    final_max_lateral_m: float = .7  # placa ID 0 aceita so se estiver a frente
    # Aproximacao cega: PARE (ID 0) ja localizado e os cones acabaram antes dele
    # (a area de parada fica depois do ultimo cone): segue reto ate a placa parar o
    # carro, no maximo isto (m). Sem ela o seguidor parava 0,8 m depois do ultimo
    # cone (fim da memoria), antes da placa (CoppeliaSim, simulador_prova1). 0 desliga.
    final_blind_m: float = 2.
    final_blind_speed: float = .3
    fork_maneuver: bool = True      # contorna a ponta do Y (divisor) pelo lado da placa
    fork_tip_range_m: float = 3.5   # ponta vista ate esta distancia a frente
    fork_pass_m: float = .55        # passa a esta distancia lateral da ponta
    fork_speed: float = .8          # manobra do Y sem a borda de fora do ramo a vista
    # Manobra com o caminho ja visto (ponta + borda de fora do ramo pedido): o Y e
    # quase reto, basta deslocar o carro para o lado da ponta, sem frear.
    fork_fast_speed: float = 1.2    # 1,6 cortou a boca do ramo esquerdo rente aos cones (03/12)
    # Placa lida (nao o padrao): anda deslocado para o lado do ramo no tronco do Y,
    # assim a ponta passa ao lado quase sem virar. Limitado pela largura no seguidor.
    side_offset_m: float = 0.       # 0,3/0,15 deixaram o carro rente aos cones (03/12): fica no meio
    # Guarda contra encostar: cone de borda (verde a esquerda, vermelho a direita)
    # a menos de guard_gap_m do centro do carro, ate guard_range_m a frente,
    # desloca a referencia para longe dele (no maximo guard_max_m).
    # Boca do Y: o tronco alarga e o estimador entra em recuperacao (teto 0,35 m/s,
    # ~1,7 s a 0,35-0,6 m/s em 03/12) mesmo com 3,6-4,5 m de caminho conhecido. Com a
    # placa lida e o Y a frente, o teto da visao nao desce abaixo disto (0 desliga).
    mouth_speed: float = 1.2   # tambem o teto de 'uma borda so' (0,9) no tronco reto
    # Trava de rumo: lado decidido, Y a frente e o carro virando para o lado ERRADO
    # mais que isto (graus, desde a largada): contra-esterca para o lado certo
    # (03/12 19:38: placa ESQUERDA lida, ponta nao reconhecida, seguidor foi a direita).
    wrong_way_deg: float = 10.
    wrong_way_after_m: float = 2.5   # a largada centraliza o carro (giros de ate 16 graus)
    wrong_way_steer: float = .8   # fracao do esterco maximo
    wrong_way_speed: float = .7
    mouth_after_m: float = 2.0
    guard_gap_m: float = .38
    ring_guard_gain: float = 1.5   # prova 2: m de raio por m de invasao da folga
    guard_range_m: float = 1.2
    guard_max_m: float = .25
    fork_lookahead: float = .55     # mira a esta fracao da distancia ate a ponta (menor = vira mais forte)
    # Teto entre a placa lida e a ponta do Y. A placa e lida ja na largada, entao
    # vale para toda a reta: 1,0 deixou a prova inteira a 1 m/s (03/12). A ponta
    # aparece a ~2,8 m: de 1,5 para fork_speed cabe com folga (~0,8 m a 0,85 m/s^2).
    fork_approach_speed: float = 1.5
    fork_max_m: float = 3.0         # manobra encerra depois deste percurso
    # Teto depois do Y ate o PARE: a placa (13 cm) so e vista a 2,0-2,7 m (03/12);
    # de 1,2 m/s o perfil de aproximacao para antes dela com folga.
    branch_speed: float = 1.2
    # Largada cega: sem nenhum corredor desde a largada (carro longe dos primeiros
    # cones, o detector so procura perto), anda reto devagar ate achar os cones.
    start_blind_m: float = 3.0
    start_blind_speed: float = .5
    stop_armed_from_start: bool = True   # PARE (ID 0) valendo desde a largada, mesmo sem ver o giro do ramo
    # Prova 2
    default_exit: int = 1        # sem placa vista ate entrar na rotatoria
    entry_speed: float = .6
    start_gap_m: float = .25        # frente do carro ate a borda de fora da rotatoria na largada (MEDIR)
    entry_straight_m: float = -1.   # andar reto antes de virar; < 0 = auto: start_gap_m - 0,15 m
    entry_radius_m: float = 1.0     # raio da curva de entrada (direita)
    entry_turn_deg: float = 60.     # quanto virar a direita antes de seguir o circulo
    entry_from_model: bool = False  # entrada calculada pelo circulo ajustado de fora (experimental)
    # Reta da largada pela visao (03/12 20:33: largada-borda ficou 0,25 m no acesso
    # comprido e o carro virou a direita no meio do corredor, derrubando os cones).
    entry_vision: bool = False      # True: reta pelo seguidor (simulador 03/12: com a ilha a vista 12 toques; reta cega medida 0)
    entry_straight_speed: float = .6
    entry_side_clear_m: float = .9  # cone a direita a menos disto a frente adia a curva ate passar dele
    entry_front_m: float = .9       # cone bem a frente (ilha) a menos disto: vira ja
    roundabout_speed: float = .6
    # Rotatoria pelo rumo (IMU) + cones (03/12 21:18: o circulo ajustado na pista real
    # pulava R 2,1-4,0 m e o carro foi reto ate bater na saida). Curvatura do meio da
    # faixa (raio medido) e a visao corrige: vermelho de fora perto -> mais a esquerda,
    # verde da ilha perto -> mais a direita. Saida N quando o rumo chega a (N-1)*90 graus.
    ring_heading_mode: bool = True
    ring_lane_radius_m: float = 1.95  # centro da rotatoria ate o meio da faixa (ajustes 20:57/21:18: ilha 1,26-1,33 + 1,28/2)
    ring_cone_gain: float = 1.2       # rad de esterco por m de cone dentro da folga
    ring_exit_lead_deg: float = 25.   # comeca a saida antes do rumo (N-1)*90 (simulador: 15 -> 12 toques, 25 -> 0)
    ring_steer_min: float = .4      # esterco na rotatoria entre min*ff e max*ff (ff = atan(L/raio da faixa))
    ring_steer_max: float = 2.2
    roundabout_accel: float = .8    # aceleracao lateral maxima na rotatoria (m/s^2)
    lane_width_m: float = 0.        # largura da faixa da rotatoria; 0 = medida (ilha ou estimador)
    roundabout_model: bool = True   # seguir o circulo ajustado (False: so o seguidor de cones)
    count_mode: str = "ambos"       # "faixa", "odometria" ou "ambos"
    exit_lead_m: float = .1         # antecipacao extra da saida (m de arco): atraso da direcao
    exit_strip_lead_m: float = .3   # sem o circulo: sai com a faixa da saida a isto do eixo dianteiro
    exit_lead_deg: float = 15.      # sem o circulo: graus de rumo antes do centro da saida
    exit_late_deg: float = 25.      # faixa nao vista: conta pela odometria este tanto depois do centro
    exit_radius_m: float = 1.15     # raio da curva de saida (o minimo do carro e ~1,1 m)
    exit_turn_deg: float = 65.      # sem o circulo: quanto virar na saida
    exit_speed: float = .6
    # Depois da manobra de saida: segue o acesso ate os cones dele acabarem e anda
    # mais past_cones_m (regra 4.6: o tempo so para quando o carro cruza INTEIRO a
    # linha de chegada, no fim do acesso), no maximo after_exit_m. Antes parava 1 m
    # depois da manobra, no meio do acesso (CoppeliaSim, simulador_prova2: acesso de 3 m).
    after_exit_m: float = 5.0
    past_cones_m: float = 1.  # o fim e detectado ~0,6 m antes do ultimo cone (camera nao ve perto)
    strip_s_min: int = 45

    @classmethod
    def from_value(cls, value):
        value = dict(value or {})
        unknown = set(value) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError("Ajuste de competicao desconhecido: " + ", ".join(sorted(unknown)))
        settings = cls(**value)
        if settings.prova not in (1, 2, 3, 4):
            raise ValueError("competition.prova deve ser 1, 2, 3 ou 4")
        if settings.default_branch not in ("esquerda", "direita"):
            raise ValueError("default_branch deve ser esquerda ou direita")
        if settings.default_exit not in (1, 2, 3, 4):
            raise ValueError("default_exit deve ser 1, 2, 3 ou 4")
        if settings.count_mode not in ("faixa", "odometria", "ambos"):
            raise ValueError("count_mode deve ser faixa, odometria ou ambos")
        if not 0. <= settings.start_gap_m <= 3.:
            raise ValueError("start_gap_m deve estar entre 0 e 3 m")
        if not 0. <= settings.after_exit_m <= 10. or not 0. <= settings.past_cones_m <= 3.:
            raise ValueError("after_exit_m deve estar entre 0 e 10 m e past_cones_m entre 0 e 3 m")
        if not 0. <= settings.final_blind_m <= 5. or not 0. < settings.final_blind_speed <= 1.:
            raise ValueError("final_blind_m deve estar entre 0 e 5 m e final_blind_speed entre 0 e 1 m/s")
        return settings

    @property
    def entry_straight(self):
        """Reta antes de virar na entrada (m). Automatica: a manobra fixa (reta 0,10 m,
        virar 60 graus com raio 1 m) foi ajustada com a frente do carro a 0,25 m da borda;
        mais longe, anda a diferenca reto antes (simulador: 0,6 m da borda, 11 -> 0 toques)."""
        if self.entry_straight_m >= 0.:
            return self.entry_straight_m
        return max(0., self.start_gap_m - .15)


@dataclass
class CompetitionCommand:
    phase: str
    hold: bool = False                # carro parado (neutro), sem seguidor
    override: tuple | None = None     # (esterco rad, esquerda +; velocidade m/s): manobra
    keep: str | None = None           # ramo pedido a visao
    speed_limit: float = math.inf
    lane_offset: float = 0.           # m, esquerda +: lado do corredor pedido ao seguidor
    vision_floor: float = 0.          # m/s: teto da visao (recuperacao) nao fica abaixo disto
    reset_follower: bool = False
    finished: bool = False
    messages: tuple = ()
    status: str = ""


BRANCH_IDS = {1: "esquerda", 2: "direita"}
EXIT_IDS = (1, 2, 3, 4)


class CompetitionController:
    """Fases de cada prova. update() a cada passo do laco de controle."""

    def __init__(self, settings, wheelbase=.36, max_steer=math.radians(20.), steering_response=1.):
        self.settings = (settings if isinstance(settings, CompetitionSettings)
                         else CompetitionSettings.from_value(settings))
        self.wheelbase = float(wheelbase)
        self.max_steer = float(max_steer)
        self.response = float(steering_response) if steering_response else 1.
        s = self.settings
        self.start = UltrasonicStart(s.start_present_m, s.start_present_s, s.start_clear_m,
                                     s.start_clear_margin_m, s.start_clear_s)
        self.phase = "LARGADA"
        self.phase_since = 0.
        self.votes = Counter()
        self.decision = None          # ramo ("esquerda"/"direita") ou saida (1-4) decidido pela placa
        self.decision_source = ""
        self.locked = False
        self.heading0 = None
        self.heading = 0.             # rumo acumulado desde a largada (rad, esquerda +)
        self.last_th = None
        self.odometer = 0.
        self.blind_from = None   # odometro do inicio da aproximacao cega (prova 1)
        self.resets = 0
        self.keep = None
        self.started_at = None
        self.counter = StripCounter()
        self.min_heading = 0.
        self.maneuver_heading = 0.
        self.maneuver_odometer = 0.
        self.access_end = None    # odometro em que os cones do acesso acabaram (prova 2)
        self.still_since = None
        self.exit_trigger = ""
        self.last_strip_ahead = math.inf
        self.entry_block_until = 0.
        self.fork_tip = None      # ponta do Y no referencial da odometria (eixo dianteiro)
        self.fork_from = None
        self.fork_done = False
        self.corridor_seen = False
        self.fork_pass = None   # meia distancia ponta-borda de fora, quando as duas aparecem
        self.pose_now = None
        self.armed_sign_ids = ({0} if self.settings.prova == 1 and self.settings.stop_armed_from_start
                               else set())   # IDs que o SignController pode usar (PARE final)
        self.virtual_count_heading = None
        self.last_marker_scan = None
        self.model = RoundaboutModel()
        self.model_stamp = None
        self.start_front = None       # ponto da largada (mundo): define o angulo da entrada
        self.ring_angle = math.nan    # angulo percorrido na rotatoria desde a entrada (rad, anti-horario)
        self.exit_angle = math.nan    # angulo da saida pedida (rad, desde a entrada)
        self.exit_angle_source = ""
        self.exit_heading_world = math.nan
        self.entry_turn = math.radians(self.settings.entry_turn_deg)
        self.status = "Aguardando o obstaculo da largada"

    # ---- utilitarios
    @property
    def target(self):
        if self.settings.prova == 1:
            return self.decision or self.settings.default_branch
        return self.decision or self.settings.default_exit

    def _set_phase(self, phase, now, messages):
        if phase != self.phase:
            self.phase, self.phase_since = phase, now
            messages.append(f"fase {phase}")

    def _track_motion(self, th, speed, dt):
        if th is None or not math.isfinite(th):
            return
        if self.last_th is not None:
            self.heading += _wrap(th - self.last_th)
        self.last_th = th
        if math.isfinite(speed) and math.isfinite(dt) and dt > 0:
            self.odometer += abs(speed)*dt

    def _read_signs(self, samples, wanted, messages):
        """Votos dos IDs `wanted` nas buscas ArUco novas; decide com sign_votes.

        samples: leituras da visao (objetos com .markers e .marker_scan, como as
        de vision_data["marker_observations"]) ou tuplas de marcador soltas. Cada
        busca conta uma vez (o quadro repete a ultima busca entre buscas)."""
        for sample in samples:
            markers = getattr(sample, "markers", None)
            if markers is None:
                markers = (sample,)
            else:
                scan = getattr(sample, "marker_scan", None)
                if scan is not None:
                    if self.last_marker_scan is not None and scan <= self.last_marker_scan:
                        continue
                    self.last_marker_scan = scan
            for marker in markers or ():
                marker_id = int(marker[0])
                if marker_id in wanted:
                    self.votes[marker_id] += 1
        if self.locked or not self.votes:
            return
        (best, count), *rest = self.votes.most_common()
        if count < self.settings.sign_votes or (rest and rest[0][1] == count):
            return
        value = BRANCH_IDS[best] if self.settings.prova == 1 else best
        if value != self.decision:
            previous = self.decision
            self.decision, self.decision_source = value, f"ArUco {best}"
            label = (f"ramo da {value}" if self.settings.prova == 1 else f"saida {value}")
            messages.append(f"placa ArUco {best} confirmada ({count} leituras): {label}"
                            + (f" (antes: {previous})" if previous is not None else ""))

    def _steer_for_radius(self, radius, side):
        """Esterco (rad, esquerda +) de uma curva de raio `radius` para `side` (+1/-1),
        corrigido pela resposta da direcao (a roda faz `response` da curva pedida)."""
        steer = math.atan(self.wheelbase/(max(radius, .05)*max(self.response, .3)))
        return side*min(steer, self.max_steer)

    # ---- passo
    def update(self, now, pose, speed, dt, distance, distance_valid, observation=None, markers=(),
               pose_at=None, sign_state="LIVRE", stale=False, curvature=0.):
        """pose: (x, y, th) da odometria; markers: buscas ArUco novas
        (tuplas de fva_car.aruco.Marker); curvature: do caminho atual (1/m)."""
        messages = []
        s = self.settings
        th = pose[2] if pose is not None else None
        self.pose_now = pose
        self.observation_now = observation
        self.curvature_now = float(curvature) if math.isfinite(curvature) else 0.
        self._track_motion(th, speed, dt)
        wanted = tuple(BRANCH_IDS) if s.prova == 1 else (EXIT_IDS if s.prova == 2 else ())
        self._read_signs(markers, wanted, messages)
        command = None
        if self.phase == "LARGADA":
            state, message = self.start.update(now, distance, distance_valid, stale)
            if message:
                messages.append(message)
            if state == "LARGOU":
                self.started_at = self.start.released_at if self.start.released_at is not None else now
                self.heading, self.odometer, self.heading0 = 0., 0., th
                if pose is not None:
                    self.start_front = np.array([pose[0] + self.wheelbase*math.cos(pose[2]),
                                                 pose[1] + self.wheelbase*math.sin(pose[2])])
                    self.model.prior = (self.start_front.copy(), float(pose[2]))
                self._set_phase({1: "PERCURSO", 2: "ENTRADA_RETA"}.get(s.prova, "CORRIDA"), now, messages)
            else:
                self.status = ("Largada: obstaculo a frente, carro parado" if state == "PRONTO"
                               else "Largada: esperando o obstaculo aparecer a frente")
                command = CompetitionCommand(self.phase, hold=True)
        if command is None and s.prova in (3, 4):
            # Provas 3 e 4 (corrida): exatamente o main.py normal depois da largada.
            self.status = f"Corrida: seguindo a pista ({self.odometer:.1f} m)"
            command = CompetitionCommand(self.phase)
        if command is None:
            command = (self._prova1(now, speed, sign_state, messages, observation) if s.prova == 1
                       else self._prova2(now, pose, speed, observation, pose_at, curvature, messages))
        return replace(command, messages=tuple(messages), status=self.status, phase=self.phase)

    # ---- prova 1: bifurcacao
    def _final_blind(self, sign_state, observation, messages):
        """Reto ate o PARE ja localizado quando o corredor acabou (cones antes da area)."""
        s = self.settings
        lost = observation is not None and getattr(observation, "errors", None) is None
        if not ((self.locked or 0 in self.armed_sign_ids) and s.final_blind_m > 0. and sign_state == "APROXIMANDO" and lost):
            if self.blind_from is not None and not lost:
                self.blind_from = None
            return None
        if self.blind_from is None:
            self.blind_from = self.odometer
            messages.append("cones acabaram antes da placa de PARE: seguindo reto ate ela"
                            f" (no maximo {s.final_blind_m:.1f} m)")
        travelled = self.odometer - self.blind_from
        if travelled > s.final_blind_m:
            self.status = f"Aproximacao cega esgotada ({travelled:.1f} m): parado sem ver cones"
            return CompetitionCommand(self.phase, keep=self.target)   # o seguidor, sem cones, para
        self.status = f"Aproximacao cega ate o PARE ({travelled:.2f}/{s.final_blind_m:.1f} m)"
        return CompetitionCommand(self.phase, override=(0., s.final_blind_speed), keep=self.target)

    @staticmethod
    def _seen_cones(observation, ground_fallback=False):
        """(verdes, vermelhos) do quadro, Nx2 no eixo dianteiro (x frente, y esquerda).
        ground_fallback: sem o debug da visao usa cone_ground (so a guarda da rotatoria)."""
        debug = getattr(observation, "debug", None) or {}
        detection = debug.get("detection") or {}
        ground = getattr(observation, "cone_ground", None)
        if ground_fallback and not detection and ground:
            # sem o debug da visao (simulador, visao sem log): cones do estimador
            def from_ground(points):
                try:
                    return np.asarray(points, float).reshape(-1, 2)
                except (TypeError, ValueError):
                    return np.empty((0, 2))
            return from_ground(ground[0]), from_ground(ground[1])
        def get(color):
            points = (detection.get(color) or {}).get("m") or []
            try:
                return np.asarray(points, float).reshape(-1, 2)
            except (TypeError, ValueError):
                return np.empty((0, 2))
        return get("green"), get("red")

    def _fork_tip(self, side, observation):
        """Ponta do Y no quadro: para a esquerda, vermelho com um verde a sua
        direita (o divisor); para a direita, verde com um vermelho a sua esquerda."""
        s = self.settings
        green, red = self._seen_cones(observation)
        if not len(green) or not len(red):
            return None
        if side == "esquerda":
            tips, others, wrong = red, green, -1.   # verde deveria estar a esquerda do vermelho
        else:
            tips, others, wrong = green, red, 1.
        best = None
        for tip in tips:
            if not (.3 < tip[0] <= s.fork_tip_range_m and abs(tip[1]) < 1.2):
                continue
            dx = np.abs(others[:, 0] - tip[0])
            dy = wrong*(others[:, 1] - tip[1])
            if np.any((dx < .8) & (dy > .1)) and (best is None or tip[0] < best[0]):
                best = tip
        return best

    def _cone_guard(self, observation, reach=None, ground_fallback=False):
        """Deslocamento (m, esquerda +) que afasta o carro de um cone de borda perto
        demais: verde a esquerda com y < guard_gap_m, vermelho a direita com -y < guard_gap_m."""
        s = self.settings
        if s.guard_gap_m <= 0. or observation is None:
            return 0.
        green, red = self._seen_cones(observation, ground_fallback)
        # lado de cada cone em relacao ao arco que o carro esta fazendo (nao a reta):
        # dentro de uma curva os cones da borda de dentro ficam perto do eixo a frente
        kappa = float(np.clip(getattr(self, "curvature_now", 0.), -.8, .8))
        arc = lambda p: np.column_stack([p[:, 0], p[:, 1] - .5*kappa*p[:, 0]**2]) if len(p) else p
        green, red = arc(green), arc(red)
        push = 0.
        reach = s.guard_range_m if reach is None else reach
        ahead = lambda p: (p[:, 0] > .1) & (p[:, 0] < reach)
        if len(green):
            left = green[ahead(green) & (green[:, 1] > 0.)]
            if len(left):
                push -= max(0., s.guard_gap_m - float(np.min(left[:, 1])))
        if len(red):
            right = red[ahead(red) & (red[:, 1] < 0.)]
            if len(right):
                push += max(0., s.guard_gap_m + float(np.max(right[:, 1])))
        return float(np.clip(push, -s.guard_max_m, s.guard_max_m))

    def _wrong_way(self, side, messages):
        """Lado decidido pela placa e o carro girando para o outro lado antes do Y:
        esterca para o lado certo ate o rumo voltar a reta (ou ao lado certo)."""
        s = self.settings
        if (s.wrong_way_deg <= 0. or self.decision is None or self.locked or self.fork_done
                or self.fork_tip is not None or self.phase != "PERCURSO"
                or self.odometer < s.wrong_way_after_m):
            self.wrong_way_on = False
            return None
        sign = 1. if side == "esquerda" else -1.
        wrong = -sign*math.degrees(self.heading)          # > 0: virado para o lado errado
        on = getattr(self, "wrong_way_on", False)
        if not on and wrong < s.wrong_way_deg:
            return None
        if on and wrong <= 0.:
            self.wrong_way_on = False
            messages.append("trava de rumo: de volta a reta; seguidor retoma")
            return None
        if not on:
            self.wrong_way_on = True
            messages.append(f"trava de rumo: virando para o lado errado ({wrong:.0f} graus);"
                            f" esterçando para a {side}")
        self.status = f"Trava de rumo: corrigindo para a {side} ({wrong:.0f} graus do lado errado)"
        return CompetitionCommand(self.phase, override=(sign*s.wrong_way_steer*self.max_steer, s.wrong_way_speed),
                                  keep=side)

    def _entry_turn_ready(self, observation, messages):
        """Prova 2, reta da largada: vira a direita depois de andar entry_straight E de
        passar os cones do lado direito do acesso (o divisor da saida vizinha); um cone
        bem a frente (a ilha) vira na hora."""
        s = self.settings
        green, red = self._seen_cones(observation, ground_fallback=True) if observation is not None \
            else (np.empty((0, 2)), np.empty((0, 2)))
        cones = np.vstack([green, red]) if len(green) or len(red) else np.empty((0, 2))
        if len(cones):
            right = cones[(cones[:, 0] > .05) & (cones[:, 0] < s.entry_side_clear_m)
                          & (cones[:, 1] < -.15) & (cones[:, 1] > -.95)]
            if len(right):
                self.entry_block_until = max(self.entry_block_until,
                                             self.odometer + float(np.max(right[:, 0])) + .25)
            front = cones[(cones[:, 0] > .05) & (cones[:, 0] < s.entry_front_m) & (np.abs(cones[:, 1]) < .35)]
            if len(front) and self.odometer >= .3:
                messages.append(f"entrada: cone a frente a {float(np.min(front[:, 0])):.2f} m: virando")
                return True
        return self.odometer >= s.entry_straight and self.odometer >= self.entry_block_until

    def _start_blind(self, observation, messages):
        """Sem corredor nenhum desde a largada: reto devagar ate os cones aparecerem."""
        s = self.settings
        if self.corridor_seen or observation is None:
            return None
        if getattr(observation, "errors", None) is not None:
            self.corridor_seen = True
            return None
        if s.start_blind_m <= 0. or self.odometer > s.start_blind_m:
            return None
        if not getattr(self, "_start_blind_said", False):
            self._start_blind_said = True
            messages.append(f"largada: nenhum cone a vista; seguindo reto a {s.start_blind_speed:.1f} m/s"
                            f" ate achar o corredor (no maximo {s.start_blind_m:.1f} m)")
        self.status = f"Largada cega: procurando os cones ({self.odometer:.1f}/{s.start_blind_m:.1f} m)"
        return CompetitionCommand(self.phase, override=(0., s.start_blind_speed), keep=self.target)

    def _fork(self, side, observation, messages):
        """Manobra da bifurcacao: com o ramo decidido, ao ver a ponta do Y, mira
        fork_pass_m ao lado dela (lado da placa) ate o giro do ramo ser visto."""
        s = self.settings
        pose = self.pose_now
        if not s.fork_maneuver or self.locked or self.fork_done or pose is None or self.phase != "PERCURSO":
            return None
        if self.decision is None:
            return None
        x, y, th = pose
        c, sn = math.cos(th), math.sin(th)
        fx, fy = x + self.wheelbase*c, y + self.wheelbase*sn
        tip = self._fork_tip(side, observation)
        sign = 1. if side == "esquerda" else -1.
        if tip is not None:
            # borda de fora do ramo pedido a vista: passa no meio entre ela e a ponta
            green, red = self._seen_cones(observation)
            outer = green if side == "esquerda" else red
            if len(outer):
                gap = sign*(outer[:, 1] - tip[1])
                near = (np.abs(outer[:, 0] - tip[0]) < 1.0) & (gap > .3) & (gap < 2.)
                if np.any(near):
                    self.fork_pass = float(np.clip(np.min(gap[near])/2., .3, 1.0))   # centro do ramo
            world = np.array([fx + c*tip[0] - sn*tip[1], fy + sn*tip[0] + c*tip[1]])
            if self.fork_tip is None:
                self.fork_tip = world
                self.fork_from = self.odometer
                messages.append(f"bifurcacao: ponta do Y vista a {tip[0]:.1f} m (y {tip[1]:+.2f});"
                                f" contornando pela {side}")
            elif np.hypot(*(world - self.fork_tip)) < .6:
                self.fork_tip = .7*self.fork_tip + .3*world
        if self.fork_tip is None:
            return None
        if self.odometer - self.fork_from > s.fork_max_m:
            self.fork_done = True
            messages.append("bifurcacao: manobra encerrada pela distancia; seguidor retoma")
            return None
        sign = 1. if side == "esquerda" else -1.
        dx, dy = self.fork_tip[0] - fx, self.fork_tip[1] - fy
        tx, ty = c*dx + sn*dy, -sn*dx + c*dy          # ponta no referencial do carro
        if tx < .1:
            # ponta do Y ja ao lado do eixo dianteiro: o carro esta no ramo pedido. O Y e
            # quase reto (o giro de fork_turn_deg pode nunca vir): o seguidor retoma ja,
            # com o ramo travado e o PARE armado, em vez de virar mais.
            self.fork_done = True
            self.locked = True
            self.armed_sign_ids = {0}
            messages.append(f"bifurcacao: ponta do Y ficou para tras; ramo da {side} tomado,"
                            " seguidor retoma (PARE armado)")
            return None
        known = self.fork_pass is not None
        passing = self.fork_pass if known else s.fork_pass_m
        speed = s.fork_fast_speed if known else s.fork_speed
        # mira ao lado da ponta; mais longe quanto mais rapido (volante suave a 1,6 m/s)
        aim_x, aim_y = max(.6 + .3*speed, s.fork_lookahead*tx), ty + sign*passing
        # borda de fora do ramo chegando perto (o ramo dobra): afasta dela tambem
        guard = self._cone_guard(observation, reach=1.8)   # trecho quase reto: olha mais longe
        if guard:
            aim_y += 2.*guard
        d2 = max(aim_x*aim_x + aim_y*aim_y, .25)
        steer = math.atan(2.*self.wheelbase*aim_y/d2)
        steer = float(np.clip(steer, -self.max_steer, self.max_steer))
        self.status = (f"Bifurcacao: contornando a ponta do Y pela {side} (ponta a {tx:.1f} m, {ty:+.2f};"
                       f" {'caminho visto' if known else 'sem a borda de fora'}, {speed:.1f} m/s)")
        return CompetitionCommand(self.phase, override=(steer, speed), keep=side)

    def _prova1(self, now, speed, sign_state, messages, observation=None):
        s = self.settings
        side = self.target
        sign = 1. if side == "esquerda" else -1.
        if not self.locked and sign*self.heading >= math.radians(s.fork_turn_deg):
            self.locked = True
            self.armed_sign_ids = {0}
            messages.append(f"bifurcacao: ramo da {side} tomado (giro de {math.degrees(self.heading):+.0f} graus);"
                            " placa de PARE (ID 0) armada")
        keep = side
        if self.phase == "PERCURSO" and sign_state == "PARADO":
            self._set_phase("PARADA_FINAL", now, messages)
            self.still_since = None
        if self.phase == "PARADA_FINAL":
            if sign_state != "PARADO":
                self._set_phase("PERCURSO", now, messages)
            else:
                if math.isfinite(speed) and abs(speed) < .05:
                    self.still_since = now if self.still_since is None else self.still_since
                if self.still_since is not None and now - self.still_since >= s.final_hold_s:
                    self._set_phase("FIM", now, messages)
                    messages.append(f"prova 1 concluida: parado {s.final_hold_s:.1f} s na area")
                    self.status = "Prova 1 concluida"
                    return CompetitionCommand(self.phase, hold=True, finished=True)
            self.status = "Parada final na placa ID 0"
            return CompetitionCommand(self.phase, keep=keep)
        blind = self._final_blind(sign_state, observation, messages)
        if blind is not None:
            return blind
        start = self._start_blind(observation, messages)
        if start is not None:
            return start
        fork = self._fork(side, observation, messages)
        if fork is not None:
            return fork
        wrong = self._wrong_way(side, messages)
        if wrong is not None:
            return wrong
        source = self.decision_source or "padrao (placa ainda nao vista)"
        self.status = (f"Percurso: ramo da {side} ({source})"
                       + (" | ramo tomado, PARE armado" if self.locked else ""))
        offset = 0.
        if self.decision is not None and not self.locked and not self.fork_done:
            offset = sign*s.side_offset_m
        offset += self._cone_guard(observation)
        limit = s.branch_speed if self.locked and s.branch_speed > 0. else math.inf
        if (not self.locked and not self.fork_done and self.decision is not None and s.fork_maneuver
                and s.fork_approach_speed > 0.):
            limit = s.fork_approach_speed   # placa lida: o Y esta perto, chega devagar para virar
        floor = 0.
        if (s.mouth_speed > 0. and self.decision is not None and not self.locked and not self.fork_done
                and self.odometer >= s.mouth_after_m):
            floor = s.mouth_speed
        return CompetitionCommand(self.phase, keep=keep, speed_limit=limit, lane_offset=offset,
                                  vision_floor=floor)

    # ---- prova 2: rotatoria
    def _prova2(self, now, pose, speed, observation, pose_at, curvature, messages):
        s = self.settings
        exit_number = int(self.target)
        if self.phase == "ENTRADA_RETA":
            # Entrada pelo circulo (opcional, entry_from_model): ajustado ainda de
            # fora da rotatoria, com os cones do proprio acesso, o raio saiu ~15%
            # pequeno no simulador; os ajustes fixos foram mais seguros.
            entry = None
            if s.entry_from_model:
                self._update_model(observation, pose_at, pose, outside=True)
                entry = self._entry_plan(pose)
            if entry is not None:
                self.entry_turn = entry[1]
            reached = (entry[0] <= 0. if entry is not None else self.odometer >= s.entry_straight)
            if entry is None and s.entry_vision:
                reached = self._entry_turn_ready(observation, messages)
            if reached or (not s.entry_vision and self.odometer >= max(s.entry_straight*4., 1.5)):
                if entry is not None:
                    messages.append(f"entrada pelo circulo (R fora {self.model.outer:.2f} m, ilha"
                                    f" {self.model.inner:.2f} m): virar {math.degrees(self.entry_turn):.0f} graus"
                                    f" depois de {self.odometer:.2f} m")
                else:
                    messages.append("entrada sem o circulo: ajustes fixos (entrada reta/angulo)")
                self._set_phase("ENTRADA_CURVA", now, messages)
                self.resets += 1  # o estimador recomeca vendo a ilha
                self.keep = "esquerda"
            else:
                self.status = f"Entrada: reto ({self.odometer:.2f}/{s.entry_straight:.2f} m)"
                if (s.entry_vision and observation is not None
                        and getattr(observation, "errors", None) is not None):
                    # corredor do acesso a vista: o seguidor centraliza na reta
                    return CompetitionCommand(self.phase, speed_limit=s.entry_straight_speed,
                                              lane_offset=self._cone_guard(observation))
                # Mantem o rumo da largada (o carro sai alinhado no acesso).
                steer = float(np.clip(-1.5*self.heading, -math.radians(8.), math.radians(8.)))
                return CompetitionCommand(self.phase, override=(steer, s.entry_speed))
        if self.phase in ("ENTRADA_CURVA", "CIRCULANDO", "SAINDO"):
            if self.phase == "ENTRADA_CURVA":
                self._observe_strips(observation, pose_at, curvature)
            self._update_model(observation, pose_at, pose, outside=self.phase == "ENTRADA_CURVA"
                               and not self._inside(pose))
        if self.phase == "ENTRADA_CURVA":
            if self.heading <= -self.entry_turn:
                self.locked = True  # saida decidida: a placa fica para tras
                if self.decision is None:
                    messages.append(f"nenhuma placa 1-4 confirmada: usando a saida padrao {exit_number}")
                messages.append(f"na rotatoria: circulando ate a saida {exit_number}")
                self._set_phase("CIRCULANDO", now, messages)
                self.min_heading = self.heading
            else:
                self.status = f"Entrada: virando a direita ({math.degrees(self.heading):+.0f} graus)"
                steer = self._steer_for_radius(s.entry_radius_m, -1.)
                return CompetitionCommand(self.phase, override=(steer, s.entry_speed), keep="esquerda")
        if self.phase == "CIRCULANDO":
            self.min_heading = min(self.min_heading, self.heading)
            ahead = self._count_strips(now, pose, observation, pose_at, curvature, messages)
            if s.ring_heading_mode:
                command = self._circulate_heading(now, pose, exit_number, messages)
                if command is not None:
                    return command
                modelled = None   # saida ja iniciada pelo rumo
            else:
                modelled = s.roundabout_model and self.model.ready and self.start_front is not None
            if self.phase == "CIRCULANDO" and modelled:
                command = self._circulate_model(now, pose, speed, exit_number, messages)
                if command is not None:
                    return command
            elif self.phase == "CIRCULANDO":
                trigger = self._legacy_exit_trigger(exit_number, ahead, messages)
                if not trigger:
                    strip_text = f"; proxima faixa a {ahead:.2f} m" if math.isfinite(ahead) else ""
                    self.status = (f"Rotatoria (sem circulo): faixas {self.counter.count}/{exit_number - 1}"
                                   f" antes da saida {exit_number}{strip_text} | rumo"
                                   f" {math.degrees(self.heading):+.0f} graus")
                    return CompetitionCommand(self.phase, keep="esquerda", speed_limit=s.roundabout_speed)
                self._start_exit(now, trigger, exit_number, pose, messages)
        if self.phase == "SAINDO":
            turned = self.heading - self.maneuver_heading
            if math.isfinite(self.exit_heading_world) and pose is not None:
                done = (_wrap(pose[2] - self.exit_heading_world) <= math.radians(12.)
                        and turned <= -math.radians(20.))
            else:
                done = turned <= -math.radians(s.exit_turn_deg)
            if done or turned <= -math.radians(115.):
                self.maneuver_odometer = self.odometer
                self.resets += 1
                messages.append(f"saida {exit_number}: manobra concluida ({math.degrees(turned):+.0f} graus);"
                                " seguindo o acesso pelos cones")
                self._set_phase("POS_SAIDA", now, messages)
                return CompetitionCommand(self.phase, reset_follower=True, speed_limit=s.exit_speed)
            self.status = (f"Saida {exit_number}: virando a direita ({math.degrees(turned):+.0f} graus)")
            steer = self._steer_for_radius(s.exit_radius_m, -1.)
            return CompetitionCommand(self.phase, override=(steer, s.exit_speed), keep="direita")
        # Depois da manobra: o acesso e uma reta radial (conhecida pelo circulo);
        # sem o circulo, o seguidor de cones.
        access = self._access_line()
        if self.phase == "POS_SAIDA":
            travelled = self.odometer - self.maneuver_odometer
            self._watch_access_end(observation, pose, travelled, messages)
            past = self.odometer - self.access_end if self.access_end is not None else -math.inf
            if travelled >= s.after_exit_m or past >= s.past_cones_m:
                self._set_phase("PARANDO", now, messages)
                self.still_since = None
            else:
                self.status = (f"Saida {exit_number}: seguindo o acesso ({travelled:.2f}/{s.after_exit_m:.2f} m)"
                               + (f" | cones acabaram, mais {max(0., s.past_cones_m - past):.2f} m"
                                  if self.access_end is not None else ""))
                if access is not None and pose is not None:
                    steer = line_pursuit(pose, *access, .6, self.wheelbase, self.response, self.max_steer)
                    return CompetitionCommand(self.phase, override=(steer, s.exit_speed))
                return CompetitionCommand(self.phase, speed_limit=s.exit_speed)
        if self.phase == "PARANDO":
            if math.isfinite(speed) and abs(speed) < .05:
                self.still_since = now if self.still_since is None else self.still_since
            if self.still_since is not None and now - self.still_since >= 1.:
                self._set_phase("FIM", now, messages)
                messages.append(f"prova 2 concluida pela saida {exit_number}")
                self.status = "Prova 2 concluida"
                return CompetitionCommand(self.phase, hold=True, finished=True)
            self.status = f"Saida {exit_number}: parando"
            if access is not None and pose is not None:
                steer = line_pursuit(pose, *access, .6, self.wheelbase, self.response, self.max_steer)
                return CompetitionCommand(self.phase, override=(steer, 0.))
            return CompetitionCommand(self.phase, speed_limit=0.)
        return CompetitionCommand(self.phase, hold=True)

    def _update_model(self, observation, pose_at, pose, outside=False, every_s=0.):
        """Cones do quadro novo -> mundo (pose da foto) -> circulo da rotatoria."""
        stamp = getattr(observation, "timestamp", None)
        if observation is None or stamp is None or stamp == self.model_stamp or pose_at is None:
            return
        if every_s and self.model_stamp is not None and stamp - self.model_stamp < every_s:
            return
        self.model_stamp = stamp
        ground = getattr(observation, "cone_ground", None)
        capture = pose_at(stamp)
        if not ground or capture is None:
            return
        front = StripCounter._front(capture, self.wheelbase)
        green, red = (StripCounter._to_world(points, front) if len(points) else np.empty((0, 2))
                      for points in ground)
        self.model.add(green, red)
        self.model.radial_lines = [
            (strip.ends.mean(axis=0), math.atan2(*(strip.ends[1] - strip.ends[0])[::-1]))
            for strip in self.counter.strips if strip.hits >= 2 and
            np.linalg.norm(strip.ends[1] - strip.ends[0]) >= .25]
        self.model.fit(pose, outside=outside)

    def _ring(self, pose):
        """Angulo (rad, anti-horario) do eixo traseiro desde a entrada, continuo."""
        center = self.model.center
        reference = math.atan2(self.start_front[1] - center[1], self.start_front[0] - center[0])
        raw = _wrap(math.atan2(pose[1] - center[1], pose[0] - center[0]) - reference)
        if math.isfinite(self.ring_angle):
            raw += 2*math.pi*round((self.ring_angle - raw)/(2*math.pi))
        elif raw < -math.pi/2:
            raw += 2*math.pi   # (a entrada fica em 0; logo depois, angulos pequenos)
        self.ring_angle = raw
        return raw, reference

    def _exit_angle(self, exit_number, reference, messages):
        """Angulo da saida (desde a entrada): a faixa amarela dela, se vista; senao k*90 graus."""
        nominal = exit_number*math.pi/2
        best = None
        for strip in self.counter.strips:
            if strip.hits < 2:
                continue
            center = strip.ends.mean(axis=0)
            angle = _wrap(self.model.angle_of(center) - reference)
            angle += 2*math.pi*round((nominal - angle)/(2*math.pi))
            if abs(angle - nominal) <= math.radians(35.):
                best = angle if best is None else .5*(best + angle)
        if best is not None:
            if self.exit_angle_source != "faixa amarela":
                messages.append(f"saida {exit_number}: faixa amarela localizada a"
                                f" {math.degrees(best):.0f} graus da entrada (nominal {math.degrees(nominal):.0f})")
            self.exit_angle, self.exit_angle_source = best, "faixa amarela"
        elif self.exit_angle_source != "faixa amarela":
            self.exit_angle, self.exit_angle_source = nominal, "90 graus por saida"
        return self.exit_angle

    def _watch_access_end(self, observation, pose, travelled, messages):
        """Marca o fim dos cones do acesso: corredor perdido (sem cones a frente) ja
        fora da rotatoria (circulo + 0,8 m) ou, sem o circulo, depois de 1 m."""
        if self.access_end is not None or observation is None:
            return
        if getattr(observation, "errors", None) is not None:
            return
        if self.model.ready and pose is not None:
            front = np.array([pose[0] + self.wheelbase*math.cos(pose[2]), pose[1] + self.wheelbase*math.sin(pose[2])])
            outside = float(np.linalg.norm(front - np.asarray(self.model.center, float))) >= self.model.outer + .8
        else:
            outside = travelled >= 1.
        if outside:
            self.access_end = self.odometer
            messages.append(f"fim dos cones do acesso ({travelled:.2f} m depois da manobra):"
                            f" andando mais {self.settings.past_cones_m:.2f} m para cruzar a chegada")

    def _access_line(self):
        """(origem, direcao) da reta do acesso da saida pedida, ou None sem o circulo."""
        if not (self.model.ready and math.isfinite(self.exit_heading_world)):
            return None
        return np.asarray(self.model.center, float), self.exit_heading_world

    def _inside(self, pose):
        if not self.model.ready or pose is None:
            return False
        return math.hypot(pose[0] - self.model.center[0], pose[1] - self.model.center[1]) < self.model.outer

    def _entry_plan(self, pose):
        """(falta andar reto em m, quanto virar em rad) para a curva de entrada (raio r,
        a direita) terminar TANGENTE ao meio da faixa; None sem o circulo.

        Com o centro C da rotatoria na reta da largada, o arco de raio r que comeca
        a D = sqrt((R + r)^2 - r^2) de C (eixo traseiro) encosta no circulo do meio
        da faixa (raio R) depois de virar acos(r / (R + r))."""
        if not self.model.ready or pose is None or self.start_front is None:
            return None
        radius = self.settings.entry_radius_m
        lane = self.model.lane_radius(self._lane_width())
        distance = math.sqrt(max((lane + radius)**2 - radius**2, 0.))
        center = self.model.center
        th0 = self.model.prior[1] if self.model.prior is not None else pose[2]
        along = (center[0] - pose[0])*math.cos(th0) + (center[1] - pose[1])*math.sin(th0)
        lead = .15  # atraso da direcao a ~0,6 m/s
        return along - distance - lead, math.acos(min(1., radius/(lane + radius)))

    def _lane_width(self):
        """Largura da faixa da rotatoria (so se a ilha nao foi vista): a medida na
        pista (lane_width_m) ou 0,9 m. Na largada a camera nao ve o acesso (os cones
        dele ficam antes dos 0,75 m visiveis): o estimador nao mede ali."""
        return self.settings.lane_width_m if self.settings.lane_width_m > 0 else .9

    def _circulate_model(self, now, pose, speed, exit_number, messages):
        """Pure pursuit no meio da faixa; dispara a saida pela geometria."""
        s = self.settings
        ring, reference = self._ring(pose)
        exit_angle = self._exit_angle(exit_number, reference, messages)
        center = self.model.center
        rho = max(math.hypot(pose[0] - center[0], pose[1] - center[1]), .3)
        # Curva de saida (raio r, direita) tangente ao circulo do carro e ao eixo do
        # acesso: comeca asin(r/(rho + r)) antes do angulo da saida.
        radius = s.exit_radius_m
        lead = math.asin(min(.95, radius/(rho + radius))) + s.exit_lead_m/rho
        start = exit_angle - lead
        if ring >= start:
            self.exit_heading_world = _wrap(reference + exit_angle)
            self._start_exit(now, f"geometria (circulo R={self.model.outer:.2f} m, saida a"
                             f" {math.degrees(exit_angle):.0f} graus por {self.exit_angle_source})",
                             exit_number, pose, messages)
            return None
        lane = self.model.lane_radius(self._lane_width())
        # Guarda: cone da borda de fora (direita) perto demais encolhe o raio-alvo na hora. Sem a ilha o circulo ajustado so pela
        # borda de fora saiu ~10% pequeno no simulador e o carro raspava a borda de
        # fora na boca dos acessos (03/12).
        # So para DENTRO: os cones verdes de um acesso aparecem a esquerda na boca dele
        # e empurravam o carro para a borda de fora (simulador, 03/12).
        guard = max(0., self._cone_guard(getattr(self, "observation_now", None), ground_fallback=True))
        if guard:
            lane = max(.5, lane - s.ring_guard_gain*guard)
        target = min(s.roundabout_speed, math.sqrt(max(s.roundabout_accel, .1)*lane))
        if (start - ring)*rho < .5:
            target = min(target, s.exit_speed)  # ja desacelerando para a manobra
        lookahead = float(np.clip(.35 + .3*abs(speed if math.isfinite(speed) else 0.), .35, .9))
        steer = circle_pursuit(pose, center, lane, lookahead, self.wheelbase, self.response, self.max_steer)
        # Anti-horario: sempre virando a esquerda perto da curvatura da faixa. Com o
        # centro ajustado errado o pure pursuit mandou a direita (03/12 20:57: o carro
        # saiu da rotatoria derrubando cones). Correcao limitada em volta do feedforward.
        ff = math.atan(self.wheelbase/max(lane, .5))
        steer = float(np.clip(steer, s.ring_steer_min*ff, min(self.max_steer, s.ring_steer_max*ff)))
        self.status = (f"Rotatoria: {math.degrees(ring):.0f}/{math.degrees(start):.0f} graus ate a saida"
                       f" {exit_number} ({self.exit_angle_source}) | R fora {self.model.outer:.2f} m, faixa"
                       f" {lane:.2f} m | faixas cruzadas {self.counter.count}")
        return CompetitionCommand(self.phase, override=(steer, target), keep="esquerda")

    def _circulate_heading(self, now, pose, exit_number, messages):
        s = self.settings
        exit_heading = math.radians((exit_number - 1)*90. - s.ring_exit_lead_deg)
        if self.heading >= exit_heading:
            self.exit_heading_world = math.nan
            self._start_exit(now, f"rumo {math.degrees(self.heading):+.0f} graus (saida {exit_number})",
                             exit_number, pose, messages)
            return None
        ff = math.atan(self.wheelbase/max(s.ring_lane_radius_m, .5))
        push = self._cone_guard(getattr(self, "observation_now", None), ground_fallback=True)
        steer = float(np.clip(ff + s.ring_cone_gain*push, 0., self.max_steer))
        self.status = (f"Rotatoria (rumo): {math.degrees(self.heading):+.0f}/{math.degrees(exit_heading):+.0f}"
                       f" graus ate a saida {exit_number} | cones {push:+.2f} m")
        return CompetitionCommand(self.phase, override=(steer, s.roundabout_speed), keep="esquerda")

    def _legacy_exit_trigger(self, exit_number, ahead, messages):
        """Sem o circulo: faixas contadas e rumo acumulado (odometria)."""
        s = self.settings
        exit_heading = math.radians((exit_number - 1)*90.)
        lead = math.radians(s.exit_lead_deg)
        if s.count_mode == "odometria":
            if self.heading >= exit_heading - lead:
                return f"odometria ({math.degrees(self.heading):+.0f} graus)"
        elif self.counter.count == exit_number - 1 and ahead <= s.exit_strip_lead_m:
            return f"faixa {exit_number} a {ahead:.2f} m"
        elif s.count_mode == "ambos":
            if (self.counter.count < exit_number - 1
                    and self.heading >= math.radians(self.counter.count*90. + s.exit_late_deg)):
                # Faixa nao vista: passou do centro daquela saida pela odometria.
                self.counter.count += 1
                self.virtual_count_heading = self.heading
                messages.append(f"faixa {self.counter.count} nao vista: contada pela odometria"
                                f" ({math.degrees(self.heading):+.0f} graus)")
            elif (self.counter.count == exit_number - 1 and not math.isfinite(ahead)
                    and self.heading >= exit_heading - lead):
                return f"odometria (faixa {exit_number} nao vista, {math.degrees(self.heading):+.0f} graus)"
        return ""

    def _start_exit(self, now, trigger, exit_number, pose, messages):
        self.exit_trigger = trigger
        self.maneuver_heading = self.heading
        self.resets += 1
        messages.append(f"saida {exit_number}: manobra iniciada por {trigger}")
        self._set_phase("SAINDO", now, messages)

    def _observe_strips(self, observation, pose_at, curvature):
        if observation is None or self.settings.count_mode not in ("faixa", "ambos"):
            return
        strips = getattr(observation, "strips", ()) or ()
        stamp = getattr(observation, "timestamp", None)
        capture = pose_at(stamp) if (pose_at is not None and stamp is not None) else None
        if capture is not None:
            self.counter.observe(strips, stamp, capture, self.wheelbase, curvature)

    def _count_strips(self, now, pose, observation, pose_at, curvature, messages):
        if pose is None:
            return math.inf
        self._observe_strips(observation, pose_at, curvature)
        counted, ahead = self.counter.update(pose, self.wheelbase, curvature, now, self.odometer)
        if (self.virtual_count_heading is not None
                and self.heading > self.virtual_count_heading + math.radians(45.)):
            self.virtual_count_heading = None
        for strip in counted:
            if self.virtual_count_heading is not None:
                # A odometria ja tinha contado esta saida (faixa vista atrasada).
                self.counter.count -= 1
                strip.index = self.counter.count
                self.virtual_count_heading = None
                messages.append(f"faixa amarela cruzada logo apos a contagem pela odometria: e a mesma"
                                f" ({self.counter.count})")
                continue
            messages.append(f"faixa amarela {strip.index} cruzada (rumo {math.degrees(self.heading):+.0f} graus)")
        self.last_strip_ahead = ahead
        return ahead

    def log_values(self):
        phases = ("LARGADA", "PERCURSO", "PARADA_FINAL", "ENTRADA_RETA", "ENTRADA_CURVA", "CIRCULANDO",
                  "SAINDO", "POS_SAIDA", "PARANDO", "FIM", "CORRIDA")
        target = self.target
        return dict(comp_phase=float(phases.index(self.phase)) if self.phase in phases else math.nan,
                    comp_heading_deg=math.degrees(self.heading), comp_odometer_m=self.odometer,
                    comp_strips=float(self.counter.count),
                    comp_strip_ahead_m=self.last_strip_ahead if math.isfinite(self.last_strip_ahead) else math.nan,
                    comp_ring_deg=math.degrees(self.ring_angle) if math.isfinite(self.ring_angle) else math.nan,
                    comp_ring_radius_m=self.model.outer if self.model.ready else math.nan,
                    comp_target=float({"esquerda": 1, "direita": 2}.get(target, target)))

    def summary(self):
        return {"prova": self.settings.prova, "fase": self.phase, "decisao": self.decision,
                "fonte": self.decision_source, "alvo": self.target, "votos": dict(self.votes),
                "faixas": self.counter.count, "eventos_faixa": self.counter.events,
                "gatilho_saida": self.exit_trigger, "rumo_graus": round(math.degrees(self.heading), 1),
                "rotatoria": None if not self.model.ready else {
                    "centro": [round(float(v), 3) for v in self.model.center],
                    "raio_fora_m": round(self.model.outer, 3),
                    "raio_ilha_m": None if not math.isfinite(self.model.inner) else round(self.model.inner, 3),
                    "pontos": self.model.inliers,
                    "angulo_saida_graus": None if not math.isfinite(self.exit_angle)
                    else round(math.degrees(self.exit_angle), 1),
                    "fonte_angulo": self.exit_angle_source},
                "odometro_m": round(self.odometer, 2), "ajustes": self.settings.__dict__}
