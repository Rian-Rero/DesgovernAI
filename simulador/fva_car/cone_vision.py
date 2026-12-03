# -*- coding: utf-8 -*-
"""Parte 3: navegacao visual entre cones e leitura do ArUco de chegada.

Cadeia de percepcao (somente a imagem da camera do carro):
  1. detect_cones      segmentacao HSV de vermelho e verde + filtro de forma
                       (cone em pe: mais alto que largo, triangulo ~50% cheio);
                       elimina as zebras do meio-fio, que sao faixas baixas.
  2. cone_ground_points base do cone (pixel mais baixo do blob) projetada no
                       chao plano z=0 com a pose da camera; soma o raio da base
                       ao longo do raio de visada (o pixel ve a borda da frente).
  3. ConeLandmarkMap   mapa de cones: associa cada observacao ao cone mais
                       proximo da mesma cor (portao de 0,5 m), media ponderada
                       por 1/d^4 (o erro da projecao cresce com d^2) e so
                       confirma depois de confirm_hits observacoes.
  4. ConeCenterPath    (cones.py) corredor entre pares de cores opostas,
                       reconstruido a partir dos cones PERCEBIDOS; onde so uma
                       borda continua (cones internos fora do campo de visao),
                       corridor_path completa a outra a largura aprendida.
  5. VisionConeNavigator  Stanley + antecipacao da curvatura (Parte 2) e PI de
                       velocidade (Parte 1); velocidade limitada pela curva,
                       pelo erro e pela distancia ate o fim do caminho conhecido
                       (sempre e possivel parar dentro do que foi visto).
  6. ArucoReader       cv2.aruco DICT_5X5_100 (IDs 0-24 da Fig. 3), mesma
                       funcao da camera do carro real; estima a distancia pelo
                       lado vertical do marcador, so aceita leituras a ate 5 m,
                       confirma o ID em 3 de 5 quadros, para a stop_distance
                       e emite o beep.
"""
from collections import deque
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .cones import ConeCenterPath
from .lateral import StanleyController, curve_speed

CONE_RADIUS = .055  # m: raio da base dos cones da cena (bbox 0,11 x 0,18 m)
# OpenCV: H em 0..179, S e V em 0..255.
RED_HSV = (((0, 120, 60), (8, 255, 255)), ((172, 120, 60), (179, 255, 255)))
GREEN_HSV = (((45, 120, 60), (80, 255, 255)),)
STATES = ('NAVEGANDO', 'APROXIMANDO', 'FREANDO', 'PARADO', 'FALHA')


@dataclass(frozen=True)
class ConeBlob:
    color: str      # 'red' ou 'green'
    u: float        # coluna do centro da base (pixel)
    v: float        # linha da base (pixel, imagem ja na orientacao normal)
    width: int
    height: int
    area: int


def _mask(hsv, ranges):
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lower, upper in ranges:
        mask |= cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
    return mask


def detect_cones(image, min_height=4, min_area=10, min_aspect=.8, fill=(.3, .9)):
    """Blobs de cones vermelhos e verdes numa imagem RGB.

    min_aspect = altura/largura minima; fill = area/(largura*altura).
    """
    hsv = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2HSV)
    blobs = []
    for color, ranges in (('red', RED_HSV), ('green', GREEN_HSV)):
        count, _, stats, _ = cv2.connectedComponentsWithStats(_mask(hsv, ranges), connectivity=8)
        for x, y, w, h, area in stats[1:count]:
            if h < min_height or area < min_area or h < min_aspect*w:
                continue
            if not fill[0] <= area/float(w*h) <= fill[1]:
                continue
            blobs.append(ConeBlob(color, x + w/2., y + h - .5, int(w), int(h), int(area)))
    return blobs


def ground_rays(pixels, shape, camera_matrix, perspective_angle, ground_z=0.):
    """Intersecao dos raios dos pixels com o plano z=ground_z (nan se invalido).

    Mesma convencao de lateral.project_ground: camera Coppelia olha em +Z, X
    para a esquerda da imagem e Y para cima; a imagem ja passou por flipud.
    """
    pixels = np.asarray(pixels, float).reshape(-1, 2)
    height, width = shape[:2]
    focal = max(width, height) / (2*math.tan(perspective_angle/2))
    matrix = np.asarray(camera_matrix, float).reshape(3, 4)
    rays = np.column_stack(((width/2 - pixels[:, 0]) / focal,
                            (height/2 - pixels[:, 1]) / focal,
                            np.ones(len(pixels)))) @ matrix[:, :3].T
    with np.errstate(divide='ignore', invalid='ignore'):
        distance = (ground_z - matrix[2, 3]) / rays[:, 2]
    points = matrix[:, 3] + rays*distance[:, None]
    points[~(np.isfinite(distance) & (distance > 0))] = np.nan
    return points


def cone_ground_points(blobs, shape, camera_matrix, perspective_angle, max_range=6.):
    """[(cor, xy no mundo, distancia horizontal ate a camera)] dentro de max_range."""
    if not blobs:
        return []
    matrix = np.asarray(camera_matrix, float).reshape(3, 4)
    points = ground_rays([(b.u, b.v) for b in blobs], shape, matrix, perspective_angle)
    observations = []
    for blob, point in zip(blobs, points):
        if not np.all(np.isfinite(point)):
            continue
        offset = point[:2] - matrix[:2, 3]
        distance = float(np.hypot(*offset))
        if distance < 1e-6 or distance > max_range:
            continue
        # O pixel mais baixo e a borda da base voltada para a camera.
        center = point[:2] + CONE_RADIUS*offset/distance
        observations.append((blob.color, center, distance + CONE_RADIUS))
    return observations


class ConeLandmarkMap:
    """Cones percebidos, fundidos ao longo do tempo (odometria da cena)."""
    def __init__(self, gate=.5, confirm_hits=3):
        if gate <= 0 or confirm_hits < 1:
            raise ValueError('gate deve ser positivo e confirm_hits >= 1.')
        self.gate, self.confirm_hits = gate, confirm_hits
        self.colors, self.sums, self.weights, self.hits, self.first_seen = [], [], [], [], []

    def __len__(self):
        return len(self.colors)

    def update(self, t, observations):
        """Retorna quantos cones passaram a ser confirmados neste quadro."""
        used, before = set(), self.confirmed_count()
        for color, xy, distance in sorted(observations, key=lambda o: o[2]):
            xy = np.asarray(xy, float)
            weight = 1. / max(distance, .5)**4
            best, best_distance = None, self.gate
            for i, c in enumerate(self.colors):
                if c != color or i in used:
                    continue
                d = float(np.hypot(*(self.sums[i]/self.weights[i] - xy)))
                if d < best_distance:
                    best, best_distance = i, d
            if best is None:
                self.colors.append(color)
                self.sums.append(weight*xy)
                self.weights.append(weight)
                self.hits.append(1)
                self.first_seen.append(t)
                used.add(len(self.colors) - 1)
            else:
                self.sums[best] = self.sums[best] + weight*xy
                self.weights[best] += weight
                self.hits[best] += 1
                used.add(best)
        return self.confirmed_count() - before

    def confirmed_count(self):
        return sum(h >= self.confirm_hits for h in self.hits)

    def confirmed(self, color):
        points = [s/w for c, s, w, h in zip(self.colors, self.sums, self.weights, self.hits)
                  if c == color and h >= self.confirm_hits]
        return np.asarray(points, float).reshape(-1, 2)


class ArucoReader:
    """Le o ArUco (DICT_5X5_100) e confirma o ID em confirm de window quadros."""
    def __init__(self, marker_m, focal_px, ids=range(25), confirm=3, window=5,
                 max_distance=5.):
        if marker_m <= 0 or focal_px <= 0 or not 1 <= confirm <= window or max_distance <= 0:
            raise ValueError('Parametros invalidos para o leitor ArUco.')
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_100)
        self.detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        self.marker_m, self.focal_px = marker_m, focal_px
        self.ids = set(int(i) for i in ids)
        self.confirm, self.max_distance = confirm, max_distance
        self.history = deque(maxlen=window)
        self.confirmed_id = None
        self.last = None  # (id, distancia [m], cantos)

    def read(self, image):
        """(id, distancia, cantos) do marcador valido mais proximo, ou None."""
        gray = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        best = None
        if ids is not None:
            for marker_id, quad in zip(ids.flatten(), corners):
                if int(marker_id) not in self.ids:
                    continue
                q = quad.reshape(4, 2)
                # Lado vertical: nao encolhe quando o marcador e visto de lado.
                side = (np.linalg.norm(q[3]-q[0]) + np.linalg.norm(q[2]-q[1])) / 2
                distance = self.focal_px*self.marker_m/max(float(side), 1e-6)
                # So vale na chegada: de longe a placa aparece por outros trechos.
                if distance > self.max_distance:
                    continue
                if best is None or distance < best[1]:
                    best = (int(marker_id), distance, q)
        self.history.append(None if best is None else best[0])
        self.last = best
        if self.confirmed_id is None and best is not None:
            if sum(i == best[0] for i in self.history) >= self.confirm:
                self.confirmed_id = best[0]
        return best


def border_extension(own, opposite, end, tangent, width, inward, max_gap=3.5, max_count=6,
                     min_separation=.5):
    """Cones virtuais da borda que falta, depois do fim do corredor de pares.

    Na curva para dentro, os cones internos saem do campo de visao (60 graus)
    antes dos externos. A partir do cone `own` mais proximo do fim do corredor,
    segue a fileira para frente (passos < max_gap, desvio < 60 graus) e poe um
    cone da outra cor a `width` metros, para dentro (inward = +1: a esquerda
    da fileira; -1: a direita). Nao cria cone a menos de min_separation de um
    cone real da outra cor (ja esta la). No grampo, todos os virtuais caem perto
    da ponta da ilha (unico cone interno): um raio maior os descartava e o
    corredor acabava antes da curva.
    """
    own, opposite = np.asarray(own, float).reshape(-1, 2), np.asarray(opposite, float).reshape(-1, 2)
    direction = np.asarray(tangent, float)[:2] / max(np.linalg.norm(tangent[:2]), 1e-9)
    end = np.asarray(end, float)[:2]
    if not len(own):
        return np.empty((0, 2))
    distance = np.hypot(*(own - end).T)
    seed = int(np.argmin(distance))
    if distance[seed] > .75*width + .5:
        return np.empty((0, 2))
    chain, used = [own[seed]], {seed}
    while len(chain) <= max_count:
        relative = own - chain[-1]
        gap = np.hypot(*relative.T)
        ahead = relative @ direction
        ok = (ahead > .3) & (gap < max_gap) & (ahead > .5*gap)
        ok[list(used)] = False
        if not ok.any():
            break
        following = int(np.flatnonzero(ok)[np.argmin(gap[ok])])
        direction = relative[following] / gap[following]
        chain.append(own[following])
        used.add(following)
    virtual = []
    for i in range(1, len(chain)):
        step = chain[min(i+1, len(chain)-1)] - chain[i-1]
        step = step / max(np.linalg.norm(step), 1e-9)
        candidate = chain[i] + inward*width*np.array([-step[1], step[0]])
        if len(opposite) and np.min(np.hypot(*(opposite - candidate).T)) < min_separation:
            continue  # ja existe um cone real da outra cor ali
        virtual.append(candidate)
    return np.asarray(virtual, float).reshape(-1, 2)


def corridor_path(red, green, front, forward, default_width=4.2):
    """Corredor de pares; se uma borda continua sozinha, completa a outra.

    Convencao da pista: vermelhos a esquerda e verdes a direita do sentido
    de percurso. Retorna (ConeCenterPath, quantidade de cones virtuais).
    """
    path = ConeCenterPath(red, green, front, forward, min_pairs=2)
    end = path.points[-1]
    tangent = end - path.points[max(0, len(path.points)-6)]
    width = float(np.median(path.widths[-40:])) if len(path.widths) else default_width
    virtual_red = border_extension(green, red, end, tangent, width, inward=+1)
    virtual_green = border_extension(red, green, end, tangent, width, inward=-1)
    count = len(virtual_red) + len(virtual_green)
    if not count:
        return path, 0
    try:
        extended = ConeCenterPath(np.vstack((red, virtual_red)), np.vstack((green, virtual_green)),
                                  front, forward, min_pairs=2)
    except ValueError:
        return path, 0
    if len(extended.points) <= len(path.points):
        return path, 0
    return extended, count


class VisionConeNavigator:
    """Navega entre os cones percebidos e para no ArUco de chegada.

    front_local: posicao do eixo dianteiro no referencial do carro. A pose do
    carro (e da camera) vem do simulador, como a odometria ideal da Parte 2.
    """
    def __init__(self, car, vref=1.5, marker_m=.3, stop_distance=1.2,
                 brake=.8, lateral_accel=.6, min_speed=.4, max_range=10.,
                 blind_limit=4., gain=1.5, softening=.5, max_rate_deg=40.):
        sim = car.sim
        self.angle = sim.getObjectFloatParam(car.cam, sim.visionfloatparam_perspective_angle)
        self.front_local = (np.asarray(sim.getObjectPosition(car.steerL, car.robot))
                            + np.asarray(sim.getObjectPosition(car.steerR, car.robot)))/2
        self.sign = car.parameters.get('steering_sign', -1.)
        self.vref, self.stop_distance, self.brake = vref, stop_distance, brake
        self.lateral_accel, self.min_speed, self.max_range = lateral_accel, min_speed, max_range
        self.blind_limit = blind_limit
        self.controller = StanleyController(gain=gain, softening=softening,
                                            max_rate=math.radians(max_rate_deg))
        self.map = ConeLandmarkMap()
        self.path, self.cumulative = None, None
        self.aruco = None
        self.marker_m = marker_m
        self.state = 'NAVEGANDO'
        self.failure = None
        self.target_heading = None
        self.blind_distance = 0.
        self.aruco_distance = math.nan
        self.beep_time = None
        self.stop_time = None
        self.image = None
        self.rebuilds = []  # (t, vermelhos, verdes, frente, direcao): reproduz offline
        self.virtual = 0    # cones sintetizados no ultimo caminho (trecho de uma borda)

    def _pose(self, car):
        matrix = np.asarray(car.sim.getObjectMatrix(car.robot, -1)).reshape(3, 4)
        return matrix[:, :3] @ self.front_local + matrix[:, 3], matrix[:, 2]

    def perceive(self, car, front, forward):
        image = car.get_image(gray=False)
        self.image = image
        if self.aruco is None:
            focal = max(image.shape[:2]) / (2*math.tan(self.angle/2))
            self.aruco = ArucoReader(self.marker_m, focal)
        blobs = detect_cones(image)
        camera = car.sim.getObjectMatrix(car.cam, -1)
        observations = cone_ground_points(blobs, image.shape, camera, self.angle, self.max_range)
        if self.map.update(car.t, observations) or self.path is None:
            red, green = self.map.confirmed('red'), self.map.confirmed('green')
            if min(len(red), len(green)) >= 2:
                self.rebuilds.append((car.t, red, green, np.asarray(front)[:2].copy(),
                                      np.asarray(forward)[:2].copy()))
                try:
                    self.path, self.virtual = corridor_path(red, green, front, forward)
                    steps = np.linalg.norm(np.diff(self.path.points, axis=0), axis=1)
                    self.cumulative = np.concatenate(([0.], np.cumsum(steps)))
                except ValueError:
                    pass  # mantem o caminho anterior ate haver cones suficientes
        marker = self.aruco.read(image)
        return blobs, observations, marker

    def __call__(self, car):
        """Um passo de controle; retorna False quando a missao terminou."""
        front, forward = self._pose(car)
        heading = math.atan2(forward[1], forward[0])
        blobs, observations, marker = self.perceive(car, front, forward)
        errors = self.path.errors(front, forward) if self.path is not None else None
        lateral = heading_error = curvature = width = remaining = math.nan
        if errors is not None:
            lateral, heading_error, width, curvature = errors
            remaining = float(self.cumulative[-1] - self.cumulative[self.path.index])
            tangent = self.path.points[min(self.path.index+1, len(self.path.points)-1)] \
                - self.path.points[self.path.index]
            self.target_heading = math.atan2(tangent[1], tangent[0])
            self.blind_distance = 0.
            anticipation = math.atan(.302*curvature)
            steer = self.controller.update(lateral, heading_error + anticipation, car.v, car.dt)
            speed = curve_speed(self.vref, curvature, lateral, heading_error,
                                min_speed=self.min_speed, lateral_accel=self.lateral_accel)
            # Sempre consegue parar antes do fim do caminho ja percebido.
            speed = min(speed, max(self.min_speed,
                                   math.sqrt(2*self.brake*max(0., remaining - .5))))
        else:
            # Sem corredor (antes do primeiro par ou depois do ultimo): mantem a
            # ultima direcao do caminho, devagar, por no maximo blind_limit metros.
            self.blind_distance += abs(car.v)*car.dt
            reference = heading if self.target_heading is None else self.target_heading
            error = math.atan2(math.sin(reference - heading), math.cos(reference - heading))
            steer = self.controller.update(0., error, car.v, car.dt)
            speed = self.min_speed
            if self.blind_distance > self.blind_limit and self.state == 'NAVEGANDO':
                self.state, self.failure = 'FALHA', 'sem cones nem ArUco a frente'
        # ArUco: confirmado -> aproxima com perfil de frenagem -> para -> beep.
        if marker is not None:
            self.aruco_distance = marker[1]
        elif math.isfinite(self.aruco_distance):
            self.aruco_distance -= abs(car.v)*car.dt  # odometria quando sai da imagem
        if self.state == 'NAVEGANDO' and self.aruco.confirmed_id is not None:
            self.state = 'APROXIMANDO'
        if self.state == 'APROXIMANDO':
            gap = self.aruco_distance - self.stop_distance
            speed = min(speed, max(.25, math.sqrt(2*self.brake*max(0., gap))))
            if gap <= 0:
                self.state = 'FREANDO'
        if self.state in ('FREANDO', 'PARADO', 'FALHA'):
            speed = 0.
            if self.state == 'FREANDO' and abs(car.v) < .05:
                self.state, self.stop_time = 'PARADO', car.t
                self.beep_time = car.t
                car.beep(0.5, silence=0.5)
                print(f'ArUco ID {self.aruco.confirmed_id} identificado; carro parado '
                      f'em t = {car.t:.2f} s.', flush=True)
        car.set_steer(self.sign*steer)
        car.set_vel(speed)
        car.log(x_front=front[0], y_front=front[1], heading_rad=heading,
                state=STATES.index(self.state), line_valid=int(errors is not None),
                cross_track_m=lateral, heading_error_rad=heading_error,
                corridor_width_m=width, curvature_m_inv=curvature, path_remaining_m=remaining,
                path_length_m=math.nan if self.cumulative is None else float(self.cumulative[-1]),
                virtual_cones=self.virtual,
                blobs_red=sum(b.color == 'red' for b in blobs),
                blobs_green=sum(b.color == 'green' for b in blobs),
                observations=len(observations),
                landmarks_red=len(self.map.confirmed('red')),
                landmarks_green=len(self.map.confirmed('green')),
                aruco_seen=np.nan if marker is None else marker[0],
                aruco_distance_m=self.aruco_distance,
                steer_geometric_rad=steer, vref_cmd=speed)
        if self.state == 'FALHA':
            return abs(car.v) > .05
        return not (self.state == 'PARADO' and car.t - self.stop_time >= 1.)
