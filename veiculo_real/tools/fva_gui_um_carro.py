# -*- coding: utf-8 -*-
#!/usr/bin/env python3
########################################
# Disciplina: Topicos em Engenharia de Controle e Automacao IV (ENG075):
# Fundamentos de Veiculos Autonomos - 2026/2
# Professores: Armando Alves Neto e Leonardo A. Mozelli
# Cursos: Engenharia de Controle e Automacao
# DELT - Escola de Engenharia
# Universidade Federal de Minas Gerais
########################################
# GUI Tkinter para envio de arquivos e execução remota em múltiplas Raspberry Pis,
# com senha SSH padrão (DEFAULT_PASS) pré-preenchida no campo.
import hashlib
import sys
import os
import re
import posixpath
import shlex
import shutil
import uuid
import platform
import subprocess
import threading
import math
import stat
import tarfile
import time
import queue
import csv
import json
import base64
import webbrowser
import urllib.request
from collections import deque
from pathlib import Path

import paramiko
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

########################################
# Configurações (ajuste aqui)
########################################
SSH_USER = "alunos"
DEFAULT_PASS = "fva2023"  # <-- coloque aqui a senha padrão desejada, ex: "rasp123"
DEFAULT_DEST = "/home/alunos/Desktop/fva"
# m/s; nos cones e a velocidade MAXIMA NAS RETAS (o carro reduz sozinho antes
# das curvas e pelo limite de visibilidade, ~1,6 m/s com curva de R = 1,5 m).
SPEED_PRESETS = ("0.7", "1.0", "1.5", "2.0", "3.0", "3.5", "4.0", "4.5", "5.0", "5.5", "6.0")
CURVE_RADII = (
    "1.2",
    "1.5",
    "2.0",
    "3.0",
)  # m: curva mais fechada da pista (--min-radius)
CURVE_ACCELS = ("0.35", "0.40", "0.45", "0.50", "0.55", "0.60")  # m/s²
STREAM_PORT = 8080  # main.py --stream


# Opcoes da missao na aba de comandos: cada uma vira um argumento do main.py.
MISSION_DEFAULTS = {
    "navigation": "cones",  # cones | line
    "speed": SPEED_PRESETS[0],
    "stream": True,  # --stream 8080 (video no navegador)
    "estimator": True,  # False: --no-estimator
    "pure_pursuit": False,  # True: --pure-pursuit (padrao do main.py: Stanley)
    "preview": True,  # False: --no-preview
    "cone_debug": True,  # False: --no-cone-debug
    "record_frames": False,  # --record-frames HZ (coleta para a rede)
    "record_hz": "3",
    "classifier": True,  # --classifier CAMINHO (rede de 19/11: 93,6% de acuracia balanceada)
    "classifier_path": "modelos/cones.onnx",
    "vision_width": "320",
    "steering_filter": "3",
    "min_radius": "1.2",  # --min-radius (so cones; 1.2 e o padrao do main.py)
    "curve_lateral_accel": "0.6",  # --curve-lateral-accel
    "curve_echo": True,  # False: --strict-ultrasonic (para em qualquer eco)
    "trim_learning": True,  # False: --no-trim-learning (trim da direcao fixo)
    "line_highcam": True,  # linha amarela com a camera alta; False: --line-classic
    "refine": True,  # False: --no-refine (base dos cones longe na imagem reduzida)
    "new_start": True,  # False: --old-start (partida como antes de 17/11, para comparar)
    "cone_map": True,  # False: --sem-mapa (mapa SLAM + tracado SVM de reserva)
    "speed_cap": False,  # True: --teto-ultrassom (teto ~2,8 m/s pela parada no ultrassom; desligado por padrao)
    "cpu_cores": True,  # False: --sem-nucleos (controle e visao sem nucleos fixos)
    "imu": True,  # False: --sem-imu (guinada pelo modelo da direcao)
    "aruco": True,  # False: --sem-aruco (placas ArUco: ID 1 = PARE)
    "path_memory": True,  # False: --memoria-tracado 0 (sem a memoria contra o esterco "pedalando")
    "max_speed": False,  # True: --politica-velocidade distancia (sem os tetos de cautela da visao)
    "two_workers": False,  # True: --auxiliares 2 (2 auxiliares da visao; controle so no nucleo 0)
    "fast_camera": False,  # True: --camera-mjpg (quadro comprimido na USB; a webcam do carro so tem 30 q/s)
    "stanley_gain": "2.5",  # --stanley-gain (ganho k do Stanley; 2.5 e o padrao do main.py)
    "racing_line": "0.15",  # --abrir-curva (m para fora antes da curva; 0.15 e o padrao do main.py)
    "mission_time": "50",  # --tempo (s): a missao acaba sozinha depois disto
    "marker_side_cm": "13",  # --placa-lado (cm na GUI): lado do quadrado preto do ArUco
    "marker_height_cm": "",  # --placa-altura (cm na GUI): altura do centro do ArUco
    "steer_left": "100",  # --esterco-esquerda (% do comando do servo nas curvas a esquerda)
    "steer_right": "100",  # --esterco-direita
    "throttle_offset": "auto",  # auto: aprendido no carro; numero: --throttle-offset fixo (comparar)
}
VISION_WIDTHS = ("0", "320", "480")
STEERING_FILTERS = ("1", "3", "5")
RECORD_RATES = ("1", "3", "5")
STANLEY_GAINS = ("1.0", "1.5", "2.0", "2.5", "3.0", "3.5")
RACING_LINES = ("0", "0.05", "0.10", "0.15", "0.20", "0.25")
MISSION_TIMES = ("30", "50", "60", "120", "180", "300", "600")
STEER_SCALES = ("80", "85", "90", "95", "100", "105", "110")
THROTTLE_OFFSETS = ("auto", "0.24", "0.28", "0.30", "0.32", "0.34", "0.36", "0.40")
CONE_ONLY_OPTIONS = (
    "estimator",
    "pure_pursuit",
    "preview",
    "cone_debug",
    "record_frames",
    "classifier",
    "curve_echo",
    "refine",
    "cone_map",
    "aruco",
    "path_memory",
    "max_speed",
    "two_workers",
)
LINE_ONLY_OPTIONS = ("line_highcam",)


def build_main_command(options: dict) -> str:
    """Linha do main.py com as opcoes marcadas (padroes de MISSION_DEFAULTS).

    Opcoes so dos cones sao ignoradas na linha amarela; pure pursuit e previa
    de curva dependem do estimador (sem ele o main.py ja usa o Stanley).
    """
    o = {**MISSION_DEFAULTS, **options}
    parts = [
        "python3 -u main.py",
        f"--navigation {o['navigation']}",
        f"--vision-width {o['vision_width']}",
        f"--steering-filter {o['steering_filter']}",
        f"--speed {o['speed']}",
    ]
    try:
        curve_accel = float(str(o["curve_lateral_accel"]).replace(",", "."))
    except ValueError:
        curve_accel = 0.0
    if 0 < curve_accel < float("inf") and curve_accel != float(
        MISSION_DEFAULTS["curve_lateral_accel"]
    ):
        parts.append(f"--curve-lateral-accel {curve_accel:g}")
    try:
        seconds = float(str(o.get("mission_time", "")).replace(",", "."))
    except ValueError:
        seconds = None
    if seconds is not None and seconds > 0:
        parts.append(f"--tempo {seconds:g}")
    if o["stream"]:
        parts.append(f"--stream {STREAM_PORT}")
    if o["navigation"] == "line" and not o["line_highcam"]:
        parts.append("--line-classic")
    if o["navigation"] == "cones":
        if not o["estimator"]:
            parts.append("--no-estimator")
        else:
            if o["pure_pursuit"]:
                parts.append("--pure-pursuit")
            if not o["preview"]:
                parts.append("--no-preview")
        if not o["cone_debug"]:
            parts.append("--no-cone-debug")
        if not o["curve_echo"]:
            parts.append("--strict-ultrasonic")
        if not o["trim_learning"]:
            parts.append("--no-trim-learning")
        if o["record_frames"]:
            parts.append(f"--record-frames {o['record_hz']}")
        if str(o["min_radius"]) != MISSION_DEFAULTS["min_radius"]:
            parts.append(f"--min-radius {o['min_radius']}")
        if o["classifier"] and str(o["classifier_path"]).strip():
            parts.append(
                f"--classifier {shlex.quote(str(o['classifier_path']).strip())}"
            )
        if not o["refine"]:
            parts.append("--no-refine")
        if o["estimator"] and not o["cone_map"]:
            parts.append("--sem-mapa")
        if not o["aruco"]:
            parts.append("--sem-aruco")
        if o["estimator"] and not o["path_memory"]:
            parts.append("--memoria-tracado 0")
        if o["estimator"] and o.get("max_speed"):
            parts.append("--politica-velocidade distancia")
        if o.get("two_workers"):
            parts.append("--auxiliares 2")
    if o["speed_cap"]:
        parts.append("--teto-ultrassom")
    if o.get("fast_camera"):
        parts.append("--camera-mjpg")
    if not o["cpu_cores"]:
        parts.append("--sem-nucleos")
    if not o["imu"]:
        parts.append("--sem-imu")
    if o["navigation"] == "cones" and not o["pure_pursuit"]:
        try:
            gain = float(str(o["stanley_gain"]).replace(",", "."))
        except ValueError:
            gain = None
        if (
            gain is not None
            and 0 < gain <= 10
            and abs(gain - float(MISSION_DEFAULTS["stanley_gain"])) > 1e-9
        ):
            parts.append(f"--stanley-gain {gain:g}")
    if o["navigation"] == "cones":
        try:
            racing = float(str(o["racing_line"]).replace(",", "."))
        except ValueError:
            racing = None
        if (
            racing is not None
            and 0 <= racing <= 0.5
            and abs(racing - float(MISSION_DEFAULTS["racing_line"])) > 1e-9
        ):
            parts.append(f"--abrir-curva {racing:g}")
        for key, flag, low, high in (
            ("marker_side_cm", "--placa-lado", 2.0, 50.0),
            ("marker_height_cm", "--placa-altura", 0.0, 20.0),
        ):
            try:
                value = float(str(o.get(key, "")).replace(",", "."))
            except ValueError:
                continue
            if low <= value <= high:
                parts.append(f"{flag} {value/100:g}")
    for key, flag in (
        ("steer_left", "--esterco-esquerda"),
        ("steer_right", "--esterco-direita"),
    ):
        try:
            value = float(str(o[key]).replace(",", "."))
        except ValueError:
            value = None
        if value is not None and 50 <= value <= 150 and abs(value - 100.0) > 1e-9:
            parts.append(f"{flag} {value:g}")
    if not o["new_start"]:
        parts.append("--old-start")  # ja traz o acelerador antigo
    else:
        try:  # campo editavel: texto invalido (digitando) fica no padrao
            offset = float(str(o["throttle_offset"]).replace(",", "."))
        except ValueError:
            offset = None
        if (
            offset is not None and 0 <= offset <= 0.6
        ):  # "auto" (ou invalido): aprendido no carro
            parts.append(f"--throttle-offset {offset:g}")
    return " ".join(parts)


# Aba Competicao (Copa FVA 2026/2): provas 1 e 2 do caderno de regras.
# Cada campo vira um argumento do main.py (grupo "Copa FVA" do --help).
COMPETITION_DEFAULTS = {
    "prova": "1",
    "speed": "1.0",            # --speed: teto nas retas (m/s)
    "time": "120",             # --tempo: a contagem comeca na largada (a espera nao conta)
    "start_near": "0.6",       # --largada-perto: obstaculo presente ate (m)
    "start_confirm": "0.25",   # --largada-confirma: retirado por (s)
    "obstacle_stop": False,    # --parar-obstaculo: parar por obstaculo na volta
    "branch_default": "esquerda",  # --ramo-padrao (prova 1, sem placa)
    "stop_before_cm": "15",    # --parar-antes (prova 1): frente do carro antes da placa ID 0
    "exit_default": "1",       # --saida-padrao (prova 2, sem placa)
    "roundabout_speed": "0.6", # --vel-rotatoria (03/12: 1,0 saiu batendo)
    "maneuver_speed": "0.6",   # --vel-manobra (entrada e saida)
    "lane_width": "1.28",      # --largura-faixa: medida na pista da Copa 03/12 (1,25-1,30 m)
    "start_gap": "1.0",        # --largada-borda: medido na pista da Copa 03/12
    "entry_straight": "auto",  # --entrada-reta (auto = largada-borda - 0,15 m)
    "entry_angle": "60",       # --entrada-angulo
    "entry_radius": "1.0",     # --entrada-raio
    "exit_lead": "0.10",       # --saida-antecipa
    "exit_radius": "1.15",     # --saida-raio
    "after_exit": "5.0",       # --apos-saida (maximo; para 1 m depois do fim dos cones do acesso)
    "count": "ambos",          # --contagem
    "strip_sat": "45",         # --faixa-saturacao
    "circle": True,            # False: --sem-circulo
    # Simulador local (tools/pista_competicao.py): medidas da pista de verdade.
    "sim_width": "0.9",        # prova 1: largura da pista
    "sim_island": "0.85",      # prova 2: raio da ilha (a largura e a largada sao os campos da prova)
    "sim_all_exits": False,    # prova 2: simula as 4 saidas (senao so a "sem placa")
    "sim_hide_island": False,  # prova 2: camera nunca ve a ilha (pior caso)
}
COMPETITION_FLAGS = {
    1: (("branch_default", "--ramo-padrao", str), ("stop_before_cm", "--parar-antes", lambda v: f"{float(v)/100:g}")),
    3: (),
    4: (),
    2: (("exit_default", "--saida-padrao", str), ("roundabout_speed", "--vel-rotatoria", float),
        ("maneuver_speed", "--vel-manobra", float), ("lane_width", "--largura-faixa", float),
        ("start_gap", "--largada-borda", float),
        ("entry_straight", "--entrada-reta", float), ("entry_angle", "--entrada-angulo", float),
        ("entry_radius", "--entrada-raio", float), ("exit_lead", "--saida-antecipa", float),
        ("exit_radius", "--saida-raio", float), ("after_exit", "--apos-saida", float),
        ("count", "--contagem", str), ("strip_sat", "--faixa-saturacao", lambda v: str(int(float(v))))),
}
# Chaves do CompetitionSettings no simulador para os campos da prova 2.
COMPETITION_SIM_KEYS = {
    "roundabout_speed": "roundabout_speed", "maneuver_speed": ("entry_speed", "exit_speed"),
    "lane_width": "lane_width_m", "start_gap": "start_gap_m", "entry_straight": "entry_straight_m",
    "entry_angle": "entry_turn_deg",
    "entry_radius": "entry_radius_m", "exit_lead": "exit_lead_m", "exit_radius": "exit_radius_m",
    "after_exit": "after_exit_m", "count": "count_mode",
}
# Campos que aceitam "auto" (o carro calcula; a opcao nao vai na linha).
COMPETITION_AUTO = ("entry_straight",)
# Linha final do otimizador (tools/pista_competicao.py --otimizar).
COMPETITION_BEST_RE = re.compile(r"RECOMENDADO\s+(.*?)\s*\|\s*(.*)")
# Chave do CompetitionSettings -> campo da aba (para aplicar a recomendacao).
COMPETITION_FROM_SETTINGS = {"entry_straight_m": "entry_straight", "entry_turn_deg": "entry_angle",
                             "exit_lead_m": "exit_lead"}
COMPETITION_LINE_RE = re.compile(r"PROVA\s+(\d)\s*\|\s*([A-Z_]+)\s*\|\s*(.*)")
# Etapas mostradas na aba (rotulo, fases do CompetitionController que caem nela).
COMPETITION_STEPS = {
    1: (("Largada", ("LARGADA",)), ("Percurso", ("PERCURSO",)), ("Parada", ("PARADA_FINAL",)),
        ("Fim", ("FIM",))),
    2: (("Largada", ("LARGADA",)), ("Entrada", ("ENTRADA_RETA", "ENTRADA_CURVA")),
        ("Rotatória", ("CIRCULANDO",)), ("Saída", ("SAINDO",)), ("Acesso", ("POS_SAIDA", "PARANDO")),
        ("Fim", ("FIM",))),
    3: (("Largada", ("LARGADA",)), ("Corrida", ("CORRIDA",))),
    4: (("Largada", ("LARGADA",)), ("Corrida", ("CORRIDA",))),
}
# Fase do main.py -> (titulo grande, cor).
COMPETITION_PHASES = {
    "LARGADA": ("Aguardando a largada", "#d98c00"),
    "PERCURSO": ("Na pista", "#1a8f47"),
    "PARADA_FINAL": ("Parado na placa PARE", "#1f6fd1"),
    "ENTRADA_RETA": ("Entrando na rotatória", "#1a8f47"),
    "ENTRADA_CURVA": ("Entrando na rotatória", "#1a8f47"),
    "CIRCULANDO": ("Circulando", "#1a8f47"),
    "SAINDO": ("Saindo da rotatória", "#1a8f47"),
    "POS_SAIDA": ("Seguindo o acesso", "#1a8f47"),
    "PARANDO": ("Parando", "#1f6fd1"),
    "FIM": ("Prova concluída", "#1f6fd1"),
    "CORRIDA": ("Correndo", "#1a8f47"),
}
COMPETITION_TITLES = {"1": "Prova 1 · Bifurcação", "2": "Prova 2 · Rotatória", "3": "Prova 3 · Corrida", "4": "Prova 4 · Corrida invertida"}
COMPETITION_DECISION_RE = re.compile(r"placa ArUco (\d) confirmada[^:]*:\s*(ramo da \w+|saida \d)")
COMPETITION_DEFAULT_RE = re.compile(r"usando a saida padrao (\d)")
COMPETITION_SIM_RE = re.compile(r"(\d+)/(\d+) tentativas corretas; toques no total: (\d+)")


def competition_step_index(prova, phase) -> int:
    """Indice da etapa (COMPETITION_STEPS) da fase, ou -1."""
    for index, (_, phases) in enumerate(COMPETITION_STEPS.get(int(prova), ())):
        if phase in phases:
            return index
    return -1


def parse_competition_decision(line: str):
    """Texto da decisao (placa lida ou saida padrao) numa linha do main.py, ou None."""
    clean = ANSI_ESCAPE_RE.sub("", line)
    match = COMPETITION_DECISION_RE.search(clean)
    if match:
        target = match.group(2).replace("saida", "saída")
        return f"Placa ID {match.group(1)} → {target}"
    match = COMPETITION_DEFAULT_RE.search(clean)
    if match:
        return f"Sem placa → saída {match.group(1)} (padrão)"
    return None


def _is_auto(value) -> bool:
    return str(value).strip().lower() in ("", "auto")


def parse_competition_best(line: str):
    """({campo da aba: valor}, resumo) da linha RECOMENDADO do otimizador, ou None."""
    match = COMPETITION_BEST_RE.search(ANSI_ESCAPE_RE.sub("", line))
    if not match:
        return None
    values = {}
    for item in match.group(1).split():
        key, _, value = item.partition("=")
        if key in COMPETITION_FROM_SETTINGS:
            values[COMPETITION_FROM_SETTINGS[key]] = value
    return values, match.group(2).strip()


def _number(value, cast=float):
    """Valor do campo (virgula ou ponto) convertido, ou ValueError."""
    return cast(str(value).strip().replace(",", "."))


def build_competition_command(competition: dict, mission: dict = None) -> str:
    """Linha do main.py para a prova: as opcoes da aba Comandos (classificador,
    ganho, camera...) com a velocidade e o tempo da prova, mais os ajustes dela.
    Campo invalido levanta ValueError com o nome do campo."""
    c = {**COMPETITION_DEFAULTS, **(competition or {})}
    prova = int(c["prova"])
    if prova not in (1, 2, 3, 4):
        raise ValueError("Prova deve ser 1, 2, 3 ou 4")
    if prova in (3, 4):
        # Corrida: as opcoes da aba Comandos como estao (igual ao main.py), so a largada.
        options = {**MISSION_DEFAULTS, **(mission or {}),
                   "speed": f"{_number(c['speed']):g}", "mission_time": f"{_number(c['time']):g}"}
    else:
        options = {**MISSION_DEFAULTS, **(mission or {}), "navigation": "cones", "aruco": True,
                   "speed": f"{_number(c['speed']):g}", "mission_time": f"{_number(c['time']):g}"}
    parts = [build_main_command(options), f"--prova {prova}",
             f"--largada-perto {_number(c['start_near']):g}",
             f"--largada-confirma {_number(c['start_confirm']):g}"]
    for key, flag, cast in COMPETITION_FLAGS[prova]:
        if key in COMPETITION_AUTO and _is_auto(c[key]):
            continue
        try:
            value = cast(c[key]) if cast is str else cast(str(c[key]).replace(",", "."))
        except ValueError:
            raise ValueError(f"Campo invalido: {key} = {c[key]!r}") from None
        parts.append(f"{flag} {value:g}" if isinstance(value, float) else f"{flag} {value}")
    if prova == 2 and not c.get("circle", True):
        parts.append("--sem-circulo")
    if c.get("obstacle_stop"):
        parts.append("--parar-obstaculo")
    return " ".join(parts)


def competition_sim_command(competition: dict, python: str = sys.executable, seeds: int = 2,
                            optimize: bool = False) -> list:
    """argv do simulador local (tools/pista_competicao.py) com os ajustes da aba.
    Prova 2: a largura da faixa e a largada sao as MESMAS medidas que vao para o carro.
    optimize: procura a entrada e a antecipacao da saida (--otimizar)."""
    c = {**COMPETITION_DEFAULTS, **(competition or {})}
    prova = int(c["prova"])
    if prova in (3, 4):
        raise ValueError(f"A prova {prova} (corrida) não tem simulador: é o main.py normal")
    width = _number(c["sim_width"]) if prova == 1 else (_number(c["lane_width"]) or .9)
    argv = [python, "-u", "tools/pista_competicao.py", "--prova", str(prova),
            "--sementes", str(int(3 if optimize else seeds)),
            "--largura", f"{width:g}", "--speed", f"{_number(c['speed']):g}"]
    if prova == 2:
        argv += ["--raio-ilha", f"{_number(c['sim_island']):g}", "--largada-borda", f"{_number(c['start_gap']):g}"]
        if optimize:
            argv.append("--otimizar")
        else:
            argv += ["--saida", *(("1", "2", "3", "4") if c.get("sim_all_exits")
                                  else (str(int(c["exit_default"])),))]
        if c.get("sim_hide_island"):
            argv.append("--sem-ilha")
        for key, target in COMPETITION_SIM_KEYS.items():
            if key in COMPETITION_AUTO and _is_auto(c[key]):
                continue
            value = c[key] if key == "count" else f"{_number(c[key]):g}"
            for name in (target if isinstance(target, tuple) else (target,)):
                argv += ["--set", f"{name}={value}"]
        if not c.get("circle", True):
            argv += ["--set", "roundabout_model=false"]
    return argv


def parse_competition_line(line: str):
    """(prova, fase, situacao) da linha "PROVA N | FASE | ..." do main.py, ou None."""
    match = COMPETITION_LINE_RE.search(ANSI_ESCAPE_RE.sub("", line))
    if not match:
        return None
    return int(match.group(1)), match.group(2), match.group(3).strip()


def with_main_command(command: str, main_line: str) -> str:
    """Troca as linhas que executam main.py pela nova; sem nenhuma, poe no inicio."""
    lines = command.splitlines()
    replaced = [
        main_line if re.search(r"\bmain\.py\b", line) else line for line in lines
    ]
    if replaced == lines and not any(
        re.search(r"\bmain\.py\b", line) for line in lines
    ):
        replaced = [main_line] + [line for line in lines if line.strip()]
    return "\n".join(replaced)


def with_speed(command: str, speed: str) -> str:
    """Troca --speed/--fast das linhas que executam main.py, sem tocar nas demais."""
    lines = []
    for line in command.splitlines():
        if re.search(r"\bmain\.py\b", line):
            line = re.sub(r"\s+--speed(?:=|\s+)\S+|\s+--fast\b", "", line).rstrip()
            line += f" --speed {speed}"
        lines.append(line)
    return "\n".join(lines)


# Colunas extras do car.csv no modo cones (main.py), lidas quando existirem.
CONE_COLUMNS = (
    "cone_green_count",
    "cone_red_count",
    "line_valid",
    "line_hold",
    "cone_segment",
    "cross_track_m",
    "curvature_m_inv",
)

MACS_CARS = {
    "verde": "2c:cf:67:1c:29:4a",
    "vermelho": "d8:3a:dd:f1:8a:4f",
    "roxo": "2c:cf:67:1c:29:07",
}

COLORS = {"verde": "#00cc00", "vermelho": "#cc0000", "roxo": "#8000cc"}

CAR_ICON = "🚗 "

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
# Cores dos codigos ANSI (normais e brilhantes) nos terminais da GUI.
ANSI_CODE_TAGS = {
    "30": "ansi_black", "31": "ansi_red", "32": "ansi_green", "33": "ansi_yellow",
    "34": "ansi_blue", "35": "ansi_magenta", "36": "ansi_cyan", "37": "ansi_white",
    "90": "ansi_black", "91": "ansi_red", "92": "ansi_green", "93": "ansi_yellow",
    "94": "ansi_blue", "95": "ansi_magenta", "96": "ansi_cyan", "97": "ansi_white",
}
ANSI_TAG_COLORS = {
    "ansi_black": "#555555", "ansi_red": "#ff5555", "ansi_green": "#55ff55", "ansi_yellow": "#ffff55",
    "ansi_blue": "#5555ff", "ansi_magenta": "#ff55ff", "ansi_cyan": "#55ffff", "ansi_white": "white",
}


def write_ansi(widget, text, tag=None):
    """Acrescenta a linha num Text (estado disabled) com as cores ANSI e, se dado,
    mais um tag na linha inteira (destaque)."""
    widget.configure(state="normal")
    current = None
    position = 0

    def insert(part):
        tags = tuple(t for t in (current, tag) if t)
        widget.insert("end", part, tags) if tags else widget.insert("end", part)

    for match in ANSI_ESCAPE_RE.finditer(text):
        if match.start() > position:
            insert(text[position:match.start()])
        for code in match.group()[2:-1].split(";"):
            if code in ("0", ""):
                current = None
            elif code in ANSI_CODE_TAGS:
                current = ANSI_CODE_TAGS[code]
        position = match.end()
    if position < len(text):
        insert(text[position:])
    widget.insert("end", "\n", (tag,) if tag else ())
    widget.see("end")
    widget.configure(state="disabled")
VISION_QPS_RE = re.compile(r"\bvis[aã]o\s*=\s*(\d+(?:\.\d+)?)\s*fps\b", re.IGNORECASE)

# Saida de cada comando/teste remoto fica NO CARRO, dentro de logs/ (o que o
# "Coletar Dados" baixa): logs/terminal/<AAAA-MM-DD>/<HHhMMmSS>_<o-que-rodou>.log
# A hora e a do notebook: no hotspot, sem internet, o relogio do Pi pode estar errado.
REMOTE_TERMINAL_DIR = "logs/terminal"
# Logs antigos (antes de logs/terminal), recuperados pelo Coletar Dados.
LEGACY_TMP_LOGS = re.compile(r"^fva_(gui|teste|camera_http)_[0-9a-f]+\.log$")


def _slug(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z._]+", "-", text).strip("-._").lower() or "comando"


def remote_log_path(workdir: str, label: str, now=None):
    """(pasta, arquivo) do log no carro para um comando com este rotulo."""
    now = time.localtime() if now is None else now
    folder = posixpath.join(
        workdir, REMOTE_TERMINAL_DIR, time.strftime("%Y-%m-%d", now)
    )
    return folder, posixpath.join(
        folder, f"{time.strftime('%Hh%Mm%S', now)}_{label}.log"
    )


# Missao em andamento no carro (main.py MISSION_*_FILE).
MISSION_PID_FILE = "/tmp/fva_missao.pid"
MISSION_CMD_FILE = "/tmp/fva_missao.cmd"
MISSION_ACK_FILE = "/tmp/fva_missao.ack"
MISSION_SIGNALS = {"encerrar": "SIGTERM", "liberar": "SIGUSR1"}
# Saida do comando remoto: 0 o carro confirmou; 2 nenhuma missao rodando;
# 4 sem confirmacao, mas o sinal foi enviado (codigo antigo no carro?).
MISSION_OK, MISSION_NONE, MISSION_SIGNAL_ONLY = 0, 2, 4


def mission_command(
    action: str,
    pid_file: str = MISSION_PID_FILE,
    cmd_file: str = MISSION_CMD_FILE,
    ack_file: str = MISSION_ACK_FILE,
    wait_s: float = 3.0,
) -> str:
    """Comando (no carro) que pede `action` a missao e espera a confirmacao dela.

    1. Acha o main.py: pelo arquivo de PID; sem ele (main.py antigo, que nao o
       grava), pelos processos em execucao (/proc). Sem nenhum: diz o que viu.
    2. Escreve "<acao> <codigo>" no arquivo de comando (o laco de controle le a
       cada 0,1 s) e espera "<codigo> <resposta>".
    3. Sem resposta em wait_s: sinal de reserva. "liberar" (SIGUSR1) so vai se o
       processo trata esse sinal: num main.py antigo ele mataria o programa
       sem parar os motores direito.
    Imprime "PID resposta"."""
    signal_name = MISSION_SIGNALS[action]
    code = (
        "import os, signal, sys, time, uuid\n"
        "def is_mission(pid):\n"
        "    try:\n"
        "        cmdline = open('/proc/%d/cmdline' % pid, 'rb').read().split(b'\\0')\n"
        "    except OSError:\n"
        "        return False\n"
        "    return any(part.endswith(b'main.py') for part in cmdline) and b'python' in b' '.join(cmdline)\n"
        "pid, source = None, ''\n"
        "try:\n"
        f"    candidate = int(open({pid_file!r}).read().split()[0])\n"
        "    if is_mission(candidate):\n"
        "        pid, source = candidate, 'arquivo de PID'\n"
        "    else:\n"
        f"        source = 'o arquivo {pid_file} aponta para um processo que ja acabou'\n"
        "except (OSError, ValueError, IndexError):\n"
        f"    source = 'sem o arquivo {pid_file} (main.py antigo ou missao ainda iniciando)'\n"
        "if pid is None:\n"
        "    found = sorted((p for p in (int(n) for n in os.listdir('/proc') if n.isdigit())\n"
        "                    if p != os.getpid() and is_mission(p)), reverse=True)\n"
        "    if not found:\n"
        "        print(0, 'nenhum main.py rodando no carro; ' + source)\n"
        f"        sys.exit({MISSION_NONE})\n"
        "    pid, source = found[0], source + '; achado pelos processos'\n"
        "nonce = uuid.uuid4().hex[:8]\n"
        f"tmp = {cmd_file!r} + '.tmp'\n"
        f"open(tmp, 'w').write({action!r} + ' ' + nonce + '\\n')\n"
        f"os.replace(tmp, {cmd_file!r})\n"
        f"deadline = time.time() + {float(wait_s)!r}\n"
        "while time.time() < deadline:\n"
        "    try:\n"
        f"        answer = open({ack_file!r}).read().strip()\n"
        "    except OSError:\n"
        "        answer = ''\n"
        "    if answer.startswith(nonce):\n"
        "        print(pid, answer[len(nonce):].strip())\n"
        f"        sys.exit({MISSION_OK})\n"
        "    time.sleep(.05)\n"
        "try:\n"
        f"    os.remove({cmd_file!r})\n"
        "except OSError:\n"
        "    pass\n"
        "caught = 0\n"
        "try:\n"
        "    for line in open('/proc/%d/status' % pid):\n"
        "        if line.startswith('SigCgt:'):\n"
        "            caught = int(line.split()[1], 16)\n"
        "except OSError:\n"
        "    pass\n"
        f"number = int(signal.{signal_name})\n"
        "if not caught >> (number - 1) & 1:\n"
        "    print(pid, 'o main.py rodando (' + source + ') nao responde a este botao: e o codigo antigo;'\n"
        "          ' envie os arquivos para o carro')\n"
        "    sys.exit(3)\n"
        "try:\n"
        f"    os.kill(pid, signal.{signal_name})\n"
        "except OSError as error:\n"
        "    print(pid, 'sem resposta e sem permissao para sinalizar:', error)\n"
        "    sys.exit(1)\n"
        "print(pid, 'sem resposta do laco de controle (' + source + '); sinal enviado')\n"
        f"sys.exit({MISSION_SIGNAL_ONLY})\n"
    )
    return f"python3 -c {shlex.quote(code)}"


def mission_signal_command(action: str, pid_file: str = MISSION_PID_FILE) -> str:
    """So o sinal, sem esperar o laco de controle (mantido para comparacao)."""
    signal_name = MISSION_SIGNALS[action]
    code = (
        "import os, signal, sys\n"
        "try:\n"
        f"    pid = int(open({pid_file!r}).read().split()[0])\n"
        "    cmdline = open('/proc/%d/cmdline' % pid, 'rb').read()\n"
        "except (OSError, ValueError, IndexError):\n"
        "    sys.exit(2)\n"
        "if b'main.py' not in cmdline:\n"
        "    sys.exit(2)\n"
        f"os.kill(pid, signal.{signal_name})\n"
        "print(pid)\n"
    )
    return f"python3 -c {shlex.quote(code)}"


def mission_alive_command(pid: int) -> str:
    """Comando que sai com 0 enquanto o processo `pid` existe."""
    return f"test -d /proc/{int(pid)}"


def command_label(command: str) -> str:
    """Nome curto e legivel do que o comando roda (para o nome do arquivo de log)."""
    try:
        argv = shlex.split(command)
    except ValueError:
        argv = command.split()
    if not argv:
        return "comando"
    joined = " ".join(argv)
    script = next((Path(a).stem for a in argv if a.endswith(".py")), None)
    if script == "main":
        options = {}
        for index, arg in enumerate(argv):
            if arg.startswith("--"):
                following = argv[index + 1] if index + 1 < len(argv) else ""
                options[arg] = "" if following.startswith("--") else following
        navigation = {"line": "linha"}.get(options.get("--navigation"), "cones")
        parts = ["missao", navigation]
        if "--fast" in options:
            parts.append("1.5ms")
        elif options.get("--speed"):
            parts.append(f"{options['--speed']}ms")
        if navigation == "cones":
            if "--no-estimator" in options:
                parts.append("sem-estimador")
            else:
                parts.append(
                    "purepursuit" if "--pure-pursuit" in options else "stanley"
                )
                if "--no-preview" in options:
                    parts.append("sem-previa")
            if "--record-frames" in options:
                parts.append("gravando")
            if "--classifier" in options and options["--classifier"].lower() != "none":
                parts.append("rede")
            if "--no-refine" in options:
                parts.append("sem-refino")
            if "--sem-mapa" in options:
                parts.append("sem-mapa")
        if "--teto-ultrassom" in options:
            parts.append("teto-ultrassom")
        if "--camera-mjpg" in options:
            parts.append("camera-mjpg")
        if "--sem-imu" in options:
            parts.append("sem-imu")
        if "--sem-aruco" in options:
            parts.append("sem-aruco")
        if options.get("--memoria-tracado") in ("0", "0.0"):
            parts.append("sem-memoria")
        if options.get("--politica-velocidade") == "distancia":
            parts.append("velocidade-max")
        if options.get("--auxiliares") == "2":
            parts.append("2aux")
        if "--old-start" in options:
            parts.append("partida-antiga")
        elif options.get("--throttle-offset"):
            parts.append(f"acel{options['--throttle-offset']}")
        return "_".join(parts)
    if "unittest" in argv:
        return "testes_unitarios"
    if script:
        return _slug(script)
    return _slug(
        Path(argv[0]).name
        if argv[0] not in ("sudo", "nohup") or len(argv) < 2
        else argv[1]
    )


# ---------------------------------------------------------------- envio incremental
# Envia so CODIGO. Fica de fora (em qualquer nivel da pasta):
#  - lixo do Python/sistema;
#  - pastas de DADOS: logs, experimentos (Coletar Dados), ensaios copiados, fotos,
#    conjuntos de treino... pelo nome, por terem nome de data (20261023_091339,
#    2026-11-10) ou por conterem arquivos de ensaio (car.csv, cones_debug.jsonl);
#  - arquivos de dados (.csv, .jsonl, .npz, .zip, .jpg, videos, .log).
# Codigo, calibracao (.json), modelos (.onnx/.pt), firmware (.ino) e scripts vao.
SYNC_SKIP_DIRS = {
    "__pycache__",
    ".git",
    ".pytest_cache",
    ".mypy_cache",
    ".idea",
    ".vscode",
    "venv",
    ".venv",
    "node_modules",
    "__MACOSX",
}
SYNC_DATA_DIR_WORDS = (
    "log",
    "experimento",
    "ajuste_camera",
    "frames",
    "recorte",
    "dataset",
    "coleta",
    "ensaio",
    "download",
    "captura",
    "gravac",
)
SYNC_DATA_DIR_DATE = re.compile(r"^\d{8}_\d{4,6}|^\d{4}-\d{2}-\d{2}")
SYNC_RUN_FILES = {
    "car.csv",
    "cones_debug.jsonl",
    "cones_summary.json",
    "vision_status.json",
}
SYNC_SKIP_SUFFIXES = (
    ".pyc",
    ".pyo",
    ".swp",
    ".csv",
    ".jsonl",
    ".npz",
    ".npy",
    ".zip",
    ".tar",
    ".gz",
    ".7z",
    ".rar",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".log",
    ".bag",
    ".h264",
    ".pdf",
)
SYNC_SKIP_FILES = {".DS_Store", "Thumbs.db"}
# Compatibilidade: pastas de dados do carro que nunca sao apagadas nem enviadas.
SYNC_SKIP_TOP_DIRS = {"logs", "experimentos", "ajuste_camera"}


def is_data_dir(name: str, path: str = None) -> bool:
    """Pasta de dados (nao vai para o carro)? Pelo nome ou pelo conteudo."""
    lower = name.lower()
    if any(word in lower for word in SYNC_DATA_DIR_WORDS) or SYNC_DATA_DIR_DATE.match(
        name
    ):
        return True
    if path is not None:
        try:
            return any(entry in SYNC_RUN_FILES for entry in os.listdir(path))
        except OSError:
            return False
    return False


def local_tree(local_dir: str, skipped: dict = None) -> dict:
    """{caminho relativo posix: (tamanho, mtime inteiro, caminho local)} do que deve ir ao carro.

    skipped (opcional) recebe {'pastas': [...], 'arquivos': n, 'bytes': n} do que ficou de fora.
    """
    files = {}
    if skipped is not None:
        skipped.update(pastas=[], arquivos=0, bytes=0)

    def skip_tree(path):
        if skipped is None:
            return
        for root, _, names in os.walk(path):
            for name in names:
                try:
                    skipped["bytes"] += os.path.getsize(os.path.join(root, name))
                    skipped["arquivos"] += 1
                except OSError:
                    pass

    for root, dirs, names in os.walk(local_dir):
        rel_root = os.path.relpath(root, local_dir)
        top = rel_root == "."
        keep = []
        for d in sorted(dirs):
            if d in SYNC_SKIP_DIRS:
                continue
            path = os.path.join(root, d)
            if is_data_dir(d, path):
                if skipped is not None:
                    skipped["pastas"].append(
                        d if top else posixpath.join(*rel_root.split(os.sep), d)
                    )
                skip_tree(path)
                continue
            keep.append(d)
        dirs[:] = keep
        for name in names:
            if name in SYNC_SKIP_FILES or name.lower().endswith(SYNC_SKIP_SUFFIXES):
                if (
                    skipped is not None
                    and not name.endswith((".pyc", ".pyo"))
                    and name not in SYNC_SKIP_FILES
                ):
                    skipped["arquivos"] += 1
                    try:
                        skipped["bytes"] += os.path.getsize(os.path.join(root, name))
                    except OSError:
                        pass
                continue
            path = os.path.join(root, name)
            if not os.path.isfile(path):
                continue
            info = os.stat(path)
            rel = name if top else posixpath.join(*rel_root.split(os.sep), name)
            files[rel] = (info.st_size, int(info.st_mtime), path)
    return files


def numba_script(workdir: str, install: bool) -> str:
    """Script do carro: (instala o numba e) compila a deteccao (tools/cone_kernels.py).

    Saidas: 0 compilado; 2 numba ausente (e nao instalado); 3 pasta inexistente.
    O pip do Raspberry Pi OS recusa instalar no Python do sistema
    (externally-managed): tenta normal e, se falhar, com --break-system-packages
    (so no usuario, --user)."""
    lines = [f"cd {shlex.quote(workdir)} || exit 3"]
    if install:
        lines += [
            'if ! python3 -c "import numba" 2>/dev/null; then',
            '  echo "Instalando numba no carro (alguns minutos)..."',
            "  python3 -m pip install --user numba 2>&1 | tail -n 2",
            '  python3 -c "import numba" 2>/dev/null || '
            "python3 -m pip install --user --break-system-packages numba 2>&1 | tail -n 2",
            "fi",
        ]
    lines += [
        'python3 -c "import numba" 2>/dev/null || { echo SEM_NUMBA; exit 2; }',
        "python3 tools/cone_kernels.py",
    ]
    return "\n".join(lines)


def prepare_numba(client, workdir: str, log, install=False, timeout=900.):
    """Compila (e, com install, instala) a deteccao com numba no carro; True se compilou.

    Chamado depois de cada envio de codigo (so compila: a 1a volta nao espera a
    compilacao) e pelo botao "Numba: instalar e compilar"."""
    command = "bash -lc " + shlex.quote(numba_script(workdir, install))
    try:
        _, out, err = client.exec_command(command, timeout=timeout)
        text = _output_text(out).strip()
        status = out.channel.recv_exit_status()
        problem = _output_text(err).strip()
    except Exception as error:  # noqa: BLE001 - so informa; o carro funciona sem numba
        log(f"⚠️ Numba: falha ao rodar no carro: {error}")
        return False
    for line in text.splitlines():
        if line.strip() and line.strip() != "SEM_NUMBA":
            log("   " + line.strip())
    if status == 0:
        log("⚡ Detecção compilada no carro (numba).")
        return True
    if status == 2:
        log("ℹ️ Numba não está instalado no carro: a detecção usa numpy (funciona, mais lenta)."
            " Use o botão “⚙ Numba (offline): instalar e compilar”." if not install else
            "❌ Não foi possível instalar o numba no carro (sem internet ou pip). A detecção segue em numpy."
            + (f" {problem.splitlines()[-1]}" if problem else ""))
        return False
    log(f"⚠️ Numba: o carro respondeu com código {status}. {problem[-300:]}")
    return False


# Pacotes do numba para o carro, baixados no notebook (com internet) e instalados
# no carro sem internet (o hotspot do carro nao tem internet).
NUMBA_CACHE = Path.home() / ".cache" / "fva_pacotes_carro"
NUMBA_MIN = "0.57"
CAR_ENV_SCRIPT = (
    "import json, platform, sys\n"
    "env = {'py': '%d%d' % sys.version_info[:2], 'machine': platform.machine(),"
    " 'glibc': platform.libc_ver()[1] or '2.31'}\n"
    "try:\n    import numpy; env['numpy'] = numpy.__version__\n"
    "except ImportError:\n    env['numpy'] = None\n"
    "try:\n    import numba; env['numba'] = numba.__version__\n"
    "except ImportError:\n    env['numba'] = None\n"
    "print(json.dumps(env))\n"
)


def car_python_env(client) -> dict:
    """Python, arquitetura, glibc, numpy e numba do carro (para baixar o pacote certo)."""
    command = "python3 -c " + shlex.quote(CAR_ENV_SCRIPT)
    _, out, _ = client.exec_command(command, timeout=30)
    return json.loads(_output_text(out).strip().splitlines()[-1])


def numba_folder(env: dict, root=NUMBA_CACHE) -> Path:
    return Path(root) / f"cp{env['py']}-{env['machine']}-numpy{env.get('numpy')}"


def numba_platforms(env: dict):
    """Tags de plataforma do pip para o carro; None se nao ha numba para ela."""
    machine = env.get("machine")
    if machine not in ("aarch64", "x86_64"):
        return None  # Pi 32 bits (armv7l): nao ha pacote do numba (piwheels so tem o 0.1)
    major, minor = (int(v) for v in str(env.get("glibc") or "2.31").split(".")[:2])
    tags = [f"manylinux2014_{machine}"]
    tags += [f"manylinux_{major}_{m}_{machine}" for m in range(17, minor + 1)]
    return tags


def numba_wheels(env: dict, root=NUMBA_CACHE):
    """[numba, llvmlite] ja baixados para este carro, ou None."""
    folder = numba_folder(env, root)
    found = {}
    for path in sorted(folder.glob("*.whl")) if folder.is_dir() else []:
        name = path.name.split("-")[0].lower()
        if name in ("numba", "llvmlite"):
            found[name] = path
    return [found["numba"], found["llvmlite"]] if len(found) == 2 else None


def download_numba(env: dict, log, root=NUMBA_CACHE, runner=subprocess.run):
    """Baixa no NOTEBOOK (com internet) o numba + llvmlite para o carro; lista ou None."""
    platforms = numba_platforms(env)
    if platforms is None:
        log(f"❌ Não há pacote do numba para este carro ({env.get('machine')}, Raspberry Pi OS 32 bits):"
            " a detecção segue em numpy. Com o sistema de 64 bits, dá.")
        return None
    folder = numba_folder(env, root)
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "pip", "download", f"numba>={NUMBA_MIN}", "--only-binary=:all:",
               "--python-version", env["py"], "--implementation", "cp", "-d", str(folder)]
    if env.get("numpy"):  # numba compativel com o numpy que JA esta no carro
        command.append(f"numpy=={env['numpy']}")
    for tag in platforms:
        command += ["--platform", tag]
    log(f"⬇ Baixando numba para o carro (Python {env['py'][0]}.{env['py'][1:]}, {env['machine']},"
        f" numpy {env.get('numpy')})...")
    result = runner(command, capture_output=True, text=True, timeout=900)
    if result.returncode != 0:
        tail = (result.stderr or result.stdout or "").strip().splitlines()[-1:]
        log("❌ Download falhou (o notebook está na internet?) " + (tail[0] if tail else ""))
        return None
    wheels = numba_wheels(env, root)
    if wheels is None:
        log("❌ O download não trouxe numba e llvmlite para esta plataforma.")
        return None
    log(f"✅ Baixado em {folder} ({sum(p.stat().st_size for p in wheels)/1e6:.0f} MB).")
    return wheels


def numba_install_script(remote_dir: str, names) -> str:
    """Instala os .whl enviados SEM internet (--no-index) e sem mexer no numpy (--no-deps)."""
    files = " ".join(shlex.quote(posixpath.join(remote_dir, name)) for name in names)
    base = f"python3 -m pip install --user --no-index --no-deps {files}"
    return "\n".join([
        f"{base} 2>&1 | tail -n 2",
        'python3 -c "import numba" 2>/dev/null || '
        f"{base} --break-system-packages 2>&1 | tail -n 2",
        'python3 -c "import numba" 2>/dev/null || { echo SEM_NUMBA; exit 2; }',
        f"rm -rf {shlex.quote(remote_dir)}",
    ])


def install_numba_offline(client, wheels, workdir: str, log, remote_dir="/tmp/fva_pacotes"):
    """Envia os pacotes pelo SSH (sem internet no carro), instala e compila."""
    sftp = client.open_sftp()
    try:
        try:
            sftp.mkdir(remote_dir)
        except OSError:
            pass
        for path in wheels:
            log(f"📦 Enviando {path.name} ({path.stat().st_size/1e6:.0f} MB)...")
            sftp.put(str(path), posixpath.join(remote_dir, path.name))
    finally:
        sftp.close()
    command = "bash -lc " + shlex.quote(numba_install_script(remote_dir, [p.name for p in wheels]))
    _, out, err = client.exec_command(command, timeout=600)
    text = _output_text(out).strip()
    if out.channel.recv_exit_status() != 0:
        log("❌ Instalação no carro falhou: " + (text or _output_text(err).strip())[-300:])
        return False
    log("✅ Numba instalado no carro (sem internet).")
    return prepare_numba(client, workdir, log)


def _output_text(stream) -> str:
    data = stream.read()
    return (
        data.decode("utf-8", errors="replace") if isinstance(data, bytes) else str(data)
    )


def remote_tree(client, remote_dir: str) -> dict:
    """{caminho relativo: (tamanho, mtime inteiro)} no carro, numa so ida e volta (find)."""
    command = (
        f"cd {shlex.quote(remote_dir)} 2>/dev/null && "
        "find . -type f -printf '%P\\t%s\\t%T@\\n' 2>/dev/null"
    )
    _, out, _ = client.exec_command(command, timeout=60)
    files = {}
    for line in _output_text(out).splitlines():
        parts = line.rsplit("\t", 2)
        if len(parts) == 3:
            try:
                files[parts[0]] = (int(parts[1]), int(float(parts[2])))
            except ValueError:
                continue
    return files


CLEAN_KEEP = ("logs",)  # dados das missoes no carro: ficam ate serem coletados


def clean_target_is_safe(remote_dir: str) -> bool:
    """So limpa uma pasta de projeto: nunca /, /home, a home do usuario, Desktop..."""
    path = posixpath.normpath(remote_dir or "")
    parts = [p for p in path.split("/") if p]
    if not path.startswith("/") or len(parts) < 3:
        return False
    if parts[0] in (
        "etc",
        "usr",
        "var",
        "bin",
        "boot",
        "lib",
        "proc",
        "sys",
        "dev",
        "root",
        "tmp",
        "opt",
    ):
        return False
    return not (
        parts[0] == "home"
        and len(parts) == 3
        and parts[2]
        in ("Desktop", "Documents", "Downloads", "Área de Trabalho", "Documentos")
    )


def clean_remote(client, remote_dir: str, keep=CLEAN_KEEP, check=True):
    """Apaga tudo em remote_dir no carro, menos `keep`. Devolve [(nome, kB)] apagados.

    check=False so nos testes (pasta temporaria); a GUI sempre confere a pasta.
    """
    if check and not clean_target_is_safe(remote_dir):
        raise RuntimeError(
            f"Pasta remota {remote_dir!r} nao parece pasta de projeto; limpeza recusada."
        )
    quoted = shlex.quote(remote_dir)
    _, out, _ = client.exec_command(
        f"cd {quoted} 2>/dev/null && find . -mindepth 1 -maxdepth 1 -printf '%P\\n' | "
        'while IFS= read -r f; do printf \'%s\\t\' "$f"; du -sk -- "$f" | cut -f1; done',
        timeout=120,
    )
    entries = []
    for line in _output_text(out).splitlines():
        name, _, size = line.rpartition("\t")
        if name and name not in keep:
            entries.append((name, int(size) if size.isdigit() else 0))
    if entries:
        names = " ".join(shlex.quote(name) for name, _ in entries)
        _, out, err = client.exec_command(
            f"cd {quoted} && rm -rf -- {names}", timeout=300
        )
        _output_text(out)
    return entries


def remote_md5(client, remote_dir: str, paths, chunk=150) -> dict:
    """md5 no carro de varios arquivos (lotes de `chunk` por comando)."""
    sums = {}
    paths = list(paths)
    for start in range(0, len(paths), chunk):
        names = " ".join(shlex.quote(p) for p in paths[start : start + chunk])
        _, out, _ = client.exec_command(
            f"cd {shlex.quote(remote_dir)} && md5sum -- {names} 2>/dev/null", timeout=60
        )
        for line in _output_text(out).splitlines():
            digest, _, name = line.partition("  ")
            if name:
                sums[name] = digest
    return sums


def local_md5(path: str) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sync_plan(local: dict, remote: dict, force=False):
    """(enviar, conferir conteudo, iguais): mesmo tamanho e data = igual; mesmo
    tamanho e data diferente = conferir o md5 (1a vez depois de enviar sem data)."""
    send, check, same = [], [], []
    for rel, (size, mtime, _) in sorted(local.items()):
        there = remote.get(rel)
        if force or there is None or there[0] != size:
            send.append(rel)
        elif there[1] == mtime:
            same.append(rel)
        else:
            check.append(rel)
    return send, check, same


def sync_directory(
    client, sftp, local_dir, remote_dir, log, force=False, delete_py=False
):
    """Envia so o que mudou de local_dir para remote_dir. Devolve um resumo (dict)."""
    started = time.monotonic()
    skipped = {}
    local = local_tree(local_dir, skipped)
    if skipped["pastas"] or skipped["arquivos"]:
        names = ", ".join(skipped["pastas"][:8]) + (
            " ..." if len(skipped["pastas"]) > 8 else ""
        )
        log(
            f"   ⏭ fora do envio (dados): {skipped['arquivos']} arquivo(s), {skipped['bytes']/1e6:.1f} MB"
            + (f" — pastas: {names}" if names else "")
        )
    remote = remote_tree(client, remote_dir)
    send, check, same = sync_plan(local, remote, force)
    touched = []
    if check:
        sums = remote_md5(client, remote_dir, check)
        for rel in check:
            if sums.get(rel) == local_md5(local[rel][2]):
                touched.append(rel)  # conteudo igual: so acerta a data no carro
            else:
                send.append(rel)
    known_dirs = {""} | {posixpath.dirname(rel) for rel in remote}
    sent_bytes = 0
    for rel in send:
        folder = posixpath.dirname(rel)
        if folder not in known_dirs:
            path = ""
            for part in folder.split("/"):
                path = posixpath.join(path, part) if path else part
                if path not in known_dirs:
                    try:
                        sftp.mkdir(posixpath.join(remote_dir, path))
                    except IOError:
                        pass  # ja existe
                    known_dirs.add(path)
        size, mtime, path = local[rel]
        target = posixpath.join(remote_dir, rel)
        sftp.put(path, target)
        sftp.utime(target, (mtime, mtime))
        sent_bytes += size
        log(f"   ↑ {rel}")
    for rel in touched:
        mtime = local[rel][1]
        sftp.utime(posixpath.join(remote_dir, rel), (mtime, mtime))
    removed = []
    if delete_py:
        # So .py que sumiram daqui (arquivo renomeado/apagado, testes de outra
        # branch); nunca dentro das pastas de dados.
        for rel in sorted(set(remote) - set(local)):
            parts = rel.split("/")
            if (
                rel.endswith(".py")
                and parts[0] not in SYNC_SKIP_TOP_DIRS
                and not any(
                    part in SYNC_SKIP_DIRS or is_data_dir(part) for part in parts[:-1]
                )
            ):
                sftp.remove(posixpath.join(remote_dir, rel))
                removed.append(rel)
                log(f"   ✗ {rel} (não existe mais aqui)")
    return {
        "sent": len(send),
        "same": len(same) + len(touched),
        "bytes": sent_bytes,
        "removed": len(removed),
        "seconds": time.monotonic() - started,
    }


def local_code_version():
    """Versao do codigo nesta copia (mesmo calculo de fva_car/version.py no carro)."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from fva_car.version import code_version

        return code_version()
    except Exception:  # noqa: BLE001 - so informativo
        return None


def remote_code_version(client, remote_dir: str):
    """Versao do codigo no carro, ou None se nao der para saber."""
    try:
        _, out, _ = client.exec_command(
            f"cd {shlex.quote(remote_dir)} && python3 -c 'from fva_car.version import code_version;"
            f" print(code_version())'",
            timeout=30,
        )
        text = _output_text(out).strip().splitlines()
        return text[-1] if text and re.fullmatch(r"[0-9a-f]{8}", text[-1]) else None
    except Exception:  # noqa: BLE001 - so informativo
        return None


########################################
# Coleta incremental, limpeza do carro e relogio
########################################
# Lista do que ja foi baixado (por carro): mover ou reorganizar os ensaios no PC
# nao faz a coleta baixar tudo de novo.
COLLECT_MANIFEST = ".coletados.json"
# Estado do carro dentro de logs/: vem na coleta, mas nunca e apagado do carro.
COLLECT_KEEP = {"direcao_trim.json", "direcao_trim_v2.json", "acelerador.json"}
COLLECT_TAR_MIN_FILES = (
    8  # a partir disto, um fluxo tar (frames: milhares de arquivos pequenos)
)
DELETE_MIN_AGE_S = (
    60  # arquivo mexido ha menos disso pode ser de uma corrida em andamento
)
CLOCK_TOLERANCE_S = 2.0


def parse_remote_listing(text: str) -> dict:
    """Saida de `find -printf '%P\\t%s\\t%T@\\n'` -> {caminho relativo: (bytes, mtime)}."""
    files = {}
    for line in text.splitlines():
        parts = line.rsplit("\t", 2)
        if len(parts) != 3 or not parts[0]:
            continue
        rel = parts[0]
        if rel.startswith("/") or ".." in rel.split("/"):
            continue
        try:
            files[rel] = (int(parts[1]), float(parts[2]))
        except ValueError:
            continue
    return files


def remote_listing(client, remote_dir: str):
    """({caminho: (bytes, mtime)}, relogio do carro) numa ida so; None se a pasta nao existe."""
    folder = shlex.quote(remote_dir)
    _, out, _ = client.exec_command(
        f"test -d {folder} || {{ echo FVA_MISSING; exit 0; }}; cd {folder} && "
        "find . -type f -printf '%P\\t%s\\t%T@\\n'; echo FVA_NOW:$(date +%s)",
        timeout=60,
    )
    text = _output_text(out)
    if "FVA_MISSING" in text.splitlines()[:1]:
        return None, None
    now = None
    lines = []
    for line in text.splitlines():
        if line.startswith("FVA_NOW:"):
            try:
                now = float(line.split(":", 1)[1])
            except ValueError:
                pass
        else:
            lines.append(line)
    return parse_remote_listing("\n".join(lines)), now


def load_manifest(local_dest: str) -> dict:
    try:
        with open(
            os.path.join(local_dest, COLLECT_MANIFEST), encoding="utf-8"
        ) as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_manifest(local_dest: str, manifest: dict):
    path = os.path.join(local_dest, COLLECT_MANIFEST)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=0, sort_keys=True)
    os.replace(temporary, path)


def _local_path(local_dest: str, rel: str) -> str:
    return os.path.join(local_dest, *rel.split("/"))


def already_collected(rel: str, info, local_dest: str, manifest: dict) -> bool:
    """Ja esta no PC: o arquivo com o mesmo tamanho, ou baixado antes (mesmo tamanho e data)."""
    size, mtime = info
    local = _local_path(local_dest, rel)
    if os.path.isfile(local) and os.path.getsize(local) == size:
        return True
    return manifest.get(rel) == [size, int(mtime)]


def collect_plan(remote: dict, local_dest: str, manifest: dict, force=False):
    """Arquivos a baixar (os que faltam no PC), em ordem."""
    return sorted(
        rel
        for rel, info in remote.items()
        if force or not already_collected(rel, info, local_dest, manifest)
    )


def deletable(remote: dict, local_dest: str, manifest: dict, remote_now) -> list:
    """O que pode sair do carro: ja no PC, parado ha 1 min e nao e estado do carro."""
    if remote_now is None:
        return []
    return sorted(
        rel
        for rel, info in remote.items()
        if rel not in COLLECT_KEEP
        and remote_now - info[1] >= DELETE_MIN_AGE_S
        and already_collected(rel, info, local_dest, manifest)
    )


def _mb(size) -> str:
    return f"{size / 1e6:.1f} MB"


def local_timezone():
    """Fuso IANA do notebook (Linux/macOS), ou None."""
    try:
        target = os.path.realpath("/etc/localtime")
        return target.split("zoneinfo/", 1)[1] if "zoneinfo/" in target else None
    except OSError:
        return None


def clock_command(epoch: float, password: str = None, timezone: str = None):
    """(comando, texto para o stdin) que acerta data, hora e fuso do carro com sudo.

    fake-hwclock: o Pi nao tem relogio com bateria; salvar faz o proximo boot ja
    comecar perto da hora certa."""
    steps = [f"date -s @{int(round(epoch))} >/dev/null"]
    if timezone and re.fullmatch(r"[A-Za-z0-9_+\-]+(/[A-Za-z0-9_+\-]+)*", timezone):
        steps.append(f"(timedatectl set-timezone {timezone} 2>/dev/null || true)")
    steps.append(
        "(command -v fake-hwclock >/dev/null && fake-hwclock save >/dev/null 2>&1; true)"
    )
    inner = " && ".join(steps)
    if password:
        return f"sudo -S -p '' sh -c {shlex.quote(inner)}", password + "\n"
    return f"sudo -n sh -c {shlex.quote(inner)}", ""


def car_clock(client):
    """(diferenca carro - notebook em s, deslocamento do fuso do carro '+hhmm')."""
    before = time.time()
    _, out, _ = client.exec_command("date +%s.%N; date +%z", timeout=15)
    lines = _output_text(out).split()
    after = time.time()
    return float(lines[0]) - (before + after) / 2, lines[1] if len(lines) > 1 else ""


def sync_car_clock(client, password: str, report, force=False):
    """Confere o relogio do carro e acerta se precisar. True se ficou certo."""
    try:
        offset, zone = car_clock(client)
    except Exception as exc:  # noqa: BLE001 - so informativo
        report(f"⚠️ Não consegui ler o relógio do carro: {exc}")
        return False
    local_zone = time.strftime("%z")
    wrong_zone = bool(zone) and zone != local_zone
    if not force and abs(offset) <= CLOCK_TOLERANCE_S and not wrong_zone:
        return True
    late = "atrasado" if offset < 0 else "adiantado"
    amount = abs(offset)
    text = (
        f"{amount / 86400:.1f} dias"
        if amount >= 86400
        else (
            f"{amount / 3600:.1f} h"
            if amount >= 3600
            else f"{amount / 60:.1f} min" if amount >= 60 else f"{amount:.1f} s"
        )
    )
    report(
        f"🕒 Relógio do carro {late} {text}"
        + (f" e fuso {zone} (notebook {local_zone})" if wrong_zone else "")
        + ": acertando..."
    )
    command, secret = clock_command(
        time.time() + 0.05, password, local_timezone() if wrong_zone else None
    )
    stdin, out, err = client.exec_command(command, timeout=20)
    if secret:
        stdin.write(secret)
        stdin.flush()
    stdin.channel.shutdown_write()
    status = out.channel.recv_exit_status()
    problem = _output_text(err).strip()
    try:
        offset, zone = car_clock(client)
    except Exception:  # noqa: BLE001
        offset = math.inf
    if status == 0 and abs(offset) <= CLOCK_TOLERANCE_S:
        report(
            f"✅ Relógio do carro acertado ({time.strftime('%d/%m/%Y %H:%M:%S')}, diferença {offset:+.1f} s)."
        )
        return True
    report(
        f"❌ Não foi possível acertar o relógio (sudo pede a senha do usuário?): {problem or status}"
    )
    return False


def open_folder(path: Path):
    """Abre a pasta no gerenciador de arquivos do sistema."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    open_file(path)


def open_file(path: Path):
    """Abre o arquivo (ou pasta) com o programa padrao do sistema."""
    path = Path(path)
    if platform.system() == "Windows":
        os.startfile(str(path))  # noqa: S606
    elif platform.system() == "Darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def parse_telemetry_line(line: str):
    """Converte uma linha DATA no protocolo oficial da telemetria FVA.

    Formato esperado:
    DATA,t,x,y,v,vref,a,u,w,th
    """
    clean_line = ANSI_ESCAPE_RE.sub("", line).strip()
    parts = [p.strip() for p in clean_line.split(",")]

    if len(parts) != 10 or parts[0] != "DATA":
        raise ValueError(
            f"esperados 10 campos iniciando por DATA, recebidos {len(parts)}"
        )

    _, t, x, y, v, vref, a, u, w, th = parts

    return {
        "t": float(t),
        "x": float(x),
        "y": float(y),
        "v": float(v),
        "vref": float(vref),
        "a": float(a),
        "u": float(u),
        "w": float(w),
        "th": float(th),
    }


########################################
# Utilitários de rede multiplataforma
########################################
def normalize_mac(mac: str) -> str:
    mac = mac.strip().lower()
    mac = re.sub(r"[^0-9a-f]", "", mac)
    if len(mac) != 12:
        raise ValueError(f"MAC inválido: {mac}")
    return ":".join(mac[i : i + 2] for i in range(0, 12, 2))


########################################
def ping_host(host: str) -> bool:
    """Envia um ping curto em Windows, Linux ou macOS."""
    if platform.system() == "Windows":
        cmd = ["ping", "-n", "1", "-w", "700", host]
    else:
        cmd = ["ping", "-c", "1", "-W", "1", host]
    try:
        return (
            subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
            == 0
        )
    except Exception:
        return False


########################################
def parse_arp_table():
    """Retorna pares (IP, MAC) usando as tabelas ARP disponíveis no SO."""
    entries = []
    commands = []
    if platform.system() == "Windows":
        commands.append(["arp", "-a"])
    else:
        commands.extend([["ip", "neigh"], ["arp", "-n"], ["arp", "-a"]])

    for cmd in commands:
        try:
            out = subprocess.check_output(cmd, text=True, errors="ignore")
        except Exception:
            continue

        for line in out.splitlines():
            ip_match = re.search(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])", line)
            mac_match = re.search(r"([0-9a-fA-F]{2}(?:[:-][0-9a-fA-F]{2}){5})", line)
            if ip_match and mac_match:
                try:
                    entries.append(
                        (ip_match.group(1), normalize_mac(mac_match.group(1)))
                    )
                except ValueError:
                    pass

    return list(dict.fromkeys(entries))


########################################
def find_ip_by_mac_arptable(target_mac: str):
    try:
        target_mac = normalize_mac(target_mac)
    except Exception:
        return None

    for ip, mac in parse_arp_table():
        if mac == target_mac:
            return ip
    return None


########################################
# Interface Principal
########################################
class RsyncGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("FVA - gerenciador de controle")
        self.geometry("1120x760")
        self.minsize(940, 620)
        # self.attributes("-fullscreen", True)
        # self.bind("<Escape>", lambda event: self.attributes("-fullscreen", False))
        self.devices = {}
        self.selected_files = []
        self.active_device = None

        # Estado exclusivo da aba "Testar Modulos"
        self.test_client = None
        self.test_channel = None
        self.test_remote_pid = None
        self.test_remote_ip = None
        self.test_run_id = None
        self.test_running = False
        self.camera_window = None
        self.camera_label = None
        self.camera_photo = None
        self.camera_frame = None
        self.live_video_running = False
        self.live_video_generation = 0
        self.live_video_photo = None
        self.live_video_frame = None
        self.live_video_queue = queue.Queue(maxsize=2)
        self.test_output_queue = queue.Queue()
        self.test_status_pending = None
        self.test_status_mark = None
        self.vision_qps_value = None
        self.vision_qps_updated_at = None

        # Estilo definido antes de criar as abas para evitar larguras excessivas.
        style = ttk.Style(self)
        style.configure(".", font=("Arial", 12))
        style.configure("TButton", font=("Arial", 11))
        style.configure("TLabel", font=("Arial", 12))
        style.configure("TCheckbutton", font=("Arial", 12))
        style.configure("TNotebook.Tab", font=("Arial", 11, "bold"), padding=[7, 7])

        self._build_ui()
        self._fit_to_screen()
        self.after(50, self._flush_test_output)
        self.after(100, self._refresh_live_video)
        self.after(500, self._refresh_vision_qps)
        # preenche a senha padrão (se houver)
        if DEFAULT_PASS:
            self.pass_entry.insert(0, DEFAULT_PASS)
        self.after(
            200, lambda: threading.Thread(target=self.refresh_ips, daemon=True).start()
        )

        self.telemetry = {}
        self.telemetry_queue = queue.Queue()
        self.after(200, self._refresh_live_plot)

    ########################################
    def _build_ui(self):

        ########################################
        # Cabecalho
        ########################################
        header = ttk.Frame(self)
        header.pack(fill="x", padx=15, pady=(10, 5))

        # titulo
        title_frame = ttk.Frame(header)
        title_frame.pack(side="left")

        ttk.Label(
            title_frame,
            text="FVA — Fundamentos de Veículos Autônomos",
            font=("Arial", 18, "bold"),
        ).pack(anchor="w")

        ttk.Label(
            title_frame,
            text="Gerenciador dos Veículos Experimentais",
            font=("Arial", 12),
        ).pack(anchor="w")

        # logo UFMG
        BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        logo_path = os.path.join(BASE_DIR, "assets", "ufmg_logo.png")
        self.ufmg_logo = tk.PhotoImage(file=logo_path)
        # reduz a imagem pela metade
        self.ufmg_logo = self.ufmg_logo.subsample(6, 6)

        ttk.Label(header, image=self.ufmg_logo).pack(side="right")

        ########################################
        # Pasta remota global
        ########################################
        workdir_frame = ttk.Frame(self)
        workdir_frame.pack(fill="x", padx=15, pady=(3, 8))

        ttk.Label(workdir_frame, text="Pasta remota:").pack(side="left")
        self.dest_entry = ttk.Entry(workdir_frame)
        self.dest_entry.insert(0, DEFAULT_DEST)
        self.dest_entry.pack(side="left", fill="x", expand=True, padx=(8, 6))
        ttk.Button(
            workdir_frame, text="Restaurar padrão", command=self.restore_default_workdir
        ).pack(side="left")

        ########################################
        # Abas
        ########################################
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True)

        self.tab_home = tk.Frame(notebook, bg="black")
        self.tab_comp = ttk.Frame(notebook)
        self.tab_files = ttk.Frame(notebook)
        self.tab_cmds = ttk.Frame(notebook)
        self.tab_video = ttk.Frame(notebook)
        self.tab_tests = ttk.Frame(notebook)
        self.tab_data = ttk.Frame(notebook)

        notebook.add(self.tab_home, text="🏠 Início")
        notebook.add(self.tab_comp, text="🏁 Competição")
        notebook.add(self.tab_files, text="📂 Enviar Arquivos")
        notebook.add(self.tab_cmds, text="💻 Comandos")
        notebook.add(self.tab_video, text="📷 Câmera")
        notebook.add(self.tab_data, text="📊 Coletar Dados")
        notebook.add(self.tab_tests, text="🧪 Módulos de Teste")

        self._build_tab_home(self.tab_home)
        self._build_tab_files(self.tab_files)
        self._build_tab_cmds(self.tab_cmds)
        self._build_tab_tests(self.tab_tests)
        self._build_tab_video(self.tab_video)
        self._build_tab_data(self.tab_data)
        self._build_tab_competition(self.tab_comp)

    ########################################
    def ui(self, func, *args, **kwargs):
        self.after(0, lambda: func(*args, **kwargs))

    ########################################
    def restore_default_workdir(self):
        self.dest_entry.delete(0, "end")
        self.dest_entry.insert(0, DEFAULT_DEST)

    ########################################
    def _build_tab_home(self, parent):

        BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        image_path = os.path.join(BASE_DIR, "assets", "wallpaper_fva.png")

        # carrega a imagem
        self.home_image = tk.PhotoImage(file=image_path)

        # label com fundo preto
        label = tk.Label(
            parent,
            image=self.home_image,
            bg="black",
            borderwidth=0,
            highlightthickness=0,
        )

        # centraliza horizontal e verticalmente
        label.place(relx=0.5, rely=0.5, anchor="center")

    ########################################
    def _build_tab_files(self, parent):
        top = ttk.Frame(parent)
        top.pack(fill="x", padx=10, pady=8)
        ttk.Label(top, text="Veículo:").pack(anchor="w")

        self.active_device_label = tk.Label(
            top, text="🔍 Procurando veículo...", font=("Arial", 12, "bold"), anchor="w"
        )
        self.active_device_label.pack(fill="x", padx=4, pady=6)

        # Cadastro interno dos veículos. Os MACs são usados apenas para detecção
        # e não são exibidos na interface.
        for name, mac in MACS_CARS.items():
            self.devices[name] = {"mac": mac, "ip": None}

        # Botões de ação
        btns = ttk.Frame(parent)
        btns.pack(fill="x", padx=6, pady=6)
        ttk.Button(
            btns,
            text="Atualizar IPs",
            command=lambda: threading.Thread(
                target=self.refresh_ips, daemon=True
            ).start(),
        ).pack(side="left", padx=4)
        ttk.Button(btns, text="Selecionar arquivos…", command=self.select_files).pack(
            side="left", padx=4
        )
        ttk.Button(btns, text="Adicionar pasta…", command=self.add_directory).pack(
            side="left", padx=4
        )
        ttk.Button(
            btns, text="Remover selecionado(s)", command=self.remove_selected
        ).pack(side="left", padx=4)
        ttk.Button(btns, text="Limpar seleção", command=self.clear_files).pack(
            side="left", padx=4
        )

        # Lista de arquivos/pastas
        ttk.Label(parent, text="Arquivos/Pastas selecionados:").pack(
            anchor="w", padx=10
        )
        self.files_listbox = tk.Listbox(parent, height=6, selectmode="extended")
        self.files_listbox.pack(fill="x", padx=10, pady=(2, 6))

        # SSH / SFTP (Paramiko)
        opt = ttk.Frame(parent)
        opt.pack(fill="x", padx=10, pady=6)
        ttk.Label(opt, text="Usuário:").pack(side="left")
        self.user_entry = ttk.Entry(opt, width=14)
        self.user_entry.insert(0, SSH_USER)
        self.user_entry.pack(side="left", padx=4)
        ttk.Label(opt, text="Senha:").pack(side="left", padx=(8, 0))
        self.pass_entry = ttk.Entry(opt, width=14, show="*")
        self.pass_entry.pack(side="left", padx=4)
        ttk.Label(opt, text="Transferência: SFTP (multiplataforma)").pack(
            side="left", padx=(12, 0)
        )

        # Envio
        send = ttk.Frame(parent)
        send.pack(fill="x", padx=10, pady=6)
        ttk.Button(send, text="Enviar arquivos", command=self.send_to_selected).pack(
            side="left", padx=4
        )
        ttk.Button(
            send, text="⚙ Numba (offline): instalar e compilar", command=self.setup_numba
        ).pack(side="left", padx=4)
        # Envio incremental: so o que mudou desde o ultimo envio vai pelo Wi-Fi.
        # 1a vez (ou carro "pesado"): apaga a pasta do codigo no carro, menos logs/,
        # e envia so o codigo. Desmarca sozinho depois: os proximos sao incrementais.
        self.sync_clean_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            send,
            text="Limpar a pasta no carro e enviar só o código (1ª vez)",
            variable=self.sync_clean_var,
        ).pack(side="left", padx=(12, 4))
        self.sync_delete_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            send,
            text="Apagar no carro .py que não existem mais aqui",
            variable=self.sync_delete_var,
        ).pack(side="left", padx=(12, 4))

        # Log
        log_frame = ttk.Frame(parent)
        log_frame.pack(fill="both", expand=True, padx=10, pady=8)
        ttk.Label(log_frame, text="Log:").pack(anchor="w")
        self.log = scrolledtext.ScrolledText(log_frame, height=10)
        self.log.pack(fill="both", expand=True)
        self.log.configure(state="disabled")

        # estilos
        style = ttk.Style()
        style.configure("Default.TCheckbutton", foreground="white", font=("Arial", 10))
        for n, c in COLORS.items():
            style.configure(
                f"{n}.TCheckbutton", foreground=c, font=("Arial", 10, "bold")
            )

    ########################################
    def _build_tab_cmds(self, parent):
        ttk.Label(parent, text="Executar comandos remotos no veículo ativo.").pack(
            anchor="w", padx=10, pady=(10, 4)
        )

        hint = ttk.Label(
            parent,
            text="Os comandos serão executados na pasta remota definida no topo da janela.",
            foreground="#888",
        )
        hint.pack(anchor="w", padx=10, pady=(0, 6))

        self._build_mission_options(parent)
        cmds_frame = ttk.Frame(parent)
        cmds_frame.pack(fill="x", padx=10, pady=4)
        ttk.Label(cmds_frame, text="Comandos (1 por linha):").pack(anchor="w")

        ttk.Label(
            cmds_frame,
            text="As opções acima reescrevem a linha do main.py; dá para editar à mão antes de Executar.",
            foreground="#888",
        ).pack(anchor="w")
        self.cmd_text = scrolledtext.ScrolledText(
            cmds_frame,
            height=3,
            bg="black",
            fg="white",
            insertbackground="white",
            font=("Courier", 11),
        )

        self.cmd_text.insert("end", build_main_command(self.mission_options()) + "\n")
        self.cmd_text.pack(fill="x", pady=4)

        cmd_buttons = ttk.Frame(parent)
        cmd_buttons.pack(fill="x", padx=10, pady=6)

        ttk.Button(
            cmd_buttons, text="Executar", command=self.run_cmds_on_selected
        ).pack(side="left", padx=(0, 6))

        ttk.Button(
            cmd_buttons, text="Ver câmera", command=self.open_camera_stream
        ).pack(side="left", padx=(0, 6))

        ttk.Button(
            cmd_buttons, text="Limpar terminal", command=self.clear_cmd_log
        ).pack(side="left", padx=(0, 6))

        ttk.Button(
            cmd_buttons, text="📂 Dados coletados", command=self.open_collected_data
        ).pack(side="left")

        # area inferior: grafico e terminal lado a lado
        bottom = ttk.PanedWindow(parent, orient="horizontal")
        bottom.pack(fill="both", expand=True, padx=10, pady=6)

        ########################################
        # painel do grafico
        plot_frame = ttk.Frame(bottom)

        # seletor do grafico
        plot_select = ttk.Frame(plot_frame)
        plot_select.pack(fill="x", pady=(0, 5))

        ttk.Label(plot_select, text="Gráfico:").pack(side="left", padx=(0, 5))

        self.plot_var = tk.StringVar(value="Velocidade")

        self.plot_combo = ttk.Combobox(
            plot_select,
            textvariable=self.plot_var,
            state="readonly",
            values=[
                "Velocidade",
                "Aceleração / Controle",
                "Velocidade angular",
                "Orientação",
                "Trajetória XY",
            ],
            width=24,
        )

        self.plot_combo.pack(side="left")

        self.plot_combo.bind("<<ComboboxSelected>>", lambda event: self.update_plot())

        self.fig = Figure(figsize=(6, 4), dpi=100)
        self.ax = self.fig.add_subplot(111)

        self.ax.set_xlabel("Tempo [s]")
        self.ax.set_ylabel("Velocidade [m/s]")
        self.ax.grid(True)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        # Pedido pequeno: na janela de 1120 px os dois paineis cabem (a figura de
        # 6 pol. + terminal de 80 colunas pediam 1344 px e cortavam o terminal).
        self.canvas.get_tk_widget().configure(width=420, height=320)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        ########################################
        # painel do terminal
        terminal_frame = ttk.Frame(bottom)

        ttk.Label(terminal_frame, text="Terminal:").pack(anchor="w")

        self.cmd_log = scrolledtext.ScrolledText(
            terminal_frame,
            bg="black",
            fg="white",
            insertbackground="white",
            font=("Courier", 11),
            width=60,
        )
        self.cmd_log.pack(fill="both", expand=True)

        # cores ANSI do terminal
        for tag, color in ANSI_TAG_COLORS.items():
            self.cmd_log.tag_configure(tag, foreground=color)

        self.cmd_log.configure(state="disabled")

        # adiciona os dois lados
        bottom.add(plot_frame, weight=1)
        bottom.add(terminal_frame, weight=3)

        # inicia com 60% para o gráfico e 40% para o terminal
        def set_initial_panes():
            width = bottom.winfo_width()
            if width > 1:
                bottom.sashpos(0, int(width * 0.60))

        self.after(100, set_initial_panes)

    def _build_mission_options(self, parent):
        """Caixas da missao (main.py): cada mudanca reescreve a linha do comando."""
        section = ttk.Frame(parent)
        section.pack(fill="x", padx=10, pady=(4, 2))
        self.mission_options_button = ttk.Button(
            section, text="Recolher opções da missão", command=self.toggle_mission_options
        )
        self.mission_options_button.pack(anchor="w")
        box = self.mission_options_panel = ttk.Frame(section)
        box.pack(fill="x")
        self.mission_vars = {}
        for key, value in MISSION_DEFAULTS.items():
            variable = (
                tk.BooleanVar(value=value)
                if isinstance(value, bool)
                else tk.StringVar(value=value)
            )
            variable.trace_add("write", lambda *_: self.apply_mission_options())
            self.mission_vars[key] = variable
        self.speed_var = self.mission_vars["speed"]  # compatibilidade

        row = ttk.Frame(box)
        row.pack(fill="x", padx=6, pady=(4, 2))
        ttk.Label(row, text="Navegação:").pack(side="left")
        for value, label in (("cones", "Cones"), ("line", "Linha amarela")):
            ttk.Radiobutton(
                row, text=label, value=value, variable=self.mission_vars["navigation"]
            ).pack(side="left", padx=(4, 8))
        # Duas linhas: numa so (1156 px) passava da janela de 1120.
        row2 = ttk.Frame(box)
        row2.pack(fill="x", padx=6, pady=(0, 2))
        for index, (label, key, values, width) in enumerate(
            (
                ("Vel. máx. retas [m/s]:", "speed", SPEED_PRESETS, 6),
                ("Curva mais fechada R [m]:", "min_radius", CURVE_RADII, 5),
                (
                    "Acel. lateral em curva [m/s²]:",
                    "curve_lateral_accel",
                    CURVE_ACCELS,
                    5,
                ),
                ("Largura da visão:", "vision_width", VISION_WIDTHS, 5),
                ("Filtro direção:", "steering_filter", STEERING_FILTERS, 4),
            )
        ):
            parent_row = row if index < 2 else row2
            ttk.Label(parent_row, text=label).pack(
                side="left", padx=(12 if index != 2 else 0, 4)
            )
            state = "normal" if key == "curve_lateral_accel" else "readonly"
            combo = ttk.Combobox(
                parent_row,
                textvariable=self.mission_vars[key],
                state=state,
                values=values,
                width=width,
            )
            combo.pack(side="left")
            self.mission_combos = {**getattr(self, "mission_combos", {}), key: combo}

        checks = ttk.Frame(box)
        checks.pack(fill="x", padx=6, pady=2)
        self.mission_checks = {}
        items = (
            ("stream", "Transmitir vídeo (Ver câmera)"),
            ("estimator", "Estimador do corredor"),
            ("pure_pursuit", "Pure pursuit (desmarcado: Stanley, o padrão)"),
            ("preview", "Reduzir antes da curva"),
            ("cone_debug", "Debug de cones (jsonl + quadros)"),
            ("curve_echo", "Ultrassom ignora cone da borda na curva"),
            ("trim_learning", "Aprender o centro da direção (trim)"),
            ("line_highcam", "Linha: câmera alta (vista de cima)"),
            ("refine", "Refino da base dos cones longe"),
            ("new_start", "Partida nova (sem engasgo)"),
            ("cone_map", "Mapa SLAM + traçado SVM (reserva)"),
            ("speed_cap", "Teto pelo ultrassom (~2,8 m/s)"),
            ("cpu_cores", "Controle e visão em núcleos separados"),
            ("imu", "IMU: guinada pelo giroscópio"),
            ("aruco", "Placas ArUco (ID 1 = PARE)"),
            ("path_memory", "Memória do traçado (sem pedalar)"),
            ("max_speed", "Velocidade máxima (sem tetos de cautela)"),
            ("two_workers", "Visão com 2 auxiliares (controle em 1 núcleo)"),
            ("fast_camera", "Câmera em MJPG (teste de atraso)"),
        )
        for index, (key, label) in enumerate(items):
            check = ttk.Checkbutton(checks, text=label, variable=self.mission_vars[key])
            check.grid(
                row=index // 3, column=index % 3, sticky="w", padx=(0, 18), pady=1
            )
            self.mission_checks[key] = check

        extra = ttk.Frame(box)
        extra.pack(fill="x", padx=6, pady=(2, 6))
        check = ttk.Checkbutton(
            extra,
            text="Gravar quadros para a rede, Hz:",
            variable=self.mission_vars["record_frames"],
        )
        check.pack(side="left")
        self.mission_checks["record_frames"] = check
        self.record_combo = ttk.Combobox(
            extra,
            textvariable=self.mission_vars["record_hz"],
            state="readonly",
            values=RECORD_RATES,
            width=3,
        )
        self.record_combo.pack(side="left", padx=(4, 18))
        check = ttk.Checkbutton(
            extra,
            text="Classificador (rede):",
            variable=self.mission_vars["classifier"],
        )
        check.pack(side="left")
        self.mission_checks["classifier"] = check
        self.classifier_entry = ttk.Entry(
            extra, textvariable=self.mission_vars["classifier_path"], width=26
        )
        self.classifier_entry.pack(side="left", padx=(4, 0))
        throttle = ttk.Frame(box)
        throttle.pack(fill="x", padx=6, pady=(0, 4))
        ttk.Label(throttle, text="Acelerador mínimo:").pack(side="left")
        # Editavel: aceita outro valor alem da lista.
        self.throttle_combo = ttk.Combobox(
            throttle,
            textvariable=self.mission_vars["throttle_offset"],
            values=THROTTLE_OFFSETS,
            width=5,
        )
        self.throttle_combo.pack(side="left", padx=(4, 8))
        ttk.Label(throttle, text="Ganho Stanley k:").pack(side="left", padx=(8, 0))
        self.gain_combo = ttk.Combobox(
            throttle,
            textvariable=self.mission_vars["stanley_gain"],
            values=STANLEY_GAINS,
            width=4,
        )
        self.gain_combo.pack(side="left", padx=(4, 8))
        ttk.Label(throttle, text="Abrir na curva (m):").pack(side="left", padx=(8, 0))
        ttk.Combobox(
            throttle,
            textvariable=self.mission_vars["racing_line"],
            values=RACING_LINES,
            width=5,
        ).pack(side="left", padx=(4, 8))
        ttk.Label(throttle, text="Tempo da missão (s):").pack(side="left", padx=(8, 0))
        ttk.Combobox(
            throttle,
            textvariable=self.mission_vars["mission_time"],
            values=MISSION_TIMES,
            width=5,
        ).pack(side="left", padx=(4, 8))
        steering = ttk.Frame(box)
        steering.pack(fill="x", padx=6, pady=(0, 4))
        ttk.Label(steering, text="Esterço à esquerda (%):").pack(side="left")
        ttk.Combobox(
            steering,
            textvariable=self.mission_vars["steer_left"],
            values=STEER_SCALES,
            width=4,
        ).pack(side="left", padx=(4, 12))
        ttk.Label(steering, text="à direita (%):").pack(side="left")
        ttk.Combobox(
            steering,
            textvariable=self.mission_vars["steer_right"],
            values=STEER_SCALES,
            width=4,
        ).pack(side="left", padx=(4, 8))
        ttk.Label(steering, text="ArUco: lado (cm):").pack(side="left", padx=(12, 0))
        ttk.Entry(
            steering, textvariable=self.mission_vars["marker_side_cm"], width=5
        ).pack(side="left", padx=(4, 8))
        ttk.Label(steering, text="altura do centro (cm):").pack(side="left")
        ttk.Entry(
            steering, textvariable=self.mission_vars["marker_height_cm"], width=5
        ).pack(side="left", padx=(4, 8))
        ttk.Label(
            steering,
            foreground="#555",
            text="curva fecha demais para um lado: baixe esse lado (comando do servo)",
        ).pack(side="left")
        ttk.Label(throttle, foreground="#555", text="(auto = o carro aprende)").pack(
            side="left"
        )
        ttk.Label(
            box,
            foreground="#b06000",
            wraplength=1000,
            justify="left",
            text="Gravar quadros deixa a visão ~20% mais lenta: só para coleta, nunca em corrida "
            "valendo. Relatório do ensaio: python3 tools/analisar_ensaio.py <pasta> --linha",
        ).pack(anchor="w", padx=6, pady=(0, 4))
        self._update_mission_widgets()

    def toggle_mission_options(self):
        panel = self.mission_options_panel
        if panel.winfo_manager() == "pack":
            panel.pack_forget()
            self.mission_options_button.configure(text="Mostrar opções da missão")
        else:
            panel.pack(fill="x")
            self.mission_options_button.configure(text="Recolher opções da missão")

    def _fit_to_screen(self):
        """Abre com o tamanho que o conteudo pede (no minimo 1120x760), ate o limite
        da tela: em 760 px de altura a aba Comandos deixava ~60 px para o terminal."""
        self.update_idletasks()
        screen_w, screen_h = self.winfo_screenwidth(), self.winfo_screenheight()
        width = max(1120, min(self.winfo_reqwidth(), screen_w - 40))
        height = max(760, min(self.winfo_reqheight(), screen_h - 100))
        self.geometry(f"{min(width, screen_w)}x{min(height, screen_h)}")

    def mission_options(self):
        return {
            key: variable.get()
            for key, variable in getattr(self, "mission_vars", {}).items()
        }

    def _update_mission_widgets(self):
        """Desabilita o que nao se aplica: opcoes de cones na linha amarela,
        pure pursuit e previa sem o estimador, Hz/caminho com a caixa desmarcada."""
        options = self.mission_options()
        cones = options.get("navigation") == "cones"
        for key, check in self.mission_checks.items():
            enabled = (cones or key not in CONE_ONLY_OPTIONS) and (
                not cones or key not in LINE_ONLY_OPTIONS
            )
            if key in ("pure_pursuit", "preview", "cone_map"):
                enabled = enabled and options.get("estimator", True)
            check.state(["!disabled"] if enabled else ["disabled"])
        self.record_combo.state(
            ["!disabled"] if cones and options.get("record_frames") else ["disabled"]
        )
        radius = getattr(self, "mission_combos", {}).get("min_radius")
        if radius is not None:  # limite de visibilidade usa o caminho do estimador
            radius.state(
                ["readonly", "!disabled"]
                if cones and options.get("estimator", True)
                else ["disabled"]
            )
        self.classifier_entry.state(
            ["!disabled"] if cones and options.get("classifier") else ["disabled"]
        )
        self.throttle_combo.state(
            ["!disabled"] if options.get("new_start", True) else ["disabled"]
        )

    def apply_mission_options(self):
        if not hasattr(self, "cmd_text") or not hasattr(self, "mission_checks"):
            return
        self._update_mission_widgets()
        command = with_main_command(
            self.cmd_text.get("1.0", "end-1c"),
            build_main_command(self.mission_options()),
        )
        self.cmd_text.delete("1.0", "end")
        self.cmd_text.insert("end", command + "\n")
        self._refresh_competition()

    ########################################
    # Aba Competicao (Copa FVA 2026/2)
    ########################################
    COMP_INK = "#10233f"
    COMP_MUTED = "#5b6b7f"
    COMP_GO = "#1a8f47"
    COMP_STOP = "#c62828"
    COMP_WAIT = "#d98c00"

    def _comp_scrollable(self, parent):
        """Quadro com rolagem vertical (a roda do mouse rola quando o ponteiro esta nele).
        Devolve (quadro, funcao da roda) para as caixas de opcao nao trocarem de valor
        com a roda quando o ponteiro passa por cima delas."""
        canvas = tk.Canvas(parent, highlightthickness=0, borderwidth=0)
        bar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        inner = ttk.Frame(canvas, padding=(2, 2, 8, 2))
        window = canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))
        canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        def wheel(event):
            if not str(event.widget).startswith(str(canvas)):
                return None  # fora do painel: o resto da janela rola como antes
            up = getattr(event, "num", 0) == 4 or getattr(event, "delta", 0) > 0
            canvas.yview_scroll(-2 if up else 2, "units")
            return "break"

        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            canvas.bind_all(sequence, wheel, add="+")
        return inner, wheel

    def _comp_field(self, card, row, label, variable, values=None, unit="", hint="", width=8,
                    editable=False, choices=None):
        """Linha de ajuste: nome (e dica embaixo), campo e unidade.
        choices: ((valor, texto), ...) mostra o texto e grava o valor na variavel."""
        names = ttk.Frame(card)
        names.grid(row=row, column=0, sticky="w", pady=(3, 3))
        ttk.Label(names, text=label).pack(anchor="w")
        if hint:
            ttk.Label(names, text=hint, style="CompHint.TLabel", wraplength=270, justify="left").pack(anchor="w")
        if choices:
            texts = [text for _, text in choices]
            to_text = {str(value): text for value, text in choices}
            to_value = {text: value for value, text in choices}
            shown = tk.StringVar(value=to_text.get(str(variable.get()), texts[0]))
            shown.trace_add("write", lambda *_: variable.set(to_value.get(shown.get(), variable.get())))
            variable.trace_add("write", lambda *_: shown.get() == to_text.get(str(variable.get()))
                               or shown.set(to_text.get(str(variable.get()), shown.get())))
            widget = ttk.Combobox(card, textvariable=shown, values=texts, state="readonly",
                                  width=max(width, max(len(t) for t in texts)))
        elif values:
            widget = ttk.Combobox(card, textvariable=variable, values=values, width=width,
                                  state="normal" if editable else "readonly")
        else:
            widget = ttk.Entry(card, textvariable=variable, width=width, justify="center")
        if isinstance(widget, ttk.Combobox):
            # A roda do mouse sobre a caixa rola o painel e nao muda o valor.
            for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                widget.bind(sequence, self._comp_wheel)
        widget.grid(row=row, column=1, sticky="w", padx=(10, 4))
        if unit:
            ttk.Label(card, text=unit, style="CompUnit.TLabel").grid(row=row, column=2, sticky="w")
        return widget

    def _comp_card(self, parent, title, subtitle=""):
        card = ttk.LabelFrame(parent, text=title, style="Comp.TLabelframe", padding=(12, 4, 12, 8))
        card.pack(fill="x", pady=(0, 10))
        card.columnconfigure(0, weight=1)
        if subtitle:
            ttk.Label(card, text=subtitle, style="CompHint.TLabel", wraplength=440, justify="left").grid(
                row=0, column=0, columnspan=3, sticky="w", pady=(0, 4))
        return card

    def _comp_section(self, card, row, text):
        ttk.Label(card, text=text, style="CompSection.TLabel").grid(row=row, column=0, columnspan=3, sticky="w",
                                                                   pady=(8, 0))

    def _build_tab_competition(self, parent):
        """Provas 1 e 2 do caderno de regras, tudo numa aba: ajustes da prova e do carro
        (os mesmos da aba Comandos), simulador, iniciar/parar, fase e terminal do carro."""
        self.comp_vars = {}
        for key, value in COMPETITION_DEFAULTS.items():
            variable = tk.BooleanVar(value=value) if isinstance(value, bool) else tk.StringVar(value=value)
            variable.trace_add("write", lambda *_: self._refresh_competition())
            self.comp_vars[key] = variable
        v, m = self.comp_vars, self.mission_vars
        ink, muted = self.COMP_INK, self.COMP_MUTED

        style = ttk.Style(self)
        style.configure("Comp.TLabelframe", padding=(12, 4))
        style.configure("Comp.TLabelframe.Label", font=("Arial", 13, "bold"), foreground=ink)
        style.configure("CompHint.TLabel", font=("Arial", 10), foreground=muted)
        style.configure("CompUnit.TLabel", font=("Arial", 11), foreground=muted)
        style.configure("CompSection.TLabel", font=("Arial", 11, "bold"), foreground="#2b5290")

        ########################################
        # Faixa do topo: titulo e veiculo
        header = tk.Frame(parent, bg=ink)
        header.pack(fill="x")
        tk.Label(header, text="🏁  Copa FVA 2026/2", bg=ink, fg="white", font=("Arial", 17, "bold")).pack(
            side="left", padx=14, pady=8)
        tk.Label(header, text="provas 1 e 2 do caderno de regras", bg=ink, fg="#9fb3cc",
                 font=("Arial", 11)).pack(side="left", pady=(6, 0))
        tk.Button(header, text="🔄 Procurar carro", relief="flat", bg="#1d3b66", fg="white",
                  activebackground="#2b5290", activeforeground="white", font=("Arial", 10, "bold"), padx=10,
                  cursor="hand2", command=lambda: threading.Thread(target=self.refresh_ips, daemon=True).start()
                  ).pack(side="right", padx=(6, 14), pady=8)
        self.comp_vehicle_label = tk.Label(header, text="🔍 procurando o carro…", bg=ink, fg="#cfd8e3",
                                           font=("Arial", 12, "bold"))
        self.comp_vehicle_label.pack(side="right")

        body = ttk.PanedWindow(parent, orient="horizontal")
        body.pack(fill="both", expand=True, padx=10, pady=10)
        left = ttk.Frame(body)
        right = ttk.Frame(body)
        body.add(left, weight=1)
        body.add(right, weight=1)

        def initial_split(_event=None):
            # Na primeira vez que a aba aparece (antes disso a largura e 1 px).
            width = body.winfo_width()
            if width > 1 and not getattr(self, "_comp_split_done", False):
                self._comp_split_done = True
                body.sashpos(0, max(530, int(width * .48)))

        body.bind("<Configure>", initial_split, add="+")
        settings, self._comp_wheel = self._comp_scrollable(left)

        ########################################
        # Escolha da prova: dois botoes grandes
        selector = ttk.Frame(settings)
        selector.pack(fill="x", pady=(0, 10))
        self.comp_prova_buttons = {}
        for column, (value, title, subtitle) in enumerate((
                ("1", "① Bifurcação", "placa escolhe o ramo"),
                ("2", "② Rotatória", "placa escolhe a saída"),
                ("3", "③ Corrida", "verde à esquerda"),
                ("4", "④ Corrida", "verde à direita"))):
            button = tk.Button(selector, text=f"{title}\n{subtitle}", font=("Arial", 12, "bold"), relief="flat",
                               justify="center", padx=8, pady=8, cursor="hand2", borderwidth=0,
                               command=lambda value=value: v["prova"].set(value))
            button.grid(row=0, column=column, sticky="ew", padx=3)
            selector.columnconfigure(column, weight=1, uniform="prova")
            self.comp_prova_buttons[value] = button
        ttk.Label(settings, style="CompHint.TLabel", wraplength=440, justify="left",
                  text="Provas 3 e 4 (corrida): roda o main.py com as opções da aba Comandos; "
                       "o carro só larga quando o obstáculo da frente for retirado. "
                       "3: verde à esquerda, vermelho à direita. 4: cores invertidas.").pack(anchor="w", pady=(0, 8))

        ########################################
        # Largada e tempo (todas as provas)
        card = self._comp_card(settings, "🚦 Largada e tempo")
        self._comp_field(card, 1, "Velocidade máxima nas retas", v["speed"], values=SPEED_PRESETS, unit="m/s",
                         editable=True)
        self._comp_field(card, 2, "Tempo limite da missão", v["time"], values=MISSION_TIMES, unit="s",
                         hint="conta a partir da largada; a espera parado não conta", editable=True)
        self._comp_field(card, 3, "Obstáculo da largada visto até", v["start_near"], unit="m",
                         hint="ultrassom; sem ver o obstáculo o carro nunca larga")
        self._comp_field(card, 4, "Confirmar a retirada por", v["start_confirm"], unit="s",
                         hint="uma leitura falsa isolada não faz o carro largar")
        ttk.Checkbutton(card, text="Parar se aparecer obstáculo durante a volta",
                        variable=v["obstacle_stop"]).grid(row=5, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Label(card, style="CompHint.TLabel", wraplength=440, justify="left",
                  text="Deixe desligado: na rotatória a ilha e os cones travavam o carro.").grid(
            row=6, column=0, columnspan=3, sticky="w")

        ########################################
        # Prova 1
        self.comp_frames = {}
        card = self.comp_frames["1"] = self._comp_card(
            settings, "① Bifurcação",
            "O ramo é escolhido pelos cones: o carro segue o corredor do lado pedido e ignora o divisor do Y.")
        self._comp_field(card, 1, "Ramo se a placa não for lida", v["branch_default"],
                         choices=(("esquerda", "Esquerda"), ("direita", "Direita")))
        self._comp_field(card, 2, "Parar antes da placa PARE (ID 0)", v["stop_before_cm"], unit="cm",
                         hint="frente do carro até a placa; fica 3,5 s parado e encerra")

        ########################################
        # Prova 2
        card = self.comp_frames["2"] = self._comp_card(
            settings, "② Rotatória",
            "O carro ajusta o círculo da rotatória com os cones de fora (a câmera quase nunca vê a ilha) e "
            "segue o meio da faixa em sentido anti-horário.")
        self._comp_section(card, 1, "Decisão")
        self._comp_field(card, 2, "Saída se a placa não for lida", v["exit_default"],
                         choices=tuple((str(k), f"Saída {k}") for k in range(1, 5)))
        self._comp_field(card, 3, "Como achar a saída", v["count"], choices=(
            ("ambos", "Círculo + faixa"), ("faixa", "Só a faixa"), ("odometria", "Só odometria")),
            hint="recomendado: círculo + faixa amarela")
        self._comp_section(card, 4, "Pista (meça com a trena)")
        self._comp_field(card, 5, "Largura da faixa da rotatória", v["lane_width"], unit="m",
                         hint="0 = automático (0,9 m). Meça: a câmera quase nunca vê a ilha")
        self._comp_field(card, 6, "Frente do carro até a borda", v["start_gap"], unit="m",
                         hint="na largada, até a linha dos cones de fora. A reta da entrada sai daqui")
        self._comp_field(card, 7, "Raio da ilha", v["sim_island"], unit="m",
                         hint="do centro até os cones verdes; só o simulador usa")
        self._comp_section(card, 8, "Velocidade")
        self._comp_field(card, 9, "Na rotatória", v["roundabout_speed"], unit="m/s")
        self._comp_field(card, 10, "Ao entrar e ao sair", v["maneuver_speed"], unit="m/s")
        self._comp_section(card, 11, "Entrada  (🎯 Otimizar ajusta sozinho)")
        self._comp_field(card, 12, "Andar reto antes de virar", v["entry_straight"], unit="m",
                         values=("auto", "0", "0.05", "0.10", "0.20", "0.30", "0.40", "0.50"), editable=True,
                         hint="auto = frente até a borda − 0,15 m")
        self._comp_field(card, 13, "Quanto virar para entrar", v["entry_angle"], unit="°",
                         hint="bate na borda de fora → aumente; na ilha → diminua")
        self._comp_field(card, 14, "Raio da curva de entrada", v["entry_radius"], unit="m")
        self._comp_section(card, 15, "Saída")
        self._comp_field(card, 16, "Antecipar a saída", v["exit_lead"], unit="m",
                         hint="bate no cone antes do acesso → diminua; passa do acesso → aumente")
        self._comp_field(card, 17, "Raio da curva de saída", v["exit_radius"], unit="m",
                         hint="o mínimo do carro é ~1,1 m")
        self._comp_field(card, 18, "Andar depois de sair (máx.)", v["after_exit"], unit="m",
                         hint="para 1 m depois de os cones do acesso acabarem")
        self._comp_section(card, 19, "Visão")
        self._comp_field(card, 20, "Saturação mínima da faixa amarela", v["strip_sat"],
                         hint="0 a 255. A faixa não vira linha azul no vídeo → diminua")
        ttk.Checkbutton(card, text="Seguir o círculo ajustado (recomendado)", variable=v["circle"]).grid(
            row=21, column=0, columnspan=3, sticky="w", pady=(6, 0))

        ########################################
        # Carro e visao: as MESMAS variaveis da aba Comandos
        card = self._comp_card(settings, "🚗 Carro e visão",
                               "As mesmas opções da aba Comandos: mudar aqui muda lá também.")
        self.comp_car_card = card
        row = ttk.Frame(card)
        row.grid(row=1, column=0, columnspan=3, sticky="w", pady=(3, 3))
        ttk.Checkbutton(row, text="Classificador de cones (rede):", variable=m["classifier"]).pack(side="left")
        ttk.Entry(row, textvariable=m["classifier_path"], width=22).pack(side="left", padx=(6, 0))
        self._comp_field(card, 2, "Lado do quadrado preto do ArUco", m["marker_side_cm"], unit="cm",
                         hint="meça! vazio = 10 cm. Dá a distância da placa e a parada da prova 1")
        self._comp_field(card, 3, "Altura do centro da placa", m["marker_height_cm"], unit="cm",
                         hint="vazio = calcula pelo tamanho")
        self._comp_field(card, 4, "Ganho do Stanley (k)", m["stanley_gain"], values=STANLEY_GAINS, editable=True)
        self._comp_field(card, 5, "Esterço nas curvas à esquerda", m["steer_left"], values=STEER_SCALES,
                         unit="%", editable=True, hint="curva fecha demais para um lado: baixe esse lado")
        self._comp_field(card, 6, "Esterço nas curvas à direita", m["steer_right"], values=STEER_SCALES,
                         unit="%", editable=True)
        self._comp_field(card, 7, "Acelerador mínimo", m["throttle_offset"], values=THROTTLE_OFFSETS,
                         editable=True, hint="auto = o carro aprende")
        checks = ttk.Frame(card)
        checks.grid(row=8, column=0, columnspan=3, sticky="w", pady=(6, 0))
        for index, (key, text) in enumerate((
                ("stream", "Transmitir vídeo (Ver câmera)"), ("cone_debug", "Gravar debug dos cones"),
                ("imu", "Giroscópio (IMU)"), ("trim_learning", "Aprender o centro da direção"),
                ("pure_pursuit", "Pure pursuit no lugar do Stanley"), ("estimator", "Estimador do corredor"))):
            ttk.Checkbutton(checks, text=text, variable=m[key]).grid(row=index, column=0, sticky="w", pady=1)
        more_button = ttk.Button(card, text="Mais opções ▸")
        more_button.grid(row=9, column=0, sticky="w", pady=(8, 0))
        more = ttk.Frame(card)
        self._comp_field(more, 0, "Largura da imagem da visão", m["vision_width"], values=VISION_WIDTHS, unit="px")
        self._comp_field(more, 1, "Filtro da direção", m["steering_filter"], values=STEERING_FILTERS,
                         unit="quadros")
        self._comp_field(more, 2, "Curva mais fechada da pista", m["min_radius"], values=CURVE_RADII, unit="m")
        self._comp_field(more, 3, "Aceleração lateral nas curvas", m["curve_lateral_accel"], values=CURVE_ACCELS,
                         unit="m/s²", editable=True)
        more_checks = ttk.Frame(more)
        more_checks.grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))
        for index, (key, text) in enumerate((
                ("preview", "Reduzir antes da curva"), ("refine", "Refino da base dos cones longe"),
                ("new_start", "Partida nova (sem engasgo)"), ("cpu_cores", "Controle e visão em núcleos separados"),
                ("two_workers", "Visão com 2 auxiliares"), ("fast_camera", "Câmera em MJPG"),
                ("cone_map", "Mapa SLAM de reserva"), ("path_memory", "Memória do traçado"))):
            ttk.Checkbutton(more_checks, text=text, variable=m[key]).grid(row=index, column=0, sticky="w", pady=1)

        def toggle_more():
            if more.winfo_manager():
                more.grid_forget()
                more_button.configure(text="Mais opções ▸")
            else:
                more.grid(row=10, column=0, columnspan=3, sticky="ew", pady=(4, 0))
                more_button.configure(text="Menos opções ▾")

        more_button.configure(command=toggle_more)

        ########################################
        # Simulador com as medidas da pista
        card = self._comp_card(settings, "🧪 Simular no notebook",
                               "Roda a prova no simulador com os ajustes e as medidas da pista acima.")
        sim1 = self.comp_sim_prova1 = ttk.Frame(card)
        sim1.columnconfigure(0, weight=1)
        self._comp_field(sim1, 0, "Largura da pista", v["sim_width"], unit="m")
        sim1.grid(row=1, column=0, columnspan=3, sticky="ew")
        sim2 = self.comp_sim_prova2 = ttk.Frame(card)
        ttk.Checkbutton(sim2, text="Testar as 4 saídas", variable=v["sim_all_exits"]).grid(
            row=0, column=0, sticky="w")
        ttk.Checkbutton(sim2, text="Câmera sem ver a ilha (pior caso)", variable=v["sim_hide_island"]).grid(
            row=1, column=0, sticky="w")
        sim2.grid(row=2, column=0, columnspan=3, sticky="ew")
        sim_buttons = ttk.Frame(card)
        sim_buttons.grid(row=3, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Button(sim_buttons, text="🧪 Simular agora", command=self.simulate_competition).pack(side="left")
        self.comp_optimize_button = ttk.Button(sim_buttons, text="🎯 Otimizar para esta pista",
                                               command=lambda: self.simulate_competition(optimize=True))
        self.comp_optimize_button.pack(side="left", padx=(8, 0))
        self.comp_optimize_hint = ttk.Label(
            card, style="CompHint.TLabel", wraplength=440, justify="left",
            text="Otimizar: ~20 s. Testa a entrada e a antecipação da saída nas 4 saídas com as medidas da "
                 "pista e oferece aplicar os melhores valores.")
        self.comp_optimize_hint.grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))

        ########################################
        # Comando gerado
        card = self._comp_card(settings, "⌨ Comando que vai rodar no carro",
                               "Gerado pelos campos. Dá para editar à mão; mudar um campo gera de novo.")
        self.comp_cmd_text = tk.Text(card, height=7, bg="#0d1117", fg="#c9d1d9", insertbackground="white",
                                     font=("Courier", 10), wrap="word", relief="flat", padx=6, pady=4)
        self.comp_cmd_text.grid(row=1, column=0, columnspan=3, sticky="ew")

        ########################################
        # Painel da direita: estado da prova
        panel = tk.Frame(right, bg="white", highlightbackground="#d5dbe3", highlightthickness=1)
        panel.pack(fill="x")
        self.comp_prova_label = tk.Label(panel, text="", bg="white", fg=muted, font=("Arial", 11, "bold"))
        self.comp_prova_label.pack(anchor="w", padx=16, pady=(12, 0))
        self.comp_phase_label = tk.Label(panel, text="Pronto para iniciar", bg="white", fg=ink,
                                         font=("Arial", 26, "bold"))
        self.comp_phase_label.pack(anchor="w", padx=16)
        self.comp_steps_frame = tk.Frame(panel, bg="white")
        self.comp_steps_frame.pack(anchor="w", padx=16, pady=(6, 6))
        self.comp_status_label = tk.Label(
            panel, bg="white", fg="#33414f", font=("Arial", 12), justify="left", anchor="w", wraplength=560,
            text="Envie o código, posicione o carro com o obstáculo à frente e clique em INICIAR PROVA.")
        self.comp_status_label.pack(fill="x", padx=16)
        info = tk.Frame(panel, bg="white")
        info.pack(fill="x", padx=16, pady=(8, 12))
        self.comp_decision_label = tk.Label(info, text="Decisão: —", bg="white", fg=ink, font=("Arial", 13, "bold"))
        self.comp_decision_label.pack(side="left")
        self.comp_qps_label = tk.Label(info, text="Visão: — q/s", bg="white", fg=muted, font=("Arial", 11))
        self.comp_qps_label.pack(side="right")
        panel.bind("<Configure>", lambda e: self.comp_status_label.configure(wraplength=max(200, e.width - 40)))

        ########################################
        # Botoes
        actions = ttk.Frame(right)
        actions.pack(fill="x", pady=(10, 4))
        actions.columnconfigure(0, weight=3)
        actions.columnconfigure(1, weight=2)
        tk.Button(actions, text="▶  INICIAR PROVA", command=self.run_competition, bg=self.COMP_GO, fg="white",
                  activebackground="#14733a", activeforeground="white", font=("Arial", 16, "bold"),
                  relief="flat", pady=10, cursor="hand2").grid(row=0, column=0, sticky="ew", padx=(0, 6))
        tk.Button(actions, text="⏹  PARAR", command=lambda: self.mission_action("encerrar"), bg=self.COMP_STOP,
                  fg="white", activebackground="#a31f1f", activeforeground="white", font=("Arial", 16, "bold"),
                  relief="flat", pady=10, cursor="hand2").grid(row=0, column=1, sticky="ew", padx=(6, 0))
        tools = ttk.Frame(right)
        tools.pack(fill="x", pady=(4, 8))
        for column, (text, command) in enumerate((
                ("📤 Enviar código", self.competition_send_code),
                ("📷 Ver câmera", self.open_camera_stream),
                ("🔓 Liberar parada", lambda: self.mission_action("liberar")),
                ("📥 Coletar dados", self.collect_data),
                ("🧹 Limpar", self.clear_competition_log))):
            ttk.Button(tools, text=text, command=command).grid(row=0, column=column, sticky="ew",
                                                              padx=(0 if column == 0 else 4, 0))
            tools.columnconfigure(column, weight=1)

        ########################################
        # Terminal do carro (tudo o que a aba Comandos mostra, com a prova em destaque)
        ttk.Label(right, text="Terminal do carro", style="CompSection.TLabel").pack(anchor="w")
        self.comp_log = scrolledtext.ScrolledText(right, height=12, bg="#0d1117", fg="#c9d1d9",
                                                  insertbackground="white", font=("Courier", 10), relief="flat",
                                                  padx=6, pady=4)
        self.comp_log.pack(fill="both", expand=True, pady=(2, 0))
        for tag, color in ANSI_TAG_COLORS.items():
            self.comp_log.tag_configure(tag, foreground=color)
        self.comp_log.tag_configure("prova", foreground="#f2cc60", font=("Courier", 10, "bold"))
        self.comp_log.tag_configure("erro", foreground="#ff6b6b", font=("Courier", 10, "bold"))
        self.comp_log.tag_configure("ok", foreground="#56d364", font=("Courier", 10, "bold"))
        self.comp_log.tag_configure("gui", foreground="#8ab4f8")
        self.comp_log.configure(state="disabled")
        self._refresh_competition()

    def competition_options(self):
        return {key: variable.get() for key, variable in getattr(self, "comp_vars", {}).items()}

    def _render_comp_steps(self, prova, phase=None):
        """Etapas da prova como fichas: feitas (verde claro), atual (verde), proximas (cinza)."""
        frame = self.comp_steps_frame
        for child in frame.winfo_children():
            child.destroy()
        current = competition_step_index(prova, phase) if phase else -1
        steps = COMPETITION_STEPS.get(int(prova), ())
        for index, (label, _) in enumerate(steps):
            if index == current:
                bg, fg = (self.COMP_WAIT if phase == "LARGADA" else self.COMP_GO), "white"
            elif index < current:
                bg, fg = "#d8f0e0", "#1a6b3a"
            else:
                bg, fg = "#eef1f5", "#7a8796"
            tk.Label(frame, text=f" {index + 1}  {label} ", bg=bg, fg=fg, font=("Arial", 10, "bold"),
                     padx=6, pady=3).pack(side="left", padx=(0, 4))

    def _refresh_competition(self):
        """Mostra so o quadro da prova escolhida e regera o comando."""
        if not hasattr(self, "comp_log"):
            return
        options = self.competition_options()
        prova = options.get("prova", "1")
        for key, button in self.comp_prova_buttons.items():
            selected = key == prova
            button.configure(bg=self.COMP_INK if selected else "#e8edf3", fg="white" if selected else self.COMP_INK,
                             activebackground="#1d3b66" if selected else "#dbe2ea",
                             activeforeground="white" if selected else self.COMP_INK)
        for key, frame in self.comp_frames.items():
            if key == prova:
                if not frame.winfo_manager():
                    frame.pack(fill="x", pady=(0, 10), before=self.comp_car_card)
            else:
                frame.pack_forget()
        for widget, show in ((self.comp_sim_prova1, prova == "1"), (self.comp_sim_prova2, prova == "2"),
                             (self.comp_optimize_hint, prova == "2")):
            widget.grid() if show else widget.grid_remove()
        if prova == "2":
            self.comp_optimize_button.pack(side="left", padx=(8, 0))
        else:
            self.comp_optimize_button.pack_forget()
        if getattr(self, "_comp_shown_prova", None) != prova:
            self._comp_shown_prova = prova
            self.comp_prova_label.configure(text=COMPETITION_TITLES.get(prova, "").upper())
            self._render_comp_steps(prova)
        try:
            command = build_competition_command(options, self.mission_options())
        except ValueError as error:
            command = f"# {error}"
        self.comp_cmd_text.delete("1.0", "end")
        self.comp_cmd_text.insert("end", command)

    def competition_log_write(self, text, tag=None):
        """Escreve no terminal da aba (com as cores ANSI do carro e um destaque opcional)."""
        if not hasattr(self, "comp_log"):
            return
        write_ansi(self.comp_log, text.rstrip("\n"), tag)

    def _comp_mirror(self, text):
        """Linha do terminal de Comandos repetida na aba Competicao, com destaque."""
        clean = ANSI_ESCAPE_RE.sub("", text)
        if re.search(r"Traceback|Error|❌|ERRO", clean):
            tag = "erro"
        elif "PROVA" in clean:
            tag = "prova"
        else:
            tag = None
        self.competition_log_write(text, tag)

    def clear_competition_log(self):
        self.comp_log.configure(state="normal")
        self.comp_log.delete("1.0", "end")
        self.comp_log.configure(state="disabled")

    def competition_send_code(self):
        """Envia o codigo para o carro (como a aba Enviar Arquivos). Sem nada
        selecionado la, envia a pasta veiculo_real inteira."""
        if not self.selected_files:
            project_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "")
            self.selected_files.append(project_dir)
            self.files_listbox.insert("end", project_dir)
        self.competition_log_write("📤 Enviando para o carro: " + ", ".join(self.selected_files), "gui")
        self.send_to_selected()

    def run_competition(self):
        """Roda o comando da prova no carro (mesmo caminho do Executar da aba Comandos)."""
        targets = self.get_selected_devices()
        if not targets:
            messagebox.showinfo("Nenhum alvo", "Nenhum veículo foi detectado. Clique em 🔄 Procurar carro.")
            return
        command = self.comp_cmd_text.get("1.0", "end").strip()
        if not command or command.startswith("#"):
            messagebox.showerror("Comando inválido", command or "Comando vazio")
            return
        self.telemetry = {}
        while not self.telemetry_queue.empty():
            try:
                self.telemetry_queue.get_nowait()
            except queue.Empty:
                break
        self.update_plot()
        prova = self.competition_options().get("prova", "1")
        self.comp_phase_label.configure(text="Iniciando…", fg=self.COMP_WAIT)
        self.comp_status_label.configure(text="Conectando ao carro e abrindo a câmera.")
        self.comp_decision_label.configure(text="Decisão: —")
        self._render_comp_steps(prova)
        self.competition_log_write(f"▶ {command}", "gui")
        threading.Thread(target=self._run_remote_cmds, args=(targets, [command]), daemon=True).start()

    def simulate_competition(self, optimize=False):
        """Simulador local com os mesmos ajustes (tools/pista_competicao.py), no notebook.
        optimize: procura a entrada e a antecipacao da saida e oferece aplicar."""
        try:
            argv = competition_sim_command(self.competition_options(), optimize=optimize)
        except ValueError as error:
            messagebox.showerror("Campo inválido", str(error))
            return
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.competition_log_write("🧪 " + " ".join(shlex.quote(part) for part in argv[1:]), "gui")
        self.comp_status_label.configure(text="Otimizando para esta pista (~20 s)…" if optimize
                                         else "Simulando no notebook…")

        def line_tag(line):
            if "FALHA" in line:
                return "erro"
            if COMPETITION_SIM_RE.search(line) or "RECOMENDADO" in line:
                return "prova"
            return "ok" if ": OK" in line else None

        def work():
            try:
                process = subprocess.Popen(argv, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True)
                for line in process.stdout:
                    self.ui(self.competition_log_write, line, line_tag(line))
                    best = parse_competition_best(line)
                    if best:
                        self.ui(self._offer_competition_best, *best)
                    match = COMPETITION_SIM_RE.search(line)
                    if match:
                        right, total, hits = match.groups()
                        self.ui(self.comp_status_label.configure,
                                text=f"Simulador: {right} de {total} tentativas certas, {hits} toque(s) em cone.")
                process.wait()
                self.ui(self.competition_log_write, f"🧪 simulador terminou (código {process.returncode})", "gui")
            except OSError as error:
                self.ui(self.competition_log_write, f"❌ simulador: {error}", "erro")

        threading.Thread(target=work, daemon=True).start()

    def _offer_competition_best(self, values, summary):
        """Mostra a recomendacao do otimizador e aplica nos campos se o usuario aceitar."""
        names = {"entry_straight": "Andar reto antes de virar", "entry_angle": "Quanto virar para entrar",
                 "exit_lead": "Antecipar a saída"}
        lines = "\n".join(f"• {names[key]}: {self.comp_vars[key].get()} → {value}" for key, value in values.items())
        self.comp_status_label.configure(text=f"Otimizador: {summary}")
        if messagebox.askyesno("Aplicar a recomendação?",
                               f"No simulador, com as medidas desta pista: {summary}.\n\n{lines}\n\nAplicar?"):
            for key, value in values.items():
                self.comp_vars[key].set(value)
            self.competition_log_write("🎯 recomendação aplicada nos campos", "ok")

    def _competition_line(self, name, clean_line):
        """Linhas da prova (main.py): fase, etapa, situacao e decisao no painel."""
        decision = parse_competition_decision(clean_line)
        if decision:
            self.ui(self.comp_decision_label.configure, text=f"Decisão: {decision}")
        parsed = parse_competition_line(clean_line)
        if parsed is None:
            return
        prova, phase, situation = parsed
        title, color = COMPETITION_PHASES.get(phase, (phase.replace("_", " ").title(), self.COMP_GO))
        self.ui(self.comp_phase_label.configure, text=title, fg=color)
        self.ui(self.comp_status_label.configure, text=situation)
        self.ui(self._render_comp_steps, prova, phase)

    def _build_tab_video(self, parent):
        controls = ttk.Frame(parent)
        controls.pack(fill="x", padx=10, pady=10)
        ttk.Label(controls, text="Porta HTTP:").pack(side="left")
        self.video_port = tk.StringVar(value="8080")
        ttk.Entry(controls, textvariable=self.video_port, width=7).pack(
            side="left", padx=6
        )
        ttk.Button(controls, text="Conectar", command=self.start_live_video).pack(
            side="left", padx=5
        )
        ttk.Button(controls, text="Parar", command=self.stop_live_video).pack(
            side="left", padx=5
        )
        # Missao: os botoes ficam aqui, junto do video (o que se olha durante o teste).
        mission = ttk.LabelFrame(parent, text="Missão")
        mission.pack(fill="x", padx=10, pady=(0, 6))
        for text, action in (
            ("▶ Iniciar", None),
            ("⏹ Encerrar", "encerrar"),
            ("🔄 Reiniciar", "reiniciar"),
            ("🔓 Liberar parada", "liberar"),
        ):
            command = (
                self.run_cmds_on_selected
                if action is None
                else (lambda a=action: self.mission_action(a))
            )
            ttk.Button(mission, text=text, command=command).pack(
                side="left", padx=4, pady=4
            )
        self.mission_status = ttk.Label(
            mission, text="Iniciar usa o comando da aba Comandos."
        )
        self.mission_status.pack(side="left", padx=10)
        self.vision_qps_status = ttk.Label(mission, text="Visão computacional: — QPS")
        self.vision_qps_status.pack(side="right", padx=10)
        self.video_status = ttk.Label(
            parent, text="Execute main.py com a camera habilitada e clique em Conectar."
        )
        self.video_status.pack(anchor="w", padx=10)
        self.live_video_label = tk.Label(
            parent, text="Sem video", bg="black", fg="white"
        )
        self.live_video_label.pack(fill="both", expand=True, padx=10, pady=10)
        self.live_video_label.bind("<Configure>", self._resize_live_video)

    def start_live_video(self):
        targets = self.get_selected_devices()
        if not targets:
            messagebox.showinfo("Video", "Nenhum veiculo detectado.")
            return
        try:
            port = int(self.video_port.get())
            if not 1 <= port <= 65535:
                raise ValueError()
        except ValueError:
            messagebox.showerror("Video", "Porta HTTP invalida.")
            return
        self.stop_live_video()
        self.live_video_running = True
        self.live_video_generation += 1
        generation = self.live_video_generation
        ip = targets[0][1]
        self.video_status.config(text=f"Conectando a {ip}:{port} ...")
        threading.Thread(
            target=self._live_video_worker, args=(ip, port, generation), daemon=True
        ).start()

    def stop_live_video(self):
        self.live_video_running = False
        self.live_video_generation += 1
        self.live_video_frame = None
        if hasattr(self, "video_status"):
            self.video_status.config(text="Video desconectado.")

    def _live_video_worker(self, ip, port, generation):
        url = f"http://{ip}:{port}/frame.png"
        while self.live_video_running and generation == self.live_video_generation:
            try:
                with urllib.request.urlopen(url, timeout=1.5) as response:
                    data = response.read(2_000_000)
                if generation != self.live_video_generation:
                    break
                try:
                    self.live_video_queue.put_nowait((generation, data, None))
                except queue.Full:
                    pass
                time.sleep(0.10)  # ate ~10 FPS; nao bloqueia a GUI
            except Exception as exc:
                try:
                    self.live_video_queue.put_nowait((generation, None, str(exc)))
                except queue.Full:
                    pass
                time.sleep(0.7)

    def _resize_live_video(self, event=None):
        """Ajusta a imagem ao espaço disponível sem distorcer a proporção."""
        if self.live_video_frame is None or not self.live_video_running:
            return
        try:
            width = max(1, self.live_video_label.winfo_width() - 12)
            height = max(1, self.live_video_label.winfo_height() - 12)
            src_w = self.live_video_frame.width()
            src_h = self.live_video_frame.height()
            if src_w < 1 or src_h < 1:
                return
            # Zoom inteiro usando Tk nativo: sem Pillow e sem alterar o stream.
            zoom = max(1, min(width // src_w, height // src_h))
            photo = (
                self.live_video_frame.zoom(zoom, zoom)
                if zoom > 1
                else self.live_video_frame
            )
            # Se a área disponível for menor que a imagem original, reduz proporcionalmente.
            if photo.width() > width or photo.height() > height:
                shrink = max(
                    (photo.width() + width - 1) // width,
                    (photo.height() + height - 1) // height,
                )
                photo = photo.subsample(shrink, shrink)
            self.live_video_photo = photo
            self.live_video_label.config(image=photo, text="")
        except tk.TclError:
            pass

    def _refresh_live_video(self):
        latest = None
        try:
            while True:
                latest = self.live_video_queue.get_nowait()
        except queue.Empty:
            pass
        if latest is not None:
            generation, data, error = latest
            if self.live_video_running and generation == self.live_video_generation:
                if data:
                    try:
                        self.live_video_frame = tk.PhotoImage(
                            data=base64.b64encode(data).decode("ascii"), format="png"
                        )
                        self._resize_live_video()
                        self.video_status.config(
                            text="Video conectado (imagem publicada pelo main.py)"
                        )
                    except Exception as exc:
                        self.video_status.config(text=f"Erro ao exibir quadro: {exc}")
                elif error:
                    self.video_status.config(text=f"Aguardando video: {error}")
        self.after(100, self._refresh_live_video)

    def _update_camera_mode_visibility(self, event=None):
        """Mostra a escolha de visao apenas para o teste da camera USB."""
        if self.test_module_var.get() == "Câmera USB":
            self.camera_mode_frame.pack(
                side="left", padx=(0, 12), before=self.test_run_button
            )
        else:
            self.camera_mode_frame.pack_forget()

    def _resize_camera_test(self, event=None):
        """Amplia a prévia do teste preservando a proporção, sem Pillow."""
        if self.camera_frame is None or self.camera_label is None:
            return
        try:
            if not self.camera_label.winfo_exists():
                return
            width = max(1, self.camera_label.winfo_width() - 12)
            height = max(1, self.camera_label.winfo_height() - 12)
            src_w = self.camera_frame.width()
            src_h = self.camera_frame.height()
            if src_w < 1 or src_h < 1:
                return
            zoom = max(1, min(width // src_w, height // src_h))
            photo = (
                self.camera_frame.zoom(zoom, zoom) if zoom > 1 else self.camera_frame
            )
            if photo.width() > width or photo.height() > height:
                shrink = max(
                    (photo.width() + width - 1) // width,
                    (photo.height() + height - 1) // height,
                )
                photo = photo.subsample(shrink, shrink)
            self.camera_photo = photo
            self.camera_label.configure(image=photo, text="")
        except tk.TclError:
            pass

    ########################################
    def _build_tab_tests(self, parent):

        ttk.Label(
            parent, text="Testar módulos individuais da biblioteca fva_car."
        ).pack(anchor="w", padx=10, pady=(10, 4))

        self.test_device_label = ttk.Label(
            parent, text="Veículo: aguardando detecção..."
        )
        self.test_device_label.pack(anchor="w", padx=10, pady=(0, 8))

        hint = ttk.Label(
            parent,
            text="O teste é executado na pasta remota definida no topo da janela.",
            foreground="#888",
        )
        hint.pack(anchor="w", padx=10, pady=(0, 8))

        controls = ttk.Frame(parent)
        controls.pack(fill="x", padx=10, pady=6)

        ttk.Label(controls, text="Módulo:").pack(side="left")

        # Começamos apenas com o módulo já validado.
        # Novos testes podem ser acrescentados aqui depois.
        self.test_modules = {
            "Encoder / RC / Chaves": "fva_car/encoder.py",
            "Ultrassom": "fva_car/ultrasonic.py",
            "Câmera USB": "__camera__",
            "Carro completo": "fva_car/car.py",
        }

        self.test_module_var = tk.StringVar(value="Encoder / RC / Chaves")

        self.test_module_combo = ttk.Combobox(
            controls,
            textvariable=self.test_module_var,
            values=list(self.test_modules.keys()),
            state="readonly",
            width=28,
        )
        self.test_module_combo.pack(side="left", padx=(8, 16))

        # Exibe o seletor de visao somente quando o modulo Camera USB estiver selecionado.
        self.camera_mode_frame = ttk.Frame(controls)
        ttk.Label(self.camera_mode_frame, text="Visão:").pack(side="left")
        self.camera_mode_var = tk.StringVar(value="Normal")
        self.camera_mode_combo = ttk.Combobox(
            self.camera_mode_frame,
            textvariable=self.camera_mode_var,
            values=["Normal", "ArUco", "Placas"],
            state="readonly",
            width=10,
        )
        self.camera_mode_combo.pack(side="left", padx=(6, 0))
        self.camera_mode_frame.pack(side="left", padx=(0, 12))
        self.test_module_combo.bind(
            "<<ComboboxSelected>>", self._update_camera_mode_visibility
        )
        self._update_camera_mode_visibility()

        self.test_run_button = ttk.Button(
            controls, text="▶ Executar", command=self.run_module_test
        )
        self.test_run_button.pack(side="left", padx=4)

        self.test_stop_button = ttk.Button(
            controls, text="■ Parar", command=self.stop_module_test, state="disabled"
        )
        self.test_stop_button.pack(side="left", padx=4)

        ttk.Button(controls, text="Gravar Arduino", command=self.flash_arduino).pack(
            side="left", padx=4
        )

        ttk.Button(controls, text="Limpar", command=self.clear_test_log).pack(
            side="left", padx=4
        )
        ttk.Button(
            controls, text="📂 Dados coletados", command=self.open_collected_data
        ).pack(side="left", padx=4)
        calibration = ttk.Frame(parent)
        calibration.pack(fill="x", padx=10, pady=(0, 6))
        ttk.Label(calibration, text="Calibração da câmera:").pack(side="left")
        ttk.Button(
            calibration, text="🖨 Marcadores da grade", command=self.calibration_markers
        ).pack(side="left", padx=4)
        ttk.Button(
            calibration, text="📷 Foto p/ calibração", command=self.calibration_photo
        ).pack(side="left", padx=4)

        ttk.Label(parent, text="Saída do teste:").pack(
            anchor="w", padx=10, pady=(10, 2)
        )

        self.test_log = scrolledtext.ScrolledText(
            parent,
            bg="black",
            fg="white",
            insertbackground="white",
            font=("Courier", 11),
        )
        self.test_log.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        # Cores ANSI usadas pelos módulos remotos
        for code, color in {
            "30": "#555555",
            "31": "#ff5555",
            "32": "#55ff55",
            "33": "#ffff55",
            "34": "#5555ff",
            "35": "#ff55ff",
            "36": "#55ffff",
            "37": "#ffffff",
            "90": "#555555",
            "91": "#ff5555",
            "92": "#55ff55",
            "93": "#ffff55",
            "94": "#5555ff",
            "95": "#ff55ff",
            "96": "#55ffff",
            "97": "#ffffff",
        }.items():
            self.test_log.tag_configure(f"ansi_{code}", foreground=color)
        self.test_log.configure(state="disabled")

    ########################################
    def _test_insert_colored(self, text):
        """Insere texto interpretando cores ANSI, sem adicionar quebra de linha."""
        current_tag = None
        pos = 0
        for match in ANSI_ESCAPE_RE.finditer(text):
            part = text[pos : match.start()]
            if part:
                self.test_log.insert("end", part, (current_tag,) if current_tag else ())
            for code in match.group()[2:-1].split(";"):
                if code in ("0", "39"):
                    current_tag = None
                elif code in ("1", "22"):
                    continue
                elif code in (
                    "30",
                    "31",
                    "32",
                    "33",
                    "34",
                    "35",
                    "36",
                    "37",
                    "90",
                    "91",
                    "92",
                    "93",
                    "94",
                    "95",
                    "96",
                    "97",
                ):
                    current_tag = f"ansi_{code}"
            pos = match.end()
        part = text[pos:]
        if part:
            self.test_log.insert("end", part, (current_tag,) if current_tag else ())

    ########################################
    def _queue_test_output(self, text):
        self.test_output_queue.put(text)

    ########################################
    def _flush_test_output(self):
        lines = []
        latest_status = None

        try:
            while len(lines) < 200:
                text = self.test_output_queue.get_nowait()

                plain = ANSI_ESCAPE_RE.sub("", text).lstrip()
                if (
                    plain.startswith("Vel =")
                    or plain.startswith("Distancia =")
                    or plain.startswith("Vel:")
                ):
                    latest_status = text
                else:
                    lines.append(text)
        except queue.Empty:
            pass

        if latest_status is not None:
            self.test_status_pending = latest_status

        if lines or latest_status is not None:
            self.test_log.configure(state="normal")

            # Se já existe uma linha dinâmica, remove-a antes de acrescentar
            # mensagens normais. Assim ela permanece sempre no final.
            if self.test_status_mark is not None:
                try:
                    self.test_log.delete(self.test_status_mark, "end-1c")
                except tk.TclError:
                    pass
                self.test_status_mark = None

            if lines:
                self._test_insert_colored("\n".join(lines) + "\n")

            if self.test_status_pending is not None:
                self.test_status_mark = self.test_log.index("end-1c")
                self._test_insert_colored(self.test_status_pending)

            self.test_log.see("end")
            self.test_log.configure(state="disabled")

        self.after(50, self._flush_test_output)

    ########################################
    def testlog_write(self, text):
        self.test_log.configure(state="normal")
        self._test_insert_colored(text + "\n")
        self.test_log.see("end")
        self.test_log.configure(state="disabled")

    ########################################
    def clear_test_log(self):
        self.test_log.configure(state="normal")
        self.test_log.delete("1.0", "end")
        self.test_log.configure(state="disabled")
        self.test_status_pending = None
        self.test_status_mark = None
        # Descarta mensagens pendentes de execuções anteriores.
        while True:
            try:
                self.test_output_queue.get_nowait()
            except queue.Empty:
                break

    ########################################
    def run_module_test(self):

        if self.test_running:
            messagebox.showinfo(
                "Teste em execução", "Já existe um teste de módulo em execução."
            )
            return

        targets = self.get_selected_devices()

        if not targets:
            messagebox.showinfo(
                "Nenhum alvo",
                "Nenhum veículo foi detectado. Atualize os IPs e tente novamente.",
            )
            return

        module_name = self.test_module_var.get()
        module_path = self.test_modules.get(module_name)

        if not module_path:
            messagebox.showerror(
                "Módulo inválido", "O módulo selecionado não foi encontrado."
            )
            return

        name, ip = targets[0]

        # Cada novo teste começa com o terminal limpo.
        self.clear_test_log()
        self.test_running = True
        self.test_remote_pid = None
        self.test_remote_ip = ip
        self.test_run_id = uuid.uuid4().hex
        self.test_status_pending = None
        self.test_status_mark = None
        self.test_run_button.configure(state="disabled")
        self.test_stop_button.configure(state="normal")
        self.test_device_label.configure(text=f"Veículo: {name.upper()} — {ip}")

        self.testlog_write("")
        self.testlog_write("=" * 60)
        self.testlog_write(f"Teste: {module_name}")
        self.testlog_write(f"Veículo: {name.upper()} ({ip})")
        self.testlog_write("=" * 60)

        if module_path == "__camera__":
            self._open_camera_window()
            camera_mode = self.camera_mode_var.get()
        else:
            camera_mode = None

        threading.Thread(
            target=(
                self._run_camera_test
                if module_path == "__camera__"
                else self._run_module_test
            ),
            args=(
                (name, ip, camera_mode)
                if module_path == "__camera__"
                else (name, ip, module_path)
            ),
            daemon=True,
        ).start()

    ########################################
    def calibration_markers(self):
        """PDF com o mapa dos pontos que a camera ve e um marcador por ponto (grade_calibracao.py)."""
        root = Path(__file__).resolve().parents[1]
        pdf = root / "calibracao" / "marcadores_grade.pdf"
        result = subprocess.run(
            [
                sys.executable,
                str(root / "tools" / "grade_calibracao.py"),
                "--pdf",
                str(pdf),
            ],
            cwd=str(root),
            capture_output=True,
            text=True,
        )
        self.clear_test_log()
        self._queue_test_output((result.stdout + result.stderr).strip())
        if result.returncode != 0:
            messagebox.showerror(
                "Marcadores", "Não foi possível gerar o PDF (veja a saída do teste)."
            )
            return
        self._queue_test_output(
            "Imprima em tamanho real. Página 1: onde marcar e como medir. Depois: cole cada marcador com o "
            "centro (onde os pretos se tocam) no ponto. A foto p/ calibração usa a mesma numeração."
        )
        open_file(pdf)

    def calibration_photo(self):
        """Tira a foto no carro, baixa e abre a calibração manual."""
        targets = self.get_selected_devices()
        if not targets:
            messagebox.showinfo("Nenhum alvo", "Nenhum veículo foi detectado.")
            return
        if self.test_running:
            messagebox.showinfo(
                "Câmera ocupada", "Pare o teste em execução antes da foto."
            )
            return
        if not messagebox.askokcancel(
            "Foto para calibração",
            "Deixe o carro parado, com os pontos medidos visíveis no chão e nenhuma missão "
            "rodando. Depois da foto, clique em cada ponto e digite as distâncias a partir "
            "do centro do eixo dianteiro.\n\nTirar a foto agora?",
        ):
            return
        self.clear_test_log()
        threading.Thread(
            target=self._calibration_photo_worker, args=targets[0], daemon=True
        ).start()

    def _calibration_photo_worker(self, name, ip):
        workdir = (self.dest_entry.get().strip() or DEFAULT_DEST).rstrip("/")
        root = Path(__file__).resolve().parents[1]
        local = (
            root / "calibracao" / "fotos" / time.strftime("foto_%Y-%m-%d_%Hh%Mm%S.jpg")
        )
        remote = "/tmp/fva_calibracao.jpg"
        client = None
        try:
            self._queue_test_output(f"Foto para calibração em {name.upper()} ({ip})...")
            client = self._connect_ssh(ip)
            _, out, err = client.exec_command(
                f"cd {shlex.quote(workdir)} && python3 tools/calibrar_camera_lateral.py"
                f" --capturar {remote}",
                timeout=60,
            )
            text = _output_text(out).strip()
            if out.channel.recv_exit_status() != 0:
                raise RuntimeError(text + " " + _output_text(err).strip())
            self._queue_test_output(text)
            local.parent.mkdir(parents=True, exist_ok=True)
            sftp = client.open_sftp()
            try:
                sftp.get(remote, str(local))
            finally:
                sftp.close()
            self._queue_test_output(f"Foto salva em {local}")
            self._queue_test_output(
                "Abrindo a calibração manual. Ao salvar, envie ao carro (Enviar arquivos)."
            )
            subprocess.Popen(
                [
                    sys.executable,
                    str(root / "tools" / "calibrar_camera_lateral.py"),
                    "--image",
                    str(local),
                    "--livre",
                ],
                cwd=str(root),
            )
        except Exception as exc:
            self._queue_test_output(f"Erro na foto para calibração: {exc}")
        finally:
            if client:
                try:
                    client.close()
                except Exception:
                    pass

    ########################################
    def _open_camera_window(self):
        if self.camera_window is not None and self.camera_window.winfo_exists():
            self.camera_window.destroy()
        window = tk.Toplevel(self)
        window.title("FVA — Câmera USB")
        window.geometry("680x560")
        window.protocol("WM_DELETE_WINDOW", self._close_camera_window)
        self.camera_window = window
        self.camera_label = tk.Label(
            window, text="Aguardando imagem...", bg="black", fg="white"
        )
        self.camera_label.pack(fill="both", expand=True, padx=10, pady=10)
        self.camera_label.bind("<Configure>", self._resize_camera_test)
        ttk.Label(
            window,
            text="Prévia HTTP (até 10 FPS, 320×240). Fechar a janela interrompe o teste.",
        ).pack(pady=(0, 8))

    def _close_camera_window(self):
        self.stop_module_test()
        if self.camera_window is not None:
            self.camera_window.destroy()
        self.camera_window = None
        self.camera_label = None
        self.camera_photo = None
        self.camera_frame = None

    def _show_camera_frame(self, image_bytes):
        if self.camera_label is None or not self.camera_label.winfo_exists():
            return
        try:
            self.camera_frame = tk.PhotoImage(
                data=base64.b64encode(image_bytes).decode("ascii"), format="png"
            )
            self._resize_camera_test()
        except tk.TclError as exc:
            self._queue_test_output(f"Falha ao exibir imagem PNG: {exc}")

    ########################################
    def _run_camera_test(self, name, ip, camera_mode):
        """Inicia camera.py --stream por SSH e exibe /frame.png na janela Tkinter."""
        workdir = (self.dest_entry.get().strip() or DEFAULT_DEST).rstrip("/")
        run_id = self.test_run_id
        log_dir, log_path = remote_log_path(
            workdir, "teste_camera_" + _slug(camera_mode)
        )
        exit_path = f"/tmp/fva_camera_http_{run_id}.exit"
        port = 8081  # independente da porta 8080 utilizada pelo main.py
        client = None
        pid = None
        log_offset = 0
        last_error = None
        try:
            client = self._connect_ssh(ip)
            mode_flag = {
                "Normal": "--normal",
                "ArUco": "--aruco",
                "Placas": "--placas",
            }[camera_mode]
            command = (
                f"cd {shlex.quote(workdir)} && python3 -u fva_car/camera.py "
                f"--stream --port {port} --fps 10 --scale 0.5 --seconds 60 {mode_flag}"
            )
            inner = (
                f"{command}; rc=$?; printf '%s\\n' \"$rc\" > {shlex.quote(exit_path)}"
            )
            launch = (
                f"mkdir -p {shlex.quote(log_dir)}; "
                f"nohup setsid sh -c {shlex.quote(inner)} "
                f"> {shlex.quote(log_path)} 2>&1 < /dev/null & echo FVA_PID:$!"
            )
            _, out, err = client.exec_command(launch, timeout=20)
            response = out.readline().strip()
            if not response.startswith("FVA_PID:"):
                raise RuntimeError(
                    f"Falha ao iniciar câmera: {response} {err.read(300).decode(errors='replace')}"
                )
            pid = int(response.split(":", 1)[1])
            self.test_remote_pid = pid
            self._queue_test_output(f"$ {command}")
            self._queue_test_output(
                f"Visualização HTTP: {ip}:{port} (10 FPS, escala 0.5)"
            )
            if not self.test_running:
                return
            url = f"http://{ip}:{port}/frame.png"
            while self.test_running and self.test_run_id == run_id:
                try:
                    with urllib.request.urlopen(url, timeout=1.5) as response:
                        frame = response.read(2_000_000)
                    if self.test_running and self.test_run_id == run_id:
                        self.ui(self._show_camera_frame, frame)
                    last_error = None
                except Exception as exc:
                    if str(exc) != last_error:
                        self._queue_test_output(f"Aguardando câmera HTTP: {exc}")
                        last_error = str(exc)
                    time.sleep(0.4)
                # Se o processo terminou, encerra o teste (sem SFTP/PNG).
                try:
                    _, stdout, _ = client.exec_command(
                        f"test -f {shlex.quote(exit_path)} && cat {shlex.quote(exit_path)}",
                        timeout=4,
                    )
                    status = stdout.read().decode().strip()
                    if status:
                        self._queue_test_output(
                            f"Teste da câmera encerrado (código {status})."
                        )
                        break
                except Exception:
                    pass
                time.sleep(0.10)
        except Exception as exc:
            self._queue_test_output(f"Erro no teste da câmera: {exc}")
        finally:
            if pid is not None:
                self._stop_remote_test_process(ip, pid)
            if client:
                try:
                    client.close()
                except Exception:
                    pass
            if self.test_run_id == run_id:
                self.test_remote_pid = None
                self.test_remote_ip = None
                self.test_running = False
                self.ui(self.test_run_button.configure, state="normal")
                self.ui(self.test_stop_button.configure, state="disabled")

    ########################################
    def _run_module_test(self, name, ip, module_path):
        """Executa módulo em sessão independente e acompanha log persistente por SFTP."""
        remote_workdir = (self.dest_entry.get().strip() or DEFAULT_DEST).rstrip("/")
        run_id = self.test_run_id
        log_dir, log_path = remote_log_path(
            remote_workdir, "teste_" + _slug(Path(module_path).stem)
        )
        exit_path = f"/tmp/fva_teste_{run_id}.exit"
        client = None
        sftp = None
        buffer = b""
        offset = 0
        pid = None
        finished = False
        connection_errors = 0
        emit = self._queue_test_output

        try:
            command = f"cd {shlex.quote(remote_workdir)} && python3 -u {shlex.quote(module_path)}"
            emit(f"$ {command}")
            emit("")
            # setsid cria grupo próprio, permitindo que Parar encerre o módulo e filhos.
            inner = (
                f"{command}; rc=$?; printf '%s\\n' \"$rc\" > {shlex.quote(exit_path)}"
            )
            launch = (
                f"mkdir -p {shlex.quote(log_dir)}; "
                f"nohup setsid sh -c {shlex.quote(inner)} "
                f"> {shlex.quote(log_path)} 2>&1 < /dev/null & echo FVA_PID:$!"
            )
            client = self._connect_ssh(ip)
            _, out, err = client.exec_command(launch, timeout=20)
            response = out.readline().strip()
            if not response.startswith("FVA_PID:"):
                raise RuntimeError(
                    f"Falha ao iniciar teste: {response} {err.read(500).decode(errors='replace')}"
                )
            pid = int(response.split(":", 1)[1])
            self.test_remote_pid = pid
            emit(f"Log no carro (vem no Coletar Dados): {log_path}")
            # Se Parar foi pressionado enquanto a conexão inicial era estabelecida.
            if not self.test_running:
                self._stop_remote_test_process(ip, pid)
            while self.test_running and not finished:
                try:
                    if (
                        client is None
                        or not client.get_transport()
                        or not client.get_transport().is_active()
                    ):
                        if client:
                            client.close()
                        client = self._connect_ssh(ip)
                    if sftp is None:
                        sftp = client.open_sftp()
                        sftp.get_channel().settimeout(10)
                    with sftp.open(log_path, "rb") as remote_file:
                        remote_file.seek(offset)
                        chunk = remote_file.read(65536)
                    if chunk:
                        offset += len(chunk)
                        buffer += chunk
                        # Retorno de carro também encerra uma atualização dinâmica do sensor.
                        while True:
                            match = re.search(rb"\r\n|\r|\n", buffer)
                            if match is None:
                                break
                            line, buffer = (
                                buffer[: match.start()],
                                buffer[match.end() :],
                            )
                            if line:
                                emit(line.decode("utf-8", errors="replace"))
                    try:
                        with sftp.open(exit_path, "r") as status_file:
                            rc = int(status_file.read().strip())
                        finished = True
                    except IOError:
                        pass
                    connection_errors = 0
                except (OSError, EOFError, paramiko.SSHException) as exc:
                    connection_errors += 1
                    if sftp:
                        try:
                            sftp.close()
                        except Exception:
                            pass
                    sftp = None
                    if client:
                        try:
                            client.close()
                        except Exception:
                            pass
                    client = None
                    if connection_errors == 1:
                        emit(f"Comunicação interrompida; recuperando log: {exc}")
                    if connection_errors >= 15:
                        raise RuntimeError(
                            f"Sem SSH após 15 tentativas; log preservado em {log_path}"
                        ) from exc
                time.sleep(0.3 if finished else 0.4)
            if buffer:
                emit(buffer.decode("utf-8", errors="replace"))
            if finished and self.test_running:
                emit(f"\nTeste finalizado (código {rc}).")
            else:
                emit("\nTeste interrompido.")
        except Exception as exc:
            if self.test_running:
                emit(f"Erro no teste de {name.upper()} ({ip}): {exc}")
        finally:
            if sftp:
                try:
                    sftp.close()
                except Exception:
                    pass
            if client:
                try:
                    client.close()
                except Exception:
                    pass
            # Não deixa um teste remoto rodando sem supervisão se a leitura falhar.
            if not finished and pid is not None:
                self._stop_remote_test_process(ip, pid)
            self.test_remote_pid = None
            self.test_remote_ip = None
            self.test_running = False
            self.ui(self.test_run_button.configure, state="normal")
            self.ui(self.test_stop_button.configure, state="disabled")

    ########################################
    def _stop_remote_test_process(self, ip, pid):
        """Encerra apenas o grupo de processos criado para este teste."""
        client = None
        try:
            client = self._connect_ssh(ip)
            # PID de setsid é também o identificador do grupo de processos.
            code = "import os,signal; " f"os.killpg({int(pid)}, signal.SIGTERM)"
            _, out, err = client.exec_command(
                f"python3 -c {shlex.quote(code)}", timeout=10
            )
            if out.channel.recv_exit_status() != 0:
                self._queue_test_output(
                    "Aviso: não foi possível confirmar parada do processo remoto."
                )
        except Exception as exc:
            self._queue_test_output(f"Aviso ao interromper teste remoto: {exc}")
        finally:
            if client:
                client.close()

    ########################################
    def stop_module_test(self):
        if not self.test_running:
            return
        self.test_running = False
        self.test_stop_button.configure(state="disabled")
        # A thread de acompanhamento encerra o processo remoto no finally.
        self._queue_test_output("Solicitada interrupção do teste...")

    ########################################
    def _build_tab_data(self, parent):

        ttk.Label(
            parent, text="Coletar dados dos experimentos armazenados no carrinho."
        ).pack(anchor="w", padx=10, pady=(10, 6))

        # pasta local
        local_frame = ttk.Frame(parent)
        local_frame.pack(fill="x", padx=10, pady=10)

        ttk.Label(local_frame, text="Destino no computador:").pack(side="left")

        self.data_dest_entry = ttk.Entry(local_frame)
        # Fora da pasta do codigo: dados coletados nunca se misturam ao que vai para o carro.
        self.data_dest_entry.insert(
            0, os.path.join(os.path.expanduser("~"), "fva_experimentos")
        )
        self.data_dest_entry.pack(side="left", fill="x", expand=True, padx=8)

        ttk.Button(
            local_frame, text="Selecionar...", command=self.select_data_destination
        ).pack(side="left")

        # botoes de coleta
        actions = ttk.Frame(parent)
        actions.pack(fill="x", padx=10, pady=6)
        ttk.Button(actions, text="📥 Coletar dados", command=self.collect_data).pack(
            side="left"
        )
        self.recollect_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            actions,
            text="Baixar de novo o que já foi coletado",
            variable=self.recollect_var,
        ).pack(side="left", padx=(6, 18))
        ttk.Button(
            actions,
            text="🗑 Apagar do carro o que já está no PC…",
            command=self.free_car_space,
        ).pack(side="left")
        ttk.Button(
            actions, text="🕒 Acertar relógio do carro", command=self.sync_clock
        ).pack(side="left", padx=(18, 0))
        training = ttk.Frame(parent)
        training.pack(fill="x", padx=10, pady=(0, 6))
        ttk.Button(
            training, text="🏷 Rotular cones (sim/não)", command=self.label_cones
        ).pack(side="left")
        ttk.Label(
            training,
            foreground="#888",
            text="Recorta os candidatos de todos os quadros coletados (só os novos) e abre a grade.",
        ).pack(side="left", padx=8)

        # Mensagens da coleta (altura reduzida para liberar espaço)
        ttk.Label(parent, text="Transferências:").pack(anchor="w", padx=10, pady=(4, 2))
        self.data_log = scrolledtext.ScrolledText(parent, height=4)
        self.data_log.pack(fill="x", padx=10, pady=(0, 6))
        self.data_log.configure(state="disabled")

        # Seleção de experimentos já baixados
        selector = ttk.Frame(parent)
        selector.pack(fill="x", padx=10, pady=(2, 5))
        ttk.Label(selector, text="Experimento:").pack(side="left")
        self.log_file_var = tk.StringVar()
        self.log_file_combo = ttk.Combobox(
            selector, textvariable=self.log_file_var, state="readonly", width=38
        )
        self.log_file_combo.pack(side="left", fill="x", expand=True, padx=6)
        self.log_file_combo.bind(
            "<<ComboboxSelected>>", lambda event: self.load_experiment()
        )
        ttk.Button(
            selector, text="Atualizar lista", command=self.refresh_experiments
        ).pack(side="left")
        ttk.Button(selector, text="📋 Relatório", command=self.experiment_report).pack(
            side="left", padx=(6, 0)
        )

        self.experiment_graphs = [
            ("Velocidade", "Velocidade medida e referência"),
            ("Aceleração", "Aceleração: estimada, modelo e IMU"),
            ("Velocidade angular", "Velocidade angular: estimada, modelo e IMU"),
            ("Orientação", "Orientação × tempo"),
            ("Controle", "Comando de aceleração × tempo"),
            ("Trajetória XY", "Trajetória XY"),
            ("Cones", "Cones: contagem, perda/hold e trecho"),
        ]
        options = ttk.Frame(parent)
        options.pack(fill="x", padx=10, pady=(0, 4))
        ttk.Label(options, text="Gráficos:").pack(side="left")
        self.graph_vars = {}
        for key, _ in self.experiment_graphs:
            var = tk.BooleanVar(value=True)
            self.graph_vars[key] = var
            ttk.Checkbutton(
                options, text=key, variable=var, command=self.render_experiment_graphs
            ).pack(side="left", padx=4)

        # Área de gráficos com rolagem vertical
        graph_area = ttk.Frame(parent)
        graph_area.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self.graph_scroll = tk.Canvas(graph_area, highlightthickness=0)
        graph_bar = ttk.Scrollbar(
            graph_area, orient="vertical", command=self.graph_scroll.yview
        )
        self.graph_scroll.configure(yscrollcommand=graph_bar.set)
        graph_bar.pack(side="right", fill="y")
        self.graph_scroll.pack(side="left", fill="both", expand=True)
        self.graph_inner = ttk.Frame(self.graph_scroll)
        self.graph_window = self.graph_scroll.create_window(
            (0, 0), window=self.graph_inner, anchor="nw"
        )
        self.graph_inner.bind(
            "<Configure>",
            lambda e: self.graph_scroll.configure(
                scrollregion=self.graph_scroll.bbox("all")
            ),
        )
        self.graph_scroll.bind(
            "<Configure>",
            lambda e: self.graph_scroll.itemconfigure(self.graph_window, width=e.width),
        )
        self.experiment_data = None
        self.experiment_paths = {}
        self.experiment_canvases = []
        self.refresh_experiments()

    ########################################
    def refresh_experiments(self):
        """Localiza car.csv dentro das pastas já coletadas, sem usar SSH."""
        base = self.data_dest_entry.get().strip()
        paths = {}
        if os.path.isdir(base):
            for root, dirs, files in os.walk(base):
                dirs.sort()
                if "car.csv" in files:
                    path = os.path.join(root, "car.csv")
                    label = os.path.relpath(root, base)
                    paths[label] = path
        self.experiment_paths = dict(sorted(paths.items(), reverse=True))
        self.log_file_combo.configure(values=list(self.experiment_paths))
        current = self.log_file_var.get()
        if current not in self.experiment_paths:
            self.log_file_var.set(next(iter(self.experiment_paths), ""))
            self.load_experiment()
        elif self.experiment_data is None:
            self.load_experiment()

    ########################################
    def load_experiment(self):
        """Lê o CSV local preservando os nomes das colunas do car.py."""
        path = self.experiment_paths.get(self.log_file_var.get())
        self.experiment_data = None
        if path:
            try:
                with open(path, newline="", encoding="utf-8-sig") as f:
                    reader = csv.DictReader(f)
                    required = {
                        "t",
                        "x",
                        "y",
                        "v",
                        "vref",
                        "a",
                        "a_model",
                        "a_x",
                        "w",
                        "w_model",
                        "w_imu",
                        "th",
                        "u",
                    }
                    if not reader.fieldnames or not required.issubset(
                        reader.fieldnames
                    ):
                        raise ValueError("Colunas necessárias ausentes no car.csv")
                    # Colunas do modo cones: opcionais, ausentes nos ensaios antigos.
                    optional = [key for key in CONE_COLUMNS if key in reader.fieldnames]
                    data = {key: [] for key in (*required, *optional)}
                    for row in reader:
                        for key in required:
                            data[key].append(float(row[key]))
                        for key in optional:
                            try:
                                data[key].append(float(row[key]))
                            except (TypeError, ValueError):
                                data[key].append(float("nan"))
                if not data["t"]:
                    raise ValueError("Arquivo sem amostras")
                self.experiment_data = data
                self.show_cone_summary(os.path.dirname(path))
            except (OSError, ValueError, TypeError) as exc:
                messagebox.showerror("Erro ao ler experimento", f"{path}\n\n{exc}")
        self.render_experiment_graphs()

    ########################################
    def experiment_report(self):
        """tools/analisar_ensaio.py --linha no experimento escolhido, numa janela."""
        path = self.experiment_paths.get(self.log_file_var.get())
        if not path:
            messagebox.showinfo("Relatório", "Escolha um experimento na lista.")
            return
        folder = os.path.dirname(path)
        window = tk.Toplevel(self)
        window.title("Relatório — " + os.path.basename(folder))
        text = scrolledtext.ScrolledText(
            window, width=120, height=24, font=("Courier", 10)
        )
        text.pack(fill="both", expand=True, padx=8, pady=8)
        text.insert(
            "end",
            "Analisando (com quadros gravados, mede a posição pela fita amarela)...\n",
        )

        def worker():
            script = Path(__file__).resolve().parent / "analisar_ensaio.py"
            try:
                result = subprocess.run(
                    [sys.executable, str(script), folder, "--linha"],
                    capture_output=True,
                    text=True,
                    timeout=600,
                )
                output = (result.stdout + result.stderr).strip()
            except Exception as exc:  # noqa: BLE001 - mostrado na janela
                output = f"Erro: {exc}"

            def show():
                if text.winfo_exists():
                    text.delete("1.0", "end")
                    text.insert(
                        "end",
                        output
                        + f"\n\n(salvo em {os.path.join(folder, 'relatorio.txt')})",
                    )

            self.ui(show)

        threading.Thread(target=worker, daemon=True).start()

    ########################################
    def show_cone_summary(self, folder):
        """Resumo de cones_summary.json (gravado pelo main.py no modo cones)."""
        path = os.path.join(folder, "cones_summary.json")
        if not os.path.isfile(path):
            return
        try:
            with open(path, encoding="utf-8") as f:
                summary = json.load(f)
        except (OSError, ValueError) as exc:
            self.datalog_write(f"Resumo de cones ilegivel: {exc}")
            return
        frames = summary.get("frames") or 0
        pct = lambda key: (
            f"{100 * (summary.get(key) or 0) / frames:.0f}%" if frames else "-"
        )
        events = (
            ", ".join(f"{k}={v}" for k, v in (summary.get("events") or {}).items())
            or "nenhum"
        )
        fps = summary.get("vision_fps")
        self.datalog_write(
            f"Cones: {frames} quadros | validos {pct('valid')} | estimados {pct('estimated')}"
            f" | hold {pct('hold')} | maior perda {summary.get('longest_invalid_frames')} quadros"
            f" | {fps:.1f} fps"
            if fps
            else f"Cones: {frames} quadros | validos {pct('valid')}"
        )
        self.datalog_write(
            f"   eventos: {events} | trechos: {summary.get('segments')}"
            f" | frames salvos {summary.get('event_frames_saved')}"
            f" | descartes {summary.get('dropped_records')}"
        )

    ########################################
    def plot_experiment_axis(self, ax, key):
        d = self.experiment_data
        if key == "Trajetória XY":
            ax.plot(d["x"], d["y"], label="Trajetória")
            ax.set_xlabel("x [m]")
            ax.set_ylabel("y [m]")
            ax.set_aspect("equal", adjustable="datalim")
        elif key == "Cones":
            if "cone_green_count" not in d:
                ax.text(
                    0.5,
                    0.5,
                    "Sem colunas de cones neste car.csv",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
            else:
                ax.plot(
                    d["t"], d["cone_green_count"], color="tab:green", label="Verdes"
                )
                ax.plot(d["t"], d["cone_red_count"], color="tab:red", label="Vermelhos")
                ax.set_ylabel("cones")
                twin = ax.twinx()
                for field, label, color in (
                    ("line_valid", "Corredor válido", "tab:blue"),
                    ("line_hold", "Hold (tolerância)", "tab:orange"),
                    ("cone_segment", "Trecho (+1 esq, -1 dir)", "tab:purple"),
                ):
                    if field in d:
                        twin.step(
                            d["t"],
                            d[field],
                            where="post",
                            label=label,
                            color=color,
                            alpha=0.7,
                        )
                twin.set_ylim(-1.2, 1.2)
                lines, labels = ax.get_legend_handles_labels()
                more, more_labels = twin.get_legend_handles_labels()
                ax.legend(
                    lines + more, labels + more_labels, fontsize=7, loc="upper left"
                )
            ax.set_xlabel("Tempo [s]")
        else:
            series = {
                "Velocidade": [("v", "Medida"), ("vref", "Referência")],
                "Aceleração": [
                    ("a", "Estimada"),
                    ("a_model", "Modelo"),
                    ("a_x", "IMU"),
                ],
                "Velocidade angular": [
                    ("w", "Estimada"),
                    ("w_model", "Modelo"),
                    ("w_imu", "IMU"),
                ],
                "Orientação": [("th", "Orientação")],
                "Controle": [("u", "Comando")],
            }
            for field, label in series[key]:
                ax.plot(d["t"], d[field], label=label)
            ax.set_xlabel("Tempo [s]")
            ax.set_ylabel(
                {
                    "Velocidade": "m/s",
                    "Aceleração": "m/s²",
                    "Velocidade angular": "rad/s",
                    "Orientação": "rad",
                    "Controle": "u",
                }[key]
            )
            ax.legend(fontsize=8)
        ax.grid(True)

    ########################################
    def render_experiment_graphs(self):
        for child in self.graph_inner.winfo_children():
            child.destroy()
        self.experiment_canvases = []
        if self.experiment_data is None:
            ttk.Label(
                self.graph_inner,
                text="Selecione um experimento local para visualizar os gráficos.",
            ).pack(pady=25)
            return
        for column in (0, 1):
            self.graph_inner.columnconfigure(column, weight=1, uniform="graphs")
        keys = [key for key, _ in self.experiment_graphs if self.graph_vars[key].get()]
        for i, key in enumerate(keys):
            frame = ttk.LabelFrame(self.graph_inner, text=key)
            frame.grid(row=i // 2, column=i % 2, sticky="nsew", padx=4, pady=4)
            fig = Figure(figsize=(4.5, 2.7), dpi=90)
            ax = fig.add_subplot(111)
            self.plot_experiment_axis(ax, key)
            fig.tight_layout()
            canvas = FigureCanvasTkAgg(fig, master=frame)
            canvas.get_tk_widget().pack(fill="both", expand=True)
            canvas.draw_idle()
            self.experiment_canvases.append(canvas)
            ttk.Button(
                frame,
                text="Ampliar",
                command=lambda k=key: self.open_experiment_graph(k),
            ).pack(anchor="e", padx=5, pady=2)

    ########################################
    def open_experiment_graph(self, key):
        if self.experiment_data is None:
            return
        window = tk.Toplevel(self)
        window.title(f"FVA — {key} — {self.log_file_var.get()}")
        window.geometry("1000x650")
        fig = Figure(figsize=(10, 6), dpi=100)
        ax = fig.add_subplot(111)
        self.plot_experiment_axis(ax, key)
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=window)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw_idle()
        window.graph_canvas = canvas

    ########################################
    # Funções utilitárias comuns
    ########################################
    def log_write(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")
        if hasattr(self, "comp_log"):  # envio de arquivos e busca do carro tambem na aba Competicao
            self.competition_log_write(text, "erro" if "❌" in text else "gui")

    ########################################
    def clear_cmd_log(self):
        self.cmd_log.configure(state="normal")
        self.cmd_log.delete("1.0", "end")
        self.cmd_log.configure(state="disabled")

    ########################################
    def cmdlog_write(self, text):
        write_ansi(self.cmd_log, text)
        if hasattr(self, "comp_log"):
            self._comp_mirror(text)

    ########################################
    def select_files(self):
        # raiz do projeto: um nível acima da pasta tools
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        files = filedialog.askopenfilenames(
            title="Selecione arquivos (Ctrl/Shift para múltiplos)",
            initialdir=project_dir,
        )

        for f in files:
            if f not in self.selected_files:
                self.selected_files.append(f)
                self.files_listbox.insert("end", f)

    ########################################
    def add_directory(self):
        # raiz do projeto: um nível acima da pasta tools
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        d = filedialog.askdirectory(title="Selecione uma pasta", initialdir=project_dir)

        if d:
            path = os.path.join(d, "")
            if path not in self.selected_files:
                self.selected_files.append(path)
                self.files_listbox.insert("end", path)

    ########################################
    def remove_selected(self):
        sel = list(self.files_listbox.curselection())
        for idx in reversed(sel):
            val = self.files_listbox.get(idx)
            self.files_listbox.delete(idx)
            try:
                self.selected_files.remove(val)
            except ValueError:
                pass

    ########################################
    def clear_files(self):
        self.files_listbox.delete(0, "end")
        self.selected_files = []

    ########################################
    def refresh_ips(self):
        """Detecta os veículos cadastrados e usa somente o primeiro encontrado."""
        self.ui(self.log_write, "🔍 Procurando veículo...")
        self.ui(
            self.active_device_label.config, text="🔍 Procurando veículo...", fg="black"
        )
        if hasattr(self, "comp_vehicle_label"):
            self.ui(self.comp_vehicle_label.config, text="🔍 procurando o carro…", fg="#cfd8e3")

        # Gera algum tráfego antes de consultar a tabela ARP.
        possible_hosts = ["raspberrypi.local", "raspberrypi"]
        for info in self.devices.values():
            if info.get("ip"):
                ping_host(info["ip"])
        for host in possible_hosts:
            ping_host(host)

        arp_entries = parse_arp_table()
        arp_by_mac = {mac: ip for ip, mac in arp_entries}

        self.active_device = None

        for name, info in self.devices.items():
            try:
                mac = normalize_mac(info["mac"])
            except ValueError:
                mac = ""

            ip = arp_by_mac.get(mac)
            info["ip"] = ip

            if ip and self.active_device is None:
                self.active_device = (name, ip)

        if self.active_device:
            name, ip = self.active_device
            self.ui(
                self.active_device_label.config,
                text=f"{CAR_ICON}{name.upper()} — {ip}",
                fg=COLORS.get(name, "#00aa00"),
            )
            self.ui(self.log_write, f"🚗 Veículo detectado: {name.upper()} ({ip})")
            if hasattr(self, "comp_vehicle_label"):
                self.ui(self.comp_vehicle_label.config, text=f"{CAR_ICON}{name.upper()} · {ip}",
                        fg=COLORS.get(name, "#7fe0a0") if name != "roxo" else "#c9a0ff")
            self.ui(
                self.test_device_label.config, text=f"Veículo: {name.upper()} — {ip}"
            )
        else:
            self.ui(
                self.active_device_label.config,
                text="⚠️ Nenhum veículo encontrado",
                fg="#cc0000",
            )
            self.ui(self.log_write, "⚠️ Nenhum veículo encontrado.")
            if hasattr(self, "comp_vehicle_label"):
                self.ui(self.comp_vehicle_label.config, text="⚠️ nenhum carro encontrado", fg="#ffb4b4")
            self.ui(
                self.test_device_label.config, text="Veículo: nenhum veículo encontrado"
            )

        self.ui(self.log_write, "✅ Atualização concluída.")

    ########################################
    def get_selected_devices(self):
        """Retorna somente o primeiro veículo detectado (veículo ativo)."""
        return [self.active_device] if self.active_device else []

    ########################################
    # Envio de arquivos (aba 1)
    ########################################
    def send_to_selected(self):
        targets = self.get_selected_devices()
        if not targets:
            messagebox.showinfo(
                "Nenhum alvo",
                "Nenhum veículo foi detectado. Atualize os IPs e tente novamente.",
            )
            return
        if getattr(self, "sync_clean_var", None) and self.sync_clean_var.get():
            dest = (self.dest_entry.get().strip() or DEFAULT_DEST).rstrip("/")
            if not clean_target_is_safe(dest):
                messagebox.showerror(
                    "Limpeza recusada",
                    f"A pasta remota {dest} não parece a pasta do projeto no carro.",
                )
                return
            if not messagebox.askyesno(
                "Limpar a pasta no carro",
                f"Isto APAGA tudo em {dest} no carro {targets[0][0].upper()}, menos a pasta "
                f"logs/ (missões ainda não coletadas), e envia só o código de novo.\n\n"
                "Não dá para desfazer. Continuar?",
            ):
                return
        threading.Thread(
            target=self._run_sftp_for_targets, args=(targets,), daemon=True
        ).start()

    ########################################
    def setup_numba(self):
        """Instala o numba no carro (uma vez) e compila a deteccao de cones."""
        targets = self.get_selected_devices()
        if not targets:
            # Fora do hotspot (notebook na internet): baixa para os carros ja anotados.
            saved = sorted(NUMBA_CACHE.glob("carro_*.json")) if NUMBA_CACHE.is_dir() else []
            if not saved:
                messagebox.showinfo(
                    "Nenhum carro",
                    "Conecte-se primeiro ao hotspot do carro e clique de novo: a GUI anota o"
                    " Python e o numpy dele para baixar o pacote certo.",
                )
                return
            log = lambda text: self.ui(self.log_write, text)

            def download_all():
                for env_file in saved:
                    env = json.loads(env_file.read_text())
                    self.ui(self.log_write, "=" * 60)
                    if numba_wheels(env):
                        log(f"✅ {env_file.stem}: pacotes já baixados. Conecte ao hotspot e clique para instalar.")
                    elif download_numba(env, log):
                        log("👉 Agora conecte ao hotspot do carro e clique de novo para instalar.")

            threading.Thread(target=download_all, daemon=True).start()
            return
        dest = (self.dest_entry.get().strip() or DEFAULT_DEST).rstrip("/")
        log = lambda text: self.ui(self.log_write, text)

        def work():
            # Um botao so, em etapas (o hotspot do carro nao tem internet):
            # 1) no hotspot: le o Python/numpy do carro e anota; 2) com internet
            # no notebook: baixa os pacotes; 3) de volta ao hotspot: envia,
            # instala sem internet e compila. Cada clique faz o que ja da.
            NUMBA_CACHE.mkdir(parents=True, exist_ok=True)
            for name, ip in targets:
                self.ui(self.log_write, "=" * 60)
                env_file = NUMBA_CACHE / f"carro_{name}.json"
                client = None
                try:
                    client = self._connect_ssh(ip)
                except Exception:  # noqa: BLE001 - provavelmente fora do hotspot
                    client = None
                try:
                    if client is None:
                        env = json.loads(env_file.read_text()) if env_file.exists() else None
                        if env is None:
                            log(f"⚙ {name.upper()} fora de alcance e ainda sem a configuração dele."
                                " Conecte ao hotspot do carro e clique de novo.")
                            continue
                        if numba_wheels(env):
                            log("✅ Pacotes já baixados. Conecte ao hotspot do carro e clique de novo para instalar.")
                        elif download_numba(env, log):
                            log("👉 Agora conecte ao hotspot do carro e clique de novo para instalar.")
                        continue
                    env = car_python_env(client)
                    env_file.write_text(json.dumps(env))
                    if env.get("numba"):
                        log(f"⚙ {name.upper()}: numba {env['numba']} já instalado; compilando...")
                        prepare_numba(client, dest, log)
                        continue
                    wheels = numba_wheels(env) or download_numba(env, log)
                    if wheels:
                        install_numba_offline(client, wheels, dest, log)
                    elif numba_platforms(env) is not None:
                        log(f"👉 Anotado o que o carro precisa (Python {env['py'][0]}.{env['py'][1:]},"
                            f" {env['machine']}, numpy {env.get('numpy')}). Conecte o NOTEBOOK à internet"
                            " e clique de novo para baixar; depois volte ao hotspot e clique para instalar.")
                except Exception as error:  # noqa: BLE001
                    log(f"❌ Erro em {name.upper()} ({ip}): {error}")
                finally:
                    if client:
                        client.close()

        threading.Thread(target=work, daemon=True).start()

    ########################################
    def send_to_all(self):
        # Mantido apenas por compatibilidade; usa somente o veículo ativo.
        self.send_to_selected()

    ########################################
    def _connect_ssh(self, ip):
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        client.connect(
            ip,
            username=self.user_entry.get().strip() or SSH_USER,
            password=self.pass_entry.get().strip() or None,
            timeout=20,
            auth_timeout=20,
            banner_timeout=20,
        )
        return client

    ########################################
    def _sftp_mkdir_p(self, sftp, remote_dir):
        remote_dir = posixpath.normpath(remote_dir)
        parts = remote_dir.strip("/").split("/") if remote_dir != "/" else []
        current = "/" if remote_dir.startswith("/") else ""
        for part in parts:
            current = posixpath.join(current, part)
            try:
                sftp.stat(current)
            except IOError:
                sftp.mkdir(current)

    ########################################
    def _sftp_upload_file(self, sftp, local_path, remote_path):
        self._sftp_mkdir_p(sftp, posixpath.dirname(remote_path))
        sftp.put(local_path, remote_path)

    ########################################
    def _sftp_upload_directory_contents(self, sftp, local_dir, remote_dir):
        self._sftp_mkdir_p(sftp, remote_dir)
        for root, dirs, files in os.walk(local_dir):
            rel = os.path.relpath(root, local_dir)
            remote_root = (
                remote_dir
                if rel == "."
                else posixpath.join(remote_dir, *rel.split(os.sep))
            )
            self._sftp_mkdir_p(sftp, remote_root)
            for dirname in dirs:
                self._sftp_mkdir_p(sftp, posixpath.join(remote_root, dirname))
            for filename in files:
                self._sftp_upload_file(
                    sftp,
                    os.path.join(root, filename),
                    posixpath.join(remote_root, filename),
                )

    ########################################
    def _run_sftp_for_targets(self, targets):
        dest = (self.dest_entry.get().strip() or DEFAULT_DEST).rstrip("/")

        if not self.selected_files:
            self.ui(self.log_write, "⚠️ Nenhum arquivo ou pasta selecionado.")
            return

        missing = [p for p in self.selected_files if not os.path.exists(p)]
        if missing:
            self.ui(self.log_write, "❌ Itens inexistentes:")
            for item in missing:
                self.ui(self.log_write, "   - " + item)
            return

        clean = bool(
            getattr(self, "sync_clean_var", None) and self.sync_clean_var.get()
        )
        force = clean
        delete_py = bool(
            getattr(self, "sync_delete_var", None) and self.sync_delete_var.get()
        )
        log = lambda text: self.ui(self.log_write, text)
        all_ok = True
        for name, ip in targets:
            self.ui(self.log_write, "=" * 60)
            self.ui(
                self.log_write,
                f"🚀 Enviando via SFTP para {name.upper()} ({ip})"
                + (
                    " — limpando a pasta e enviando todo o código"
                    if clean
                    else " — só o que mudou"
                ),
            )
            client = None
            sftp = None
            try:
                client = self._connect_ssh(ip)
                sftp = client.open_sftp()
                if clean:
                    removed = clean_remote(client, dest)
                    freed = sum(size for _, size in removed)
                    log(
                        f"🧹 Apagado no carro: {len(removed)} item(ns), {freed/1024:.1f} MB"
                        + (
                            f" — {', '.join(n for n, _ in sorted(removed, key=lambda e: -e[1])[:6])}"
                            if removed
                            else ""
                        )
                        + "; mantido: logs/"
                    )
                self._sftp_mkdir_p(sftp, dest)

                for path in self.selected_files:
                    base = os.path.basename(os.path.normpath(path))
                    if os.path.isdir(path) and is_data_dir(base, path):
                        log(f"⏭ {path}: pasta de dados, não vai para o carro")
                        continue
                    if os.path.isfile(path) and (
                        base.lower().endswith(SYNC_SKIP_SUFFIXES)
                        or is_data_dir(Path(path).resolve().parent.name)
                    ):
                        log(f"⏭ {path}: arquivo de dados, não vai para o carro")
                        continue
                    if os.path.isdir(path):
                        # Mesmo comportamento do antigo rsync com barra final:
                        # envia o CONTEÚDO da pasta para o destino.
                        self.ui(self.log_write, f"📁 {path} -> {dest}/")
                        summary = sync_directory(
                            client, sftp, path, dest, log, force, delete_py
                        )
                        self.ui(
                            self.log_write,
                            f"   {summary['sent']} enviado(s) ({summary['bytes']/1024:.0f} kB),"
                            f" {summary['same']} igual(is) pulado(s)"
                            + (
                                f", {summary['removed']} apagado(s)"
                                if summary["removed"]
                                else ""
                            )
                            + f" — {summary['seconds']:.1f} s",
                        )
                    else:
                        remote_path = posixpath.join(dest, os.path.basename(path))
                        self.ui(self.log_write, f"📄 {path} -> {remote_path}")
                        self._sftp_upload_file(sftp, path, remote_path)

                self.ui(self.log_write, f"✅ Sucesso: {name.upper()} ({ip})")
                # Codigo novo: compila a deteccao ja (sem esperar a 1a volta).
                if any(os.path.isdir(p) for p in self.selected_files):
                    prepare_numba(client, dest, log)
            except Exception as e:
                all_ok = False
                self.ui(self.log_write, f"❌ Erro em {name.upper()} ({ip}): {e}")
            finally:
                if sftp:
                    sftp.close()
                if client:
                    client.close()

        if clean and all_ok:
            # Limpeza feita: os proximos envios voltam a ser so o que mudou.
            self.ui(self.sync_clean_var.set, False)
            self.ui(
                self.log_write,
                "ℹ️ Limpeza concluída; os próximos envios mandam só o que mudar.",
            )
        self.ui(self.log_write, "🏁 Todas as transferências finalizadas.")

    ########################################
    # Execução remota (aba 2)
    ########################################
    def apply_speed_preset(self):
        self.apply_mission_options()

    def open_camera_stream(self):
        """A missao precisa estar rodando com --stream; abre no navegador local."""
        targets = self.get_selected_devices()
        if not targets:
            messagebox.showinfo(
                "Nenhum alvo",
                "Nenhum veículo foi detectado. Atualize os IPs e tente novamente.",
            )
            return
        webbrowser.open(f"http://{targets[0][1]}:{STREAM_PORT}/")

    def run_cmds_on_selected(self):
        targets = self.get_selected_devices()
        if not targets:
            messagebox.showinfo(
                "Nenhum alvo",
                "Nenhum veículo foi detectado. Atualize os IPs e tente novamente.",
            )
            return
        cmds = [
            c.strip() for c in self.cmd_text.get("1.0", "end").splitlines() if c.strip()
        ]
        if not cmds:
            messagebox.showinfo("Nenhum comando", "Digite ao menos um comando.")
            return

        self.telemetry = {}
        while not self.telemetry_queue.empty():
            try:
                self.telemetry_queue.get_nowait()
            except queue.Empty:
                break
        self.update_plot()

        threading.Thread(
            target=self._run_remote_cmds, args=(targets, cmds), daemon=True
        ).start()

    ########################################
    def mission_action(self, action):
        """Encerrar, reiniciar ou liberar a parada do ultrassom da missao em andamento."""
        targets = self.get_selected_devices()
        if not targets:
            messagebox.showinfo(
                "Nenhum alvo",
                "Nenhum veículo foi detectado. Atualize os IPs e tente novamente.",
            )
            return
        threading.Thread(
            target=self._mission_action, args=(targets, action), daemon=True
        ).start()

    def _mission_report(self, text):
        """Resultado dos botoes da missao: na aba da camera e no terminal de comandos."""
        self.ui(self.cmdlog_write, text)
        if getattr(self, "mission_status", None) is not None:
            self.ui(self.mission_status.configure, text=text)

    def _mission_action(self, targets, action):
        report = self._mission_report
        for name, ip in targets:
            client = None
            try:
                client = self._connect_ssh(ip)
                request = "liberar" if action == "liberar" else "encerrar"
                report(f"⏳ {name.upper()}: enviando '{request}'...")
                _, out, err = client.exec_command(mission_command(request), timeout=15)
                text = out.read().decode(errors="replace").strip()
                code = out.channel.recv_exit_status()
                answer = text.split(" ", 1)[1] if " " in text else ""
                pid = (
                    int(text.split()[0])
                    if text.split() and text.split()[0].isdigit()
                    else None
                )
                if code == MISSION_NONE:
                    report(
                        f"ℹ️ {name.upper()}: {answer or 'nenhuma missão rodando no carro'}."
                    )
                    if action == "reiniciar":
                        report(
                            f"🔄 {name.upper()}: iniciando com o comando da aba Comandos."
                        )
                        self.ui(self.run_cmds_on_selected)
                    continue
                if code == MISSION_OK:
                    report(f"✅ {name.upper()}: {answer}.")
                elif code == MISSION_SIGNAL_ONLY:
                    report(
                        f"⚠️ {name.upper()}: o carro não respondeu ao pedido; sinal enviado como reserva."
                        " O código no carro está atualizado (Enviar Arquivos)?"
                    )
                else:
                    detail = (answer or err.read(300).decode(errors="replace")).strip()
                    report(
                        f"❌ {name.upper()}: não foi possível pedir '{request}' (código {code}) {detail}"
                    )
                    continue
                if action == "liberar" or pid is None:
                    continue
                deadline = time.monotonic() + 20.0
                while time.monotonic() < deadline:
                    _, alive, _ = client.exec_command(
                        mission_alive_command(pid), timeout=10
                    )
                    if alive.channel.recv_exit_status() != 0:
                        break
                    time.sleep(0.5)
                else:
                    report(f"⚠️ {name.upper()}: a missão não terminou em 20 s.")
                    continue
                report(f"⏹ {name.upper()}: missão encerrada (logs salvos).")
                if action == "reiniciar":
                    report(
                        f"🔄 {name.upper()}: iniciando de novo com o comando da aba Comandos."
                    )
                    self.ui(self.run_cmds_on_selected)
            except Exception as exc:
                report(f"❌ {name.upper()}: {exc}")
            finally:
                if client is not None:
                    client.close()

    ########################################
    def flash_arduino(self):
        """Compila e grava o firmware do Nano via Arduino CLI na Raspberry."""
        targets = self.get_selected_devices()
        if not targets:
            messagebox.showinfo(
                "Nenhum veículo", "Nenhum veículo foi detectado. Atualize os IPs."
            )
            return
        if not messagebox.askyesno(
            "Gravar Arduino Nano",
            "Gravar firmware/odometer.ino no Arduino Nano (Old Bootloader)?\n\n"
            "O programa atual do Arduino será substituído. "
            "Verifique se o veículo está imobilizado e seguro.",
        ):
            return

        # Executado integralmente na Raspberry, sem dependências adicionais na GUI.
        # A cópia temporária respeita a exigência da Arduino CLI de pasta/sketch homônimos.
        script = r"""set -eu
if ! command -v arduino-cli >/dev/null 2>&1; then
    echo 'ERRO: arduino-cli não instalado na Raspberry.'
    echo 'Instale o Arduino CLI e o core arduino:avr antes de gravar.'
    exit 1
fi
if [ ! -f firmware/odometer.ino ]; then
    echo 'ERRO: firmware/odometer.ino não encontrado na pasta remota.'
    exit 1
fi
if ! arduino-cli core list | grep -q 'arduino:avr'; then
    echo 'ERRO: core arduino:avr não instalado.'
    echo 'Execute: arduino-cli core install arduino:avr'
    exit 1
fi
# Preferir o caminho persistente por-id; sem ele, usar a única ttyUSB/ttyACM.
set -- /dev/serial/by-id/*
if [ -e "$1" ]; then
    candidates=''
    for port in "$@"; do
        case "$(readlink -f "$port")" in
            /dev/ttyUSB*|/dev/ttyACM*) candidates="$candidates $port" ;;
        esac
    done
    set -- $candidates
else
    set -- /dev/ttyUSB* /dev/ttyACM*
fi
ports=''
for port in "$@"; do
    [ -e "$port" ] && ports="$ports $port"
done
set -- $ports
if [ "$#" -ne 1 ]; then
    echo "ERRO: esperado exatamente um dispositivo serial Arduino; encontrados $# ($ports)."
    exit 1
fi
port="$1"
if command -v fuser >/dev/null 2>&1 && fuser "$port" >/dev/null 2>&1; then
    echo "ERRO: porta $port está sendo usada por outro processo."
    fuser -v "$port" || true
    exit 1
fi
sketch_dir="$(mktemp -d /tmp/fva_arduino_XXXXXX)"
trap 'rm -rf "$sketch_dir"' EXIT
mkdir -p "$sketch_dir/odometer"
cp firmware/odometer.ino "$sketch_dir/odometer/odometer.ino"
echo "Arduino Nano (Old Bootloader) | Porta: $port"
echo 'Compilando firmware...'
arduino-cli compile --fqbn arduino:avr:nano:cpu=atmega328old "$sketch_dir/odometer"
echo 'Gravando Arduino...'
arduino-cli upload --fqbn arduino:avr:nano:cpu=atmega328old -p "$port" "$sketch_dir/odometer"
echo 'SUCESSO: firmware gravado no Arduino Nano.'"""
        command = "sh -c " + shlex.quote(script)
        # A gravação também utiliza o terminal da aba Testar Módulos.
        self.clear_test_log()
        threading.Thread(
            target=self._run_remote_cmds, args=(targets, [command], True), daemon=True
        ).start()

    ########################################
    def _handle_remote_log_line(self, name, line):
        """Processa a mesma telemetria DATA usada anteriormente."""
        line = line.rstrip("\r\n")
        if not line:
            return
        clean_line = ANSI_ESCAPE_RE.sub("", line)
        qps = VISION_QPS_RE.search(clean_line)
        if qps:
            self.vision_qps_value = float(qps.group(1))
            self.vision_qps_updated_at = time.monotonic()
            self.ui(
                self.vision_qps_status.configure,
                text=f"Visão computacional: {self.vision_qps_value:.1f} QPS",
            )
            if hasattr(self, "comp_qps_label"):
                self.ui(self.comp_qps_label.configure, text=f"Visão: {self.vision_qps_value:.1f} q/s")
        if "PROVA" in clean_line or "Traceback" in clean_line or "Error" in clean_line:
            self._competition_line(name, clean_line)
        if clean_line.lstrip().startswith("DATA,"):
            try:
                self.telemetry_queue.put((name, parse_telemetry_line(line)))
            except ValueError as exc:
                self.ui(
                    self.cmdlog_write,
                    f"[{name.upper()}] Telemetria inválida: {exc} | {line!r}",
                )
        else:
            self.ui(self.cmdlog_write, f"[{name.upper()}] {line}")

    def _refresh_vision_qps(self):
        """Apaga a taxa quando a missão deixa de enviar diagnósticos recentes."""
        updated = self.vision_qps_updated_at
        if updated is None or time.monotonic() - updated > 3.0:
            self.vision_qps_status.configure(text="Visão computacional: — QPS")
            if hasattr(self, "comp_qps_label"):
                self.comp_qps_label.configure(text="Visão: — q/s")
        elif self.vision_qps_value is not None:
            self.vision_qps_status.configure(
                text=f"Visão computacional: {self.vision_qps_value:.1f} QPS"
            )
        self.after(1000, self._refresh_vision_qps)

    def _run_remote_cmds(self, targets, cmds, arduino_flash=False):
        """Executa no Raspberry e lê log persistente via SFTP com retomada por offset.

        O processo não depende da sessão que lê a saída. O marcador .exit
        indica a conclusão, mesmo se a conexão de leitura cair.
        """
        remote_workdir = (self.dest_entry.get().strip() or DEFAULT_DEST).rstrip("/")

        def report(message):
            if arduino_flash:
                self.ui(self.testlog_write, message)
            else:
                self.ui(self.cmdlog_write, message)

        for name, ip in targets:
            if arduino_flash:
                report(f"🔄 {name.upper()}: compilando e gravando Arduino Nano...")
            else:
                report("\n" + "=" * 60)
                report(
                    f"💻 Executando carro {name.upper()} ({ip}) - workdir: {remote_workdir}"
                )
            for raw_cmd in cmds:
                client = None
                sftp = None
                try:
                    # Nome exclusivo evita misturar execuções antigas e novas.
                    run_id = uuid.uuid4().hex
                    label = (
                        "gravar_arduino" if arduino_flash else command_label(raw_cmd)
                    )
                    log_dir, log_path = remote_log_path(remote_workdir, label)
                    exit_path = f"/tmp/fva_gui_{run_id}.exit"
                    if not arduino_flash:
                        report(f"$ cd {remote_workdir} && {raw_cmd}")
                        if re.search(r"\bmain\.py\b", raw_cmd):
                            # Confere antes de andar: o carro ja rodou codigo velho sem ninguem saber.
                            local = local_code_version()
                            checker = self._connect_ssh(ip)
                            try:
                                remote = remote_code_version(checker, remote_workdir)
                                # Relogio errado = logs com data errada (o Pi nao tem bateria).
                                sync_car_clock(
                                    checker,
                                    self.pass_entry.get().strip() or None,
                                    report,
                                )
                            finally:
                                checker.close()
                            if local and remote and local != remote:
                                report(
                                    f"⚠️ CÓDIGO DIFERENTE: carro {remote}, notebook {local}."
                                    " Envie os arquivos antes de testar."
                                )
                            elif local and remote:
                                report(
                                    f"✅ Código igual ao do notebook (versão {local})."
                                )
                    # Processo remoto em segundo plano: grava stdout/stderr na Raspberry.
                    # O status é escrito em arquivo separado APÓS a saída terminar.
                    inner = (
                        f"cd {shlex.quote(remote_workdir)} && {raw_cmd}; "
                        "rc=$?; "
                        f"printf '%s\\n' \"$rc\" > {shlex.quote(exit_path)}"
                    )
                    launch = (
                        f"mkdir -p {shlex.quote(log_dir)}; "
                        f"nohup sh -c {shlex.quote(inner)} > {shlex.quote(log_path)} 2>&1 "
                        "< /dev/null & echo FVA_PID:$!"
                    )
                    client = self._connect_ssh(ip)
                    _, out, err = client.exec_command(launch, timeout=20)
                    response = out.readline().strip()
                    if not response.startswith("FVA_PID:"):
                        raise RuntimeError(
                            f"Não foi possível iniciar comando remoto: {response} {err.read(500).decode(errors='replace')}"
                        )
                    if not arduino_flash:
                        report(f"📄 Log no carro (vem no Coletar Dados): {log_path}")
                    flash_lines = []
                    # Reabre SFTP se necessário; mantém offset para não duplicar dados.
                    offset = 0
                    buffer = b""
                    finished = False
                    connection_errors = 0
                    while not finished:
                        try:
                            if (
                                client is None
                                or not client.get_transport()
                                or not client.get_transport().is_active()
                            ):
                                if client:
                                    client.close()
                                client = self._connect_ssh(ip)
                            if sftp is None:
                                sftp = client.open_sftp()
                            # Ler somente bytes novos, mesmo depois de reconexão.
                            with sftp.open(log_path, "rb") as remote_file:
                                remote_file.seek(offset)
                                chunk = remote_file.read(65536)
                            if chunk:
                                offset += len(chunk)
                                buffer += chunk
                                while b"\n" in buffer:
                                    line, buffer = buffer.split(b"\n", 1)
                                    decoded = line.decode("utf-8", errors="replace")
                                    if arduino_flash:
                                        flash_lines.append(decoded)
                                    else:
                                        self._handle_remote_log_line(name, decoded)
                            try:
                                with sftp.open(exit_path, "r") as status_file:
                                    rc = int(status_file.read().strip())
                                finished = True
                            except IOError:
                                pass  # comando ainda em execução
                            connection_errors = 0
                        except (OSError, EOFError, paramiko.SSHException) as exc:
                            connection_errors += 1
                            if sftp:
                                try:
                                    sftp.close()
                                except Exception:
                                    pass
                            sftp = None
                            if client:
                                try:
                                    client.close()
                                except Exception:
                                    pass
                            client = None
                            if connection_errors == 1:
                                report(
                                    f"⚠️ Comunicação interrompida; tentando recuperar saída: {exc}"
                                )
                            if connection_errors >= 15:
                                raise RuntimeError(
                                    "Sem comunicação SSH após 15 tentativas. O processo remoto pode continuar; log: "
                                    + log_path
                                ) from exc
                        time.sleep(0.25 if finished else 0.5)
                    if buffer:
                        if arduino_flash:
                            flash_lines.append(buffer.decode("utf-8", errors="replace"))
                        else:
                            self._handle_remote_log_line(
                                name, buffer.decode("utf-8", errors="replace")
                            )

                    if arduino_flash:
                        if rc == 0 and any(
                            "SUCESSO: firmware gravado" in line for line in flash_lines
                        ):
                            report(f"✅ {name.upper()}: firmware gravado com sucesso.")
                        else:
                            errors = [
                                line.strip()
                                for line in flash_lines
                                if "ERRO:" in line
                                or "Error" in line
                                or "error:" in line
                                or "avrdude:" in line
                            ]
                            reason = (
                                errors[-1] if errors else f"Código de retorno: {rc}"
                            )
                            report(
                                f"❌ {name.upper()}: falha na gravação. {reason} (log: {log_path})"
                            )
                    elif rc != 0:
                        report(f"⚠️ Retorno {rc} para comando: {raw_cmd}")
                    else:
                        report(f"✅ Comando finalizado (código 0)")
                except Exception as exc:
                    report(f"❌ Erro em {name.upper()} ({ip}): {exc}")
                    break
                finally:
                    if sftp:
                        try:
                            sftp.close()
                        except Exception:
                            pass
                    if client:
                        try:
                            client.close()
                        except Exception:
                            pass
            if not arduino_flash:
                report(f"🏁 Execução encerrada para {name.upper()}")

    ########################################
    # Execução remota (aba 3)
    ########################################
    def select_data_destination(self):
        directory = filedialog.askdirectory(
            title="Selecione onde salvar os dados dos experimentos"
        )

        if directory:
            self.data_dest_entry.delete(0, "end")
            self.data_dest_entry.insert(0, directory)
            self.refresh_experiments()

    ########################################
    def open_collected_data(self):
        """Abre a pasta onde o Coletar Dados salva (aba Coletar Dados)."""
        open_folder(
            os.path.abspath(self.data_dest_entry.get().strip() or "experimentos")
        )

    def collect_data(self, then_delete=False):

        targets = self.get_selected_devices()

        if not targets:
            messagebox.showinfo(
                "Nenhum alvo",
                "Nenhum veículo foi detectado. Atualize os IPs e tente novamente.",
            )
            return

        local_base = self.data_dest_entry.get().strip()

        if not local_base:
            messagebox.showinfo(
                "Destino inválido", "Selecione uma pasta para salvar os dados."
            )
            return

        os.makedirs(local_base, exist_ok=True)
        force = bool(self.recollect_var.get()) and not then_delete

        threading.Thread(
            target=self._collect_data,
            args=(targets, local_base, force, then_delete),
            daemon=True,
        ).start()

    def free_car_space(self):
        """Coleta o que falta e depois apaga do carro so o que esta comprovadamente no PC."""
        if not messagebox.askokcancel(
            "Apagar experimentos do carro",
            "Primeiro a coleta traz o que ainda falta para o PC.\n\n"
            "Depois a GUI mostra quanto pode ser apagado e pede confirmação de novo. "
            "Só sai do carro o que já está no PC com o mesmo tamanho. Ficam no carro:\n"
            "  • o trim da direção (direcao_trim.json);\n"
            "  • arquivos mexidos no último minuto (corrida em andamento).",
        ):
            return
        self.collect_data(then_delete=True)

    ########################################
    def _sftp_download_directory_contents(self, sftp, remote_dir, local_dir):
        """Caminho antigo (sem find no carro): baixa o que falta, arquivo a arquivo."""
        os.makedirs(local_dir, exist_ok=True)
        for entry in sftp.listdir_attr(remote_dir):
            remote_path = posixpath.join(remote_dir, entry.filename)
            local_path = os.path.join(local_dir, entry.filename)
            if stat.S_ISDIR(entry.st_mode):
                self._sftp_download_directory_contents(sftp, remote_path, local_path)
            elif (
                not os.path.isfile(local_path)
                or os.path.getsize(local_path) != entry.st_size
            ):
                sftp.get(remote_path, local_path)

    ########################################
    def _collect_legacy_tmp_logs(self, sftp, local_dest):
        """Saidas gravadas em /tmp pelas versoes antigas da GUI (fva_gui_<id>.log...).

        Nomeadas pela hora do arquivo no carro; baixadas so uma vez.
        """
        try:
            entries = sftp.listdir_attr("/tmp")
        except (OSError, IOError):
            return 0
        folder = os.path.join(local_dest, "terminal", "recuperados_tmp")
        count = 0
        for entry in entries:
            if not LEGACY_TMP_LOGS.match(entry.filename) or not entry.st_size:
                continue
            stamp = time.strftime(
                "%Y-%m-%d_%Hh%Mm%S", time.localtime(entry.st_mtime or 0)
            )
            local_path = os.path.join(folder, f"{stamp}_{entry.filename}")
            if (
                os.path.isfile(local_path)
                and os.path.getsize(local_path) == entry.st_size
            ):
                continue
            os.makedirs(folder, exist_ok=True)
            sftp.get(posixpath.join("/tmp", entry.filename), local_path)
            count += 1
        return count

    def _download_files(
        self, client, sftp, remote_dir, local_dest, remote, todo, manifest, report
    ):
        """Baixa `todo`: um fluxo tar para muitos arquivos, SFTP para poucos (ou se o tar falhar)."""
        wanted = set(todo)
        done = 0
        last = time.monotonic()

        def finished(rel, path):
            nonlocal done, last
            mtime = remote[rel][1]
            os.utime(path, (mtime, mtime))
            # Tamanho que chegou: arquivo pego no meio da escrita nao conta como coletado.
            manifest[rel] = [os.path.getsize(path), int(mtime)]
            wanted.discard(rel)
            done += 1
            if time.monotonic() - last > 3:
                last = time.monotonic()
                report(f"   ... {done}/{len(todo)} arquivos")

        if len(todo) >= COLLECT_TAR_MIN_FILES:
            try:
                stdin, out, _ = client.exec_command(
                    f"cd {shlex.quote(remote_dir)} && tar -cf - --null -T -",
                    timeout=600,
                )
                stdin.write("\0".join(todo) + "\0")
                stdin.flush()
                stdin.channel.shutdown_write()
                with tarfile.open(fileobj=out, mode="r|") as archive:
                    for member in archive:
                        rel = posixpath.normpath(member.name)  # "./a/b" -> "a/b"
                        if not member.isfile() or rel not in wanted:
                            continue  # so o que foi pedido, nunca fora da pasta de destino
                        path = _local_path(local_dest, rel)
                        os.makedirs(os.path.dirname(path), exist_ok=True)
                        source = archive.extractfile(member)
                        with open(path + ".part", "wb") as handle:
                            shutil.copyfileobj(source, handle, 1 << 20)
                        os.replace(path + ".part", path)
                        finished(rel, path)
            except Exception as exc:  # noqa: BLE001 - o resto vai por SFTP
                report(
                    f"   (fluxo tar interrompido: {exc}; seguindo arquivo a arquivo)"
                )
        failed = []
        for rel in sorted(wanted):
            path = _local_path(local_dest, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            try:
                sftp.get(posixpath.join(remote_dir, rel), path + ".part")
            except (OSError, IOError) as exc:  # sumiu do carro no meio da coleta
                failed.append(f"{rel} ({exc})")
                continue
            os.replace(path + ".part", path)
            finished(rel, path)
        if failed:
            report(f"⚠️ {len(failed)} arquivo(s) não vieram: " + "; ".join(failed[:3]))
        return done

    def _collect_data(self, targets, local_base, force=False, then_delete=False):
        remote_workdir = (self.dest_entry.get().strip() or DEFAULT_DEST).rstrip("/")
        remote_logs = posixpath.join(remote_workdir, "logs")
        report = lambda text: self.ui(self.datalog_write, text)

        for name, ip in targets:
            local_dest = os.path.join(local_base, name)
            os.makedirs(local_dest, exist_ok=True)
            report(f"📥 Coletando dados de {name.upper()} ({ip})...")

            client = None
            sftp = None
            manifest = load_manifest(local_dest)
            try:
                client = self._connect_ssh(ip)
                sftp = client.open_sftp()
                started = time.monotonic()
                try:
                    remote, remote_now = remote_listing(client, remote_logs)
                except (
                    Exception
                ) as exc:  # noqa: BLE001 - carro sem find GNU: caminho antigo
                    report(
                        f"   (listagem rápida falhou: {exc}; usando o caminho antigo)"
                    )
                    self._sftp_download_directory_contents(
                        sftp, remote_logs, local_dest
                    )
                    remote, remote_now = {}, None
                if remote is None:
                    report(f"❌ Pasta remota não encontrada: {remote_logs}")
                    continue
                todo = collect_plan(remote, local_dest, manifest, force)
                total = sum(size for size, _ in remote.values())
                new = sum(remote[rel][0] for rel in todo)
                report(
                    f"   No carro: {len(remote)} arquivos ({_mb(total)}); já no PC: {len(remote) - len(todo)};"
                    f" baixando {len(todo)} ({_mb(new)})"
                )
                done = self._download_files(
                    client,
                    sftp,
                    remote_logs,
                    local_dest,
                    remote,
                    todo,
                    manifest,
                    report,
                )
                recovered = self._collect_legacy_tmp_logs(sftp, local_dest)
                if recovered:
                    report(
                        f"   + {recovered} log(s) antigo(s) de /tmp em terminal/recuperados_tmp/"
                    )
                report(
                    f"✅ {done} arquivo(s) novo(s) de {name.upper()} em {time.monotonic() - started:.0f} s:"
                    f" {os.path.abspath(local_dest)}"
                )
                if then_delete:
                    candidates = deletable(remote, local_dest, manifest, remote_now)
                    if candidates:
                        size = sum(remote[rel][0] for rel in candidates)
                        self.ui(
                            self._confirm_delete,
                            name,
                            ip,
                            remote_logs,
                            candidates,
                            size,
                            len(remote) - len(candidates),
                        )
                    else:
                        report(
                            "   Nada para apagar do carro (tudo é recente ou é o trim)."
                        )
            except Exception as e:
                report(f"❌ Erro em {name.upper()} ({ip}): {e}")
            finally:
                try:
                    save_manifest(local_dest, manifest)
                except OSError as exc:
                    report(f"⚠️ Não salvei a lista do que já foi coletado: {exc}")
                if sftp:
                    sftp.close()
                if client:
                    client.close()

        report("🏁 Coleta finalizada.")
        self.ui(self.refresh_experiments)

    def _confirm_delete(self, name, ip, remote_logs, candidates, size, kept):
        runs = sorted({rel.split("/", 1)[0] for rel in candidates if "/" in rel})
        sample = ", ".join(runs[:6]) + (
            f" e mais {len(runs) - 6}" if len(runs) > 6 else ""
        )
        if not messagebox.askyesno(
            "Confirmar: apagar do carro",
            f"Apagar do carro {name.upper()} {len(candidates)} arquivos ({_mb(size)}),"
            f" todos já conferidos no PC?\n\nPastas: {sample or '-'}\n"
            f"Ficam no carro: {kept} arquivo(s) (trim e recentes).\n\nIsso não pode ser desfeito no carro.",
            icon="warning",
        ):
            self.datalog_write("   Nada apagado.")
            return
        threading.Thread(
            target=self._delete_remote,
            args=(name, ip, remote_logs, candidates, size),
            daemon=True,
        ).start()

    def _delete_remote(self, name, ip, remote_logs, candidates, size):
        report = lambda text: self.ui(self.datalog_write, text)
        client = None
        try:
            client = self._connect_ssh(ip)
            folder = shlex.quote(remote_logs)
            stdin, out, err = client.exec_command(
                f"cd {folder} && xargs -0 rm -f -- && find . -mindepth 1 -type d -empty -delete;"
                f" df -h {folder} | tail -1",
                timeout=300,
            )
            stdin.write("\0".join(candidates) + "\0")
            stdin.flush()
            stdin.channel.shutdown_write()
            free = _output_text(out).split()
            problem = _output_text(err).strip()
            if out.channel.recv_exit_status() != 0 or problem:
                report(f"⚠️ Apagando em {name.upper()}: {problem}")
            report(
                f"🗑 Apagados {len(candidates)} arquivos ({_mb(size)}) de {name.upper()}."
                + (f" Livre no carro: {free[3]}" if len(free) >= 4 else "")
            )
        except Exception as exc:
            report(f"❌ Erro apagando em {name.upper()}: {exc}")
        finally:
            if client:
                client.close()

    ########################################
    def label_cones(self):
        """Prepara (incremental) os candidatos de tudo que foi coletado e abre a grade sim/nao."""
        base = os.path.abspath(self.data_dest_entry.get().strip() or "experimentos")
        out = os.path.join(base, "rotulagem")
        script = str(Path(__file__).resolve().parent / "rotular_sim_nao.py")
        report = lambda text: self.ui(self.datalog_write, text)

        def worker():
            report(
                f"🏷 Preparando os recortes dos quadros coletados em {base} (só os novos)..."
            )
            try:
                result = subprocess.run(
                    [sys.executable, script, "preparar", base, "--saida", out],
                    capture_output=True,
                    text=True,
                    timeout=3600,
                )
                lines = (result.stdout + result.stderr).strip().splitlines()
                for line in lines[-6:]:
                    report("   " + line)
                if result.returncode != 0:
                    return
                subprocess.Popen([sys.executable, script, "rotular", out])
                report(
                    "   Grade aberta. Ao terminar: rotular_sim_nao.py exportar "
                    f"{out} --out {os.path.join(out, 'cones.npz')}"
                )
            except Exception as exc:  # noqa: BLE001 - mostrado no log
                report(f"❌ Rotulagem: {exc}")

        threading.Thread(target=worker, daemon=True).start()

    ########################################
    def sync_clock(self):
        targets = self.get_selected_devices()
        if not targets:
            messagebox.showinfo("Nenhum alvo", "Nenhum veículo foi detectado.")
            return
        name, ip = targets[0]
        report = lambda text: self.ui(self.datalog_write, text)

        def worker():
            client = None
            try:
                client = self._connect_ssh(ip)
                sync_car_clock(
                    client, self.pass_entry.get().strip() or None, report, force=True
                )
            except Exception as exc:
                report(f"❌ Relógio de {name.upper()}: {exc}")
            finally:
                if client:
                    client.close()

        report(
            f"🕒 Acertando o relógio de {name.upper()} pelo do notebook ({time.strftime('%d/%m/%Y %H:%M:%S')})..."
        )
        threading.Thread(target=worker, daemon=True).start()

    ########################################
    def datalog_write(self, text):
        self.data_log.configure(state="normal")
        self.data_log.insert("end", text + "\n")
        self.data_log.see("end")
        self.data_log.configure(state="disabled")
        if hasattr(self, "comp_log"):  # coleta de dados tambem na aba Competicao
            self.competition_log_write(text, "erro" if "❌" in text else "gui")

    ########################################
    def _refresh_live_plot(self):
        """Consome telemetria na thread Tk e atualiza o gráfico no máximo a 5 Hz."""
        changed = False
        try:
            while True:
                name, sample = self.telemetry_queue.get_nowait()
                if name not in self.telemetry:
                    self.telemetry[name] = {key: deque(maxlen=1000) for key in sample}
                for key, value in sample.items():
                    self.telemetry[name][key].append(value)
                changed = True
        except queue.Empty:
            pass
        if changed:
            self.update_plot()
        self.after(200, self._refresh_live_plot)

    ########################################
    def update_plot(self):

        self.ax.clear()

        plot_type = self.plot_var.get()

        # configura os eixos mesmo sem dados
        if plot_type == "Velocidade":
            self.ax.set_xlabel("Tempo [s]")
            self.ax.set_ylabel("Velocidade [m/s]")

        elif plot_type == "Aceleração / Controle":
            self.ax.set_xlabel("Tempo [s]")
            self.ax.set_ylabel("a / u [m/s²]")

        elif plot_type == "Velocidade angular":
            self.ax.set_xlabel("Tempo [s]")
            self.ax.set_ylabel("Velocidade angular [rad/s]")

        elif plot_type == "Orientação":
            self.ax.set_xlabel("Tempo [s]")
            self.ax.set_ylabel("Orientação [rad]")

        elif plot_type == "Trajetória XY":
            self.ax.set_xlabel("x [m]")
            self.ax.set_ylabel("y [m]")
            self.ax.set_aspect("equal", adjustable="datalim")

        # plota os dados, caso existam
        for name, data in self.telemetry.items():

            if plot_type == "Velocidade":

                self.ax.plot(data["t"], data["v"], label=f"{name.upper()} - v")

                self.ax.plot(
                    data["t"], data["vref"], "--", label=f"{name.upper()} - vref"
                )

            elif plot_type == "Aceleração / Controle":

                self.ax.plot(data["t"], data["a"], label=f"{name.upper()} - a")

                self.ax.plot(data["t"], data["u"], "--", label=f"{name.upper()} - u")

            elif plot_type == "Velocidade angular":

                self.ax.plot(data["t"], data["w"], label=f"{name.upper()} - w")

            elif plot_type == "Orientação":

                self.ax.plot(data["t"], data["th"], label=f"{name.upper()} - θ")

            elif plot_type == "Trajetória XY":

                self.ax.plot(data["x"], data["y"], label=name.upper())

        if self.telemetry:
            self.ax.legend()

        self.ax.grid(True)
        self.canvas.draw_idle()


########################################
# Execução
########################################
if __name__ == "__main__":
    app = RsyncGUI()
    app.mainloop()
