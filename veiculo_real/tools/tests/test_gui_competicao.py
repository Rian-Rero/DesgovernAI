"""Aba Competicao da fva_gui_um_carro: o comando gerado e aceito pelo main.py."""
import importlib.util
from pathlib import Path
import shlex
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("fva_gui_competicao", ROOT / "tools" / "fva_gui_um_carro.py")
gui = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gui)
sys.path.insert(0, str(ROOT))
import main as mission  # noqa: E402


def parsed(command):
    argv = shlex.split(command)
    assert argv[:3] == ["python3", "-u", "main.py"], argv
    with patch.object(sys, "argv", argv[2:]), patch.object(mission, "run_mission") as run:
        mission.main()
    return run.call_args[0][0]


class CompetitionCommandTests(unittest.TestCase):
    def test_prova1_defaults_reach_main(self):
        settings = parsed(gui.build_competition_command({"prova": "1"}))
        self.assertEqual(settings["competition"]["prova"], 1)
        self.assertEqual(settings["competition"]["default_branch"], "esquerda")
        self.assertAlmostEqual(settings["aruco"]["stop_at_m"], -.15)
        self.assertEqual(settings["ts"], 120.)
        self.assertFalse(settings["obstacle_stop"])

    def test_prova2_fields_reach_main(self):
        options = {"prova": "2", "exit_default": "4", "count": "faixa", "lane_width": "0,8",
                   "exit_radius": "1.2", "maneuver_speed": "0.5", "circle": False, "obstacle_stop": True}
        settings = parsed(gui.build_competition_command(options))
        competition = settings["competition"]
        self.assertEqual(competition["default_exit"], 4)
        self.assertEqual(competition["count_mode"], "faixa")
        self.assertAlmostEqual(competition["lane_width_m"], .8)
        self.assertAlmostEqual(competition["exit_radius_m"], 1.2)
        self.assertAlmostEqual(competition["exit_speed"], .5)
        self.assertFalse(competition["roundabout_model"])
        self.assertTrue(settings["obstacle_stop"])

    def test_mission_tab_options_are_kept(self):
        command = gui.build_competition_command({"prova": "1", "speed": "1.5"},
                                                {"stanley_gain": "2.0", "classifier": False})
        settings = parsed(command)
        self.assertEqual(settings["velocity_reference"], 1.5)
        self.assertEqual(settings["stanley_gain"], 2.0)
        self.assertNotIn("--classifier", command)

    def test_invalid_field_is_reported(self):
        with self.assertRaises(ValueError):
            gui.build_competition_command({"prova": "2", "exit_radius": "abc"})

    def test_status_line_is_parsed(self):
        self.assertEqual(gui.parse_competition_line("\x1b[32mPROVA 2 | SAINDO | Saida 3: virando\x1b[0m"),
                         (2, "SAINDO", "Saida 3: virando"))
        self.assertIsNone(gui.parse_competition_line("PROVA 2: fase SAINDO"))

    def test_simulator_command_uses_tab_settings(self):
        argv = gui.competition_sim_command({"prova": "2", "exit_default": "3", "sim_island": "1.0"},
                                           python="python3")
        self.assertIn("tools/pista_competicao.py", argv)
        self.assertEqual(argv[argv.index("--saida") + 1], "3")
        self.assertEqual(argv[argv.index("--raio-ilha") + 1], "1")
        self.assertIn("exit_radius_m=1.15", argv)


if __name__ == "__main__":
    unittest.main()
