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

    def test_simulator_options_for_all_exits_and_hidden_island(self):
        argv = gui.competition_sim_command({"prova": "2", "sim_all_exits": True, "sim_hide_island": True},
                                           python="python3")
        index = argv.index("--saida")
        self.assertEqual(argv[index + 1:index + 5], ["1", "2", "3", "4"])
        self.assertIn("--sem-ilha", argv)
        self.assertNotIn("--sem-ilha", gui.competition_sim_command({"prova": "1"}, python="python3"))

    def test_start_gap_reaches_main_and_auto_entry_is_left_to_the_car(self):
        command = gui.build_competition_command({"prova": "2", "start_gap": "0,55"})
        self.assertNotIn("--entrada-reta", command)
        competition = parsed(command)["competition"]
        self.assertAlmostEqual(competition["start_gap_m"], .55)
        self.assertNotIn("entry_straight_m", competition)
        command = gui.build_competition_command({"prova": "2", "entry_straight": "0.3"})
        self.assertAlmostEqual(parsed(command)["competition"]["entry_straight_m"], .3)

    def test_simulator_uses_the_same_track_measurements_as_the_car(self):
        argv = gui.competition_sim_command({"prova": "2", "lane_width": "0.8", "start_gap": "0.5"},
                                           python="python3")
        self.assertEqual(argv[argv.index("--largura") + 1], "0.8")
        self.assertEqual(argv[argv.index("--largada-borda") + 1], "0.5")
        self.assertIn("start_gap_m=0.5", argv)
        self.assertFalse(any(a.startswith("entry_straight_m=") for a in argv))
        argv = gui.competition_sim_command({"prova": "2"}, python="python3")
        self.assertEqual(argv[argv.index("--largura") + 1], "0.9")
        optimize = gui.competition_sim_command({"prova": "2"}, python="python3", optimize=True)
        self.assertIn("--otimizar", optimize)
        self.assertNotIn("--saida", optimize)

    def test_optimizer_line_is_parsed(self):
        values, summary = gui.parse_competition_best(
            "RECOMENDADO entry_straight_m=0.4 entry_turn_deg=60 exit_lead_m=0.1 | 8/8 certas, 0 toques")
        self.assertEqual(values, {"entry_straight": "0.4", "entry_angle": "60", "exit_lead": "0.1"})
        self.assertEqual(summary, "8/8 certas, 0 toques")
        self.assertIsNone(gui.parse_competition_best("saida 1 semente 0: OK"))

    def test_default_exit_lead_matches_controller(self):
        from fva_car.competition import CompetitionSettings
        self.assertAlmostEqual(float(gui.COMPETITION_DEFAULTS["exit_lead"]), CompetitionSettings().exit_lead_m)


class CompetitionPanelTextTests(unittest.TestCase):
    def test_every_controller_phase_has_a_title_and_a_step(self):
        from fva_car.competition import CompetitionController
        import inspect
        source = inspect.getsource(CompetitionController)
        import re
        phases = set(re.findall(r'_set_phase\("([A-Z_]+)"', source))
        self.assertTrue(phases)
        for phase in phases | {"LARGADA"}:
            self.assertIn(phase, gui.COMPETITION_PHASES)
            prova = 1 if phase in ("PERCURSO", "PARADA_FINAL") else 2
            self.assertGreaterEqual(gui.competition_step_index(prova, phase), 0, phase)

    def test_decision_lines(self):
        self.assertEqual(gui.parse_competition_decision(
            "[VERDE] PROVA 2: placa ArUco 3 confirmada (2 leituras): saida 3"), "Placa ID 3 → saída 3")
        self.assertEqual(gui.parse_competition_decision(
            "PROVA 1: placa ArUco 2 confirmada (3 leituras): ramo da direita (antes: esquerda)"),
            "Placa ID 2 → ramo da direita")
        self.assertEqual(gui.parse_competition_decision(
            "PROVA 2: nenhuma placa 1-4 confirmada: usando a saida padrao 4"), "Sem placa → saída 4 (padrão)")
        self.assertIsNone(gui.parse_competition_decision("PROVA 2 | CIRCULANDO | Rotatoria"))


@unittest.skipUnless(__import__("os").environ.get("FVA_TEST_TK") == "1", "Set FVA_TEST_TK=1 for real Tk testing")
class CompetitionTabTkTests(unittest.TestCase):
    def setUp(self):
        with patch.object(gui.RsyncGUI, "refresh_ips"):
            self.app = gui.RsyncGUI()
        self.app.update()

    def tearDown(self):
        self.app.destroy()

    def command(self):
        return self.app.comp_cmd_text.get("1.0", "end")

    def test_prova_buttons_show_the_right_card(self):
        app = self.app
        app.comp_prova_buttons["2"].invoke()
        app.update()
        self.assertEqual(app.comp_vars["prova"].get(), "2")
        self.assertTrue(app.comp_frames["2"].winfo_manager())
        self.assertFalse(app.comp_frames["1"].winfo_manager())
        self.assertIn("--prova 2", self.command())
        app.comp_prova_buttons["1"].invoke()
        app.update()
        self.assertTrue(app.comp_frames["1"].winfo_manager())
        self.assertIn("--prova 1", self.command())

    def test_choice_box_writes_the_value_and_wheel_does_not_change_it(self):
        app = self.app
        app.comp_prova_buttons["2"].invoke()
        app.update()
        box = [w for w in app.comp_frames["2"].winfo_children()
               if isinstance(w, gui.ttk.Combobox) and w.get() == "Círculo + faixa"][0]
        box.set("Só a faixa")
        app.update()
        self.assertEqual(app.comp_vars["count"].get(), "faixa")
        self.assertIn("--contagem faixa", self.command())
        box.event_generate("<Button-4>")
        box.event_generate("<Button-5>")
        app.update()
        self.assertEqual(app.comp_vars["count"].get(), "faixa")

    def test_car_options_are_shared_with_the_commands_tab(self):
        app = self.app
        app.mission_vars["stanley_gain"].set("3.0")
        app.mission_vars["marker_side_cm"].set("15")
        app.update()
        self.assertIn("--stanley-gain 3", self.command())
        self.assertIn("--placa-lado 0.15", self.command())
        self.assertIn("--stanley-gain 3", app.cmd_text.get("1.0", "end"))

    def test_car_output_is_mirrored_and_updates_the_panel(self):
        app = self.app
        app._handle_remote_log_line("verde", "PROVA 2: placa ArUco 4 confirmada (2 leituras): saida 4")
        app._handle_remote_log_line("verde", "PROVA 2 | SAINDO | Saida 4: virando a direita (-20 graus)")
        app._handle_remote_log_line("verde", "Traceback (most recent call last):")
        app.update()
        text = app.comp_log.get("1.0", "end")
        self.assertIn("SAINDO", text)
        self.assertIn("Traceback", text)
        self.assertEqual(app.comp_phase_label.cget("text"), "Saindo da rotatória")
        self.assertEqual(app.comp_decision_label.cget("text"), "Decisão: Placa ID 4 → saída 4")
        self.assertIn("erro", app.comp_log.tag_names("end-2l linestart"))


if __name__ == "__main__":
    unittest.main()
