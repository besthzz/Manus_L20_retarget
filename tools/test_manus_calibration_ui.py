#!/usr/bin/env python3
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from manus_calibration_ui import ASSET_DIR, MainWindow, ManusGloveCalibrationPage, SystemPage


class ManusCalibrationUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_ui_contains_only_mcal_workflow(self) -> None:
        source = Path(__file__).with_name("manus_calibration_ui.py").read_text()
        self.assertNotIn(".yaml", source)
        self.assertNotIn("class CalibrationPage", source)
        self.assertIn(".mcal", source)

    def test_manus_gesture_assets_are_available(self) -> None:
        self.assertTrue((ASSET_DIR / "manus" / "MANUS_Core_Calibration_01.gif").is_file())
        self.assertTrue((ASSET_DIR / "manus" / "MANUS_Core_Calibration_02.gif").is_file())
        self.assertTrue((ASSET_DIR / "manus" / "MANUS_Core_Calibration_03.gif").is_file())
        self.assertTrue((ASSET_DIR / "manus" / "MANUS_Core_Calibration_04.gif").is_file())

    def test_status_protocol_selects_glove_and_loads_dynamic_steps(self) -> None:
        page = ManusGloveCalibrationPage(auto_start_bridge=False)
        sent: list[str] = []
        page._send = sent.append
        page.bridge_ready = True

        page.handle_status("GLOVES\t101\t202\t7\t4")
        self.assertIsNone(page.selected_hand)
        QTest.mouseClick(page.hand_buttons["left"], Qt.LeftButton)
        self.assertEqual(page.selected_hand, "left")
        self.assertTrue(page.action.isEnabled())

        page.handle_status("STARTED\tleft\t101\t3\t7")
        page.handle_status("STEP_READY\t0\t3\tOpen hand\tKeep still\t5.0")
        self.assertEqual(page.step_list.count(), 3)
        self.assertEqual(page.step_title.text(), "1. 张开手掌")
        self.assertTrue(page.action.isEnabled())
        self.assertIsNotNone(page.movie._movie)

        page._primary_action()
        self.assertEqual(sent[-1], "capture")
        page.handle_status("CAPTURING\t0\t3")
        self.assertFalse(page.action.isEnabled())
        page.handle_status("STEP_DONE\t0\t3")
        self.assertTrue(page.next_button.isEnabled())
        page.next_button.click()
        self.assertEqual(sent[-1], "next")

    def test_finished_status_reports_mcal_path_and_resets_preview(self) -> None:
        page = ManusGloveCalibrationPage(auto_start_bridge=False)
        page.handle_status("STARTED\tright\t202\t4\t7")
        page.handle_status("STEP_READY\t0\t4\tOpen hand\tKeep still\t5.0")
        self.assertIs(page.preview_stack.currentWidget(), page.movie)

        page.handle_status("FINISHED\t/tmp/Calibration_right.mcal")
        self.assertIn("Calibration_right.mcal", page.result.text())
        self.assertIs(page.preview_stack.currentWidget(), page.skeleton)
        self.assertFalse(page.active)

    def test_error_and_stop_statuses_leave_workflow_retryable(self) -> None:
        page = ManusGloveCalibrationPage(auto_start_bridge=False)
        page.handle_status("STARTED\tleft\t101\t3\t7")
        page.handle_status("ERROR\tMANUS SDK rejected the pose")
        self.assertIn("rejected the pose", page.result.text())
        self.assertFalse(page.busy)

        page.handle_status("STOPPED")
        self.assertFalse(page.active)
        self.assertEqual(page.step_count, 0)
        self.assertIn("重新开始", page.result.text())

    def test_skeleton_status_is_parsed_without_resyncing_controls(self) -> None:
        page = ManusGloveCalibrationPage(auto_start_bridge=False)
        sync_calls = []
        page._sync_controls = lambda: sync_calls.append(True)
        page.handle_status("SKELETON\tleft\t0,-1,0,0,0;1,0,0.02,0.01,0.03")

        self.assertEqual(sync_calls, [])
        self.assertEqual(page.skeleton.visible_hands(), ["left"])

    def test_system_page_reports_topics_used_by_bridge(self) -> None:
        page = SystemPage()
        received = []
        page.topics_ready.connect(received.append)
        page._probe_active = True
        topics = {"/manus_glove_0", "/manus_glove_1"}
        page._complete_probe(topics)

        self.assertEqual(received, [topics])
        self.assertEqual(page.rows["ros"][0].property("status"), "ok")
        self.assertEqual(page.rows["manus"][0].property("status"), "ok")
        page.stop()

    def test_main_window_contains_only_the_glove_calibration_page(self) -> None:
        window = MainWindow(auto_start_bridge=False)
        self.assertEqual(window.pages.count(), 1)
        self.assertIsInstance(window.pages.widget(0), ManusGloveCalibrationPage)
        self.assertEqual(window.windowTitle(), "灵巧手标定")
        window.close()


if __name__ == "__main__":
    unittest.main()
