"""Hardware-free regression tests. Run: python -m unittest discover -s tests -v."""
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import cv2
import numpy as np
from PySide6.QtCore import Qt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import camera
import capture
import color_pipeline
import color_yolo_pipeline
import black_cylinder_pipeline
import yolo
import detector
import ring_pipeline
import qr_pipeline
import runtime_config as cfg
import system_config
import scale_calibrator as calibration
import stm32_serial as uart
import serial_responder
from view import LatestFrameView
from image_output import encode_jpeg
from state_machine import StateController, StateError
from web.vision import create_app

cv2.setNumThreads(2)


class DetectorTests(unittest.TestCase):
    def test_native_sizes_and_result_contract(self):
        for width, height in [(320, 240), (640, 480), (377, 251)]:
            frame = np.zeros((height, width, 3), np.uint8)
            cv2.circle(frame, (width - 60, height - 60), 30, (255, 255, 255), 4)
            for method in ('contour', 'hough'):
                with self.subTest(size=(width, height), method=method):
                    with patch.object(cv2, 'resize', side_effect=AssertionError('algorithm resized input')):
                        canvas, result, ms = detector.process(frame, method)
                    self.assertEqual(canvas.shape, (height * 2, width * 2, 3))
                    self.assertEqual(result['roi'], [0, 0, width, height])
                    self.assertEqual(result['candidate_count'], len(result['centers']))
                    self.assertEqual(result['centers'], [c[:2] for c in result['circles']])
                    self.assertTrue(result['centers'])
                    self.assertTrue(any(abs(c[0] - (width - 60)) < 5 for c in result['centers']))
                    json.dumps(result)
                    self.assertGreaterEqual(ms, 0)
                    if method == 'hough':
                        self.assertEqual(result['ellipses'], [])
                        self.assertIsNone(result['ellipse'])

    def test_empty_and_input_formats(self):
        for shape in [(240, 320), (240, 320, 3), (240, 320, 4)]:
            for fn in [detector.process_contour, detector.process_hough]:
                canvas, result, _ = fn(np.zeros(shape, np.uint8))
                self.assertEqual(result['status'], 'NO_CIRCLE')
                self.assertIsNone(result['center'])
                self.assertEqual(result['centers'], [])
                self.assertEqual(canvas.shape, (480, 640, 3))

    def test_dispatch_and_invalid_method(self):
        frame = np.zeros((120, 200, 3), np.uint8)
        with patch.object(cfg, 'RING_DETECTOR_METHOD', 'hough'):
            self.assertEqual(detector.process(frame)[1]['detector'], 'HOUGH_CIRCLES')
            self.assertEqual(detector.process(frame, 'contour')[1]['detector'], 'CONTOUR_REFERENCE')
        with self.assertRaises(ValueError):
            detector.process(frame, 'typo')
        with self.assertRaises(ValueError):
            detector.process(None)

    def test_multiple_contour_candidates(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        for center in [(60, 60), (245, 160)]:
            cv2.circle(frame, center, 25, (255, 255, 255), 4)
        result = detector.process_contour(frame)[1]
        for x, y in [(60, 60), (245, 160)]:
            self.assertTrue(any(abs(cx - x) < 3 and abs(cy - y) < 3 for cx, cy in result['centers']))


class PipelineTests(unittest.TestCase):
    def test_every_ring_center_is_published_with_pixel_offsets(self):
        pipeline = ring_pipeline.RingPipeline()
        for width, height in [(320, 240), (640, 480), (377, 251)]:
            self.assertEqual(pipeline.target_center((height, width, 3)), (width / 2, height / 2))
        frame = np.zeros((240, 320, 3), np.uint8)
        result = detector.process_contour(frame)[1]
        result['centers'] = [[180, 100], [100, 50]]
        with patch.object(detector, 'process', return_value=(frame, result, 1.0)):
            pipeline._render_contour(frame, 123)
        published = pipeline.serial_result()
        self.assertEqual(published['targets'], [(1, 20, 20), (2, -60, 70)])
        self.assertEqual(published['captured_at_ns'], 123)

    def test_digit_model_boxes_publish_centers_with_label_class(self):
        pipeline = ring_pipeline.RingPipeline()
        frame = np.zeros((240, 320, 3), np.uint8)
        fake_model = SimpleNamespace(
            class_names=("1", "2", "3"),
            process=lambda _frame: (frame, [(100, 50, 140, 90, 0.9, 1), (200, 150, 220, 170, 0.5, 2)], 1.0),
        )
        pipeline.yolo_model = fake_model
        pipeline._render_yolo(frame, 456)
        self.assertEqual(pipeline.serial_result()['models'], [(-40, 50, 2), (50, -40, 3)])
        self.assertEqual(pipeline.serial_result()['models_captured_at_ns'], 456)
        self.assertEqual(pipeline.serial_result()['targets'], [])

    def test_no_circle_publishes_empty_result_with_new_sequence(self):
        pipeline = ring_pipeline.RingPipeline()
        frame = np.zeros((240, 320, 3), np.uint8)
        result = detector.process_contour(frame)[1]
        with patch.object(detector, 'process', return_value=(frame, result, 1.0)):
            pipeline._render_contour(frame, 123)
        self.assertEqual(pipeline.serial_result()['targets'], [])
        self.assertEqual(pipeline.serial_result()['seq'], 1)

    def test_single_algorithm_call_per_ring_frame_not_yolo(self):
        pipeline = ring_pipeline.RingPipeline()
        frame = np.zeros((240, 320, 3), np.uint8)
        result = detector.process_contour(frame)[1]
        with patch.object(detector, 'process', return_value=(frame, result, 1.0)) as process:
            _, extra, _ = pipeline._render_contour(frame, 123)
            process.assert_called_once_with(frame)
            self.assertIs(extra['detection'], result)
            pipeline.yolo_model = SimpleNamespace(class_names=("1", "2", "3"), process=lambda f: (f, [], 0.0))
            pipeline._render_yolo(frame, 123)
            self.assertEqual(process.call_count, 1)
        self.assertEqual(pipeline.serial_result()['seq'], 1)

    def test_marker_uses_same_center_at_new_size(self):
        pipeline = ring_pipeline.RingPipeline()
        frame = np.zeros((480, 640, 3), np.uint8)
        with patch.object(ring_pipeline.cv2, 'drawMarker', wraps=cv2.drawMarker) as marker:
            pipeline._update_raw_overlay(frame)
        self.assertEqual(marker.call_args.args[1], (320, 240))
        decoded = cv2.imdecode(np.frombuffer(pipeline.raw_jpeg(), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, frame.shape)

    def test_color_publishes_every_candidate_with_task_ids(self):
        pipeline = color_pipeline.ColorPipeline()
        frame = np.zeros((240, 320, 3), np.uint8)
        cv2.rectangle(frame, (30, 30), (79, 79), (255, 255, 255), -1)
        cv2.rectangle(frame, (200, 150), (249, 189), (255, 255, 255), -1)
        pipeline.lab_bounds = ((200, 255, 120, 136, 120, 136),) + ((0, 0, 0, 0, 0, 0),) * 5
        pipeline._render(frame, 123)
        targets = pipeline.serial_result()['targets']
        self.assertEqual(len(targets), 2)
        self.assertEqual({item_id for item_id, _, _ in targets}, {cfg.COLOR_TASK_IDS[0]})
        self.assertEqual([item['color'] for item in pipeline.status()['objects']], ['RED', 'RED'])

    def test_qr_serial_result_tracks_every_decode(self):
        pipeline = qr_pipeline.QRPipeline()
        pipeline.result.update(True, '123456', [(0, 0), (1, 0), (1, 1), (0, 1)], 1.0)
        self.assertEqual(pipeline.serial_result()['text'], '123456')
        pipeline.result.update(False, '', None, 1.0)
        self.assertEqual(pipeline.serial_result()['text'], '')
        self.assertEqual(pipeline.serial_result()['seq'], 2)


class ColorYoloPipelineTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = color_yolo_pipeline.ColorYoloPipeline()

    def test_class_mapping_for_all_six_labels(self):
        self.assertEqual(cfg.COLOR_YOLO_CLASS_NAMES,
                         ("BLACK", "BLUE", "GREEN", "LIGHT BLUE", "RED", "YELLOW"))
        self.assertEqual(cfg.COLOR_YOLO_CLASS_TO_TASK1_ID, (1, 2, 3, 4, 5, 6))

    def test_render_publishes_every_detection_with_pixel_offsets(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        detections = [
            (150.0, 110.0, 170.0, 130.0, 0.9, 4),
            (5.0, 5.0, 25.0, 25.0, 0.99, 0),
        ]
        self.pipeline.model = SimpleNamespace(infer=lambda image: detections, upscale=2)
        canvas, extra, _ = self.pipeline._render(frame, 123)
        self.assertEqual(self.pipeline.serial_result()['targets'], [(5, 0, 0), (1, -145, 105)])
        self.assertEqual(self.pipeline.serial_result()['captured_at_ns'], 123)
        self.assertEqual(len(extra["detections"]), 2)
        self.assertEqual(extra["detections"][0]["class_id"], 4)
        self.assertEqual(canvas.shape, (frame.shape[0] * 2, frame.shape[1] * 2, 3))
        json.dumps(extra)

    def test_empty_frame_publishes_zero_targets_and_status_contract(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        self.pipeline.model = SimpleNamespace(infer=lambda image: [], upscale=2)
        canvas, result, _ = self.pipeline._render(frame, 123)
        self.assertEqual(result["detections"], [])
        self.assertEqual(self.pipeline.serial_result()["targets"], [])
        self.assertTrue(np.any(canvas[:50, :160] != 0))
        self.assertEqual(self.pipeline.status()["state"], cfg.STATE_COLOR_YOLO)

    def test_new_routes_and_state_are_isolated(self):
        controller = StateController()
        app = create_app(controller)
        client = app.test_client()
        for path in ['/color_yolo/video_feed', '/color_yolo/snapshot', '/color_yolo/result']:
            response = client.get(path)
            self.assertEqual(response.status_code, 409)
            self.assertEqual(response.json['expected_state'], '0x04')
        with patch.object(controller, '_create_pipeline', return_value=SimpleNamespace(
                state_name='color_yolo', start=lambda: None, stop=lambda: None,
                status=lambda: {'state': 4, 'name': 'color_yolo'},
                main_jpeg=lambda: encode_jpeg(np.zeros((30, 40, 3), np.uint8), 80),
                result_json=lambda: {'detections': []})):
            controller.set_state(cfg.STATE_COLOR_YOLO)
        self.assertTrue(client.get('/health').json['active'])
        self.assertEqual(client.get('/').status_code, 200)
        self.assertEqual(client.get('/color_yolo/snapshot').status_code, 200)
        self.assertEqual(client.get('/color_yolo/result').json['detections'], [])
        controller.stop()

    def test_six_class_rknn_contract_when_model_present(self):
        model_path = Path(system_config.COLOR_YOLO_MODEL_PATH)
        if not model_path.is_file():
            self.skipTest('color_best128.fp16.rknn is unavailable in this workspace')
        model = yolo.Yolo(str(model_path), cfg.COLOR_YOLO_CLASS_NAMES, input_size=128)
        self.assertEqual(model.input_size, 128)
        self.assertEqual(model.class_names, cfg.COLOR_YOLO_CLASS_NAMES)
        _, detections, _ = model.process(np.zeros((240, 320, 3), np.uint8))
        for x1, y1, x2, y2, confidence, class_id in detections:
            self.assertTrue(0 <= class_id < 6)
            self.assertTrue(0 <= x1 < x2 <= 320 and 0 <= y1 < y2 <= 240)


class FakePort:
    def __init__(self, fail=None, incoming=b""):
        self.is_open = True
        self.fail = fail
        self.packets = []
        self.incoming = bytearray(incoming)

    @property
    def in_waiting(self):
        return len(self.incoming)

    def read(self, size):
        data = bytes(self.incoming[:size])
        del self.incoming[:size]
        return data

    def write(self, data):
        if self.fail:
            raise self.fail
        self.packets.append(bytes(data))
        return len(data)

    def flush(self):
        pass

    def close(self):
        self.is_open = False


class FakeSerialPipeline:
    """Publishes one new result per poll unless ``advance`` is False."""

    def __init__(self, targets=(), text="", advance=True):
        self.targets = list(targets)
        self.text = text
        self.advance = advance
        self.output = uart.SerialOutput()

    def serial_result(self):
        if self.advance:
            self.output.publish(self.targets, text=self.text, captured_at_ns=time.monotonic_ns())
        return self.output.snapshot()


class FakeSerialController:
    def __init__(self, pipeline=None, state=cfg.STATE_RING, fail_set=False):
        self.pipeline = pipeline
        self.state = state
        self.calls = []
        self.fail_set = fail_set

    def set_state(self, value):
        self.calls.append(value)
        if self.fail_set:
            raise StateError("boom")
        self.state = value

    def get_pipeline(self):
        return self.pipeline

    def get_state(self):
        return self.state


class BlackCylinderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.qt_app = QApplication.instance() or QApplication([])

    def test_render_keeps_detections_and_never_publishes_serial(self):
        pipeline = black_cylinder_pipeline.BlackCylinderPipeline()
        frame = np.zeros((240, 320, 3), np.uint8)
        det = (10.0, 20.0, 50.0, 60.0, 0.9, 0)
        pipeline.model = SimpleNamespace(process=lambda image: (image, [det], 0.0))
        _, extra, _ = pipeline._render(frame, 123)
        self.assertEqual(len(extra["detections"]), 1)
        self.assertEqual(extra["detections"][0]["label"], "BLACK_CYLINDER")
        self.assertEqual(extra["detections"][0]["box"], [10.0, 20.0, 50.0, 60.0])
        self.assertEqual(pipeline.serial_result()["seq"], 0)
        self.assertEqual(pipeline.serial_result()["targets"], [])
        self.assertEqual(pipeline.status()["state"], cfg.STATE_BLACK_CYLINDER)
        self.assertEqual(pipeline.status()["detection_count"], 1)
        json.dumps(extra)

    def test_black_cylinder_rknn_contract_when_model_present(self):
        model_path = Path(system_config.BLACK_CYLINDER_MODEL_PATH)
        if not model_path.is_file():
            self.skipTest("black_best.fp16.rknn is not deployed in this workspace")
        model = yolo.Yolo(str(model_path), cfg.BLACK_CYLINDER_CLASS_NAMES, input_size=cfg.BLACK_CYLINDER_INPUT_SIZE)
        self.assertEqual(model.warmup(), (1, 5, 336))

    def test_button_selects_black_cylinder_state(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest
        from qt_window import QtVisionWindow
        controller = FakeStateController(cfg.STATE_RING)
        window = QtVisionWindow(controller, mode="debug")
        self.addCleanup(window.close)
        window.resize(800, 480)
        window.show()
        self.assertEqual(len(window._buttons), 6)
        QTest.mouseClick(window._buttons[cfg.STATE_BLACK_CYLINDER], Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(10, 10))
        self.assertIn(("set_state", cfg.STATE_BLACK_CYLINDER), controller.calls)

    def test_index_and_video_feed_know_black_cylinder_state(self):
        controller = StateController()
        client = create_app(controller).test_client()
        pipeline = SimpleNamespace(
            state_name="black_cylinder", start=lambda: None, stop=lambda: None,
            status=lambda: {"camera": {"device": "x"}, "detection_count": 0},
            main_jpeg=lambda: encode_jpeg(np.zeros((20, 30, 3), np.uint8), 80),
        )
        with patch.object(controller, "_create_pipeline", return_value=pipeline):
            controller.set_state(cfg.STATE_BLACK_CYLINDER)
        self.assertEqual(client.get("/").status_code, 200)
        response = client.get("/video_feed", buffered=False)
        self.assertEqual(response.status_code, 200)
        response.close()
        controller.stop()

    def test_continuous_serial_never_sends_for_black_cylinder(self):
        pipeline = FakeSerialPipeline(advance=False)
        pipeline.output.publish([(1, 0, 0)], captured_at_ns=time.monotonic_ns())
        controller = FakeSerialController(pipeline, state=cfg.STATE_BLACK_CYLINDER)
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.CONTINUOUS)
        sent = []
        with patch.object(uart, "send_packet", side_effect=lambda packet: sent.append(packet) or packet):
            worker.step()
        self.assertEqual(sent, [])


class SerialTests(unittest.TestCase):
    def tearDown(self):
        uart.close_uart()

    def test_targets_packet_layout_and_clamp(self):
        with patch.object(uart.time, 'monotonic_ns', return_value=1_000_000_000):
            packet = uart.build_targets_packet(4, [(1, 20, -20), (6, -40000, 40000)], 1_000_000_000)
        self.assertEqual(packet, bytes.fromhex("aa550402" + "011400ecff" + "060080ff7f" + "0000" + "55aa"))

    def test_ring_packet_layout_class_and_model_ids(self):
        with patch.object(uart.time, 'monotonic_ns', return_value=1_000_000_000):
            packet = uart.build_ring_packet(
                [(1, 20, -20), (2, -40000, 40000)], [(-60, 70, 2), (0, 0, 3)], 1_000_000_000)
        self.assertEqual(packet, bytes.fromhex(
            "aa5501" "04"
            "01" "1400" "ecff" "00"
            "02" "0080" "ff7f" "00"
            "03" "c4ff" "4600" "02"
            "04" "0000" "0000" "03"
            "0000" "55aa"))

    def test_ring_packet_without_models_has_only_class_zero(self):
        with patch.object(uart.time, 'monotonic_ns', return_value=1_000_000_000):
            packet = uart.build_ring_packet([(1, 0, 0)], [], 1_000_000_000)
        self.assertEqual(packet, bytes.fromhex("aa550101" + "01" + "0000" + "0000" + "00" + "0000" + "55aa"))

    def test_ring_packet_keeps_ring_items_first_when_count_is_capped(self):
        ring = [(index, 0, 0) for index in range(1, 251)]
        models = [(0, 0, 1 + index % 3) for index in range(10)]
        packet = uart.build_ring_packet(ring, models, 1_000_000_000)
        self.assertEqual(packet[3], 255)
        self.assertEqual(len(packet), 8 + 6 * 255)
        self.assertEqual(packet[4 + 249 * 6], 250)
        self.assertEqual(packet[4 + 250 * 6], 251)
        self.assertEqual(packet[4 + 254 * 6 + 5], 1 + 4 % 3)

    def test_ring_packet_rejects_bad_class_and_ids(self):
        with self.assertRaises(ValueError):
            uart.build_ring_packet([], [(0, 0, 0)], 1)
        with self.assertRaises(ValueError):
            uart.build_ring_packet([(256, 0, 0)], [], 1)

    def test_empty_targets_packet_has_zero_count_and_no_items(self):
        with patch.object(uart.time, 'monotonic_ns', return_value=1_000_000_000):
            packet = uart.build_targets_packet(3, [], 1_000_000_000)
        self.assertEqual(packet, bytes.fromhex("aa550300" + "0000" + "55aa"))

    def test_visual_packet_rejects_qr_ring_and_bad_ids(self):
        with self.assertRaises(ValueError):
            uart.build_targets_packet(2, [], 1)
        with self.assertRaises(ValueError):
            uart.build_targets_packet(1, [], 1)
        with self.assertRaises(ValueError):
            uart.build_targets_packet(3, [(256, 0, 0)], 1)

    def test_delay_field_and_saturation(self):
        with patch.object(uart.time, 'monotonic_ns', return_value=1_987_654_321):
            packet = uart.build_ring_packet([], [], 1_234_567_890)
            self.assertEqual(int.from_bytes(packet[-4:-2], 'little'), 753)
        with patch.object(uart.time, 'monotonic_ns', return_value=70_000_000_000):
            packet = uart.build_ring_packet([], [], 0)
            self.assertEqual(int.from_bytes(packet[-4:-2], 'little'), 65535)

    def test_count_is_capped_at_one_byte(self):
        packet = uart.build_ring_packet([(1, 0, 0)] * 300, [], 1_000_000_000)
        self.assertEqual(packet[3], 255)
        self.assertEqual(len(packet), 8 + 6 * 255)

    def test_qr_packet_text_empty_and_long(self):
        self.assertEqual(uart.build_qr_packet("HELLO"), bytes.fromhex("aa55020548454c4c4f55aa"))
        self.assertEqual(uart.build_qr_packet(""), bytes.fromhex("aa5502013055aa"))
        long_packet = uart.build_qr_packet("A" * 300)
        self.assertEqual(long_packet[3], 255)
        self.assertEqual(len(long_packet), 6 + 255)

    def test_parse_raw_request_bytes_and_ignore_others(self):
        buffer = bytearray(b"\x00\x09\x01\xAA\x03")
        self.assertEqual(uart.parse_requests(buffer), [1, 3])
        self.assertEqual(buffer, bytearray())
        self.assertEqual(uart.parse_requests(bytearray(b"\x02"), (1,)), [])

    def test_each_byte_is_one_request_across_fragments(self):
        buffer = bytearray()
        tasks = []
        for byte in b"\x04\x02":
            buffer.append(byte)
            tasks += uart.parse_requests(buffer)
        self.assertEqual(tasks, [4, 2])

    def test_send_retries_once_after_port_failure(self):
        bad = FakePort(fail=uart.serial.SerialException('USB unplugged'))
        good = FakePort()
        packet = uart.build_qr_packet('OK')
        with patch.object(uart.serial, 'Serial', side_effect=[bad, good]):
            self.assertEqual(uart.send_packet(packet), packet)
        self.assertFalse(bad.is_open)
        self.assertEqual(good.packets, [packet])

    def test_send_raises_when_port_missing_and_recovers_later(self):
        with patch.object(uart.serial, 'Serial', side_effect=uart.serial.SerialException('missing')):
            with self.assertRaises(uart.serial.SerialException):
                uart.send_packet(b'x')
        self.assertIsNone(uart._serial)
        with patch.object(uart.serial, 'Serial', return_value=FakePort()):
            self.assertEqual(uart.send_packet(b'ok'), b'ok')

    def test_read_available_returns_only_waiting_bytes(self):
        port = FakePort(incoming=b"\xAA\x55\x01\x55\xAA")
        with patch.object(uart.serial, 'Serial', return_value=port):
            self.assertEqual(uart.read_available(), b"\xAA\x55\x01\x55\xAA")
            self.assertEqual(uart.read_available(), b"")


class SerialWorkerTests(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.incoming = bytearray()
        for patcher in (
            patch.object(uart, 'read_available', side_effect=self._read),
            patch.object(uart, 'send_packet', side_effect=self._send),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _read(self):
        data = bytes(self.incoming)
        self.incoming.clear()
        return data

    def _send(self, packet):
        self.sent.append(packet)
        return packet

    def request(self, task):
        self.incoming.extend(bytes((0xAA, 0x55, task, 0x55, 0xAA)))

    def test_request_switches_task_and_replies_with_first_new_result(self):
        controller = FakeSerialController(FakeSerialPipeline(targets=[(1, 20, 20)]))
        worker = serial_responder.SerialWorker(controller)
        self.request(cfg.STATE_RING)
        worker.step()
        self.assertEqual(controller.calls, [cfg.STATE_RING])
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.sent[0][:10], bytes.fromhex("aa550101011400140000"))
        self.assertEqual(len(self.sent[0]), 14)
        self.assertEqual(self.sent[0][-2:], b"\x55\xaa")

    def test_request_timeout_replies_with_zero_targets(self):
        controller = FakeSerialController(FakeSerialPipeline(advance=False))
        worker = serial_responder.SerialWorker(controller)
        self.request(cfg.STATE_COLOR)
        with patch.object(cfg, 'SERIAL_RESULT_TIMEOUT_S', 0.05):
            worker.step()
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.sent[0][:4], bytes.fromhex("aa550300"))
        self.assertEqual(self.sent[0][-2:], b"\x55\xaa")
        self.assertEqual(len(self.sent[0]), 8)

    def test_state_error_replies_with_empty_result_and_reports_error(self):
        controller = FakeSerialController(None, fail_set=True)
        worker = serial_responder.SerialWorker(controller)
        self.request(cfg.STATE_COLOR)
        worker.step()
        self.assertEqual(self.sent[0][:4], bytes.fromhex("aa550300"))
        self.assertEqual(worker.last_error, "boom")

    def test_qr_request_replies_with_text_or_zero(self):
        worker = serial_responder.SerialWorker(FakeSerialController(FakeSerialPipeline(text="HELLO"), state=cfg.STATE_QR))
        self.request(cfg.STATE_QR)
        worker.step()
        self.assertEqual(self.sent[-1], bytes.fromhex("aa55020548454c4c4f55aa"))
        worker = serial_responder.SerialWorker(FakeSerialController(FakeSerialPipeline(text=""), state=cfg.STATE_QR))
        self.request(cfg.STATE_QR)
        worker.step()
        self.assertEqual(self.sent[-1], bytes.fromhex("aa5502013055aa"))

    def test_continuous_mode_streams_new_results_and_ignores_requests(self):
        pipeline = FakeSerialPipeline(advance=False)
        controller = FakeSerialController(pipeline, state=cfg.STATE_COLOR_YOLO)
        worker = serial_responder.SerialWorker(controller, mode=serial_responder.CONTINUOUS)
        self.request(cfg.STATE_RING)
        worker.step()
        self.assertEqual(self.sent, [])
        pipeline.output.publish([(3, 0, 0)], captured_at_ns=time.monotonic_ns())
        worker.step()
        worker.step()
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(self.sent[0][:4], bytes.fromhex("aa550401"))
        self.assertEqual(controller.calls, [])
        pipeline.output.publish([], captured_at_ns=time.monotonic_ns())
        worker.step()
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(self.sent[1][:4], bytes.fromhex("aa550400"))

    def test_ring_reply_carries_digit_model_results_with_class(self):
        pipeline = FakeSerialPipeline(targets=[(1, 20, 20)])
        ring_result = pipeline.serial_result
        pipeline.serial_result = lambda: {**ring_result(), "models": [(-40, 50, 2)]}
        controller = FakeSerialController(pipeline)
        worker = serial_responder.SerialWorker(controller)
        self.request(cfg.STATE_RING)
        worker.step()
        self.assertEqual(self.sent[0][:4], bytes.fromhex("aa550102"))
        self.assertEqual(self.sent[0][4:10], bytes.fromhex("01" "1400" "1400" "00"))
        self.assertEqual(self.sent[0][10:16], bytes.fromhex("02" "d8ff" "3200" "02"))

    def test_bytes_received_outside_request_mode_are_discarded(self):
        controller = FakeSerialController(FakeSerialPipeline(advance=False))
        worker = serial_responder.SerialWorker(controller)
        self.incoming.extend(b"\x01")
        worker.set_mode(serial_responder.CONTINUOUS)
        worker.step()
        worker.set_mode(serial_responder.REQUEST)
        worker.step()
        self.assertEqual(controller.calls, [])
        self.assertEqual(self.sent, [])

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            serial_responder.SerialWorker(FakeSerialController(), mode="bogus")


class WebTests(unittest.TestCase):
    def setUp(self):
        self.jpeg = encode_jpeg(np.zeros((40, 50, 3), np.uint8), 80)
        self.controller = StateController()
        self.client = create_app(self.controller).test_client()
        self.pipeline = SimpleNamespace(state_name='fake', start=lambda: None, stop=lambda: None,
            status=lambda: {'name': 'fake'}, main_jpeg=lambda: self.jpeg, raw_jpeg=lambda: self.jpeg,
            contour_jpeg=lambda: self.jpeg, yolo_jpeg=lambda: self.jpeg, display_jpeg=lambda: self.jpeg,
            result_json=lambda: {'found': False, 'text': ''})

    def stream(self, client, path):
        response = client.get(path, buffered=False)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'--frame\r\nContent-Type: image/jpeg', next(iter(response.response)))
        response.close()

    def test_inactive_and_start_failure(self):
        self.assertEqual(self.client.get('/health').status_code, 200)
        self.assertEqual(self.client.get('/snapshot').status_code, 503)
        for path in ['/ring/video_feed', '/ring/contour_feed', '/ring/yolo_feed', '/qr/video_feed', '/color/video_feed']:
            r = self.client.get(path)
            self.assertEqual(r.status_code, 409)
            self.assertEqual(r.json['error'], 'inactive_state')
        self.pipeline.start = lambda: (_ for _ in ()).throw(RuntimeError('startup failed'))
        with patch.object(self.controller, '_create_pipeline', return_value=self.pipeline):
            with self.assertRaises(StateError):
                self.controller.set_state(cfg.STATE_RING)
        self.assertIn('startup failed', self.client.get('/health').json['error'])

    def test_state_routes_and_templates(self):
        with patch.object(self.controller, '_create_pipeline', return_value=self.pipeline):
            for state, paths in [(cfg.STATE_RING, ['/ring/video_feed', '/ring/contour_feed', '/ring/yolo_feed']),
                                  (cfg.STATE_QR, ['/qr/video_feed']), (cfg.STATE_COLOR, ['/color/video_feed'])]:
                self.controller.set_state(state)
                self.assertEqual(self.client.get('/').status_code, 200)
                self.assertTrue(self.client.get('/health').json['active'])
                self.assertEqual(self.client.get('/snapshot').data, self.jpeg)
                self.stream(self.client, '/video_feed')
                for path in paths:
                    self.stream(self.client, path)
            self.controller.set_state(cfg.STATE_QR)
            self.assertEqual(self.client.get('/qr/snapshot').data, self.jpeg)
            self.assertEqual(self.client.get('/qr/result').json['text'], '')
            self.controller.set_state(cfg.STATE_COLOR)
            self.assertEqual(self.client.get('/color/snapshot').data, self.jpeg)

    def test_calibration_ui_and_metrics(self):
        stream = SimpleNamespace(get_jpeg=lambda: self.jpeg, get_metrics=lambda: {'ok': True})
        client = calibration.make_app(stream).test_client()
        self.assertEqual(client.get('/').status_code, 200)
        self.assertEqual(client.get('/status').json, {'ok': True})
        self.assertEqual(client.get('/snapshot').data, self.jpeg)
        self.stream(client, '/video_feed')


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.frame = np.full((80, 100, 3), 80, np.uint8)
        self.raw = encode_jpeg(self.frame, 80)
        self.fake_cam = SimpleNamespace(latest_bgr=self.frame, last_error='', opened=True,
            dev='/dev/fake', holder=[], negotiated_fps=30.0, reconnects=0, read_fail=0,
            get_snapshot=lambda: (1, self.frame.copy(), self.raw))
        self.patches = [patch.dict(capture.CFG, {'dir': self.temp.name}),
                        patch.object(capture, 'SESSION', None), patch.object(capture, 'cam', self.fake_cam),
                        patch.object(capture, 'session_meta_extra', return_value={}),
                        patch.dict(capture.BURST, {'on': False, 'done': 0}),
                        patch.dict(capture.PREVIEW, {'jpeg': self.raw})]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)
        self.client = capture.app.test_client()

    def test_capture_all_formats_and_raw_exact_bytes(self):
        with patch.object(capture.shutil, 'disk_usage', return_value=SimpleNamespace(free=10**9)):
            for fmt in ['raw', 'q95', 'png']:
                with self.subTest(format=fmt), patch.dict(capture.CFG, {'save_format': fmt}):
                    session, error = capture.new_session('format-' + fmt)
                    self.assertIsNone(error)
                    result = capture.do_capture()
                    self.assertTrue(result['ok'])
                    saved = (Path(session.dir) / result['file']).read_bytes()
                    if fmt == 'raw':
                        self.assertEqual(saved, self.raw)
                    elif fmt == 'png':
                        self.assertTrue(saved.startswith(b'\x89PNG'))
                    else:
                        self.assertTrue(saved.startswith(b'\xff\xd8'))
                    decoded = cv2.imdecode(np.frombuffer(saved, np.uint8), cv2.IMREAD_COLOR)
                    self.assertEqual(decoded.shape, self.frame.shape)
                    self.assertEqual(self.client.get('/snapshot').status_code, 200)

    def test_sessions_burst_download_and_routes(self):
        self.assertEqual(self.client.get('/').status_code, 200)
        self.assertEqual(self.client.get('/state').status_code, 200)
        self.assertTrue(self.client.post('/session', json={'name': 'dataset'}).json['ok'])
        self.assertEqual(self.client.post('/session', json={'name': 'dataset'}).status_code, 409)
        self.assertEqual(self.client.post('/session', json={'name': '../bad'}).status_code, 409)
        with patch.object(capture.shutil, 'disk_usage', return_value=SimpleNamespace(free=10**9)):
            self.assertTrue(self.client.post('/capture').json['ok'])
        r = self.client.post('/burst', json={'on': True, 'interval': 0.01})
        self.assertEqual(r.json, {'burst_on': True, 'burst_interval': 0.05})
        self.assertFalse(self.client.post('/burst', json={'on': False}).json['burst_on'])
        real_temp = tempfile.NamedTemporaryFile
        with patch.object(capture.tempfile, 'NamedTemporaryFile', side_effect=lambda **kw: real_temp(**dict(kw, dir=self.temp.name))):
            response = self.client.get('/download?session=dataset')
            self.assertEqual(response.status_code, 200)
            with zipfile.ZipFile(io.BytesIO(response.data)) as archive:
                self.assertIn('meta.json', archive.namelist())
                self.assertIn('images/000001.jpg', archive.namelist())
            response.close()
        self.assertEqual(self.client.get('/download?session=../bad').status_code, 400)
        self.assertEqual(self.client.get('/download?session=missing').status_code, 404)
        response = self.client.get('/preview_feed', buffered=False)
        self.assertIn(self.raw, next(iter(response.response)))
        response.close()

    def test_raw_fallback_and_no_frame(self):
        self.fake_cam.get_snapshot = lambda: (1, self.frame, None)
        capture.new_session('fallback')
        with patch.object(capture.shutil, 'disk_usage', return_value=SimpleNamespace(free=10**9)):
            self.assertEqual(capture.do_capture()['format'], 'q95-fallback')
        self.fake_cam.get_snapshot = lambda: (0, None, None)
        self.fake_cam.latest_bgr = None
        self.assertEqual(self.client.get('/snapshot').status_code, 503)
        self.assertFalse(capture.do_capture()['ok'])

    def test_burst_limit(self):
        with patch.dict(capture.CFG, {'burst_max': 1}), patch.dict(capture.BURST, {'on': True, 'done': 0}), patch.object(capture, 'do_capture', return_value={'ok': True}) as save, patch.object(capture.time, 'sleep', side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                capture.burst_loop()
            save.assert_called_once_with('burst')
            self.assertFalse(capture.BURST['on'])
            self.assertEqual(capture.BURST['done'], 1)


class FrameTimestampViewTests(unittest.TestCase):
    def test_every_pipeline_callback_accepts_frame_timestamp(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        ring = ring_pipeline.RingPipeline()
        ring.yolo_model = SimpleNamespace(class_names=("1", "2", "3"), process=lambda f: (f, [], 0.0))
        qr = qr_pipeline.QRPipeline()
        color = color_pipeline.ColorPipeline()
        color_yolo = color_yolo_pipeline.ColorYoloPipeline()
        color_yolo.model = SimpleNamespace(infer=lambda f: [], upscale=2)
        callbacks = [ring._render_contour, ring._render_yolo, qr._render_display,
                     color._render, color_yolo._render]
        for callback in callbacks:
            with self.subTest(callback=callback.__qualname__):
                def render(image, captured_at_ns):
                    self.assertEqual(captured_at_ns, 123_456_789)
                    result = callback(image, captured_at_ns)
                    worker.running = False
                    return result

                fake_camera = SimpleNamespace(get_frame=lambda: (7, frame, 123_456_789), capture_fps=30.0)
                worker = LatestFrameView('timestamp-test', fake_camera, render, 20, 80)
                with patch.object(worker, '_bind_cpu'), patch('view.time.sleep'):
                    worker.run()
                self.assertEqual(worker.error, '')
                self.assertEqual(worker._last_frame_id, 7)
                self.assertTrue(worker.get_jpeg().startswith(b'\xff\xd8'))


class CameraAndCalibrationTests(unittest.TestCase):
    def run_one_frame(self, session, frame):
        session.running = True
        session._demand_until = float('inf')  # a consumer wants decoded frames
        def grab():
            session.running = False
            return True
        session.cap = SimpleNamespace(isOpened=lambda: True, grab=grab, retrieve=lambda: (True, frame.copy()))
        session._read_loop()
        return session.get_frame()[1]

    def test_idle_camera_only_grabs_without_decoding(self):
        session = camera.CameraSession('test', 'test', '/dev/test', {'width': 320, 'height': 240, 'capture_fps': 30})
        grabs, retrieves = [], []
        def grab():
            grabs.append(True)
            session.running = len(grabs) < 3
            return True
        def retrieve():
            retrieves.append(True)
            return True, np.zeros((240, 320, 3), np.uint8)
        session.running = True
        session.cap = SimpleNamespace(isOpened=lambda: True, grab=grab, retrieve=retrieve)
        session._read_loop()
        self.assertEqual(len(grabs), 3)
        self.assertEqual(retrieves, [])
        self.assertFalse(session.status()['decoding'])
        self.assertEqual(session.get_frame(), (-1, None, 0))

    def test_shared_camera_is_one_session_per_device(self):
        first = camera.shared_camera(device='/dev/shared-test', name='a', purpose='a',
                                     settings={'width': 320, 'height': 240, 'capture_fps': 30})
        second = camera.shared_camera(device='/dev/shared-test', name='b', purpose='b',
                                      settings={'width': 640, 'height': 480, 'capture_fps': 15})
        self.assertIs(first, second)
        self.assertEqual(first.width, 320)
        self.assertEqual(first.name, 'a')
        camera._shared_cameras.pop('/dev/shared-test', None)

    def test_each_pipeline_requests_its_configured_device(self):
        import ring_pipeline, color_pipeline, color_yolo_pipeline, qr_pipeline
        import system_config as sc
        import runtime_config as rc
        cases = [
            (ring_pipeline, ring_pipeline.RingPipeline, sc.RING_CAMERA_DEVICE, 'ring_camera'),
            (color_pipeline, color_pipeline.ColorPipeline, sc.RING_CAMERA_DEVICE, 'color_camera'),
            (color_yolo_pipeline, color_yolo_pipeline.ColorYoloPipeline, sc.RING_CAMERA_DEVICE, 'color_yolo_camera'),
            (qr_pipeline, qr_pipeline.QRPipeline, sc.QR_CAMERA_DEVICE, 'qr_camera'),
        ]
        for module, pipeline_class, device, name in cases:
            with self.subTest(pipeline=pipeline_class.__name__), patch.object(module, 'shared_camera') as shared:
                pipeline_class()
            shared.assert_called_once()
            kwargs = shared.call_args.kwargs
            self.assertEqual(kwargs['device'], device)
            self.assertEqual(kwargs['name'], name)
            self.assertIsInstance(kwargs['settings'], dict)

    def test_get_yolo_loads_each_model_once(self):
        import yolo
        yolo._model_cache.clear()
        loads = []
        class FakeYolo:
            def __init__(self, path, class_names=None, input_size=None):
                loads.append(path)
        with patch.object(yolo, 'Yolo', FakeYolo):
            first = yolo.get_yolo('/m/ring.fp16.rknn')
            second = yolo.get_yolo('/m/ring.fp16.rknn')
            other = yolo.get_yolo('/m/color.fp16.rknn', ('A',), input_size=128)
        self.assertIs(first, second)
        self.assertIsNot(first, other)
        self.assertEqual(loads, ['/m/ring.fp16.rknn', '/m/color.fp16.rknn'])
        yolo._model_cache.clear()

    def test_camera_publishes_capture_timestamp_with_frame(self):
        session = camera.CameraSession('test', 'test', '/dev/test', {'width': 320, 'height': 240, 'capture_fps': 30})
        frame = np.zeros((240, 320, 3), np.uint8)
        self.assertEqual(session.get_frame(), (-1, None, 0))
        with patch.object(camera.time, 'monotonic_ns', return_value=123_456_789):
            self.run_one_frame(session, frame)
        frame_id, published, captured_at_ns = session.get_frame()
        self.assertEqual(frame_id, 1)
        self.assertEqual(published.shape, frame.shape)
        self.assertEqual(captured_at_ns, 123_456_789)
        published[:] = 255
        self.assertFalse(np.any(session.get_frame()[1]))
        with patch.object(camera.time, 'monotonic_ns', return_value=987_654_321):
            self.run_one_frame(session, np.ones_like(frame))
        second_id, second_frame, second_timestamp = session.get_frame()
        self.assertEqual(second_id, 2)
        self.assertTrue(np.all(second_frame == 1))
        self.assertEqual(second_timestamp, 987_654_321)
        session.stop()
        self.assertEqual(session.get_frame(), (-1, None, 0))

    def test_camera_does_not_force_dimensions(self):
        session = camera.CameraSession('test', 'test', '/dev/test', {'width': 320, 'height': 240, 'capture_fps': 30})
        frame = np.zeros((251, 377, 3), np.uint8)
        with patch.object(cv2, 'resize', side_effect=AssertionError('unrequested resize')):
            result = self.run_one_frame(session, frame)
        self.assertEqual(result.shape, frame.shape)
        self.assertEqual(session.status()['output_resolution'], [377, 251])

    def test_camera_reconnect_after_failed_reads(self):
        session = camera.CameraSession('test', 'test', '/dev/test',
                                       {'width': 320, 'height': 240, 'capture_fps': 30})
        released = []
        session._demand_until = float('inf')
        session.cap = SimpleNamespace(isOpened=lambda: True, grab=lambda: False,
                                      release=lambda: released.append(True))
        session.running = True
        def reopen():
            session.running = False
        with patch.object(session, '_open_or_raise', side_effect=reopen) as open_camera, patch.object(camera.time, 'sleep'):
            session._read_loop()
        self.assertEqual(session.reconnects, 1)
        self.assertEqual(released, [True])
        open_camera.assert_called_once()

    def test_qr_decode_and_display_without_physical_camera(self):
        text = 'cam_demo_refactor_QR'
        code = cv2.QRCodeEncoder_create().encode(text)
        code = cv2.copyMakeBorder(code, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
        code = cv2.resize(code, (240, 240), interpolation=cv2.INTER_NEAREST)
        frame = cv2.cvtColor(code, cv2.COLOR_GRAY2BGR)
        result = qr_pipeline.QRResult()
        fake_camera = SimpleNamespace(get_frame=lambda: (1, frame, 123))
        worker = qr_pipeline.QRDecodeWorker(fake_camera, result, cfg.QR_RUNTIME['decode_fps'])
        def one_frame():
            worker.running = False
            return 1, frame, 123
        fake_camera.get_frame = one_frame
        with patch.object(worker, '_bind_cpu'), patch.object(qr_pipeline.time, 'sleep'):
            worker.run()
        snapshot = result.snapshot()
        self.assertTrue(snapshot['found'])
        self.assertEqual(snapshot['text'], text)
        pipeline = qr_pipeline.QRPipeline()
        pipeline.result = result
        canvas, extra, _ = pipeline._render_display(frame, 123)
        self.assertEqual(canvas.shape, frame.shape)
        self.assertEqual(extra['text'], text)
        self.assertEqual(pipeline.result_json()['text'], text)

    def test_explicit_capture_output_conversion(self):
        session = camera.CameraSession('test', 'test', '/dev/test', {'width': 320, 'height': 240, 'capture_width': 640, 'capture_height': 480, 'capture_fps': 30})
        result = self.run_one_frame(session, np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(result.shape, (240, 320, 3))

    def test_undistortion_retained(self):
        session = camera.CameraSession('test', 'test', '/dev/test', {'width': 320, 'height': 240, 'capture_fps': 30}, calibration={
            'image_size': (320, 240), 'camera_matrix': [[200, 0, 160], [0, 200, 120], [0, 0, 1]],
            'dist_coeffs': [0, 0, 0, 0, 0], 'move_xy': (0, 0)})
        result = self.run_one_frame(session, np.zeros((240, 320, 3), np.uint8))
        self.assertEqual(result.shape, (240, 320, 3))
        self.assertIsNotNone(session.undistort_maps)

    def test_calibration_selftest_and_custom_scale(self):
        calibration.run_self_test()
        corners = np.array([[0, 0], [240, 0], [240, 240], [0, 240]], np.float32)
        self.assertEqual(calibration.measure_corners(corners, 120)['mm_per_pixel'], 0.5)
        self.assertEqual(calibration.measure_corners(corners, 60)['mm_per_pixel'], 0.25)
        frame = np.zeros((480, 640, 3), np.uint8)
        cv2.rectangle(frame, (200, 120), (440, 360), (255, 255, 255), -1)
        a = calibration.detect_rectangle(frame, 120)[0]['measurement']
        b = calibration.detect_rectangle(frame, 60)[0]['measurement']
        self.assertEqual(a['mm_per_pixel'], 2 * b['mm_per_pixel'])


class QtWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.qt_app = QApplication.instance() or QApplication([])

    def make_window(self, pipeline, state=cfg.STATE_RING, active=True, error=""):
        from qt_window import QtVisionWindow
        controller = SimpleNamespace(
            status=lambda: {
                'state_code': state,
                'active': active,
                'error': error,
                'pipeline': pipeline.status() if pipeline else {},
            },
            get_pipeline=lambda: pipeline,
            set_state=lambda value: None,
            stop=lambda: None,
        )
        return QtVisionWindow(controller, mode="debug")

    def test_state_button_labels_and_ring_frame_mapping(self):
        jpeg = encode_jpeg(np.zeros((20, 30, 3), np.uint8), 80)
        pipeline = SimpleNamespace(
            contour_jpeg=lambda: jpeg,
            display_jpeg=lambda: jpeg,
            main_jpeg=lambda: jpeg,
            status=lambda: {'camera': {'output_resolution': [30, 20], 'reconnects': 0}},
        )
        window = self.make_window(pipeline)
        self.addCleanup(window.close)
        self.assertEqual(len(window._buttons), 6)
        window.show_fullscreen()
        self.assertTrue(window.isFullScreen())
        self.assertEqual(window._pipeline_jpeg(cfg.STATE_RING, pipeline), jpeg)
        self.assertEqual(window._pipeline_jpeg(cfg.STATE_QR, pipeline), jpeg)
        self.assertEqual(window._pipeline_jpeg(cfg.STATE_COLOR, pipeline), jpeg)
        self.assertEqual(window._pipeline_jpeg(cfg.STATE_COLOR_YOLO, pipeline), jpeg)

    def test_failed_switch_keeps_window_alive(self):
        from qt_window import QtVisionWindow
        calls = []
        controller = SimpleNamespace(
            status=lambda: {'state_code': cfg.STATE_RING, 'active': False, 'error': 'camera failed', 'pipeline': {}},
            get_pipeline=lambda: None,
            set_state=lambda value: (_ for _ in ()).throw(RuntimeError('switch failed')),
            stop=lambda: None,
        )
        window = QtVisionWindow(controller, mode="debug")
        self.addCleanup(window.close)
        window.select_state(cfg.STATE_QR)
        self.assertIn('切换失败', window.error_label.text())
        self.assertFalse(any(button.isChecked() for button in window._buttons.values()))

class FakeStateController:
    """One pipeline at a time; a fresh QR pipeline starts with an empty result."""

    def __init__(self, state=cfg.STATE_QR):
        self.state = state
        self.calls = []
        self.qr_text = ""
        self.fail_set_state = False
        self.jpeg = encode_jpeg(np.zeros((20, 30, 3), np.uint8), 80)
        self.pipeline = self._make_pipeline()

    def _make_pipeline(self):
        self.qr_text = ""
        jpeg = self.jpeg
        return SimpleNamespace(
            result_json=lambda: {"text": self.qr_text},
            display_jpeg=lambda: jpeg,
            main_jpeg=lambda: jpeg,
            contour_jpeg=lambda: jpeg,
            yolo_jpeg=lambda: jpeg,
            status=lambda: {"camera": {"output_resolution": [30, 20], "reconnects": 0}},
        )

    def status(self):
        return {
            "state_code": self.state,
            "active": self.pipeline is not None,
            "error": "",
            "pipeline": self.pipeline.status() if self.pipeline else {},
        }

    def get_pipeline(self):
        return self.pipeline

    def set_state(self, state):
        self.calls.append(("set_state", state))
        if self.pipeline is not None and self.state == state:
            return
        self.pipeline = None
        self.state = state
        if self.fail_set_state:
            raise RuntimeError("switch failed")
        self.pipeline = self._make_pipeline()

    def stop(self):
        self.calls.append(("stop",))
        self.pipeline = None


class ScanModeWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.qt_app = QApplication.instance() or QApplication([])

    def make_window(self, mode="scan", state=cfg.STATE_QR):
        from qt_window import QtVisionWindow
        controller = FakeStateController(state)
        window = QtVisionWindow(controller, mode=mode, serial_worker=FakeSerialWorker())
        self.addCleanup(window.close)
        window.resize(800, 480)
        window.show()
        return window, controller

    def press(self, target, pos):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest
        QTest.mousePress(target, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(*pos))

    def release(self, target, pos):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest
        QTest.mouseRelease(target, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(*pos))

    def move(self, target, pos):
        from PySide6.QtCore import QEvent, QPoint, QPointF
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtWidgets import QApplication
        event = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(*pos),
            QPointF(target.mapToGlobal(QPoint(*pos))),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(target, event)

    def test_starts_in_scan_mode_with_white_page_and_hidden_controls(self):
        window, _ = self.make_window()
        self.assertIs(window._stack.currentWidget(), window._scan_page)
        self.assertFalse(window._debug_page.isVisible())
        image = window._scan_page.grab().toImage()
        self.assertEqual(image.pixelColor(2, 2).name(), "#ffffff")
        self.assertEqual(image.pixelColor(400, 240).name(), "#ffffff")

    def test_scan_text_keeps_last_valid_result_and_replaces_with_new_one(self):
        window, _ = self.make_window()
        window.refresh()
        self.assertEqual(window._scan_page.text(), "")
        window._serial_worker.last_scan_text = "123456"
        window.refresh()
        self.assertEqual(window._scan_page.text(), "123456")
        window.refresh()
        self.assertEqual(window._scan_page.text(), "123456")
        window._serial_worker.last_scan_text = "HELLO-世界"
        window.refresh()
        self.assertEqual(window._scan_page.text(), "HELLO-世界")

    def test_scan_mode_enables_scan_display_and_answers_all_requests(self):
        window, _ = self.make_window()
        self.assertEqual(window._serial_worker.modes[-1], "request")
        self.assertTrue(window._serial_worker.scan_display[-1])

    def test_overflowing_scan_text_is_truncated_inside_800_by_480_page(self):
        from PySide6.QtCore import QRect
        from PySide6.QtGui import QFontMetrics
        from qt_window import SCAN_TEXT_FLAGS
        window, _ = self.make_window()
        window._scan_page.set_text("ABCDEFGHIJ" * 400)
        rect = QRect(16, 16, 800 - 32, 480 - 32)
        font, text = window._scan_page._fit_text(rect)
        self.assertGreaterEqual(font.pixelSize(), 24)
        bounds = QFontMetrics(font).boundingRect(rect, SCAN_TEXT_FLAGS, text)
        self.assertTrue(bounds.width() <= rect.width() and bounds.height() <= rect.height())
        self.assertTrue(text.endswith("…"))

    def test_fitting_scan_text_is_shrunk_not_truncated(self):
        from PySide6.QtCore import QRect
        from PySide6.QtGui import QFontMetrics
        from qt_window import SCAN_TEXT_FLAGS
        window, _ = self.make_window()
        text_in = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" * 3
        window._scan_page.set_text(text_in)
        rect = QRect(16, 16, 800 - 32, 480 - 32)
        font, text = window._scan_page._fit_text(rect)
        self.assertEqual(text, text_in)
        self.assertGreaterEqual(font.pixelSize(), 24)
        self.assertLess(font.pixelSize(), 320)
        bounds = QFontMetrics(font).boundingRect(rect, SCAN_TEXT_FLAGS, text)
        self.assertTrue(bounds.width() <= rect.width() and bounds.height() <= rect.height())

    def test_enter_debug_clears_scan_text_and_selects_default_state(self):
        window, controller = self.make_window()
        window._serial_worker.last_scan_text = "123456"
        window.refresh()
        window.enter_debug()
        self.assertIs(window._stack.currentWidget(), window._debug_page)
        self.assertEqual(window._scan_page.text(), "")
        self.assertEqual(window._serial_worker.last_scan_text, "")
        self.assertIn(("set_state", cfg.DEBUG_DEFAULT_STATE), controller.calls)
        self.assertTrue(window._buttons[cfg.DEBUG_DEFAULT_STATE].isChecked())
        self.assertEqual(len(window._buttons), 6)

    def test_enter_debug_failure_stays_in_debug_with_error(self):
        window, controller = self.make_window()
        controller.fail_set_state = True
        window.enter_debug()
        self.assertIs(window._stack.currentWidget(), window._debug_page)
        self.assertIn("切换失败", window.error_label.text())

    def test_enter_scan_stops_debug_pipeline_and_goes_idle(self):
        window, controller = self.make_window(mode="debug", state=cfg.STATE_QR)
        window.enter_scan()
        self.assertEqual(controller.calls, [("stop",)])
        self.assertIsNone(controller.pipeline)
        self.assertIs(window._stack.currentWidget(), window._scan_page)
        self.assertEqual(window._scan_page.text(), "")
        self.assertEqual(window._serial_worker.modes[-1], "request")
        self.assertTrue(window._serial_worker.scan_display[-1])

    def test_debug_buttons_still_switch_states(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest
        window, controller = self.make_window(mode="debug", state=cfg.STATE_RING)
        QTest.mouseClick(window._buttons[cfg.STATE_COLOR], Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(10, 10))
        self.assertIn(("set_state", cfg.STATE_COLOR), controller.calls)
        self.assertTrue(window._buttons[cfg.STATE_COLOR].isChecked())

    def test_digit_button_shows_yolo_view_on_the_same_ring_pipeline(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest
        window, controller = self.make_window(mode="debug", state=cfg.STATE_RING)
        controller.pipeline.yolo_jpeg = lambda: b"digit-view"
        pipeline_before = controller.pipeline
        self.assertEqual(window._buttons["digit"].text(), "数字 YOLO")
        QTest.mouseClick(window._buttons["digit"], Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(10, 10))
        self.assertEqual(window._ring_view, "digit")
        self.assertTrue(window._buttons["digit"].isChecked())
        self.assertFalse(window._buttons[cfg.STATE_RING].isChecked())
        self.assertIs(controller.pipeline, pipeline_before)
        self.assertEqual(window._pipeline_jpeg(cfg.STATE_RING, controller.pipeline), b"digit-view")

    def test_ring_button_returns_to_contour_view(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest
        window, controller = self.make_window(mode="debug", state=cfg.STATE_RING)
        controller.pipeline.yolo_jpeg = lambda: b"digit-view"
        QTest.mouseClick(window._buttons["digit"], Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(10, 10))
        QTest.mouseClick(window._buttons[cfg.STATE_RING], Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(10, 10))
        self.assertEqual(window._ring_view, "contour")
        self.assertTrue(window._buttons[cfg.STATE_RING].isChecked())
        self.assertFalse(window._buttons["digit"].isChecked())
        self.assertNotEqual(window._pipeline_jpeg(cfg.STATE_RING, controller.pipeline), b"digit-view")

    def test_digit_button_from_other_state_starts_ring_pipeline(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest
        window, controller = self.make_window(mode="debug", state=cfg.STATE_COLOR)
        QTest.mouseClick(window._buttons["digit"], Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(10, 10))
        self.assertIn(("set_state", cfg.STATE_RING), controller.calls)
        self.assertEqual(window._ring_view, "digit")

    def test_short_press_does_not_toggle_mode(self):
        from PySide6.QtTest import QTest
        window, controller = self.make_window()
        self.press(window, (400, 240))
        QTest.qWait(500)
        self.release(window, (400, 240))
        QTest.qWait(1200)
        self.assertIs(window._stack.currentWidget(), window._scan_page)
        self.assertEqual(controller.calls, [])

    def test_long_press_enters_debug_once_and_release_does_not_toggle_again(self):
        from PySide6.QtTest import QTest
        window, controller = self.make_window()
        self.press(window, (400, 240))
        QTest.qWait(1700)
        self.assertIs(window._stack.currentWidget(), window._debug_page)
        self.release(window, (400, 240))
        QTest.qWait(200)
        self.assertIs(window._stack.currentWidget(), window._debug_page)
        self.assertEqual(controller.calls, [("set_state", cfg.DEBUG_DEFAULT_STATE)])

    def test_long_press_on_debug_button_returns_to_scan_without_selecting_button(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest
        window, controller = self.make_window(mode="debug", state=cfg.STATE_RING)
        button = window._buttons[cfg.STATE_COLOR]
        QTest.mousePress(button, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(10, 10))
        QTest.qWait(1700)
        self.assertIs(window._stack.currentWidget(), window._scan_page)
        QTest.mouseRelease(button, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(10, 10))
        QTest.qWait(100)
        self.assertEqual(controller.calls, [("stop",)])
        self.assertFalse(button.isDown())
        self.assertFalse(button.isChecked())

    def test_tap_after_long_press_still_selects_debug_button(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtTest import QTest
        window, controller = self.make_window()
        self.press(window, (400, 240))
        QTest.qWait(1700)
        self.release(window, (400, 240))
        QTest.qWait(50)
        self.assertIs(window._stack.currentWidget(), window._debug_page)
        QTest.mouseClick(window._buttons[cfg.STATE_COLOR], Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(10, 10))
        self.assertIn(("set_state", cfg.STATE_COLOR), controller.calls)

    def test_long_press_again_in_debug_returns_to_scan(self):
        from PySide6.QtTest import QTest
        window, controller = self.make_window()
        self.press(window, (400, 240))
        QTest.qWait(1700)
        self.release(window, (400, 240))
        self.press(window, (400, 240))
        QTest.qWait(1700)
        self.release(window, (400, 240))
        self.assertIs(window._stack.currentWidget(), window._scan_page)
        self.assertEqual(controller.calls[-1:], [("stop",)])

    def test_new_press_after_lost_release_can_still_long_press(self):
        from PySide6.QtTest import QTest
        window, _ = self.make_window()
        self.press(window, (400, 240))
        QTest.qWait(1700)
        self.assertIs(window._stack.currentWidget(), window._debug_page)
        self.press(window, (400, 240))
        QTest.qWait(1700)
        self.assertIs(window._stack.currentWidget(), window._scan_page)
        self.release(window, (400, 240))

    def test_moving_beyond_tolerance_cancels_long_press(self):
        from PySide6.QtTest import QTest
        window, controller = self.make_window()
        self.press(window, (100, 100))
        self.move(window, (200, 100))
        QTest.qWait(1700)
        self.release(window, (200, 100))
        self.assertIs(window._stack.currentWidget(), window._scan_page)
        self.assertEqual(controller.calls, [])


class FakeSerialWorker:
    def __init__(self):
        self.modes = []
        self.scan_display = []
        self.last_error = ""
        self.last_scan_text = ""

    @property
    def screen_text(self):
        return self.last_scan_text

    def set_mode(self, mode, request_tasks=None, scan_display=False):
        self.modes.append(mode)
        self.scan_display.append(scan_display)

    def clear_scan_text(self):
        self.last_scan_text = ""


class SerialToggleWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        cls.qt_app = QApplication.instance() or QApplication([])

    def make_window(self, mode="scan"):
        from qt_window import QtVisionWindow
        worker = FakeSerialWorker()
        window = QtVisionWindow(FakeStateController(cfg.STATE_QR), mode=mode, serial_worker=worker)
        self.addCleanup(window.close)
        window.resize(800, 480)
        window.show()
        return window, worker

    def test_toggle_is_hidden_in_scan_and_off_in_debug_by_default(self):
        window, worker = self.make_window()
        self.assertEqual(worker.modes[-1], serial_responder.REQUEST)
        self.assertFalse(window.serial_toggle.isVisible())
        window.enter_debug()
        self.assertFalse(window.serial_toggle.isChecked())
        self.assertEqual(worker.modes[-1], serial_responder.CONTINUOUS)

    def test_clicking_toggle_switches_between_request_and_continuous(self):
        from PySide6.QtTest import QTest
        window, worker = self.make_window()
        window.enter_debug()
        QTest.mouseClick(window.serial_toggle, Qt.MouseButton.LeftButton)
        self.assertTrue(window.serial_toggle.isChecked())
        self.assertEqual(worker.modes[-1], serial_responder.REQUEST)
        QTest.mouseClick(window.serial_toggle, Qt.MouseButton.LeftButton)
        self.assertEqual(worker.modes[-1], serial_responder.CONTINUOUS)

    def test_scan_forces_request_and_debug_reapplies_toggle(self):
        window, worker = self.make_window()
        window.enter_debug()
        window.serial_toggle.setChecked(True)
        self.assertEqual(worker.modes[-1], serial_responder.REQUEST)
        window.enter_scan()
        self.assertEqual(worker.modes[-1], serial_responder.REQUEST)
        window.serial_toggle.setChecked(False)
        window.enter_debug()
        self.assertEqual(worker.modes[-1], serial_responder.CONTINUOUS)


class StateControllerStartTests(unittest.TestCase):
    def factory(self, created):
        def make_pipeline(state):
            pipeline = SimpleNamespace(
                state_name="state-%02x" % state,
                started=False,
                stopped=False,
                start=lambda: setattr(pipeline, "started", True),
                stop=lambda: setattr(pipeline, "stopped", True),
                status=lambda: {"state": state},
            )
            created.append(pipeline)
            return pipeline
        return make_pipeline

    def test_default_start_keeps_default_state(self):
        controller = StateController()
        created = []
        with patch.object(controller, "_create_pipeline", side_effect=self.factory(created)):
            controller.start()
        self.assertEqual(controller.get_state(), cfg.DEFAULT_STATE)
        self.assertEqual(len(created), 1)
        controller.stop()

    def test_start_with_qr_creates_only_qr_pipeline(self):
        controller = StateController()
        created = []
        with patch.object(controller, "_create_pipeline", side_effect=self.factory(created)):
            controller.start(initial_state=cfg.STATE_QR)
        self.assertEqual(controller.get_state(), cfg.STATE_QR)
        self.assertEqual(len(created), 1)
        self.assertTrue(created[0].started)
        self.assertIs(controller.get_pipeline(), created[0])
        controller.stop()

    def test_restart_same_state_after_stop_creates_new_pipeline(self):
        controller = StateController()
        created = []
        with patch.object(controller, "_create_pipeline", side_effect=self.factory(created)):
            controller.set_state(cfg.STATE_QR)
            controller.stop()
            controller.set_state(cfg.STATE_QR)
        self.assertEqual(len(created), 2)
        self.assertTrue(created[0].stopped)
        self.assertTrue(created[1].started)
        self.assertIs(controller.get_pipeline(), created[1])
        controller.stop()


class StateControllerSelectionTests(unittest.TestCase):
    def test_all_four_states_are_exclusive(self):
        controller = StateController()
        created = []

        def make_pipeline(state):
            pipeline = SimpleNamespace(
                state_name="state-%02x" % state,
                started=False,
                stopped=False,
                start=lambda: setattr(pipeline, "started", True),
                stop=lambda: setattr(pipeline, "stopped", True),
                status=lambda: {"state": state},
            )
            created.append(pipeline)
            return pipeline

        with patch.object(controller, "_create_pipeline", side_effect=make_pipeline):
            for state in (cfg.STATE_RING, cfg.STATE_QR, cfg.STATE_COLOR, cfg.STATE_COLOR_YOLO, cfg.STATE_BLACK_CYLINDER):
                controller.set_state(state)
                self.assertEqual(controller.get_state(), state)
                self.assertIs(controller.get_pipeline(), created[-1])
                self.assertTrue(created[-1].started)
                if len(created) > 1:
                    self.assertTrue(created[-2].stopped)
        controller.stop()
        self.assertTrue(created[-1].stopped)


if __name__ == '__main__':
    unittest.main()


