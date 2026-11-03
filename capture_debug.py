"""串口请求后的调试抓拍：开关和参数见 runtime_config.CAPTURE_DEBUG_*，默认关闭。

只抓本次请求所启动 pipeline 使用的摄像头；未被选中的摄像头不抓拍。每次请求在发车目录下建一个
按类别分文件夹（圆环 / 物料 / 二维码），类别下分 raw/（摄像头原始帧）与 result/（识别叠加图）两个文件夹，文件名相同的两张同一时刻保存。
圆环请求的 result/ 下再分为“圆环”和“数字模型”，分别保存两路识别结果。
抓拍只读取已有的最新帧和已渲染好的叠加图，不新开设备，也不额外渲染。回包在抓拍开始前已经发出，
抓拍在独立的 daemon 线程里按间隔写盘，不占用串口线程，也不持有状态机的锁。pipeline 被切换后，
本轮抓拍立即停止。
"""
import logging
import os
import threading
import time

import runtime_config
import system_config
from camera import shared_camera
from image_output import encode_jpeg

log = logging.getLogger("capture_debug")

# 与 main.py 开机打开的摄像头参数保持一致，shared_camera 因此返回同一个 CameraSession。
CAMERAS = {
    "ring": (system_config.RING_CAMERA_DEVICE, "ring_camera", "圆环与颜色识别", runtime_config.RING_RUNTIME),
    "qr": (system_config.QR_CAMERA_DEVICE, "qr_camera", "二维码识别", runtime_config.QR_RUNTIME),
}

# 请求码 -> (摄像头名, 结果图配置, 类别文件夹)。结果图配置为 (目录名, pipeline 方法)；
# 单结果任务使用 None 目录名，保持原有 result/ 目录结构。
# 类别按请求的任务划分：圆环摄像头同时服务圆环与物料，所以不能只按摄像头分。
TASKS = {
    runtime_config.STATE_RING: ("ring", (("圆环", "contour_jpeg"), ("数字模型", "yolo_jpeg")), "圆环"),
    runtime_config.STATE_COLOR: ("ring", ((None, "main_jpeg"),), "物料"),
    runtime_config.STATE_COLOR_YOLO: ("ring", ((None, "main_jpeg"),), "物料"),
    runtime_config.STATE_QR: ("qr", ((None, "display_jpeg"),), "二维码"),
    runtime_config.STATE_BLACK_CYLINDER: ("qr", ((None, "main_jpeg"),), "物料"),
}


class CaptureDebugger:
    """每次串口请求完成后启动一轮抓拍；新请求会取消上一轮尚未结束的抓拍。"""

    def __init__(self, controller):
        self._controller = controller
        self._lock = threading.Lock()
        self._cancel = None

    def wants(self, task):
        """本次请求是否需要抓拍：开关开启，且该请求对应的摄像头被选中。"""
        if not runtime_config.CAPTURE_DEBUG_ENABLED:
            return False
        entry = TASKS.get(task)
        return entry is not None and entry[0] in runtime_config.CAPTURE_DEBUG_CAMERAS

    def start(self, task, capture_dir):
        if not self.wants(task):
            return
        pipeline = self._controller.get_pipeline()
        if pipeline is None:
            log.warning("[capture-debug] 请求 0x%02X 没有运行中的 pipeline，跳过抓拍", task)
            return
        cancel = threading.Event()
        with self._lock:
            if self._cancel is not None:
                self._cancel.set()
            self._cancel = cancel
        stamp = time.strftime("%H%M%S") + "-%03d" % (int(time.time() * 1000) % 1000)
        threading.Thread(
            target=self._run,
            args=(task, stamp, capture_dir, pipeline, cancel),
            name="capture-debug",
            daemon=True,
        ).start()

    def stop(self):
        with self._lock:
            if self._cancel is not None:
                self._cancel.set()
                self._cancel = None

    def _run(self, task, stamp, capture_dir, pipeline, cancel):
        name, result_specs, category = TASKS[task]
        category_dir = os.path.join(capture_dir, category)
        raw_dir = os.path.join(category_dir, "raw")
        result_dir = os.path.join(category_dir, "result")
        try:
            os.makedirs(raw_dir, exist_ok=True)
            os.makedirs(result_dir, exist_ok=True)
            for result_name, _ in result_specs:
                if result_name is not None:
                    os.makedirs(os.path.join(result_dir, result_name), exist_ok=True)
        except OSError as exc:
            log.warning("抓拍目录创建失败 %s：%s", category_dir, exc)
            return
        session = shared_camera(*CAMERAS[name])
        interval = runtime_config.CAPTURE_DEBUG_INTERVAL_S
        count = runtime_config.CAPTURE_DEBUG_COUNT
        log.info("[capture-debug] 请求 0x%02X 抓拍 %d 张，间隔 %.2fs，摄像头 %s，目录 %s",
                 task, count, interval, name, category_dir)
        started = time.monotonic()
        for index in range(count):
            # 按固定时间轴触发，避免每张的编码和写盘耗时把间隔逐步拉长。
            if cancel.wait(max(0.0, started + index * interval - time.monotonic())):
                break
            if self._controller.get_pipeline() is not pipeline:
                log.info("[capture-debug] pipeline 已切换，停止抓拍（已保存 %d 张）", index)
                break
            fname = "%s_0x%02X_%02d.jpg" % (stamp, task, index + 1)
            self._save(raw_dir, result_dir, fname, index, name, session, pipeline, result_specs)

    @staticmethod
    def _save(raw_dir, result_dir, fname, index, name, session, pipeline, result_specs):
        _, frame, _ = session.get_frame()
        if frame is None:
            log.warning("[capture-debug] %s 暂无画面，跳过第 %d 张", name, index + 1)
            return
        raw = encode_jpeg(frame, runtime_config.CAPTURE_DEBUG_JPEG_QUALITY)
        if raw is None:
            log.warning("[capture-debug] %s 第 %d 张原图编码失败", name, index + 1)
            return
        _write(os.path.join(raw_dir, fname), raw)
        saved_result = False
        for result_name, method in result_specs:
            try:
                result = getattr(pipeline, method)()
            except Exception as exc:  # 叠加图出错不能影响原图，也不能影响主流程
                log.warning(
                    "[capture-debug] %s 第 %d 张%s识别叠加图获取失败：%s",
                    name, index + 1, result_name or "", exc,
                )
                continue
            if result is None:
                log.warning(
                    "[capture-debug] %s 第 %d 张%s没有识别叠加图，只保存原图",
                    name, index + 1, result_name or "",
                )
                continue
            output_dir = result_dir if result_name is None else os.path.join(result_dir, result_name)
            os.makedirs(output_dir, exist_ok=True)
            _write(os.path.join(output_dir, fname), result)
            saved_result = True
        if not saved_result:
            log.warning("[capture-debug] %s 第 %d 张没有识别叠加图，只保存原图", name, index + 1)


def _write(path, data):
    try:
        with open(path, "wb") as handle:
            handle.write(data)
    except OSError as exc:
        log.warning("抓拍写入失败 %s：%s", path, exc)
