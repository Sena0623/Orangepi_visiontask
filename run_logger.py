"""MCU 遥测日志：从串口字节流截出 @S/@L 行，按发车保存，并加香橙派接收时间戳。

MCU 以 20 Hz 发送状态行 @S 和事件行 @L（纯 ASCII，不含 0x01–0x04）。它们与 01–04 查询共用同一条串口，
所以在请求解析之前截出；其余字节原样交回请求解析。

发车目录：vision_logs/runs/runNNNN_YYYYMMDD-HHMMSS/，内含 state.log、mcu.log、vision.log、run.json。
vision_logs/latest 指向最新一次发车。
调试抓拍目录：vision_logs/captures/<发车目录名>/，与发车一一对应，超出保留数量时一起清理。
"""
import json
import logging
import os
import queue
import re
import shutil
import threading
import time
from datetime import datetime

import system_config

log = logging.getLogger("run_logger")

STATE_PREFIX = "@S,"
EVENT_PREFIX = "@L,"
LINE_MAX_BYTES = 512
RUNS_DIR = "runs"
LATEST_LINK = "latest"
COUNTER_FILE = "run_counter"
STATE_FILE = "state.log"
EVENT_FILE = "mcu.log"
VISION_FILE = "vision.log"
RUN_FILE = "run.json"
CAPTURES_DIR = "captures"
_AT = ord("@")
_LF = ord("\n")
_RUN_DIR_RE = re.compile(r"^run(\d+)_")


def _stamp(now):
    """香橙派时间戳，精确到毫秒。"""
    return now.strftime("%Y-%m-%d %H:%M:%S.") + "%03d" % (now.microsecond // 1000)


def _is_run_start(text):
    """@L,<mcu_ms>,<seq>,<level>,RUN,START,<按键时刻ms> 为 PC9 发车信号。"""
    parts = text.split(",", 5)
    return len(parts) == 6 and parts[4] == "RUN" and parts[5].split(",")[0].strip() == "START"


class LineExtractor:
    """从任意分片的字节流中截出完整的 @S/@L 行。

    返回两部分：应继续交给请求解析的字节，以及完整的遥测行（已去掉 CR）。
    不完整的行留在缓冲里，等换行到达再输出；超长行整行丢弃。
    """

    def __init__(self):
        self._line = None  # 正在收集的候选行；None 表示当前不在行内
        self._at_line_start = True
        self._overflow = False

    def feed(self, data):
        passthrough = bytearray()
        lines = []
        for byte in data:
            # MCU日志按短块发送，裸查询可插在一行中间；它们不属于ASCII日志内容。
            if 1 <= byte <= 5:
                passthrough.append(byte)
                if self._line is None:
                    self._at_line_start = True
                continue
            if self._line is None:
                if byte == _AT and self._at_line_start:
                    self._line = bytearray(b"@")
                    self._overflow = False
                else:
                    passthrough.append(byte)
                    # 行首：换行之后，或紧跟一个控制字节（如 01–04 查询字节）之后。
                    self._at_line_start = byte < 0x20
                continue
            if byte == _LF:
                text = bytes(self._line).decode("ascii", "replace").rstrip("\r")
                if self._overflow:
                    pass  # 超长行可能已损坏，整行丢弃
                elif text.startswith((STATE_PREFIX, EVENT_PREFIX)):
                    lines.append(text)
                else:
                    # 不是遥测的 @ 行原样交还请求解析
                    passthrough += self._line + b"\n"
                self._line = None
                self._at_line_start = True
            elif len(self._line) < LINE_MAX_BYTES:
                self._line.append(byte)
            else:
                self._overflow = True
        return bytes(passthrough), lines


class RunLogger:
    """按发车记录 MCU 遥测。文件由后台线程写入，串口线程只入队。"""

    def __init__(self, root=None, silence_timeout_s=None, keep=None,
                 clock=time.monotonic, wall=datetime.now):
        self.root = root or system_config.VISION_LOG_DIR
        self.silence_timeout_s = (system_config.RUN_SILENCE_TIMEOUT_S
                                  if silence_timeout_s is None else silence_timeout_s)
        self.keep = system_config.RUN_KEEP_COUNT if keep is None else keep
        self._clock = clock
        self._wall = wall
        self._extractor = LineExtractor()
        self._run = None
        self._last_line_at = None
        self._queue = queue.Queue()
        self._writer = threading.Thread(target=self._write_loop, name="run-logger", daemon=True)
        self._writer.start()

    def feed(self, data):
        """交入串口读到的原始字节，返回应继续交给请求解析的字节。"""
        passthrough, lines = self._extractor.feed(data)
        for text in lines:
            self._on_line(text)
        return passthrough

    def tick(self):
        """静默超时：超过 silence_timeout_s 没有遥测行，结束当前发车。"""
        if self._run is None or self._last_line_at is None:
            return
        if self._clock() - self._last_line_at >= self.silence_timeout_s:
            self._close_run("silence", self._wall())

    def event(self, message):
        """香橙派自身事件（查询、回包等）写入当前发车的 vision.log；没有发车时写入根目录。"""
        base = self._run["dir"] if self._run else self.root
        self._queue.put(("line", base, VISION_FILE, "%s | %s" % (_stamp(self._wall()), message)))

    def current_capture_dir(self):
        """当前发车对应的抓拍目录；没有发车时返回 None。目录由抓拍线程按需创建。"""
        if self._run is None:
            return None
        return os.path.join(self.root, CAPTURES_DIR, self._run["name"])

    def flush(self):
        """等待已入队的写入全部完成。"""
        self._queue.join()

    def stop(self):
        if self._run is not None:
            self._close_run("stop", self._wall())
        self.flush()

    def _on_line(self, text):
        now = self._wall()
        self._last_line_at = self._clock()
        is_start = text.startswith(EVENT_PREFIX) and _is_run_start(text)
        if self._run is None:
            self._open_run(armed=is_start, now=now)
        elif is_start:
            if self._run["armed"]:
                # 已有一次正式发车，PC9 再次按下，开新的一次。
                self._close_run("next_start", now)
                self._open_run(armed=True, now=now)
            else:
                # 上电后自动开始的空闲段，被 PC9 按下认领为本次发车。
                self._arm_run(now)
        run = self._run
        if text.startswith(STATE_PREFIX):
            run["state_lines"] += 1
            self._queue.put(("line", run["dir"], STATE_FILE, "%s | %s" % (_stamp(now), text)))
        else:
            run["event_lines"] += 1
            self._queue.put(("line", run["dir"], EVENT_FILE, "%s | %s" % (_stamp(now), text)))

    def _open_run(self, armed, now):
        number = self._next_number()
        run_dir = os.path.join(self.root, RUNS_DIR,
                               "run%04d_%s" % (number, now.strftime("%Y%m%d-%H%M%S")))
        os.makedirs(run_dir, exist_ok=True)
        self._run = {
            "dir": run_dir,
            "name": os.path.basename(run_dir),
            "number": number,
            "opened": _stamp(now),
            "armed": False,
            "armed_at": None,
            "ended": None,
            "end_reason": None,
            "state_lines": 0,
            "event_lines": 0,
        }
        if armed:
            self._arm_run(now)
        self._point_latest(run_dir)
        self._queue.put(("prune", os.path.join(self.root, RUNS_DIR), self.keep, run_dir))
        captures_dir = os.path.join(self.root, CAPTURES_DIR)
        self._queue.put(("prune", captures_dir, self.keep,
                         os.path.join(captures_dir, os.path.basename(run_dir))))
        self._save()

    def _arm_run(self, now):
        self._run["armed"] = True
        self._run["armed_at"] = _stamp(now)
        self._save()

    def _close_run(self, reason, now):
        run = self._run
        self._run = None
        run["ended"] = _stamp(now)
        run["end_reason"] = reason
        self._queue.put(("json", run["dir"], dict(run)))
        self._queue.put(("close", run["dir"]))

    def _save(self):
        self._queue.put(("json", self._run["dir"], dict(self._run)))

    def _next_number(self):
        """发车计数取计数文件与已有目录名的较大值加一，计数文件丢失也不会重复编号。"""
        last = 0
        try:
            with open(os.path.join(self.root, COUNTER_FILE), encoding="ascii") as fh:
                last = int(fh.read().strip() or 0)
        except (OSError, ValueError):
            pass
        try:
            for name in os.listdir(os.path.join(self.root, RUNS_DIR)):
                match = _RUN_DIR_RE.match(name)
                if match:
                    last = max(last, int(match.group(1)))
        except OSError:
            pass
        number = last + 1
        try:
            os.makedirs(self.root, exist_ok=True)
            tmp = os.path.join(self.root, COUNTER_FILE + ".tmp")
            with open(tmp, "w", encoding="ascii") as fh:
                fh.write("%d\n" % number)
            os.replace(tmp, os.path.join(self.root, COUNTER_FILE))
        except OSError as exc:
            log.warning("发车计数文件写入失败：%s", exc)
        return number

    def _point_latest(self, run_dir):
        link = os.path.join(self.root, LATEST_LINK)
        tmp = link + ".tmp"
        try:
            if os.path.lexists(tmp):
                os.remove(tmp)
            os.symlink(os.path.join(RUNS_DIR, os.path.basename(run_dir)), tmp)
            os.replace(tmp, link)
        except OSError as exc:
            log.warning("latest 链接更新失败：%s", exc)

    def _write_loop(self):
        handles = {}
        while True:
            item = self._queue.get()
            try:
                self._apply(item, handles)
                # 队列清空时先刷盘，再标记完成，flush() 返回时数据已落到文件。
                if self._queue.empty():
                    for handle in handles.values():
                        handle.flush()
            except Exception as exc:  # 写盘线程不能因单条失败退出
                log.warning("遥测日志写入失败：%s", exc)
            finally:
                self._queue.task_done()

    @staticmethod
    def _apply(item, handles):
        kind = item[0]
        if kind == "line":
            _, base, name, text = item
            key = (base, name)
            if key not in handles:
                os.makedirs(base, exist_ok=True)
                handles[key] = open(os.path.join(base, name), "a", encoding="utf-8", newline="\n")
            handles[key].write(text + "\n")
        elif kind == "json":
            _, run_dir, data = item
            os.makedirs(run_dir, exist_ok=True)
            path = os.path.join(run_dir, RUN_FILE)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=2)
            os.replace(tmp, path)
        elif kind == "close":
            for key in [key for key in handles if key[0] == item[1]]:
                handles.pop(key).close()
        elif kind == "prune":
            _, runs_dir, keep, current = item
            if keep <= 0:
                return
            try:
                names = sorted(name for name in os.listdir(runs_dir) if _RUN_DIR_RE.match(name))
            except OSError:
                return  # captures/ 还没有创建过
            for name in names[:-keep]:
                path = os.path.join(runs_dir, name)
                if path != current:
                    shutil.rmtree(path, ignore_errors=True)
