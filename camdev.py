"""USB 摄像头节点识别 (app.py / capture.py 共用).

/dev/videoN 的编号会漂移: 实测这颗 "USB 2.0 Camera: LRCP VH1080P" 被 USB hub
重新枚举后 (dmesg: "usb usb4-port1: disabled by hub (EMI?)"), 节点从 video3
变成 video4, 于是 --cam 3 报 "can't open camera by index"。

所以这里不靠编号: 按设备名 (/sys/class/video4linux/*/name) 找 UVC 节点, 按
采集节点优先 (UVC metadata 节点的 index=1, 排在后面), 只用 sysfs 和 udev 的
/dev/v4l/by-id, 不需要 v4l2-ctl 也不需要 root。
"""
import logging
import os

log = logging.getLogger("camdev")

SYSFS_VIDEO = "/sys/class/video4linux"
BY_ID_DIR = "/dev/v4l/by-id"

# 内核里的设备名关键字 (小写子串匹配): rockchip-rga / *vpu* 这类 M2M 节点不含这些词
NAME_HINTS = ("usb 2.0 camera", "usb camera", "vh1080p")


def _read_text(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def list_usb_nodes():
    """按编号列出 USB 摄像头节点: [(number, name, sub_index)], 采集节点 (index=0) 在前."""
    found = []
    try:
        entries = os.listdir(SYSFS_VIDEO)
    except OSError:
        return found
    for entry in entries:
        if not entry.startswith("video") or not entry[5:].isdigit():
            continue
        num = int(entry[5:])
        name = _read_text(os.path.join(SYSFS_VIDEO, entry, "name"))
        if not any(hint in name.lower() for hint in NAME_HINTS):
            continue
        idx = _read_text(os.path.join(SYSFS_VIDEO, entry, "index"))
        found.append((num, name, int(idx) if idx.isdigit() else 0))
    found.sort(key=lambda n: (n[2], n[0]))       # 采集节点 (index=0) 优先
    return found


def by_id_capture_links():
    """/dev/v4l/by-id 里的采集节点软链 (udev 生成, 名字稳定, 不受编号漂移影响)."""
    links = []
    try:
        names = sorted(os.listdir(BY_ID_DIR))
    except OSError:
        return links
    for name in names:
        if name.startswith("usb-") and name.endswith("video-index0"):
            links.append(os.path.join(BY_ID_DIR, name))
    return links


def candidates(cam_id=None):
    """候选设备列表 (去重, 按优先级): --cam 指定值 > by-id 采集软链 > sysfs 找到的节点.

    传入的 cam_id 是"首选", 不是"唯一": 它不存在时调用方可以顺次试后面的候选。
    """
    out, seen = [], set()

    def add(spec):
        try:
            key = os.path.realpath(spec)
        except OSError:
            key = spec
        if key not in seen:
            seen.add(key)
            out.append(spec)

    if cam_id is not None:
        add("/dev/video%s" % cam_id)
    for link in by_id_capture_links():
        add(link)
    for num, _name, _idx in list_usb_nodes():
        add("/dev/video%d" % num)
    return out


def resolve(cam_id=None):
    """挑一个当前存在的节点; 首选不存在就换成自动找到的 USB 采集节点."""
    for spec in candidates(cam_id):
        if os.path.exists(spec):
            return spec
    if cam_id is not None:
        return "/dev/video%s" % cam_id
    found = candidates()
    return found[0] if found else "/dev/video0"


def describe():
    """日志/报错用的一行说明: 当前识别到的 USB 摄像头节点."""
    found = list_usb_nodes()
    if not found:
        return "未发现 USB 摄像头节点 (可跑 v4l2-ctl --list-devices 确认)"
    return ", ".join("/dev/video%d(%s%s)" % (num, name, " 元数据" if idx else "")
                     for num, name, idx in found)
