# 香橙派视觉触摸终端部署手册

## 1. 目标环境

- Debian、Ubuntu 或 Armbian；
- X11 + LightDM，主显示器为 `:0`；
- 800×480 MIPI 屏幕及已识别的触摸输入；
- 运行用户默认是 `orangepi`；
- 摄像头使用 `system_config.py` 中固定的 `/dev/v4l/by-path/...` 路径；
- STM32 默认串口为 RK3566 UART3-M0 的 `/dev/ttyS3`（40-pin 第 27、28 脚），115200 波特率。

如果实际用户名、X11 授权文件或显示编号不同，安装服务前修改 `deploy/cam-demo.service`。

## 2. 安装依赖

```bash
cd /home/orangepi/work/cam_demo
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

确认 Qt 可用：

```bash
.venv/bin/python -c "from PySide6.QtWidgets import QApplication; print('PySide6 OK')"
```

## 3. 配置

常用配置文件：

- `runtime_config.py`：四种状态、默认状态、分辨率、帧率、识别阈值；
- `system_config.py`：摄像头固定路径、模型路径、HTTP 端口、串口路径和波特率。
- 串口使用 RK3566 UART3-M0，`/boot/orangepiEnv.txt` 的 `overlays` 需包含 `uart3-m0`（当前已启用）。

默认进入扫码显示模式，后台固定使用二维码识别 pipeline（`STATE_QR (0x02)`）。调试模式进入的识别状态由 `runtime_config.DEBUG_DEFAULT_STATE` 决定，当前与 `runtime_config.DEFAULT_STATE` 相同，即 `STATE_RING (0x01)`。长按时间由 `LONG_PRESS_SECONDS` 决定，当前为 1.5 秒。

如需覆盖串口配置：

```bash
export STM32_SERIAL_PORT=/dev/ttyS3
export STM32_SERIAL_BAUD=115200
```

用户必须有摄像头、串口和显示设备权限。建议将用户加入 `video`、`dialout`、`input` 组后重新登录。

## 4. 手动试运行

在已经登录图形桌面的终端执行：

```bash
cd /home/orangepi/work/cam_demo
DISPLAY=:0 XAUTHORITY=/home/orangepi/.Xauthority .venv/bin/python main.py
```

屏幕出现扫码显示界面（全屏白底）。在屏幕任意位置长按 1.5 秒进入调试模式，底部四个按钮分别进入圆环、二维码、颜色和颜色 YOLO 状态；再次长按 1.5 秒返回扫码显示模式。每次只启动一个 pipeline，调试模式下只显示当前状态的主识别画面。

## 5. 安装开机服务

开机时 `cam-demo-time-sync.service` 会在后台运行 `deploy/sync-time-from-router.sh`，从局域网路由器（`192.168.10.1`）的 HTTP Date 头设置系统时间，不阻塞 `cam-demo.service` 启动。路由器的 NTP 服务不可用（该网络 UDP 123 被挡，路由器未开启 NTP 服务），因此不使用 NTP。路由器 IP 变化时需要同步修改脚本中的 `ROUTER_URL`。

```bash
cd /home/orangepi/work/cam_demo
sudo cp deploy/cam-demo-time-sync.service deploy/cam-demo.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable cam-demo-time-sync.service cam-demo.service
sudo systemctl start cam-demo.service
```

查看服务：

```bash
sudo systemctl status cam-demo.service
journalctl -u cam-demo.service -f
```

常用操作：

```bash
sudo systemctl restart cam-demo.service
sudo systemctl stop cam-demo.service
sudo systemctl disable cam-demo.service
```

服务由 systemd 负责开机启动。Python 进程异常退出时，systemd 会在 3 秒后自动重启；连续异常达到限制时先停止拉起，便于通过日志排查。

## 6. 使用说明

1. 开机后默认进入扫码显示模式（后台运行二维码识别 `0x02`），屏幕为全屏白底，识别到的内容居中显示；
2. 在屏幕任意位置长按 1.5 秒进入调试模式，默认切换到圆环识别（`0x01`），底部按钮可切换其他功能；
3. 调试模式中再次长按 1.5 秒返回扫码显示模式，旧扫码结果被清空并重新识别；
4. 高亮按钮表示当前运行状态；
5. 摄像头尚未读到首帧时显示等待提示（仅调试模式）；
6. 摄像头断帧时，原有摄像头重连逻辑继续工作；
7. UART 线路暂时断开时，串口读写失败会关闭旧句柄，约 1 秒后自动重新打开配置的串口；
8. 串口线程随程序启动即打开端口并等待 STM32 请求；无目标时回包的目标数量为 0。

## 7. 远程诊断

Flask 接口仍在 `system_config.PORT`（默认 5000）提供诊断服务：

- `/health`：当前状态、摄像头和 pipeline 状态；二维码 pipeline 的 `result` 字段是最近一次解码结果，未识别到时为空（本地白底页面保留的是最后一次有效识别内容，不受影响）；
- `/snapshot`：当前主画面快照；
- `/video_feed`：当前主画面 MJPEG；
- 各状态专用视频、快照和结果接口保持原有路径。

Qt 本地界面不依赖这些 HTTP 接口。

## 8. 故障排查

### 黑屏或 Qt 启动失败

```bash
echo $DISPLAY
ls -l /home/orangepi/.Xauthority
journalctl -u cam-demo.service -b --no-pager
```

确认服务中的 `DISPLAY`、`XAUTHORITY` 与当前 LightDM 会话一致，并确认 `QT_QPA_PLATFORM=xcb` 对应 X11 环境。

### 摄像头打不开

```bash
ls -l /dev/v4l/by-path/
v4l2-ctl --list-devices
fuser -v /dev/video0
```

确认抓拍程序、标定程序或其他服务没有同时占用摄像头。

### 串口无法恢复

```bash
ls -l /dev/ttyS3
journalctl -u cam-demo.service -b | grep -i serial
```

串口固定为 RK3566 UART3-M0 的 `/dev/ttyS3`；如需改用其他串口，设置 `STM32_SERIAL_PORT`，程序不做自动探测。

## 9. 验证命令

开发机或设备上执行：

```bash
.venv/bin/python -m unittest discover -s tests -v
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -v
```

真实设备还需验证触摸坐标、摄像头画面、UART 线路断开恢复和 systemd 重启行为。


## 10. STM32 串口协议

完整协议见 `README.md` 第五节，摘要如下：

- 请求包：`AA 55 task 55 AA`，5 字节，由 STM32 发送；默认模式（扫码显示）只响应 `0x02`，调试「等待请求」模式响应 `0x01`–`0x04`；
- 视觉回包：0x03/0x04 为 `AA 55 task count [id x y]×count delay 55 AA`；0x01 为 `AA 55 01 count [id x y class]×count delay 55 AA`（每项 6 字节，`class` 圆环为 0、数字模型为 1–3），不定长，`count` 决定长度；
- 二维码回包：`AA 55 02 len content 55 AA`，不定长，`len` 决定长度，未识别到时内容为 `0`；
- 路径规划包（路径规划页确认锁定后，每 100 ms 一包）：`AA 55 05 zone count [cell]×count 55 AA`，`zone` 为启停区 1 或 2（1 字节，在 count 之前），`count` 为 0–16，`cell` 为 1 字节格子编号 1..21（行优先，R1→R5，C1→C5，去掉四个洞，编号表见 `README.md` 第五节）；
- 坐标为小端 int16 像素偏移，延时为小端 uint16 毫秒。

STM32 接收端需要按长度字段解析回包，并在未收到回包时允许重新发送请求。

## 11. 黑色圆柱模型

- 模型文件必须存在：`model/black_best.fp16.rknn`（单类，输入 128×128，输出 `1x5x336`）。
- 摄像头使用 `system_config.QR_CAMERA_DEVICE`，该路径需要与设备上的二维码摄像头一致。
- 该状态不经串口发送结果。

## 12. MCU 遥测日志

MCU 经 USART1 以 20 Hz 发送状态行 `@S,...` 和事件行 `@L,...`（纯 ASCII），香橙派在请求解析之前截出这些行（`run_logger.py`），加上接收时间戳后按发车保存。

目录结构（默认 `vision_logs/`，可用 `VISION_LOG_DIR` 修改）：

```text
vision_logs/
  run_counter                       发车计数
  latest -> runs/run0007_...        最新一次发车
  runs/run0007_20261031-120000/
    state.log                       状态行（20 Hz），格式：<香橙派时间> | @S,...
    mcu.log                         MCU 事件行，格式：<香橙派时间> | @L,...
    vision.log                      香橙派自身事件（收到的查询、回包摘要）
    run.json                        开始/结束时间、结束原因、行数
```

发车边界：

- MCU 发出 `@L,...,RUN,START,...`（PC9 按下）时开新一次发车；同一次上电内每次按下各自成为一次发车。
- 超过 `RUN_SILENCE_TIMEOUT_S`（默认 5 秒）收不到任何遥测行，判定当前发车结束，`run.json` 的 `end_reason` 为 `silence`。
- MCU 上电后第一条遥测行若没有对应的 `RUN,START`，也会先开一次发车（`armed` 为 false）；之后的 `RUN,START` 会认领这次发车。
- 最多保留 `RUN_KEEP_COUNT` 次（默认 50），超出删除最旧的。

读取：

```bash
cat vision_logs/latest/run.json
tail -f vision_logs/latest/state.log
grep ERR vision_logs/latest/mcu.log
```

