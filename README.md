# Orange Pi 视觉程序：入口和修改位置

## 一、运行入口

```bash
cd /home/orangepi/work/cam_demo
./run.sh                           # 主视觉网页，默认5000
./capture.sh                       # 抓拍网页，默认5001
.venv/bin/python scale_calibrator.py  # 比例校准网页，默认5002
```

三个程序独立运行。抓拍/校准与主视觉共用摄像头，切换程序前先停止持有摄像头的程序；不会自动抢占设备。

## 二、调用关系

```text
main.py → StateController → 当前pipeline（ring / qr / color）
       └→ web.vision.create_app(controller) → HTTP响应/模板

ring_pipeline.py
 ├→ CameraSession → 最新原始帧
 ├→ LatestFrameView → detector.process(frame)
 │   ├→ 圆环拼图 / 检测状态
 │   ├→ 原始帧黄色中心标记
 │   └→ 选定圆心 → uart(..., task_id=2)
 └→ 独立YOLO线程 → 模型推理/数字画面（不重复检测圆环）

qr_pipeline.py → 独立解码线程 + 显示线程
color_pipeline.py → 颜色候选/稳定判定（仅显示）
color_yolo_pipeline.py → 六色模型/稳定判定 → task_id=1
stm32_serial.py → 共享USB-TTL连接、10字节数据包和失败重连

capture.py → 原始MJPEG抓拍/编码、会话、连拍、ZIP下载
           └→ web.capture（接收抓拍服务，不创建摄像头）
scale_calibrator.py → 矩形检测/比例计算
                    └→ web.calibration（接收标定stream）
```

`image_output.py` 只负责复用JPEG编码；`web/responses.py` 只负责HTTP输出。算法和业务模块不依赖Flask。
旧霍夫圆参考入口保留，但委托给统一实现，不维护算法副本。

## 三、更换圆环算法：只改一个位置

编辑 `runtime_config.py`，然后重启主程序：

```python
RING_DETECTOR_METHOD = "contour"  # 边缘/轮廓/椭圆拟合，默认
# RING_DETECTOR_METHOD = "hough"  # Sobel/OTSU/形态学/霍夫圆
```

统一函数：

```python
canvas, detection, elapsed_ms = detector.process(frame)
# 显式选择或离线调试：
canvas, detection, elapsed_ms = detector.process(frame, method="hough")
canvas, detection, elapsed_ms = detector.process_contour(frame)
canvas, detection, elapsed_ms = detector.process_hough(frame)
```

返回结构一致：`centers`、`circles`、`ellipses`、`candidate_count`、`roi`；保留旧单目标字段。
没有目标时列表为空，串口不发送。无效方法直接报错，不自动切换其他算法。
网页仍访问 `/ring/contour_feed`，该格内容随选择改变；YOLO格不变。

## 四、分辨率和坐标

在对应runtime字典改 `width` 和 `height`，采集与处理共用这一份尺寸。

```python
RING_RUNTIME = {
    "width": 640, "height": 480,
    # 其余原有参数保持不变
}
```

上述为尺寸修改示意，不要删掉原字典中的帧率和JPEG质量参数。
圆环算法不缩放、不限制输入大小。每格是当前帧`W×H`，拼图为`2W×3H`，圆心和ROI均是当前输入帧坐标。
如果硬件没有接受请求尺寸，下游处理实际帧，并在摄像头状态中显示协商/输出尺寸，不隐藏为320×240。

仅在你确实需要不同采集/输出尺寸时，额外填写 `capture_width` / `capture_height`；转换只在摄像头边界发生。
去畸变能力保留；内参与标定图像尺寸有关，不会擅自缩放内参。换尺寸后需使用适合该分辨率的标定数据。

圆环目标中心：

```python
RING_TARGET_CENTER_RATIO = (0.5, 0.5)
```

在320×240为(160,120)，在640×480为(320,240)。显示标记和串口共用同一中心计算。
面积阈值单位为像素²，半径/核大小单位为像素；这些阈值不随分辨率暗中缩放，需要时明确调参。
YOLO仍按固定ONNX模型尺寸letterbox，但检测框映射回原帧，不限制圆环输入。

## 五、串口和手动选择

```python
TASK2_NUMBER_ID = 1  # 1..3，手动给定数字，不通过YOLO匹配
RING_INDEX = 0      # 候选列表索引，不是跨帧稳定对象编号
```

任务二每个圆环处理帧发送一次；实际频率取决于`contour_fps`、算法耗时、USB写入耗时。
`contour_fps`这个历史键供两种算法共用，同时保持原网页/状态接口兼容。

```python
uart(item_id, x, y, task_id=2, captured_at_ns=captured_at_ns)  # 圆环：像素偏移
uart(item_id, x, y, task_id=1, captured_at_ns=captured_at_ns)  # 六色 YOLO：像素偏移
```

协议现为 10 字节：`AA 55 task_id item_id x_low x_high y_low y_high delay_low delay_high`。
坐标为小端 signed int16，末尾 `delay_ms` 为小端 uint16，表示对应帧从摄像头 `cap.read()` 成功完成到串口开始写入前的毫秒数，超过 65535 ms 时饱和。
STM32 接收端必须同步按 10 字节解析；当前工程只包含香橙派发送端。
两个当前发送路径均使用当前帧像素偏移，X向右为正、Y向上为正。
`x_mm/y_mm`函数形参名为旧调用兼容保留，单位以任务约定为准。

采集接口现在返回 `(frame_id, frame, captured_at_ns)`，处理回调接收 `(frame, captured_at_ns)`。
时间戳在读帧后立即由 `time.monotonic_ns()` 取得，与帧一起在同一把锁下发布，不使用墙上时钟，也不从后续帧重新取时间。
延时包含该帧在最新帧缓存中等待、预处理、检测/推理、目标选择、串口锁等待和打开端口的耗时；每次重试在写入前重新计算。
不包含相机曝光/USB读取之前的耗时、串口写入及 `flush()`、发送后的 JPEG 编码或网络推流。
六色 YOLO 稳定 5 帧后，记录的是触发发送的当前帧延时，不是从第 1 帧开始的整个稳定等待时长。
`uart()` 仍返回成功写入尝试的完整 packet bytes；`/health` 的 `pipeline.serial.delay_ms` 和六色 YOLO 结果接口显示包尾采用的值，未发送时 `serial` 为 null。
例如任务二 item_id=1、x=10、y=-20、delay_ms=50：`AA 55 02 01 0A 00 EC FF 32 00`。

系统配置保留默认`/dev/ttyUSB0`、115200，以及`STM32_SERIAL_PORT` / `STM32_SERIAL_BAUD`环境变量覆盖。
写入失败会丢弃旧句柄并立即重试一次，失败仍交给调用方；以后发送继续尝试打开，不阻塞等待USB出现。
设备必须以配置路径重新出现；如果系统重新枚举成ttyUSB1，需要设置正确的路径，不会盲目选择另一台USB设备。
在没有有效目标、未发生发送时不会后台打开串口。失败日志保持限频，不把失败伪装成成功。

## 六、配置职责与保留接口

- `system_config.py`：设备路径、模型、服务端口、CPU、串口连接参数。
- `runtime_config.py`：分辨率、频率、算法阈值、目标中心、对象选择、颜色稳定判定、抓拍/校准参数。
- 抓拍/校准原有命令行参数仍可覆盖各自runtime默认值。
- `web/templates/`：主视觉、抓拍、校准页面；可直接改HTML，不必动算法。

主视觉接口保留：`/`、`/health`、`/video_feed`、`/snapshot`、`/ring/video_feed`、`/ring/contour_feed`、`/ring/yolo_feed`、`/qr/video_feed`、`/qr/snapshot`、`/qr/result`、`/color/video_feed`、`/color/snapshot`。
抓拍接口保留：`/`、`/state`、`/preview_feed`、`/snapshot`、`/capture`、`/burst`、`/session`、`/download`。
校准接口保留：`/`、`/status`、`/snapshot`、`/video_feed`。

## 七、验证

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scale_calibrator.py --self-test
```

自动测试使用模拟摄像头/串口和临时数据集，不写真实设备，不启动推流服务。
覆盖两种算法多分辨率、统一输出、单次检测、中心/串口单位、任务一、状态/路由、抓拍保存格式/连拍/会话/下载、去畸变和校准。
真实USB拔插与真实标定靶精度需单独联调，模拟通过不代表接收端已经收到数据。


## 六色 YOLO 状态

新增状态 `0x04`，使用独立模型 `/home/orangepi/work/cam_demo/model/color_best128.onnx`。用户需要手动上传模型；原有 `model/best.onnx` 不变。模型输入为 `128×128`，输出形状为 `(1, 10, 336)`。模型标签映射为 `0 BLACK`、`1 BLUE`、`2 GREEN`、`3 LIGHT BLUE`、`4 RED`、`5 YELLOW`，任务一编号对应 `1..6`。

进入状态后访问 `/color_yolo/video_feed`、`/color_yolo/snapshot`、`/color_yolo/result`。任务一串口由该状态发送，使用当前帧像素偏移、X向右为正、Y向上为正；LAB 六色状态 `0x03` 仍显示识别结果，但不再发送任务一串口。

## 九、界面布局与串口行为

- 本地 Qt 窗口以全屏模式覆盖 Xfce 顶部面板，完整占用 800×480 屏幕；
- 圆环画面为 2×2 四宫格：原图、灰度、边缘、检测叠加；
- 圆环有效检测发送任务二 `task_id=2`；
- 颜色 YOLO 目标稳定 5 帧后发送任务一 `task_id=1`；
- 两种模式继续使用原有串口断联重试逻辑。

## 八、800×480 触摸终端

`main.py` 现在同时启动原生 PySide6 触摸界面和后台 Flask 诊断接口。开机后屏幕默认进入扫码显示模式：后台运行 `0x02` 二维码识别，屏幕为 800×480 全屏白底，识别到内容后居中显示黑色文本，不显示摄像头画面和状态文字；识别结果保持到下一次有效识别或进入调试模式。

任意位置长按 1.5 秒进入调试模式，恢复原有摄像头画面、四个状态按钮（`0x01` 圆环、`0x02` 二维码、`0x03` 颜色、`0x04` 颜色 YOLO），默认切换到 `runtime_config.DEBUG_DEFAULT_STATE`（当前为圆环 `0x01`）。调试模式中再次长按 1.5 秒返回扫码显示模式，旧扫码结果被清空并重新启动二维码识别。长按按钮时不会同时触发该按钮的普通点击。任意时刻只启动一个 pipeline。

### 路径规划页（手动规划）

调试页右侧的“路径规划”按钮选择手动规划状态（`0x05`），与四个识别按钮一样通过 `controller.set_state` 切换。该状态没有摄像头 pipeline，因此进入时停止识别。规划页中长按不切换模式，返回调试页用“返回调试”按钮（选择 `DEBUG_DEFAULT_STATE`）。

- 点击 5×5 格点设置或取消障碍，最多 16 个；站点格（C3-R1、C3-R5、C1-R3、C5-R3）和启停区 2 接入格（C5-R1）不能设置障碍。
- 障碍编辑只保存在 `StateController`，不发送。点击“确认锁定”后锁定障碍，并调用 `stm32_serial.send_manual_plan` 发送一次完整列表；锁定后不能编辑，点击“解锁”后才能修改，修改后需再次确认锁定才会发送。
- 发车区固定为启停区 2，不发送。香橙派不做规划，堵路判断在 32 位端完成。
- “自动观察”模式按钮暂时禁用，编号 `0x06` 已保留，未实现。

### 路径规划串口协议（0x05，仅发送）

香橙派发送：

```
AA 55 05 count (x_low x_high y_low y_high) × count
```

- 坐标原点在地图右下角，x、y 正方向不变（x 仍向右，y 仍向上）。发送值为 `x' = x − 2400`，`y' = y`，单位 mm，因此 x 为负数，取值 −2125..−275；y 取值 275..2125。
- 每个障碍的 x、y 为小端 signed int16。格点中心坐标先四舍五入为整数 mm（半数向上取整），再按右下角原点换算。
- `count` 为 0..16。
- 例：障碍 C2-R1（x=738 → −1662，y=275）发送 `AA 55 05 01 82 F9 13 01`。
- 只有点击“确认锁定”时发送一次完整列表；编辑障碍、进入规划页和解锁都不发送。
- 当前版本只发送，不接收 32 位端的应答。32 位端固件需要按右下角原点解析坐标。

## 十、USB 扫码模块（HID 键盘）

`0x02` 状态运行时同时启动摄像头和 USB 扫码模块。扫码模块通过 `hid_scanner.py` 独占读取 `/dev/input/eventN`（按 VID:PID `002c:261a` 自动查找，也可用 `HID_SCANNER_DEVICE` 指定）。

- 白屏显示扫码模块最近一次读到的内容（保持到下一次读取）；摄像头二维码结果暂不在白屏显示，但解码线程、`/qr/*` 接口和串口 0x02 回包保持不变；
- 二维码摄像头为可选：未接摄像头时扫码模块照常工作，摄像头错误显示在调试页状态栏；
- 程序运行期间扫码模块始终独占（由 `main.py` 启动的共享读取器持有，与二维码 pipeline 无关），包括调试模式；扫码按键只留在本程序，其他程序收不到该键盘输入，关闭本程序后恢复；
- `/health` 的 `pipeline.result.scanner_text` 为扫码内容，`pipeline.result.scanner` 为设备路径、独占状态和扫码次数；
- 调试脚本：`python hid_scanner.py`（打印扫码内容）或 `python hid_scanner.py --raw`（打印原始按键，用于确认结束符和键盘布局）。


```bash
cd /home/orangepi/work/cam_demo
.venv/bin/python main.py
```

部署和 systemd 开机自启动见 `DEPLOYMENT.md`，现场触摸操作见 `USER_MANUAL.md`，服务单元为 `deploy/cam-demo.service`。Flask 的 `/health`（含当前 QR pipeline 的 `result` 字段）、`/snapshot`、`/video_feed` 及既有状态接口继续保留，用于远程诊断，不参与本地触摸画面显示。

