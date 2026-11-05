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
 │   └→ 全部圆心 → SerialOutput（串口线程读取）
 └→ 独立YOLO线程 → 模型推理/数字画面（不重复检测圆环）

qr_pipeline.py → 独立解码线程 + 显示线程
color_pipeline.py → 颜色全部候选 → SerialOutput
color_yolo_pipeline.py → 六色模型全部检测 → SerialOutput
stm32_serial.py → 协议构包/解析、UART 收发和失败重连
serial_responder.py → 串口线程：请求-回包 / 连续发送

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
没有目标时列表为空。无效方法直接报错，不自动切换其他算法。
网页仍访问 `/ring/contour_feed`，该格内容随选择改变；YOLO格不变。

## 四、分辨率和坐标

在 `runtime_config.py` 的 `RING_RUNTIME` 或 `QR_RUNTIME` 中改 `width` 和 `height`。颜色、颜色 YOLO、黑色圆柱分别复用圆环、二维码摄像头，不在各自字典里配置尺寸；采集与处理共用这一份尺寸。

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
YOLO仍按固定模型输入尺寸letterbox（NPU 上运行 `.rknn` 模型），但检测框映射回原帧，不限制圆环输入。

## 五、串口协议与工作模式

视觉结果全部上报，不做稳定性判定或中心目标筛选。串口有两种工作方式，由调试模式侧边的「串口」按钮切换；扫码显示模式固定使用请求-回包，且只响应二维码请求 `0x02`；路径规划页单独使用持续发送 `0x05`。

### 请求包（STM32 → 香橙派，5 字节定长）

```text
AA 55 task 55 AA
```

- `task` 为状态码：`0x01` 圆环、`0x02` 二维码、`0x03` 颜色、`0x04` 颜色 YOLO；其他值忽略。扫码显示模式只接受 `0x02`，其余请求忽略；调试模式「等待请求」下接受 `0x01`–`0x04`。
- 香橙派收到请求后切换到对应任务，处理完该任务的第一帧新结果，回一包，然后等待下一个请求。

### 视觉回包（任务 0x03 / 0x04，8 + 5N 字节）

```text
AA 55 task count [id x_low x_high y_low y_high] × count delay_low delay_high 55 AA
```

- `count` 为目标数量（0–255），无目标时为 0，此时包长 8 字节。
- `id` 为对象编号，1 字节；`x`、`y` 为小端 signed int16 像素偏移，原点为 `RING_TARGET_CENTER_RATIO` 对应的目标中心，X 向右为正、Y 向上为正。
- `delay` 为小端 uint16 毫秒，表示该帧采集完成到构包的耗时，超过 65535 ms 时饱和。
- 对象编号：颜色 YOLO 为 BLACK=1、BLUE=2、GREEN=3、LIGHT BLUE=4、RED=5、YELLOW=6；颜色识别使用相同编号（RED=5、YELLOW=6、BLUE=2、GREEN=3、BLACK=1、LIGHT BLUE=4）。
- 白屏扫码订单映射（`scan_order.py`）：白屏模式下，若最近一次能通过解析的订单只含蓝色或浅蓝色之一（不同时含有、也不都不含），0x03/0x04 回包中蓝色与浅蓝色统一使用该订单中的编号，坐标不变；调试模式与连续发送不映射。每次进入白屏模式时清空，扫码失败或订单不合法时保持原映射。

### 圆环回包（任务 0x01，8 + 6N 字节）

```text
AA 55 01 count [id x_low x_high y_low y_high class] × count delay_low delay_high 55 AA
```

- 每个目标 6 字节，`id`、`x`、`y`、`delay`、帧尾的含义与 0x03/0x04 相同；`count` 为 0–255，无目标时包长 8 字节。
- `class` 为 1 字节：圆环目标为 `0`；数字模型结果为对应的标签 `1`、`2`、`3`（与数字 YOLO 的类别名一致）。
- 圆环目标在前、模型目标在后。圆环 `id` 为候选序号 1..N；模型目标 `id` 接续圆环编号，依次为 N+1、N+2……，同一包内 `id` 不重复。
- 圆环结果与数字模型结果各自异步更新：回包时使用圆环最新一帧，并附带模型的最新结果，两者不保证来自同一帧。
- 总数超过 255 时先保留全部圆环目标，剩余名额给模型目标，超出部分截断。
- 此格式与旧版 5 字节目标不兼容，STM32 端需按 6 字节步长解析 0x01。

例如任务 `0x01` 有一个圆环目标 id=1、x=20、y=-20，以及一个数字模型目标（标签 2）位于 x=-60、y=70，延时 50 ms：

```text
AA 55 01 02 01 14 00 EC FF 00 02 C4 FF 46 00 02 32 00 55 AA
```

### 二维码回包（任务 0x02，7 + L 字节）

```text
AA 55 02 len content 55 AA
```

- `content` 为解码文本的 UTF-8 字节，最长 255 字节；未识别到内容时发送 ASCII `0`，即 `len=1`。

例如识别到 `HELLO`：

```text
AA 55 02 05 48 45 4C 4C 4F 55 AA
```

### 路径规划包（任务 0x05，香橙派 → STM32）

```text
AA 55 05 zone count [cell] × count 55 AA
```

- `zone` 为本场启停区，1 字节，只能是 1 或 2；放在 `count` 之前，32 位端先校验它。
- `count` 为障碍数量，0–16；无障碍时为 0，整包 6 字节（`AA 55 05 02 00 55 AA`）。
- `cell` 为格子编号，1 字节，取值 1..21，不发送坐标。同一包内编号不能重复。
- 编号规则：按行优先，R1 → R5，每行列 C1 → C5，去掉四个洞（C2-R2、C4-R2、C2-R4、C4-R4），共 21 个格子：

| 行 | 格子 → 编号 |
| --- | --- |
| R1 | C1-R1=1, C2-R1=2, C3-R1=3, C4-R1=4, C5-R1=5 |
| R2 | C1-R2=6, C3-R2=7, C5-R2=8 |
| R3 | C1-R3=9, C2-R3=10, C3-R3=11, C4-R3=12, C5-R3=13 |
| R4 | C1-R4=14, C3-R4=15, C5-R4=16 |
| R5 | C1-R5=17, C2-R5=18, C3-R5=19, C4-R5=20, C5-R5=21 |

- 只有在路径规划页点击「确认锁定」之后才发送，每 100 ms 一包（10 次/秒），内容为当前锁定的完整障碍列表；解锁后立即停止，编辑障碍不发送。
- 例如启停区 2、障碍 C2-R1（编号 2）、C3-R3（编号 11）、C4-R5（编号 20）：`AA 55 05 02 03 02 0B 14 55 AA`；启停区 1、障碍 C3-R3：`AA 55 05 01 01 0B 55 AA`。

### 工作方式

- 请求-回包：STM32 每发一个请求，香橙派回一包。调试模式下按钮显示「串口：等待请求」时使用，扫码显示模式始终使用。
- 连续发送：调试模式下按钮显示「串口：连续发送」时使用。不等待请求，按界面当前选中的功能，每处理一帧发送一包全量结果，期间收到的字节被丢弃。

进入扫码显示模式时强制为请求-回包；进入调试模式后按按钮当前状态执行，默认为连续发送。进入路径规划页时切换为路径规划发送，返回调试模式后恢复为按钮当前状态对应的方式。

### 超时与失败

- 请求后 `SERIAL_RESULT_TIMEOUT_S`（默认 3 秒）内未等到新结果，回空包（二维码回 `0`）。
- 切换任务失败同样回空包，错误显示在调试界面的错误栏。
- 串口读写失败时关闭旧句柄，约 1 秒后重新打开 `STM32_SERIAL_PORT`；失败日志限频，不阻塞界面。
- `/health` 中各 pipeline 不再包含 `serial` 字段；串口错误只在本地调试界面显示。

## 六、配置职责与保留接口

- `system_config.py`：设备路径、模型、服务端口、CPU、串口连接参数。
- `runtime_config.py`：分辨率、频率、算法阈值、目标中心、颜色对象编号、串口等待超时、抓拍/校准参数。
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
覆盖两种算法多分辨率、统一输出、单次检测、中心/串口单位、全量串口结果、状态/路由、抓拍保存格式/连拍/会话/下载、去畸变和校准。
真实USB拔插与真实标定靶精度需单独联调，模拟通过不代表接收端已经收到数据。


## 六色 YOLO 状态

新增状态 `0x04`，使用独立模型 `model/color_best128.fp16.rknn`（NPU）。用户需要手动上传模型；原有 `model/best.fp16.rknn` 不变。模型输入为 `128×128`，输出形状为 `(1, 10, 336)`。模型标签映射为 `0 BLACK`、`1 BLUE`、`2 GREEN`、`3 LIGHT BLUE`、`4 RED`、`5 YELLOW`，任务一编号对应 `1..6`。

进入状态后访问 `/color_yolo/video_feed`、`/color_yolo/snapshot`、`/color_yolo/result`。该状态的全部检测结果由串口线程输出，坐标为当前帧像素偏移（X 向右为正、Y 向上为正），不做稳定判定或中心筛选。

## 九、界面布局与串口行为

- 本地 Qt 窗口以全屏模式覆盖 Xfce 顶部面板，完整占用 800×480 屏幕；
- 圆环画面为 2×2 四宫格：原图、灰度、边缘、检测叠加；
- 调试模式侧边「串口」按钮决定串口工作方式：等待请求或连续发送（见第五节）；侧边同一列的「路径规划」按钮进入路径规划页；
- 扫码显示模式始终为请求-回包，且只响应 `0x02`；
- 路径规划页：点击格点设置障碍（最多 16 个，站点和两个启停区接入格不可设）；点击图上启停区 1 或 2 的圆圈切换本场启停区（锁定时不可改）；「确认锁定」后启停区与障碍每 100 ms 持续发送 `0x05`，「解锁」后停止；原点标在右下角；
- 串口断联后自动重试打开，失败日志限频。

## 八、800×480 触摸终端

`main.py` 现在同时启动原生 PySide6 触摸界面和后台 Flask 诊断接口。开机后屏幕默认进入扫码显示模式：后台运行 `0x02` 二维码识别，屏幕为 800×480 全屏白底，识别到内容后居中显示黑色文本，不显示摄像头画面和状态文字；识别结果保持到下一次有效识别或进入调试模式。

任意位置长按 1.5 秒进入调试模式，恢复原有摄像头画面、四个状态按钮（`0x01` 圆环、`0x02` 二维码、`0x03` 颜色、`0x04` 颜色 YOLO），默认切换到 `runtime_config.DEBUG_DEFAULT_STATE`（当前为圆环 `0x01`）。调试模式中再次长按 1.5 秒返回扫码显示模式，旧扫码结果被清空并重新启动二维码识别。长按按钮时不会同时触发该按钮的普通点击。任意时刻只启动一个 pipeline。

```bash
cd /home/orangepi/work/cam_demo
.venv/bin/python main.py
```

部署和 systemd 开机自启动见 `DEPLOYMENT.md`，现场触摸操作见 `USER_MANUAL.md`，服务单元为 `deploy/cam-demo.service`。Flask 的 `/health`（含当前 QR pipeline 的 `result` 字段）、`/snapshot`、`/video_feed` 及既有状态接口继续保留，用于远程诊断，不参与本地触摸画面显示。

## 十一、黑色圆柱识别（状态 0x06）

- 调试页第五个按钮「黑色圆柱」切换到 `0x06`，使用二维码摄像头（`system_config.QR_CAMERA_DEVICE`）运行 `model/black_best.fp16.rknn`（单类，输入 128×128）。
- 检出结果只显示在画面上和 `/health` 的 `pipeline.detection_count` 中，不经串口发送；`0x06` 不在请求任务列表中，32 端请求会被忽略。
- 模型启动时预加载（`main.py` 的 `preload_models`），切换时不重复加载。
