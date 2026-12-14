#!/usr/bin/env python3
"""
带钢表面缺陷智能检测系统 · 虚拟原型（PySide6 桌面端）

核心产出③。设计要点（对应申报书 4.5 分级预警方案）：
- 统一推理出口 ONNX Runtime CPU（现场演示无独显也能跑）；无 ONNX 时自动回退 torch best.pt（CPU）
- 三区布局：检测画面 | 分级统计面板 | 预警日志
- 支持：图片 / 视频文件 / 摄像头流
- 分级规则：缺陷类型危险度（高：龟裂、夹杂；中：氧化铁皮、斑块；低：麻点、划痕）
  × 检出面积占比 → Ⅰ级(红)/Ⅱ级(橙)/Ⅲ级(黄)/正常(绿)
- 预警：连续帧滑动窗口内同类缺陷检出频次超阈值 → 写入预警日志
- 报表：检测记录一键导出 CSV

理论对照：附录 F（GUI 建造）+ 模块四 4.5（部署）+ 讲义 G.6（本文件精读）。

用法：
    env/bin/python prototype/app.py
"""
import csv                  # 报表导出
import sys
import time                 # 预警冷却计时、报表时间戳
from collections import deque  # 滑动窗口（先进先出队列）
from pathlib import Path

import cv2                  # 读帧 + 画框（附录 F.5 决策②）
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal   # Qt / 线程 / 信号
from PySide6.QtGui import QImage, QPixmap        # numpy 数组 → 界面可显示图像
from PySide6.QtWidgets import (QApplication, QFileDialog, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QLineEdit, QMainWindow,
                               QMessageBox, QPushButton, QSlider, QTableWidget,
                               QTableWidgetItem, QTextEdit, QVBoxLayout,
                               QWidget)          # 各种界面控件

try:                          # 原版依赖 ultralytics/torch
    from ultralytics import YOLO
except ImportError:            # 体检环境：无 torch，用 ONNX Runtime 替身，接口一致
    from onnx_backend import YOLO

PROJECT = Path(__file__).resolve().parents[1]         # 项目根
MODELS_DIR = Path(__file__).resolve().parent / "models"  # 部署模型目录
CLASSES = ["crazing", "inclusion", "patches",
           "pitted_surface", "rolled-in_scale", "scratches"]
CN = {"crazing": "龟裂", "inclusion": "夹杂", "patches": "斑块",   # 中文名（画框显示用）
      "pitted_surface": "麻点", "rolled-in_scale": "氧化铁皮", "scratches": "划痕"}
# 危险度（申报书 4.5）：高=3 中=2 低=1 —— 分级公式的第一个因子
DANGER = {"crazing": 3, "inclusion": 3, "rolled-in_scale": 2,
          "patches": 2, "pitted_surface": 1, "scratches": 1}
LEVEL_CN = {0: "正常", 1: "Ⅲ级", 2: "Ⅱ级", 3: "Ⅰ级"}
LEVEL_COLOR = {0: (0, 200, 0), 1: (0, 200, 255), 2: (0, 140, 255), 3: (0, 0, 230)}
# ↑ BGR 颜色：绿/黄/橙/红（OpenCV 用 BGR 顺序，不是 RGB）


def find_model() -> str:
    """模型加载顺序：ONNX（部署出口）→ YOLOv8n best.pt → v8s best.pt。

    优先 ONNX：现场演示用 INT8/FP32 的 CPU 推理（无独显也能跑）；
    没有 ONNX 时回退训练产物，保证"没跑导出也能演示"。
    """
    onnx_models = sorted(MODELS_DIR.glob("*.onnx"))
    if onnx_models:
        return str(onnx_models[-1])               # 有多个 ONNX 时取最新
    for prefix in ("yolov8n", "yolov8s"):         # 先 v8n（部署主线）再 v8s
        cands = sorted(
            PROJECT.glob(f"experiments/02_baseline_yolo/runs/{prefix}_*/weights/best.pt"),
            key=lambda p: p.stat().st_mtime)
        if cands:
            return str(cands[-1])
    raise FileNotFoundError("未找到模型：先跑 06_deploy/export_onnx.py 或完成基线训练")



# ---- 中文标签渲染（PIL + Noto Sans CJK；cv2 自带字体不含中文）----
_FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
_font_cache = {}


def _font(size):
    from PIL import ImageFont
    if size not in _font_cache:
        _font_cache[size] = ImageFont.truetype(_FONT_PATH, size)
    return _font_cache[size]


def draw_cn_text(frame, labels, size=22):
    """在一张 BGR 图上批量写中文标签（一次 PIL 往返，避免逐标签转换）。"""
    if not labels:
        return
    from PIL import Image, ImageDraw
    img = Image.fromarray(frame[:, :, ::-1])          # BGR → RGB
    d = ImageDraw.Draw(img)
    f = _font(size)
    W = img.width
    for text, (x, y), bgr in labels:
        tw = d.textlength(text, font=f)               # 量一下文字宽度，防出右边界
        x = int(min(x, max(W - tw - 2, 0)))
        d.text((x + 1, y + 1), text, font=f, fill=(0, 0, 0))   # 描边阴影
        d.text((x, y), text, font=f, fill=tuple(int(v) for v in bgr[::-1]))
    frame[:] = np.asarray(img)[:, :, ::-1]           # RGB → BGR，原地写回


def severity_level(class_id: int, area_ratio: float) -> int:
    """分级公式：危险度 × 面积占比 → 缺陷等级（0~3）。

    三档阈值（score = 危险度 × 面积占比）：
      ≥0.06 → Ⅰ级（如：龟裂[危险度3]面积占 2% 就触发）
      ≥0.02 → Ⅱ级
      ≥0.004 → Ⅲ级
    阈值是工程默认值，冶金同学（李厅栋）将给出领域校准建议。
    """
    score = DANGER[CLASSES[class_id]] * max(area_ratio, 1e-4)  # max 防零
    if score >= 0.06:
        return 3
    if score >= 0.02:
        return 2
    if score >= 0.004:
        return 1
    return 0


class InferThread(QThread):
    """推理线程：图片单张 / 视频流逐帧，避免阻塞 UI（附录 F.5 决策①）。

    为什么必须是线程：单帧推理 ~45ms，视频 720 帧 = 30+ 秒。
    若放主线程，界面会冻结 30 秒；放子线程，界面永远流畅。
    """
    frameReady = Signal(np.ndarray)      # 信号①：画好框的画面（numpy BGR 帧）
    resultReady = Signal(list)           # 信号②：检出列表 [(class_id, conf, xyxy, level), ...]
    logMsg = Signal(str)                 # 信号③：预警/错误消息

    def __init__(self, parent=None):
        super().__init__(parent)
        self.model = None
        self.source = None               # 视频路径 / 摄像头编号 / None(图片模式)
        self.conf = 0.25                 # 置信度阈值（界面滑杆会改它）
        self.running = False             # 停止标志
        self._last_alarm = {}            # 预警冷却记录：类别 → 上次报警时间

    def set_task(self, source, conf):
        """界面启动任务前配置：数据源 + 置信度。"""
        self.source = source
        self.conf = conf

    def stop(self):
        """请求停止：run() 的循环会检查这个标志退出。"""
        self.running = False

    def run(self):
        """线程主函数（QThread.start() 后自动在新线程执行）。

        图片模式：推理一次 → 发信号 → 结束；
        视频/摄像头模式：循环读帧 → 推理 → 画框 → 滑窗统计预警 → 发信号。
        """
        self.running = True
        model = YOLO(find_model())       # 每次任务重新加载模型（附录 F.5 决策③）
        try:
            if self.source is None:                      # ---- 图片模式 ----
                res = model.predict(self.source_path, imgsz=640, conf=self.conf,
                                    device="cpu", verbose=False)[0]
                frame = res.orig_img.copy()              # 原图副本（不在原数组上画）
                self._draw(frame, res)                   # 画框 + 写标签
                self.frameReady.emit(frame)              # 发画面 → 界面显示
                self.resultReady.emit(self._collect(res))  # 发结果 → 表格/统计更新
                self.running = False
                return
            # ---- 视频 / 摄像头模式 ----
            cap = cv2.VideoCapture(self.source if not isinstance(self.source, int)
                                   else self.source)     # 路径=文件，整数=摄像头编号
            window = deque()                             # 滑动窗口：存最近 W 帧的检出
            W = 30                                        # 30 帧窗口（约 1.5 秒）
            while self.running and cap.isOpened():
                ok, frame = cap.read()                   # 读一帧
                if not ok:
                    break                                # 视频结束
                res = model.predict(frame, imgsz=640, conf=self.conf,
                                    device="cpu", verbose=False)[0]
                self._draw(frame, res)                   # 画框
                items = self._collect(res)               # 转成结构化列表
                window.append(items)                     # 滑窗进队
                if len(window) > W:
                    window.popleft()                     # 滑窗出队（保持 30 帧）
                self._check_alarm(window)                # 频次统计 → 可能报警
                self.frameReady.emit(frame)
                self.resultReady.emit(items)
            cap.release()                                # 释放摄像头/文件
        except Exception as e:
            self.logMsg.emit(f"[错误] {e}")              # 出错也通过信号报给界面
        self.running = False

    def _collect(self, res) -> list:
        """把 ultralytics 的检测结果转成结构化列表（供表格/统计/预警用）。"""
        items = []
        if res.boxes is not None and len(res.boxes):
            img_area = res.orig_img.shape[0] * res.orig_img.shape[1]  # 原图总面积
            # zip 三个并行数组：框坐标 / 置信度 / 类别
            for xyxy, conf, cls in zip(res.boxes.xyxy.cpu().numpy(),
                                       res.boxes.conf.cpu().numpy(),
                                       res.boxes.cls.cpu().numpy()):
                w = xyxy[2] - xyxy[0]                    # 框宽
                h = xyxy[3] - xyxy[1]                    # 框高
                lv = severity_level(int(cls), (w * h) / img_area)  # 面积占比 → 等级
                items.append((int(cls), float(conf), xyxy.tolist(), lv))
        return items

    def _draw(self, frame, res):
        """在画面上画检测框和标签（cv2 画框 + PIL 写中文，见附录 F.5 决策②）。

        注：原版用 cv2.putText 写中文标签，Hershey 字体不含中文字形，
        画面上的中文会变成一串 "?"；这里改用 PIL + Noto Sans CJK 渲染中文。
        """
        if res.boxes is None or not len(res.boxes):
            return
        h, w = frame.shape[:2]
        fs = max(11, min(24, min(h, w) // 16))            # 字号随画面尺寸自适应
        labels = []                                      # (文字, 左上坐标, BGR 颜色)
        for xyxy, conf, cls in zip(res.boxes.xyxy.cpu().numpy(),
                                   res.boxes.conf.cpu().numpy(),
                                   res.boxes.cls.cpu().numpy()):
            cid = int(cls)
            lv = severity_level(cid, (xyxy[2]-xyxy[0])*(xyxy[3]-xyxy[1])/(h*w))
            color = LEVEL_COLOR[lv]                      # 等级 → 颜色
            cv2.rectangle(frame, (int(xyxy[0]), int(xyxy[1])),
                          (int(xyxy[2]), int(xyxy[3])), color, 2)   # 画框（线宽2）
            label = f"{CN[CLASSES[cid]]} {conf:.2f} [{LEVEL_CN[lv]}]"
            labels.append((label, (int(xyxy[0]), max(int(xyxy[1]) - fs - 4, 2)), color))
            # ↑ 标签画在框上方；max 防止越出画面顶部
        draw_cn_text(frame, labels, fs)

    def _check_alarm(self, window: deque):
        """滑动窗口内同类缺陷频次超阈值 → 预警（同类 5 秒冷却，避免刷屏）。

        规则：近 30 帧里同类缺陷检出 ≥10 次 → 报警。
        冷却：同一类 5 秒内只报一次（否则每帧都报，日志刷屏）。
        """
        if len(window) < 10:
            return                                    # 窗口未满 10 帧不统计
        from collections import Counter
        cnt = Counter()                               # 数每类在窗口里的出现次数
        for items in window:
            cnt.update(cls for cls, _, _, _ in items)
        now = time.time()
        for cls, n in cnt.items():
            last = self._last_alarm.get(cls, 0)
            if n >= 10 and now - last >= 5:           # 30 帧内 ≥10 次 + 5s 冷却
                self._last_alarm[cls] = now
                self.logMsg.emit(                     # 通过信号发给界面日志框
                    f"[预警] {CN[CLASSES[cls]]}({CLASSES[cls]}) 近 30 帧检出 {n} 次，"
                    f"超阈值，建议停机检查")


class MainWindow(QMainWindow):
    """主窗口：左画面 + 右（控制/统计/明细/日志）三区布局。"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("带钢表面缺陷智能检测系统 · 虚拟原型")
        self.resize(1280, 760)
        # ---- 创建推理线程并绑定信号槽（附录 F.3：跨线程通信的三条通道）----
        self.thread = InferThread(self)
        self.thread.frameReady.connect(self.on_frame)     # 线程发画面 → 界面显示
        self.thread.resultReady.connect(self.on_result)   # 线程发结果 → 表格/统计
        self.thread.logMsg.connect(self.on_log)           # 线程发预警 → 日志框
        self.det_records = []                             # 检测记录累积（报表用）
        self.build_ui()

    def build_ui(self):
        """搭界面：纯"摆控件"代码，没有业务逻辑。"""
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)                       # 左右两大列

        # ---- 左：检测画面（一个大 QLabel 当画布）----
        left = QVBoxLayout()
        self.canvas = QLabel("请导入图片 / 视频，或打开摄像头")
        self.canvas.setAlignment(Qt.AlignCenter)
        self.canvas.setMinimumSize(800, 600)
        self.canvas.setStyleSheet("background:#1e1e1e;color:#888;font-size:16px;")
        left.addWidget(self.canvas)

        # ---- 右：控制 + 统计 + 明细 + 日志（从上到下）----
        right = QVBoxLayout()
        right.setSpacing(8)

        gb_ctrl = QGroupBox("控制")                        # ① 控制区
        grid = QGridLayout(gb_ctrl)
        btn_img = QPushButton("检测图片")
        btn_video = QPushButton("检测视频")
        btn_cam = QPushButton("打开摄像头")
        btn_stop = QPushButton("停止")
        btn_img.clicked.connect(self.open_image)          # 每个按钮绑一个槽函数
        btn_video.clicked.connect(self.open_video)
        btn_cam.clicked.connect(self.open_camera)
        btn_stop.clicked.connect(self.stop)
        grid.addWidget(btn_img, 0, 0)
        grid.addWidget(btn_video, 0, 1)
        grid.addWidget(btn_cam, 1, 0)
        grid.addWidget(btn_stop, 1, 1)
        grid.addWidget(QLabel("置信度阈值"), 2, 0)
        self.conf_slider = QSlider(Qt.Horizontal)         # 置信度滑杆
        self.conf_slider.setRange(5, 95)                  # 5%~95%
        self.conf_slider.setValue(25)                     # 默认 25%
        grid.addWidget(self.conf_slider, 2, 1)
        right.addWidget(gb_ctrl)

        gb_stat = QGroupBox("分级统计（当前帧）")          # ② 统计区
        v = QVBoxLayout(gb_stat)
        self.level_labels = {lv: QLabel(f"{LEVEL_CN[lv]}: 0") for lv in (1, 2, 3)}
        self.level_labels[0] = QLabel("正常: 0")           # 四个等级的计数标签
        for lv in (3, 2, 1, 0):
            lb = self.level_labels[lv]
            lb.setStyleSheet(f"color:rgb{tuple(reversed(LEVEL_COLOR[lv]))};font-weight:bold;")
            # ↑ 文字颜色和框颜色一致（Qt 用 RGB 顺序，cv2 是 BGR，所以 reversed）
            v.addWidget(lb)
        right.addWidget(gb_stat)

        gb_tab = QGroupBox("检出明细")                     # ③ 明细表
        v2 = QVBoxLayout(gb_tab)
        self.table = QTableWidget(0, 4)                   # 4 列：类别/置信度/等级/位置
        self.table.setHorizontalHeaderLabels(["类别", "置信度", "等级", "位置"])
        self.table.horizontalHeader().setStretchLastSection(True)  # 最后一列拉满
        v2.addWidget(self.table)
        right.addWidget(gb_tab)

        gb_log = QGroupBox("预警日志")                     # ④ 日志 + 导出
        v3 = QVBoxLayout(gb_log)
        self.log = QTextEdit()
        self.log.setReadOnly(True)                        # 只读（日志不许手改）
        v3.addWidget(self.log)
        btn_csv = QPushButton("导出检测报表 CSV")
        btn_csv.clicked.connect(self.export_csv)
        v3.addWidget(btn_csv)
        right.addWidget(gb_log)

        root.addLayout(left, 3)                           # 左右宽度比 3:2
        root.addLayout(right, 2)

    # ---- 槽函数（按钮点击 / 线程信号到达时执行）----
    def _start(self, source, is_image=False):
        """统一启动入口：停止旧任务 → 清记录 → 配任务 → 起线程。"""
        if self.thread.isRunning():
            self.stop()                                   # 有任务在跑就先停
        self.det_records.clear()
        self.thread.source_path = source if is_image else None   # 图片路径存这
        self.thread.set_task(None if is_image else source,       # 视频/摄像头则存 source
                             self.conf_slider.value() / 100)     # 滑杆值 → 0.05~0.95
        self.thread.start()                               # 起线程（自动调 run()）

    def open_image(self):
        """文件对话框选图片 → 启动。"""
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", str(PROJECT / "data"),
            "图片 (*.jpg *.jpeg *.png *.bmp)")
        if path:                                          # 用户取消则 path 为空
            self._start(path, is_image=True)

    def open_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", "", "视频 (*.mp4 *.avi *.mov *.mkv)")
        if path:
            self._start(path)

    def open_camera(self):
        self._start(0)                                    # 0 = 默认摄像头

    def stop(self):
        self.thread.stop()                                # 置停止标志
        self.thread.wait(2000)                            # 等线程退出（最多 2 秒）

    def on_frame(self, frame_bgr):
        """槽①：推理线程发来的画面 → 缩放 → 显示到 canvas。"""
        h, w = frame_bgr.shape[:2]
        scale = min(790 / w, 590 / h)                     # 等比缩到 790×590 内
        frame = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)      # BGR → RGB（Qt 用 RGB）
        img = QImage(rgb.data, rgb.shape[1], rgb.shape[0],
                     rgb.strides[0], QImage.Format_RGB888)  # numpy → QImage
        self.canvas.setPixmap(QPixmap.fromImage(img))     # 上墙

    def on_result(self, items):
        """槽②：更新分级统计标签 + 检出明细表 + 报表记录。"""
        counts = {lv: 0 for lv in range(4)}               # 先清零四个等级计数
        self.table.setRowCount(len(items))                # 表格行数 = 检出数
        for r, (cls, conf, xyxy, lv) in enumerate(items):
            counts[lv] += 1
            for c, val in enumerate(
                    (CN[CLASSES[cls]], f"{conf:.2f}", LEVEL_CN[lv],
                     f"[{xyxy[0]:.0f},{xyxy[1]:.0f},{xyxy[2]:.0f},{xyxy[3]:.0f}]")):
                self.table.setItem(r, c, QTableWidgetItem(val))   # 逐格填表
            self.det_records.append((time.strftime("%H:%M:%S"), CLASSES[cls],
                                     conf, LEVEL_CN[lv], *xyxy))  # 累积报表记录
        for lv, n in counts.items():
            self.level_labels[lv].setText(f"{LEVEL_CN[lv]}: {n}")  # 刷新统计标签

    def on_log(self, msg):
        """槽③：预警/错误消息 → 日志框（带时间戳）。"""
        self.log.append(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def export_csv(self):
        """把累积的检测记录导出成 CSV（Excel 可直接打开）。"""
        if not self.det_records:
            QMessageBox.information(self, "提示", "暂无检测记录")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出报表", "检测报表.csv", "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            # utf-8-sig：带 BOM，Excel 打开中文不乱码
            w = csv.writer(f)
            w.writerow(["时间", "类别", "置信度", "等级", "x1", "y1", "x2", "y2"])
            w.writerows(self.det_records)
        QMessageBox.information(self, "完成", f"已导出 {len(self.det_records)} 条记录")


def main():
    app = QApplication(sys.argv)     # 1. 创建应用（附录 F.1）
    win = MainWindow()               # 2. 摆好窗口
    win.show()
    sys.exit(app.exec())             # 3. 进入事件循环（等用户操作）


if __name__ == "__main__":
    main()
