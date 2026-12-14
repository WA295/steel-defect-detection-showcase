# 带钢表面缺陷实时检测与预警系统

> 把带钢表面缺陷的**检测、分级、预警**装进一台没有独立显卡的工控机。
>
> 第十八届东北大学大学生科普节 · “智启·锻造”科创实践双轨竞赛 **校级一等奖**（证书编号 CY2026462734）

<p align="center">
  <img src="figures/06_gui_demo.png" width="820">
</p>

---

## 一句话概览

针对热轧带钢表面质检仍以人工目检为主、漏检率高、判级尺度不一的问题，用 **YOLOv8n** 检测六类缺陷，
经 **INT8 量化**把模型压到 3.47 MB，在**纯 CPU** 上跑到端到端 **22 帧**，
配套 **PySide6** 桌面端完成“检测 → 分级 → 预警 → 报表”闭环。

## 结果

| 指标 | 值 |
|---|---|
| 数据集 | NEU-DET 1800 张，六类各 300，4189 个标注框 |
| 数据划分 | 分层 8:2（1440 / 360），seed=42 |
| **mAP50** | **75.99%** |
| mAP50-95 | 42.44% |
| Precision / Recall / F1 | 71.86% / 70.50% / 71.17% |
| 模型体积 | FP32 12.75 MB → **INT8 3.47 MB**（压缩 72.8%） |
| 精度损失 | **1.31** 个百分点（外部同口径） |
| CPU 帧率（4 / 8 线程） | 35 / 54.5 fps |
| 端到端（含解码、画框、界面） | **22 fps** |
| 同口径传统基线 | HOG+GLCM+LBP+SVM **73.33%** |

<p align="center">
  <img src="figures/02_performance_deploy.png" width="900">
</p>

*a 训练曲线　b YOLOv8n / v8s 对比　c 混淆矩阵　d CPU 线程扩展*

## 系统结构

```
工业相机 ──► 边缘工控机（无独显） ──► PySide6 上位机 ──► MES
              YOLOv8n → ONNX RT
              INT8 / FP32
              分级 + 滑窗预警
```

<p align="center">
  <img src="figures/03_architecture.png" width="760">
</p>

## 三个设计决策

**1. ONNX 作为唯一推理出口。**
训练用 PyTorch，部署只认 ONNX Runtime CPU。这样现场没有显卡、没有 CUDA 也能跑，
导出前后做逐框无损校验，保证“训练看到的”和“部署跑出来的”是同一个模型。

**2. 固定种子 + 同口径对照。**
8:2 分层划分、seed=42，传统方法（HOG+GLCM+LBP+SVM）与深度模型用**同一份划分**评估，
避免“换了个划分所以数字好看”的自我欺骗。

**3. 分级不看单帧，看趋势。**
等级 = 缺陷类型危险度（高/中/低）× 检出面积占比。
预警则用 **30 帧滑窗 + 同类别 5 秒冷却**：窗口内同类检出 ≥10 次才判趋势异常，
高危缺陷（龟裂、夹杂）单帧即报。既不漏报，也不被单帧噪声刷屏。

<p align="center">
  <img src="figures/05_warning_flow.png" width="700">
</p>

## 快速开始

无需 PyTorch，直接跑 ONNX Runtime 后端：

```bash
python -m venv venv && source venv/bin/activate
pip install -r code/requirements.txt
python code/app.py
```

界面支持 **图片 / 视频 / 摄像头** 三种输入，检测结果按等级着色（红=Ⅰ级，橙=Ⅱ级，黄=Ⅲ级，绿=正常），
可一键导出 CSV 报表（时间 / 类别 / 置信度 / 等级 / 坐标）。

> 若安装了 `ultralytics`，程序会优先用它原生推理并支持 `.pt` 权重回退；
> 未安装时自动切换到 `code/onnx_backend.py`（ONNX Runtime 实现，接口与 `ultralytics.YOLO` 兼容）。

## 演示

| 文件 | 说明 |
|---|---|
| `demo/portfolio_56s.mp4` | 56 秒作品集短片：启动 → 六类检测 → 导出报表 → 数据 → 证书 |
| `demo/demo_detected.mp4` | 36 秒连续检测片段（原始画面 + 检出框对比） |

## 可复现性

- 数据划分清单、每个实验的 `results.csv` / `results.json` 全部留档
- 失败实验同样记录：模型剪枝减参 46.3% 但精度掉 4.57 分，**按预案回退**；
  x86 平台 INT8 动态量化**没有提速**（实测反而慢约 1.5×），如实写入报告
- 指标汇总见本仓库结果表，图表由原始 CSV 生成

## 目录

```
figures/   数据集总览、性能与部署、架构图、拓扑图、预警流程、GUI、Grad-CAM
models/    yolov8n_640_fp32.onnx (12.75MB) / yolov8n_640_int8.onnx (3.47MB)
code/      PySide6 桌面端 + ONNX Runtime 后端 + 依赖清单
demo/      演示视频
certificate.png  获奖证书
```

## 局限

- 只在 NEU-DET 公开数据集上验证，**未在真实产线数据上做迁移**
- 龟裂类缺陷 mAP 仅 47.4%，类间相似、纹理微弱，是当前主要瓶颈
- 分级阈值是工程默认值，尚未经过冶金工艺校准

---

*本项目为东北大学第十八届大学生科普节参赛作品，已结题。*
