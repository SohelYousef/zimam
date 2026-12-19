[English](en.md) · [العربية](ar.md) · [简体中文](zh.md) · [Deutsch](de.md) · [Français](fr.md) · [Italiano](it.md) · [Español](es.md)

# ZIMAM v2 · 用无人机与人工智能识别森林火情和水中遇险迹象

ZIMAM 帮助无人机服务商、林业巡护队和水域救援人员在本地分析航拍视频，标记烟雾、火焰和疑似溺水迹象。查看测试结果并设计试点。

[查看版本](https://github.com/SohelYousef/zimam/releases/tag/v2.2.1) · [洽谈试点](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml) · [ZIMAM ↗](https://sohelyousef.github.io/zimam/zh/)

[森林火灾烟雾与火焰识别](https://sohelyousef.github.io/zimam/zh/wildfire-detection/) · [疑似溺水识别与游泳者跟踪](https://sohelyousef.github.io/zimam/zh/water-rescue/)

## Sadeem S13 · 烟雾与火焰跟踪

在这一帧中，Sadeem S13 在较大的烟雾区域内单独框出了两处火焰。系统区分淡烟和雾，补偿相机运动，并将重复观测关联到同一事件。首次复核请求保留在日志中，后续相关更新不会重复鸣响。

![烟雾与火焰跟踪](../docs/images/sadeem-zh.png)

## Yamm Y11 · 水上救援与机队地图

在 37 次跟踪中断后，Yamm Y11 有 20 次恢复了原跟踪编号，Y10 为 11 次。对比包含训练视频，模型分数无法确认溺水。打开视频旁的“地图与机队”可查看最多 50 架无人机。图中位置为模拟数据。启用“街道”图层会将可见地图范围发送给 OpenStreetMap。

[Yamm V1 → Y11 · CSV](../docs/results/yamm-y11.csv)

![水上救援与机队地图](../docs/images/yamm-zh.png)

## Athar A02 · 无人机陆地搜救

Athar 在森林和山区的航拍视频中标记可能出现的人员。它补偿无人机运动，并比较候选框内外的运动。操作员应复核全部视频，包括没有检测框的画面。

在 234 帧有标注的森林画面中，以 IoU ≥ 0.50 为标准，A02 匹配了 92 帧，A01 匹配了 31 帧。可见度低于 20% 时仅匹配 3/34。部分片段用于开发。最后使用不同时段测试时，A02 匹配了 15/63，A01 为 0/63。

![Athar A02 桌面界面显示塞浦路斯救援演练录像](../docs/images/athar-zh.png)

[对比结果 · CSV](../docs/results/athar-a02.csv)

Windows 为当前用户保护本地保存的视频流地址。导出机队配置时会移除这些地址。旧文件可能含有凭据，请妥善保管。

[安全与升级说明](../SECURITY.md)

## 从视频到人工复核

选择本地录像、摄像头或经授权的 RTSP 视频流。程序启动时加载模型，在不同会话之间保留模型。可选择自动模式、CPU 或 CUDA。更换视频源时，跟踪记录将重新开始。

视频播放与分析独立运行。系统根据评分发出一至四声提示音。静音后仍可查阅复核记录。

提示音示例　[25%](../docs/audio/alert-25.wav) · [55%](../docs/audio/alert-55.wav) · [78%](../docs/audio/alert-78.wav) · [95%](../docs/audio/alert-95.wav)

## 13 个版本有哪些变化？

我们利用早期版本保存的结果比较了 50 段视频的 4,689 个样本。S12 和 S13 都在相同的 35 段视频中提出了复核请求。合并重复事件后，请求从 73 次降至 42 次。8 段负样本视频中仍有 1 次误报。

在一段 131 秒的录像中，首次请求仍出现在第 20.35 秒，请求总数从 8 次降至 1 次。在选取的 15 个参考框中，主要火焰有 11 个匹配成功，阈值为 IoU ≥ 0.50。测试电脑的播放速度为每秒 29.9 帧。

> 档案包含用于训练和开发的素材，这些数字无法衡量现场准确率。蒸汽可能被识别为烟雾，邻近事件可能被合并，快速运动可能中断跟踪。每条提示都需专人复核。切勿仅凭本研究原型做出应急决策。

|版本|阳性视频 / 10|误报次数|有请求的视频 / 50|请求总数|
|---|---:|---:|---:|---:|
|v1|7|4|29|97|
|S02|7|3|28|80|
|S03|8|6|33|96|
|S04|8|6|34|100|
|S05|8|2|31|87|
|S06|8|2|29|78|
|S07|8|3|31|73|
|S08|8|1|26|54|
|S09|9|1|27|56|
|S10|10|1|31|69|
|S11|10|1|31|69|
|S12|10|1|35|73|
|S13|10|1|35|42|

[下载数据](../docs/results/all-versions.csv)

## 发行说明

- **v1** · 初始检测器与复核日志
- **S02 → S03** · 微调与多种航拍素材
- **S04** · 烟雾运动与方向
- **S05** · 场景分类
- **S06 → S07** · 区域框与云层
- **S08** · 融合运动和空间特征
- **S09** · 单独标记烟雾和蒸汽
- **S10** · 相机运动时的跟踪
- **S11** · 过滤检测框并加速处理
- **S12** · 恢复对淡烟的灵敏度
- **S13** · 独立火焰框、雾气检查和事件合并

## 在 Windows 上试用

[下载 Windows 版 · EXE](https://github.com/SohelYousef/zimam/releases/download/v2.2.1/ZIMAM-Setup-2.2.1-x64.exe)

安装程序为 Windows 10 或 11 x64 配置独立的 CPU 运行环境及三个模型。请预留 4 GB 磁盘空间，首次联网下载约 562 MB。无需手动安装 Python，之后可离线分析本地视频。

### 开发者安装

请使用 Python 3.11 至 3.13，并安装版本匹配的 PyTorch 和 torchvision。在 PowerShell 中运行以下命令。安装程序会校验文件哈希，并一次性下载 DINOv2 Small（88 MB）。请自行选择录像。发行包不含训练视频或机队配置。 在 Windows 上也可解压发行包，运行一次 Install-ZIMAM.cmd，然后打开 ZIMAM.cmd。

~~~powershell
git clone --branch v2.2.0 https://github.com/SohelYousef/zimam.git
cd zimam
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: torch==2.14.1 torchvision==0.29.1
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r zimam-v2/requirements-display.txt
.\.venv\Scripts\python.exe setup_models.py
.\.venv\Scripts\python.exe zimam/ZIMAM_V2.pyw
~~~

## 项目所有者

**[Sohel Yousef](https://github.com/SohelYousef)**<br>
ZIMAM 创始人兼技术负责人<br>
首席软件开发工程师兼首席研究员<br>
应用人工智能、计算机视觉与智能系统

## 贡献者

**[Soliman Soliman](https://github.com/solimansolimanss)**<br>
法律研究员兼人工智能伦理与合规负责人<br>
研发贡献者 | 数据集收集与模型测试

**[Eng. Yosef Soliman](https://github.com/drwatson99)**<br>
研发贡献者 | 数据集收集与模型测试

## [洽谈试点](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml)

如需开展试点或技术交流，请在 GitHub 公开议题中介绍使用场景、相机型号和运行条件。请勿公开录像、视频流地址、登录凭据或精确位置。
