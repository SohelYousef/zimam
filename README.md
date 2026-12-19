# ZIMAM · زمام

**Drone video analysis for wildfires, water rescue and land search and rescue**

[Sohel Yousef](https://github.com/SohelYousef) · Founder & Technical Lead of ZIMAM　／　**v2.2.1** · Windows installer

[العربية](guides/ar.md)　·　[English](guides/en.md)　·　[简体中文](guides/zh.md)　·　[Deutsch](guides/de.md)　·　[Français](guides/fr.md)　·　[Italiano](guides/it.md)　·　[Español](guides/es.md)

[**Explore the illustrated site**](https://sohelyousef.github.io/zimam/)　·　[**Get the release**](https://github.com/SohelYousef/zimam/releases/tag/v2.2.1)　·　[**Discuss a pilot**](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml)

ZIMAM helps drone operators, forestry teams, water rescue researchers and ground search teams review aerial video on a local Windows workstation. Open a file, connect a camera or use an authorized RTSP stream. Inspect detections in context and acknowledge requests in the review log.

زمام برنامج لتحليل فيديو الطائرات المسيّرة محليًا. يحدّد **سديم** الدخان واللهب في مشاهد حرائق الغابات، ويشير **يم** إلى حالات محتملة تحتاج لمراجعة فرق الإنقاذ المائي. يساعد **أثر** فرق البحث البري في مراجعة المواقع المحتملة للأشخاص بين الأشجار وفي الجبال. [شاهد الشرح المصوّر بالعربية](https://sohelyousef.github.io/zimam/ar/).

[![Sadeem S13 marks two flames separately from a smoke plume in a moving drone recording](docs/images/sadeem-en.png)](https://sohelyousef.github.io/zimam/)

## [Download for Windows · تحميل زمام لويندوز](https://github.com/SohelYousef/zimam/releases/download/v2.2.1/ZIMAM-Setup-2.2.1-x64.exe)

**Windows 10/11 x64** · Run the online EXE and select **Install**. It sets up a private CPU runtime and all three models. Allow about 562 MB of downloads and 4 GB of free storage. No manual Python installation. Open **ZIMAM Desktop** from Start to analyze local video offline. Setup 2.2.1 installs the tested v2.2.0 application. The installer is unsigned. [Installation, checksums and source](windows/README.md) · [Release](https://github.com/SohelYousef/zimam/releases/tag/v2.2.1)

شغّل ملف التثبيت واختر «العربية» ثم «تثبيت». سيحمّل البرنامج كل المتطلبات تلقائياً مرة واحدة. افتح **ZIMAM Desktop** من قائمة ابدأ. يعمل تحليل الفيديو المحلي دون إنترنت. رقم المثبّت 2.2.1، وإصدار برنامج التحليل 2.2.0.

## Athar A02 and security updates in 2.2.0

[![Athar flags possible people during a recorded rescue exercise in Cyprus](docs/images/athar-en.png)](ATHAR.md)

Athar combines person detection with camera motion compensation. On 234 annotated forest frames it matched 92 boxes, compared with 31 for A01. When less than 20% of a person was visible, A02 matched only 3 of 34 frames. Some footage informed development. On the final time-separated intervals, A02 matched 15 of 63 boxes and A01 matched none. Both checkpoints ship with this release. [Methods, credits and limitations](ATHAR.md) · [Results CSV](docs/results/athar-a02.csv)

**Upgrading from v2.1.0?** Extract to a fresh folder. Windows protects saved RTSP URLs for the current user. Fleet exports omit network video URLs. Keep older plaintext files private. [Read the security and migration notes](SECURITY.md).

## Evaluate drone video with your team

- [Early wildfire detection with drones and AI](https://sohelyousef.github.io/zimam/wildfire-detection/) · Compare repeat requests and time from first visible smoke to the first alert.
- [Water rescue and signs of drowning](https://sohelyousef.github.io/zimam/water-rescue/) · Check how glare affects swimmer tracking and missed gestures.
- [كشف حرائق الغابات](https://sohelyousef.github.io/zimam/ar/wildfire-detection/) · [رصد مؤشرات الغرق](https://sohelyousef.github.io/zimam/ar/water-rescue/)

Each guide includes a downloadable trial worksheet in seven languages. Keep operational footage and personal details private.

## Sadeem S13 · Wildfire monitoring

In this frame the operator can inspect two flame regions inside a larger smoke track. S13 reuses S12's camera motion compensation and light smoke recovery. It adds a flame classifier, a smoke versus fog check and spatial grouping of repeat requests. New requests produce one to four short pulses on Windows. The score controls loudness and cadence. Related updates stay in the log without sounding again.

| Archived comparison | Original v1 | S12 | S13 |
|---|---:|---:|---:|
| Positive clips with a request out of 10 | 7 | 10 | 10 |
| False requests across 8 negative clips | 4 | 1 | 1 |
| Clips with a request out of 50 | 29 | 35 | 35 |
| Total review requests | 97 | 73 | **42** |

S13 reduced the request count by **42.5%** relative to S12 and flagged the same 35 clips. On one 131-second recording, the first request remained at 20.35 seconds and the count fell from eight to one. The primary flame matched 11 of 15 selected references at IoU ≥ 0.50. The archive combines training, development and evaluation footage. These results describe that archive only. Repeated alerts, missed flames and confusion with steam remain possible.

[All 13 versions](guides/en.md) · [650 clip/version records](docs/results/all-versions.csv) · [Method and sources](RESEARCH.md) · [S13 technical report in Arabic](zimam-v2/S13.ar.md)

## Yamm Y11 · Water rescue and fleet map

Open **Map and fleet** beside the video. Search up to 50 entries, select a unit, edit its stream and receive its position, recent route and battery data. Toggle the panel to return to analysis. Both launchers use one window. The screenshot uses simulated positions.

[![Yamm Y11 with the local map and three simulated drone positions beside recorded video](docs/images/yamm-en.png)](docs/images/yamm-en.png)

Y11 recovered the same tracking ID after **20 of 37** short gaps, up from 11 with Y10. In bright conditions it recovered only 2 of 8. Both versions flagged 24 of 27 annotated arm-raise intervals. The median delay for those 24 was 1.5 seconds. The comparison includes training footage. Use at least 1400 × 700 video for Y11 recovery. Smaller frames use the Y10 baseline.

[All 11 versions](docs/results/yamm-y11.csv) · [Evaluation limits and credits](RESEARCH.md) · [Map and fleet guide](FLEET.md)

> **Human review is essential.** This research prototype can miss incidents or raise false alarms. Do not rely on it alone for emergency response, dispatch or any decision about a person's safety.

## Run the desktop application

**Developer ZIP for v2.2.0** · Install 64-bit Python 3.11–3.13 with the `python` command available. Extract [the Windows package](https://github.com/SohelYousef/zimam/releases/download/v2.2.0/ZIMAM-2.2.0-Windows.zip) to a fresh writable folder. Run `Install-ZIMAM.cmd` once with internet access, then open `ZIMAM.cmd`. Allow several GB for dependencies. The package contains source code, model components and launch scripts. Python and PyTorch are installed separately.

**Manual setup** · Use 64-bit Windows with Git and Python 3.11–3.13. The development workstation used Python 3.13. For GPU support select a matching PyTorch and torchvision build for your hardware using the [PyTorch installer guide](https://pytorch.org/get-started/locally/). In PowerShell, start from a directory where you want the checkout.

~~~powershell
git clone --branch v2.2.0 https://github.com/SohelYousef/zimam.git
cd zimam
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: torch==2.14.1 torchvision==0.29.1
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r zimam-v2/requirements-display.txt
.\.venv\Scripts\python.exe setup_models.py
.\.venv\Scripts\python.exe zimam/ZIMAM_V2.pyw
~~~

If you downloaded the source ZIP, extract it, enter the folder containing `setup_models.py` and start at the virtual environment step. The setup verifies the checkpoints and downloads [DINOv2 Small](https://huggingface.co/facebook/dinov2-small) once (88 MB). For an existing verified file, use `setup_models.py --dino PATH_TO_MODEL.safetensors`. Models stay in memory between videos. Choose a language, a module and your own video. The development previews, raw footage, flight logs, private fleet settings and local map cache are excluded.

The desktop uses **Athar A02** for land search, **Yamm Y11** for water and **Sadeem S13** for wildfire. S12 remains selectable. Playback and inference run at different rates. The built-in map works offline by default. Enabling **Streets** sends the visible map area to OpenStreetMap. The app receives telemetry on request and does not send flight commands. Keep telemetry addresses and exported unit details private.

[Listen at 25%](docs/audio/alert-25.wav) · [55%](docs/audio/alert-55.wav) · [78%](docs/audio/alert-78.wav) · [95%](docs/audio/alert-95.wav)

## Research and collaboration

For an evaluation, [open a pilot enquiry](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml) with the operating environment, camera and the metric you want to test. GitHub issues are public. Keep personal information, footage, locations and credentials private.

**Project owner**

**[Sohel Yousef](https://github.com/SohelYousef)**<br>
Founder & Technical Lead of ZIMAM<br>
Principal Software Developer & Principal Researcher<br>
Applied Artificial Intelligence, Computer Vision & Intelligent Systems

**Contributors**

**[Soliman Soliman](https://github.com/solimansolimanss)**<br>
Legal Researcher & AI Ethics and Compliance Lead<br>
Research and Development Contributor | Dataset Collection & Model Testing

**[Eng. Yosef Soliman](https://github.com/drwatson99)**<br>
Research and Development Contributor | Dataset Collection & Model Testing

[Credits](CONTRIBUTORS.md) · [Release history](CHANGELOG.md) · [Project documentation](zimam-v2/README.md) · [Dependency and dataset notices](RESEARCH.md)

© 2026 Sohel Yousef · ZIMAM. Contact the project owner about use and collaboration. Third-party components retain their own terms.
