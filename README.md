# ZIMAM · زمام

**Drone video analysis for wildfire smoke, flame detection and water rescue**

[Sohel Yousef](https://github.com/SohelYousef) · Founder & Technical Lead of ZIMAM　／　**v2.0.0** · Research release

[العربية](guides/ar.md)　·　[English](guides/en.md)　·　[简体中文](guides/zh.md)　·　[Deutsch](guides/de.md)　·　[Français](guides/fr.md)　·　[Italiano](guides/it.md)　·　[Español](guides/es.md)

[**Explore the illustrated site**](https://sohelyousef.github.io/zimam/)　·　[**Get the release**](https://github.com/SohelYousef/zimam/releases/tag/v2.0.0)　·　[**Discuss a pilot**](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml)

ZIMAM helps drone operators, forestry teams and water rescue researchers review aerial video on a local Windows workstation. Open a file, connect a camera or use an authorized RTSP stream. Inspect detections in context and acknowledge requests in the review log.

زمام برنامج لتحليل فيديو الطائرات المسيّرة محليًا. يحدّد **سديم** الدخان واللهب في مشاهد حرائق الغابات، ويشير **يم** إلى حالات محتملة تحتاج لمراجعة فرق الإنقاذ المائي. [شاهد الشرح المصوّر بالعربية](https://sohelyousef.github.io/zimam/ar/).

[![Sadeem S13 marks two flames separately from a smoke plume in a moving drone recording](docs/images/sadeem-en.png)](https://sohelyousef.github.io/zimam/)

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

## Yamm V1 · Water rescue review

The recorded preview below shows a surfer and a weak possible distress signal. Inspect adjacent frames before interpreting a box. A model score does not establish that someone is drowning.

[![Yamm recorded preview with a surfer, model scores and the operator review log](docs/images/yamm-en.png)](docs/images/yamm-en.png)

> **Human review is essential.** This research prototype can miss incidents or raise false alarms. Do not rely on it alone for emergency response, dispatch or any decision about a person's safety.

## Run the desktop application

Use 64-bit Windows with Git and Python 3.11–3.13. The development workstation used Python 3.13. For GPU support select a matching PyTorch and torchvision build for your hardware using the [PyTorch installer guide](https://pytorch.org/get-started/locally/). In PowerShell, start from a directory where you want the checkout.

~~~powershell
git clone --branch v2.0.0 https://github.com/SohelYousef/zimam.git
cd zimam
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision
.\.venv\Scripts\python.exe -m pip install -r zimam-v2/requirements-display.txt
.\.venv\Scripts\python.exe setup_models.py
.\.venv\Scripts\python.exe zimam/ZIMAM_V2.pyw
~~~

If you downloaded the source ZIP, extract it, enter the folder containing `setup_models.py` and start at the virtual environment step. The setup verifies the checkpoints and downloads [DINOv2 Small](https://huggingface.co/facebook/dinov2-small) once (88 MB). For an existing verified file, use `setup_models.py --dino PATH_TO_MODEL.safetensors`. Models stay in memory between videos. Choose a language, a module and your own video. The development previews, raw footage, flight logs, private fleet settings and local planner installation are excluded.

The desktop defaults to Sadeem S13. S12 is selectable. The command-line replay retains its earlier defaults. On a 30 fps recording the viewer typically samples about three frames per second for inference while displaying the intervening frames. Playback speed and analysis throughput are separate measurements.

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
