[English](en.md) · [العربية](ar.md) · [简体中文](zh.md) · [Deutsch](de.md) · [Français](fr.md) · [Italiano](it.md) · [Español](es.md)

# ZIMAM v2 · AI for wildfire detection and water rescue by drone

ZIMAM helps drone operators review smoke, flames and possible signs of drowning in aerial video. Compare results and plan a trial with your rescue team.

[Explore the release](https://github.com/SohelYousef/zimam/releases/tag/v2.2.1) · [Propose a pilot](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml) · [ZIMAM ↗](https://sohelyousef.github.io/zimam/)

[Wildfire smoke and flame detection](https://sohelyousef.github.io/zimam/wildfire-detection/) · [Signs of drowning and swimmer tracking](https://sohelyousef.github.io/zimam/water-rescue/)

## Sadeem S13 · Smoke and flame tracking

In this frame, Sadeem S13 draws two flame boxes inside a larger smoke region. It checks light smoke against fog, compensates for camera motion and links repeated observations to an incident. The first request stays in the log while matching updates remain silent.

![Smoke and flame tracking](../docs/images/sadeem-en.png)

## Yamm Y11 · Water rescue and fleet map

Yamm Y11 recovered the same tracking ID after 20 of 37 gaps, up from 11 with Y10. The archive includes training footage. A score cannot confirm drowning. Open Map and fleet beside the video to inspect up to 50 units. The positions shown here are simulated. The optional Streets layer shares the visible map area with OpenStreetMap.

[Yamm V1 → Y11 · CSV](../docs/results/yamm-y11.csv)

![Water rescue and fleet map](../docs/images/yamm-en.png)

## Athar A02 · Land search and rescue with drones

Athar flags possible people in forest and mountain footage. It compensates for drone movement and compares motion inside a candidate box with its surroundings. Operators must review the full video, including frames without boxes.

In 234 labelled forest frames, A02 matched 92 boxes and A01 matched 31 at IoU ≥ 0.50. Only 3 of 34 cases with less than 20% visibility matched. Some clips informed development. The final time-separated test scored 15 of 63 for A02 and 0 for A01.

![Athar A02 in the desktop app during a recorded rescue exercise in Cyprus](../docs/images/athar-en.png)

[Comparison · CSV](../docs/results/athar-a02.csv)

Windows protects saved stream URLs for the current user. Fleet exports omit stream URLs. Older files may still contain credentials. Keep them private.

[Security and upgrade notes](../SECURITY.md)

## From recording to review

Pick a local recording, camera or authorized RTSP stream. Models load at startup and stay in memory between sessions. Choose automatic processing, CPU or CUDA. Each source starts with a fresh tracking history.

Playback and analysis run separately. New alerts sound one to four pulses according to the score. Muting the sound keeps the review log intact.

Alert samples　[25%](../docs/audio/alert-25.wav) · [55%](../docs/audio/alert-55.wav) · [78%](../docs/audio/alert-78.wav) · [95%](../docs/audio/alert-95.wav)

## What changed across 13 versions?

We compared 50 clips and 4,689 samples using stored results for earlier versions. S12 and S13 both raised requests in the same 35 clips. S13 reduced requests from 73 to 42 through grouping. One false request remained across eight negative clips.

On one 131-second recording the first request stayed at 20.35 seconds. Requests fell from eight to one. The primary flame matched 11 of 15 selected reference boxes at IoU ≥ 0.50. Playback reached 29.9 fps on the test PC.

> The archive includes development and training material. Counts do not measure field accuracy. Steam may resemble smoke, nearby incidents can merge and fast movement can break a track. A trained operator must check each alert. Never rely on this prototype alone for emergency decisions.

|Version|Positive clips / 10|False requests|Clips / 50|Requests|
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

[Download data](../docs/results/all-versions.csv)

## Release notes

- **v1** · Original detector and review log
- **S02 → S03** · Fine-tuning and varied aerial footage
- **S04** · Motion and smoke direction
- **S05** · Scene classification
- **S06 → S07** · Regional boxes and clouds
- **S08** · Motion and spatial features
- **S09** · Separate smoke and steam regions
- **S10** · Tracking during camera motion
- **S11** · Box filtering and faster processing
- **S12** · Light smoke recovery
- **S13** · Flame boxes, fog checks and incident grouping

## Try it on Windows

[Download for Windows · EXE](https://github.com/SohelYousef/zimam/releases/download/v2.2.1/ZIMAM-Setup-2.2.1-x64.exe)

The EXE sets up a private CPU runtime and all three models on Windows 10 or 11 x64. Allow 4 GB of free space and about 562 MB of downloads once. No manual Python setup. Local video works offline.

### Developer setup

Use Python 3.11–3.13 and a compatible PyTorch and torchvision pair. Run these commands in PowerShell. The setup checks hashes and downloads DINOv2 Small once (88 MB). Use your own footage. Training videos and fleet settings are excluded. On Windows you can also extract the release ZIP, run Install-ZIMAM.cmd once and open ZIMAM.cmd.

~~~powershell
git clone --branch v2.2.0 https://github.com/SohelYousef/zimam.git
cd zimam
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: torch==2.14.1 torchvision==0.29.1
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r zimam-v2/requirements-display.txt
.\.venv\Scripts\python.exe setup_models.py
.\.venv\Scripts\python.exe zimam/ZIMAM_V2.pyw
~~~

## Project owner

**[Sohel Yousef](https://github.com/SohelYousef)**<br>
Founder & Technical Lead of ZIMAM<br>
Principal Software Developer & Principal Researcher<br>
Applied Artificial Intelligence, Computer Vision & Intelligent Systems

## Contributors

**[Soliman Soliman](https://github.com/solimansolimanss)**<br>
Legal Researcher & AI Ethics and Compliance Lead<br>
Research and Development Contributor | Dataset Collection & Model Testing

**[Eng. Yosef Soliman](https://github.com/drwatson99)**<br>
Research and Development Contributor | Dataset Collection & Model Testing

## [Propose a pilot](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml)

For a technical enquiry or evaluation, describe your use case, camera type and operating conditions in a public GitHub issue. Keep footage, stream addresses, credentials and precise locations private.
