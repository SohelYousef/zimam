# ZIMAM v2.2.1 · Windows installer

- Install the existing v2.2.0 desktop, a private CPU runtime and verified models with one [Windows x64 setup EXE](windows/README.md). Local video review works offline after setup.
- Verify digests, resume downloads, check all three models, add shortcuts and register removal in Windows Settings for the current account.
- Publish install instructions in the seven supported languages. The public EXE retrieves third-party components from upstream. Model weights, training results and project licensing are unchanged.

# ZIMAM v2.2.0 · Athar and security updates

- Add [Athar A02](ATHAR.md) and its A01 baseline, camera motion compensation, seven interface languages and annotated comparison results.
- Protect locally saved RTSP URLs with Windows DPAPI. Exclude network video URLs from fleet exports. Validate imported connection fields, reject desktop UNC file inputs and bound metadata reads.
- Pin model manifests, limit the DINOv2 download, disable automatic runtime installation and check both Athar checkpoints. Update Pillow and remove the runtime Transformers dependency.
- Keep Sadeem S13, S12 and Yamm Y11. See [security and upgrade guidance](SECURITY.md).

# ZIMAM v2.1.0 · Yamm Y11 and integrated fleet map

- Review video and the map in one desktop window. The earlier launcher opens the same application.
- Search, edit and export up to 50 units. Connect manually for read-only MAVLink positions, route and battery. Offline map by default, optional street tiles.
- Yamm Y11 links tracks across short gaps. Same-ID returns rose from 11 to 20 in 37 archived gaps. Arm-raise requests stayed at 24/27. See [evaluation limits](RESEARCH.md).
- Keep Sadeem S13 and S12, resident models and seven interface languages. Add Windows setup and launch scripts, illustrated guides and an [11-version comparison](docs/results/yamm-y11.csv).

# ZIMAM v2.0.0 · Sadeem S13 and Yamm V1

This research release brings wildfire smoke and flame detection and water rescue review into one Windows desktop application.

- Inspect separate smoke and flame boxes, review fog and steam confusions, and follow tracks as the camera moves.
- Keep the first review request visible while matching observations update the log silently. New requests use score-dependent sound and a mute control.
- Switch between S13, S12 and Yamm V1. Reuse models across files, cameras and authorized RTSP streams.
- Explore seven illustrated guides, the 13-version comparison, 650 clip/version records, tests and research scripts.

**Archived results.** S12 and S13 both flagged 35 of 50 clips. Requests fell from 73 to 42 with grouping. One false request remained on eight negative clips. Training and development footage is included in this comparison. Human review remains essential.

**Start here** · [Windows setup](https://github.com/SohelYousef/zimam#run-the-desktop-application) · [Research notes](https://github.com/SohelYousef/zimam/blob/main/RESEARCH.md) · [Pilot enquiries](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml)

Use the source ZIP or the v2.0.0 tag for the desktop application. Run `setup_models.py` to verify the included weights and obtain DINOv2 Small. The separate historical checkpoint archives are optional. Private recordings and fleet settings are excluded.

[العربية](https://sohelyousef.github.io/zimam/ar/) · [English](https://sohelyousef.github.io/zimam/) · [简体中文](https://sohelyousef.github.io/zimam/zh/) · [Deutsch](https://sohelyousef.github.io/zimam/de/) · [Français](https://sohelyousef.github.io/zimam/fr/) · [Italiano](https://sohelyousef.github.io/zimam/it/) · [Español](https://sohelyousef.github.io/zimam/es/)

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

![Sadeem S13 in ZIMAM](https://raw.githubusercontent.com/SohelYousef/zimam/v2.0.0/docs/images/sadeem-en.png)
