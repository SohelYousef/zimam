# ZIMAM Desktop for Windows · Setup 2.2.1

[Download ZIMAM-Setup-2.2.1-x64.exe](https://github.com/SohelYousef/zimam/releases/download/v2.2.1/ZIMAM-Setup-2.2.1-x64.exe) · [Release and checksums](https://github.com/SohelYousef/zimam/releases/tag/v2.2.1)

## التثبيت

حمّل ملف EXE وشغّله واختر «العربية» ثم «تثبيت». أول مرة تحتاج إنترنت ومساحة فارغة 4 غيغابايت. يجلب المثبّت المكونات تلقائياً ضمن حسابك من دون تثبيت بايثون يدوياً. وافق على مكوّن Visual C++ إذا طلبه ويندوز وتأكد أن الناشر Microsoft. بعد الفحص افتح **ZIMAM Desktop** من قائمة ابدأ. يعمل تحليل الفيديو المحلي دون إنترنت. رقم المثبّت 2.2.1 ورقم واجهة التحليل 2.2.0. راجع النتائج بشرياً.

## Install

1. Use a recent Intel or AMD x64 PC running Windows 10 22H2 or Windows 11, with .NET Framework 4.8 and 4 GB of free storage. The CPU build does not require NVIDIA drivers. Hardware and Windows editions vary. Testing covered one Windows 11 x64 system. Windows on ARM, 32-bit Windows, older processors, Windows S mode and N editions without media features are unverified.
2. Compare the file hash with the release using `Get-FileHash .\ZIMAM-Setup-2.2.1-x64.exe -Algorithm SHA256`. The EXE is unsigned. Windows may show an unknown publisher warning. Only obtain the installer from the official release. Review its source and check the digest before running it. Do not turn off security controls.
3. Choose English or Arabic and click **Install**. Setup retrieves about 562 MB over HTTPS, with an additional 26 MB for the Microsoft Visual C++ x64 runtime when needed. That separate Microsoft installer may ask for permission. Setup resumes incomplete downloads and verifies SHA-256 digests before using them. If a download stops, reopen the same installer. Keep it open during model checks.
4. Launch **ZIMAM Desktop** from Start or the optional desktop shortcut. Local analysis works offline. Opening online maps or network streams still needs connectivity. Choose any of the seven languages inside the application. This release adds Windows packaging around the v2.2.0 application. The window shows 2.2.0. Model versions are unchanged.
5. Remove the program through Windows **Settings → Apps → Installed apps → ZIMAM Desktop** after closing the application. Personal fleet settings are retained. The uninstaller preserves modified files and local caches under a Saved-2.2.1 folder with a unique suffix when needed. Legacy project folders are separate. See [security and migration guidance](../SECURITY.md).

## Technical details

- The small public EXE contains the installer, launcher, a [locked manifest](packages.tsv) and installation scripts. It retrieves the [existing ZIMAM application](https://github.com/SohelYousef/zimam/releases/tag/v2.2.0), [CPython embedded runtime](https://www.python.org/downloads/windows/), pinned Windows wheels from PyPI, [DINOv2 Small](https://huggingface.co/facebook/dinov2-small) and the [Microsoft runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) as needed. Network requests go directly to the respective hosts and their delivery networks. The installer does not need a GitHub account or a package manager.
- The private runtime uses an isolated search path. It leaves the global PATH, Python environments and existing ZIMAM folders unchanged. Installation runs synthetic CPU checks on Athar A02, Sadeem S13 and Yamm Y11 before registration. The program and shortcut live under the current user. Setup logs and partial downloads are in `%LOCALAPPDATA%\ZIMAM Setup\2.2.1`. Redact personal paths before sharing logs.
- For GPU acceleration, use the [developer installation](../README.md) with a compatible PyTorch build. This CPU installer can be slower on high-resolution footage. Human review remains essential.
- © 2026 Sohel Yousef · ZIMAM. Project ownership and [contributor credits](../CONTRIBUTORS.md) remain unchanged. Third-party terms apply separately, including [Ultralytics](https://www.ultralytics.com/license) and [PyQt](https://www.riverbankcomputing.com/software/pyqt/intro). This installer grants no additional commercial or redistribution permissions. Review all applicable licenses before deployment or redistribution.

## Build and smoke test

Run `.\build.ps1` from this folder in Windows PowerShell or PowerShell 7 with the .NET Framework compiler installed. The build uses the Windows compiler and the project mark. The output is `dist\ZIMAM-Setup-2.2.1-x64.exe`. The build does not require any API keys. Compiler timestamps can change the binary hash.

Use `Start-Process .\dist\ZIMAM-Setup-2.2.1-x64.exe -ArgumentList '--test' -Wait -PassThru` for an installation without desktop registration. It requires the Microsoft runtime to be available and leaves its isolated folder under the setup log directory for inspection. Run its `rt\python.exe -I -B -X utf8 desktop.py --test-window` from that folder to check Qt and the worker. Success returns exit code 0. Production installs are under `%LOCALAPPDATA%\Programs\ZIMAM\2.2.1`.
