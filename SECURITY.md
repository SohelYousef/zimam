# Security and safe upgrades

The [v2.2.1 Windows installer](windows/README.md) verifies its downloads and sets up the existing desktop in its own directory. Verify the EXE against its GitHub release digest before use. It is unsigned. The ZIP steps below apply to the developer package.

Use [ZIMAM v2.2.0](https://github.com/SohelYousef/zimam/releases/tag/v2.2.0) for current testing. Earlier builds remain available for comparison and do not receive these changes automatically.

## Upgrade on Windows

1. Download the Windows ZIP and SHA256SUMS.txt from the official release. Compare the ZIP with `Get-FileHash .\ZIMAM-2.2.0-Windows.zip -Algorithm SHA256`. Compare the displayed digest with the one on the release page as well. A digest helps identify unexpected changes. It does not authenticate a compromised publisher.
2. Extract into a fresh user-writable directory and run Install-ZIMAM.cmd. Avoid reusing the old environment. Keep the executable directory and the model folders writable only by trusted users.
3. For an existing fleet, keep a private backup. Review imported names and addresses before connecting. Saving an edit writes the current table to local application settings. This protects the saved stream URLs under the signed-in Windows account. Confirm that your feeds reopen. A previously exported file or an earlier fleet file in a different location keeps its original contents.
4. Only use the new **Export** for a separate, shareable configuration. It omits network video URLs, including their passwords and query parameters, and keeps camera numbers. It still includes unit names, telemetry addresses and baud rates. Inspect those before sharing. Do not copy passwords into names. Old versions cannot read protected streams.

## Scope of the changes

- Local stream protection uses [Windows DPAPI](https://learn.microsoft.com/en-us/windows/win32/api/dpapi/nf-dpapi-cryptprotectdata) with user scope. The app cancels a protected save if DPAPI fails. Processes running under the same account may be able to access the streams. This does not encrypt network traffic. Use an isolated trusted network and secure streams where supported. Rotate credentials previously shared in plaintext.
- Input checks limit fleet and preview metadata, validate connection fields, and reject UNC paths in the desktop file selector. Use trusted video files and sources. Third-party decoders still process the input. Telemetry remains receive-only and does not verify the identity of a sender.
- Setup pins the expected model manifests, checks SHA-256 digests and limits the DINOv2 download to the expected byte length. It refuses to overwrite a different model. Use the original release files. PyTorch checkpoints can contain executable objects. Never substitute untrusted weights, code or plugins.
- Updated Pillow from 11.2.1 to 13.0.0. Removed the Transformers 4.56.2 runtime dependency. A fixed PyTorch inference module reads the verified DINOv2 Small safetensors weights for Sadeem and Yamm. The application worker disables automatic model installation. The setup step still uses the network.
- Checks cover the published paths and selected dependencies. Third-party advisories can change, and this work does not certify the product or its use for safety decisions.

## Release checks

The [Windows resolution snapshot](docs/results/windows-packages.csv) lists 42 runtime packages selected for 64-bit Windows with CPython 3.13 at release preparation. The [PyPI release-specific JSON API](https://docs.pypi.org/api/json/) returned no active advisory records for those versions when checked. The earlier Pillow and Transformers pins had advisory records. This is a point-in-time package metadata check. It cannot establish exploitability, cover every bundled native component or predict future dependency resolutions. GPU wheels, other Python versions and subsequent installations may differ.

Check the model digests after installation with the setup command. For a local inference check using generated zero-valued frames, run `python -B tools/check_models.py`. This needs the installed runtime and all verified models. It opens no camera and starts no telemetry receiver.

## How to report a security issue

Use [private vulnerability reporting](https://github.com/SohelYousef/zimam/security/advisories/new) if the option is available. Otherwise contact the [maintainer](https://github.com/SohelYousef) privately. Include the release version, platform and a redacted description. Never post credentials, operational video or locations in an issue.

## التحديث الآمن

ثبّت الإصدار في مجلد جديد وتحقق من البصمة. عند حفظ تعديل على الأسطول يحمي Windows روابط البث للحساب الحالي. استعمل ملفاً منفصلاً للتصدير. تُحذف منه روابط البث الشبكي وتبقى أسماء الوحدات وعناوين القياس عن بعد. راجعها قبل المشاركة. قد تحتوي ملفات الإصدارات السابقة على كلمات مرور صريحة. لا تُنشر هذه الملفات وغيّر أي كلمة مرور سبق كشفها. لا يضمن التحديث سلامة شبكة الاتصال أو دقة اكتشاف حالات الطوارئ.
