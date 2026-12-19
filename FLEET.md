# Map and fleet · الخريطة والأسطول

## الاستخدام

1. افتح **الخريطة والأسطول** بجانب الفيديو. ابحث عن الوحدة أو اخترها من القائمة. اضغط الزر نفسه للعودة إلى أدوات التحليل.
2. افتح **تعديل الوحدة** لإدخال اسمها وعنوان البث ومنفذ استقبال البيانات ثم احفظ. تستطيع استيراد ملف JSON للجلسة أو تصديره. يحمي Windows روابط البث للحساب الحالي عند الحفظ. يستبعد التصدير روابط البث الشبكي ويحتفظ بعناوين القياس عن بعد. راجع [ملاحظات الترقية](SECURITY.md).
3. اضغط **اتصال** لاستقبال بيانات الوحدة. شغّل تحليل الفيديو من أدوات التحليل. مسار الطائرة وموقعها يخصّان بيانات الاتصال الحالية، وقد لا يتوافقان مع زمن أي فيديو مسجّل. إذا أصبحت البيانات قديمة فلا تعتمد على آخر إحداثيات ظاهرة.
4. الخريطة الأساسية محلية. عند اختيار **شوارع** يتلقى OpenStreetMap نطاق الخريطة الظاهر. يمكنك سحب الخريطة وتكبيرها واختيار علامة الطائرة. المواقع في صور الدليل تجريبية.
5. أنهِ الاتصال عند الانتهاء. الواجهة تستقبل البيانات فقط. اختُبر الاتصال بمحاكاة محلية ولم يُختبر بطائرة فعلية.

![واجهة زمام بالعربية مع مواقع تجريبية](docs/images/yamm-ar.png)

## Operation

1. Toggle **Map and fleet** beside the video. Search by unit name or select a marker. Toggle back to the analysis controls without closing the window.
2. Choose **Edit unit**. Set a name, authorized video source and telemetry address. Save edits locally. You can import JSON for the current session or export the table. Windows protects stream URLs for the current account on save. Exports omit network video URLs but retain telemetry endpoints. See [upgrade notes](SECURITY.md).
3. Choose **Connect** for telemetry. Start video analysis separately. The map shows live reports and recent positions, even when the video is a recording. Do not assume time alignment. A stale position is historical.
4. Drag to pan, zoom or center on a selected unit. The coarse land map is available offline. Enable **Streets** only if sharing the visible area with [OpenStreetMap](https://www.openstreetmap.org/copyright) is acceptable. The guide uses simulated positions.
5. Disconnect when finished. The application receives MAVLink data and does not issue flight commands. Tests used local simulation. Real hardware and field conditions require separate verification.

### Link examples

| Transport | Address | Meaning |
|---|---|---|
| UDP | `udpin:127.0.0.1:14550` | Listen on a local address and port |
| TCP | `tcp:localhost:5760` | Receive from an existing server |
| Serial | `COM3` | Select a local port and the matching baud rate |

Use distinct endpoints per unit and a trusted network. The list stores up to 50 entries. The video pane analyzes one selected stream at a time. Enter an address for each source you use. Disconnect before switching fleet files.
