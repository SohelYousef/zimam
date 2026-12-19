[English](en.md) · [العربية](ar.md) · [简体中文](zh.md) · [Deutsch](de.md) · [Français](fr.md) · [Italiano](it.md) · [Español](es.md)

# ZIMAM v2 · KI für Waldbrandfrüherkennung und Wasserrettung mit Drohnen

ZIMAM hilft Drohnenteams, Rauch, Flammen und Anzeichen für Ertrinken zu erkennen. Prüfen Sie die Ergebnisse und testen Sie eigene Aufnahmen.

[Zur Veröffentlichung](https://github.com/SohelYousef/zimam/releases/tag/v2.2.1) · [Pilotversuch anfragen](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml) · [ZIMAM ↗](https://sohelyousef.github.io/zimam/de/)

[Rauch und Flammen im Wald erkennen](https://sohelyousef.github.io/zimam/de/waldbranderkennung/) · [Schwimmer verfolgen und Anzeichen für Ertrinken prüfen](https://sohelyousef.github.io/zimam/de/wasserrettung/)

## Sadeem S13 · Rauch und Flammen verfolgen

In diesem Bild markiert Sadeem S13 zwei Flammen innerhalb einer größeren Rauchfläche. Das Modell unterscheidet dünnen Rauch von Nebel, gleicht Kamerabewegungen aus und ordnet wiederholte Beobachtungen demselben Ereignis zu. Die erste Meldung bleibt im Protokoll. Weitere zugehörige Einträge bleiben stumm.

![Rauch und Flammen verfolgen](../docs/images/sadeem-de.png)

## Yamm Y11 · Wasserrettung und Flottenkarte

Yamm Y11 stellte nach 20 von 37 Unterbrechungen dieselbe Spur-ID wieder her, Y10 nach 11. Der Vergleich enthält Trainingsvideos. Ein Modellwert kann Ertrinken nicht bestätigen. Unter „Karte und Flotte“ lassen sich neben dem Video bis zu 50 Drohnen einsehen. Die angezeigten Positionen sind simuliert. Die optionale Straßenansicht übermittelt den sichtbaren Kartenausschnitt an OpenStreetMap.

[Yamm V1 → Y11 · CSV](../docs/results/yamm-y11.csv)

![Wasserrettung und Flottenkarte](../docs/images/yamm-de.png)

## Athar A02 · Suche und Rettung an Land mit Drohnen

Athar markiert mögliche Personen in Wald- und Bergaufnahmen. Es gleicht die Drohnenbewegung aus und vergleicht die Bewegung im Rahmen mit der Umgebung. Prüfen Sie das gesamte Video, auch Bilder ohne Markierung.

Bei IoU ≥ 0,50 traf A02 in 92 von 234 Waldbildern, A01 in 31. Bei weniger als 20 % Sichtbarkeit gelangen nur 3 von 34 Treffern. Einige Clips dienten der Entwicklung. Im letzten Test mit getrennten Zeitabschnitten traf A02 in 15 von 63 Bildern, A01 in keinem.

![Athar A02 zeigt die Aufnahme einer Rettungsübung auf Zypern](../docs/images/athar-de.png)

[Vergleich · CSV](../docs/results/athar-a02.csv)

Windows schützt gespeicherte Stream-Adressen für das aktuelle Konto. Flottenexporte enthalten diese Adressen nicht. Ältere Dateien können Zugangsdaten enthalten. Halten Sie sie vertraulich.

[Sicherheit und Aktualisierung](../SECURITY.md)

## Vom Video zur Prüfung

Wählen Sie eine lokale Datei, eine Kamera oder einen autorisierten RTSP-Stream. Die Modelle werden beim Start geladen und bleiben im Speicher. Zur Auswahl stehen Automatik, CPU und CUDA. Die Objektverfolgung beginnt für jede Quelle neu.

Wiedergabe und Analyse laufen getrennt. Je nach Bewertung ertönen ein bis vier Signale. Beim Stummschalten bleiben die Einträge im Protokoll erhalten.

Hörproben　[25%](../docs/audio/alert-25.wav) · [55%](../docs/audio/alert-55.wav) · [78%](../docs/audio/alert-78.wav) · [95%](../docs/audio/alert-95.wav)

## Was hat sich in 13 Versionen geändert?

Wir verglichen 50 Clips mit 4.689 Stichproben anhand der gespeicherten Ergebnisse früherer Versionen. S12 und S13 meldeten dieselben 35 Clips. Durch die Gruppierung sank die Zahl der Prüfanforderungen von 73 auf 42. Bei acht negativen Clips blieb eine Fehlmeldung.

In einer 131 Sekunden langen Aufnahme erschien die erste Meldung weiterhin nach 20,35 Sekunden. Die Zahl der Meldungen sank von acht auf eine. Die Hauptflamme stimmte bei IoU ≥ 0,50 mit 11 von 15 ausgewählten Referenzrahmen überein. Die Wiedergabe erreichte 29,9 Bilder pro Sekunde auf dem Testrechner.

> Das Archiv enthält Trainings- und Entwicklungsmaterial. Die Zahlen erlauben keine Aussage über die Genauigkeit im Einsatz. Dampf kann wie Rauch wirken, nahe Ereignisse können verschmelzen und schnelle Bewegungen die Verfolgung unterbrechen. Fachkräfte müssen jede Meldung prüfen. Treffen Sie keine Notfallentscheidungen allein auf Grundlage dieses Prototyps.

|Version|Positive Clips / 10|Fehlmeldungen|Clips / 50|Meldungen|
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

[Daten herunterladen](../docs/results/all-versions.csv)

## Versionshinweise

- **v1** · Erster Detektor und Prüfprotokoll
- **S02 → S03** · Feinabstimmung mit verschiedenen Luftaufnahmen
- **S04** · Rauchbewegung und Richtung
- **S05** · Szenenklassifizierung
- **S06 → S07** · Markierungen für Regionen und Wolken
- **S08** · Bewegung und räumliche Merkmale
- **S09** · Getrennte Rauch- und Dampfregionen
- **S10** · Verfolgung bei Kamerabewegung
- **S11** · Filterung und schnellere Verarbeitung
- **S12** · Schwachen Rauch besser erfassen
- **S13** · Flammenrahmen, Nebelprüfung und Gruppierung

## Unter Windows testen

[Für Windows herunterladen · EXE](https://github.com/SohelYousef/zimam/releases/download/v2.2.1/ZIMAM-Setup-2.2.1-x64.exe)

Die EXE installiert alle drei Modelle mit eigener CPU-Laufzeitumgebung für Windows 10 oder 11 x64. Halten Sie 4 GB frei. Der erste Download umfasst etwa 562 MB. Python wird automatisch eingerichtet. Lokale Videos lassen sich danach offline auswerten.

### Installation für Entwickler

Nutzen Sie Python 3.11–3.13 und zueinander passende Versionen von PyTorch und torchvision. Führen Sie die Befehle in PowerShell aus. Die Einrichtung prüft die Dateihashes und lädt DINOv2 Small einmalig herunter (88 MB). Wählen Sie eigene Aufnahmen. Trainingsvideos und Flotteneinstellungen sind ausgenommen. Unter Windows können Sie auch die ZIP-Datei der Version entpacken, einmal Install-ZIMAM.cmd ausführen und dann ZIMAM.cmd öffnen.

~~~powershell
git clone --branch v2.2.0 https://github.com/SohelYousef/zimam.git
cd zimam
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: torch==2.14.1 torchvision==0.29.1
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r zimam-v2/requirements-display.txt
.\.venv\Scripts\python.exe setup_models.py
.\.venv\Scripts\python.exe zimam/ZIMAM_V2.pyw
~~~

## Projektinhaber

**[Sohel Yousef](https://github.com/SohelYousef)**<br>
Gründer und technischer Leiter von ZIMAM<br>
Leitender Softwareentwickler und leitender Forscher<br>
Angewandte künstliche Intelligenz, Computer Vision und intelligente Systeme

## Mitwirkende

**[Soliman Soliman](https://github.com/solimansolimanss)**<br>
Rechtswissenschaftler und Leiter für KI-Ethik und Compliance<br>
Mitwirkender in Forschung und Entwicklung | Erhebung von Datensätzen und Modelltests

**[Eng. Yosef Soliman](https://github.com/drwatson99)**<br>
Mitwirkender in Forschung und Entwicklung | Erhebung von Datensätzen und Modelltests

## [Pilotversuch anfragen](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml)

Beschreiben Sie für einen Pilotversuch oder eine technische Anfrage den Einsatzbereich, Kameratyp und die Bedingungen in einem öffentlichen GitHub-Issue. Halten Sie Aufnahmen, Stream-Adressen, Zugangsdaten und genaue Standorte vertraulich.
