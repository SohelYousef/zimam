[English](en.md) · [العربية](ar.md) · [简体中文](zh.md) · [Deutsch](de.md) · [Français](fr.md) · [Italiano](it.md) · [Español](es.md)

# ZIMAM v2 · Analisi video con droni e IA per gli incendi boschivi e il soccorso in acqua

ZIMAM aiuta gli operatori di droni a individuare fumo, fiamme e possibili segnali di annegamento. Consulta i risultati e prepara una prova con i tuoi filmati.

[Esplora la versione](https://github.com/SohelYousef/zimam/releases/tag/v2.2.1) · [Proponi una prova](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml) · [ZIMAM ↗](https://sohelyousef.github.io/zimam/it/)

[Rilevamento di fumo e fiamme nei boschi](https://sohelyousef.github.io/zimam/it/incendi-boschivi/) · [Tracciamento dei bagnanti e segnali di annegamento](https://sohelyousef.github.io/zimam/it/soccorso-acquatico/)

## Sadeem S13 · Tracciamento di fumo e fiamme

In questo fotogramma Sadeem S13 disegna due riquadri per le fiamme all’interno di un’area di fumo più grande. Distingue il fumo leggero dalla nebbia, compensa il movimento della telecamera e raggruppa osservazioni dello stesso evento. La prima richiesta resta nel registro. Gli aggiornamenti collegati sono silenziosi.

![Tracciamento di fumo e fiamme](../docs/images/sadeem-it.png)

## Yamm Y11 · Soccorso in acqua e mappa della flotta

Yamm Y11 ha recuperato lo stesso identificativo dopo 20 interruzioni su 37, rispetto alle 11 di Y10. Il confronto include video di addestramento. Un punteggio non conferma un annegamento. Apri «Mappa e flotta» accanto al video per consultare i dati di un massimo di 50 droni. Le posizioni mostrate sono simulate. Il livello stradale opzionale comunica a OpenStreetMap l’area visibile.

[Yamm V1 → Y11 · CSV](../docs/results/yamm-y11.csv)

![Soccorso in acqua e mappa della flotta](../docs/images/yamm-it.png)

## Athar A02 · Ricerca e soccorso a terra con droni

Athar segnala possibili persone nei filmati di boschi e montagne. Compensa il movimento del drone e confronta il moto dentro il riquadro con quello circostante. Esamina tutto il video, anche i fotogrammi senza riquadri.

Con IoU ≥ 0,50, A02 ha ottenuto 92 corrispondenze su 234 fotogrammi di bosco, contro 31 per A01. Con visibilità inferiore al 20%, solo 3 su 34. Alcuni filmati sono serviti allo sviluppo. Nel test finale su intervalli distinti, A02 ha ottenuto 15 su 63 e A01 zero.

![Athar A02 mostra una registrazione di un’esercitazione di soccorso a Cipro](../docs/images/athar-it.png)

[Confronto · CSV](../docs/results/athar-a02.csv)

Windows protegge gli URL dei flussi per l’utente corrente. Le esportazioni della flotta li escludono. I vecchi file potrebbero contenere credenziali e vanno tenuti riservati.

[Sicurezza e aggiornamento](../SECURITY.md)

## Dal video alla verifica

Scegli una registrazione locale, una telecamera o un flusso RTSP autorizzato. I modelli si caricano all’avvio e restano in memoria tra le sessioni. Seleziona la modalità automatica, CPU o CUDA. Il tracciamento riparte per ogni sorgente.

Riproduzione e analisi procedono separatamente. Ogni nuovo avviso emette da uno a quattro impulsi in base al punteggio. Il registro resta disponibile anche senza audio.

Esempi audio　[25%](../docs/audio/alert-25.wav) · [55%](../docs/audio/alert-55.wav) · [78%](../docs/audio/alert-78.wav) · [95%](../docs/audio/alert-95.wav)

## Come sono cambiate le 13 versioni?

Abbiamo confrontato 50 video e 4.689 campioni usando i risultati salvati delle versioni precedenti. S12 e S13 hanno segnalato gli stessi 35 video. Il raggruppamento ha ridotto le richieste da 73 a 42. Resta un falso allarme negli otto video negativi.

In una registrazione di 131 secondi la prima richiesta arriva ancora a 20,35 secondi. Le richieste scendono da otto a una. La fiamma principale coincide con 11 dei 15 riquadri di riferimento selezionati con IoU ≥ 0,50. Il PC di prova ha riprodotto 29,9 fotogrammi al secondo.

> L’archivio include materiale di sviluppo e addestramento. Questi dati non misurano la precisione sul campo. Il vapore può sembrare fumo, due eventi vicini possono fondersi e i movimenti rapidi interrompere il tracciamento. Ogni avviso richiede verifica umana. Non basare decisioni di emergenza solo su questo prototipo.

|Versione|Video positivi / 10|Falsi allarmi|Video / 50|Richieste|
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

[Scarica i dati](../docs/results/all-versions.csv)

## Note di versione

- **v1** · Rilevatore iniziale e registro
- **S02 → S03** · Affinamento su varie riprese aeree
- **S04** · Movimento e direzione del fumo
- **S05** · Classificazione delle scene
- **S06 → S07** · Riquadri regionali e nuvole
- **S08** · Movimento e caratteristiche spaziali
- **S09** · Zone separate di fumo e vapore
- **S10** · Tracciamento con telecamera mobile
- **S11** · Filtri e maggiore velocità
- **S12** · Sensibilità al fumo leggero
- **S13** · Riquadri delle fiamme, nebbia e raggruppamento

## Prova su Windows

[Scarica per Windows · EXE](https://github.com/SohelYousef/zimam/releases/download/v2.2.1/ZIMAM-Setup-2.2.1-x64.exe)

Il file EXE configura i tre modelli e un ambiente CPU dedicato per Windows 10 o 11 x64. Servono 4 GB liberi e circa 562 MB da scaricare una volta. Python viene configurato automaticamente. I video locali si possono poi analizzare offline.

### Installazione per sviluppatori

Usa Python 3.11–3.13 e versioni compatibili di PyTorch e torchvision. Esegui i comandi in PowerShell. Il programma verifica le impronte dei file e scarica una sola volta DINOv2 Small (88 MB). Usa le tue riprese. Video di addestramento e configurazioni della flotta sono esclusi. Su Windows puoi anche estrarre il file ZIP della versione, eseguire Install-ZIMAM.cmd una volta e aprire ZIMAM.cmd.

~~~powershell
git clone --branch v2.2.0 https://github.com/SohelYousef/zimam.git
cd zimam
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: torch==2.14.1 torchvision==0.29.1
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r zimam-v2/requirements-display.txt
.\.venv\Scripts\python.exe setup_models.py
.\.venv\Scripts\python.exe zimam/ZIMAM_V2.pyw
~~~

## Proprietario del progetto

**[Sohel Yousef](https://github.com/SohelYousef)**<br>
Fondatore e responsabile tecnico di ZIMAM<br>
Sviluppatore software principale e ricercatore principale<br>
Intelligenza artificiale applicata, visione artificiale e sistemi intelligenti

## Collaboratori

**[Soliman Soliman](https://github.com/solimansolimanss)**<br>
Ricercatore giuridico e responsabile dell’etica dell’IA e della conformità<br>
Collaboratore alla ricerca e sviluppo | Raccolta di set di dati e test dei modelli

**[Eng. Yosef Soliman](https://github.com/drwatson99)**<br>
Collaboratore alla ricerca e sviluppo | Raccolta di set di dati e test dei modelli

## [Proponi una prova](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml)

Per una prova o una domanda tecnica descrivi il caso d’uso, la telecamera e le condizioni operative in una segnalazione pubblica su GitHub. Mantieni privati video, indirizzi dei flussi, credenziali e posizioni precise.
