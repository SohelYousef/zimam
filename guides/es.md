[English](en.md) · [العربية](ar.md) · [简体中文](zh.md) · [Deutsch](de.md) · [Français](fr.md) · [Italiano](it.md) · [Español](es.md)

# ZIMAM v2 · Drones e IA para detectar incendios forestales y apoyar el rescate acuático

ZIMAM ayuda a empresas de drones y equipos de rescate a revisar humo, llamas y posibles signos de ahogamiento. Consulta los resultados y prepara una prueba local.

[Ver la versión](https://github.com/SohelYousef/zimam/releases/tag/v2.2.1) · [Proponer una prueba](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml) · [ZIMAM ↗](https://sohelyousef.github.io/zimam/es/)

[Detección de humo y llamas en el bosque](https://sohelyousef.github.io/zimam/es/incendios-forestales/) · [Seguimiento de bañistas y señales de ahogamiento](https://sohelyousef.github.io/zimam/es/rescate-acuatico/)

## Sadeem S13 · Seguimiento del humo y las llamas

En este fotograma, Sadeem S13 delimita dos llamas dentro de una zona de humo más amplia. Distingue el humo tenue de la niebla, compensa el movimiento de la cámara y agrupa observaciones del mismo incidente. La primera solicitud permanece en el registro. Las actualizaciones vinculadas no repiten el aviso sonoro.

![Seguimiento del humo y las llamas](../docs/images/sadeem-es.png)

## Yamm Y11 · Rescate acuático y mapa de la flota

Yamm Y11 recuperó el mismo identificador tras 20 de 37 interrupciones, frente a 11 con Y10. La comparación incluye vídeos de entrenamiento. Una puntuación no confirma un ahogamiento. Abre «Mapa y flota» junto al vídeo para consultar hasta 50 drones. Las posiciones de la imagen son simuladas. La capa opcional de calles comunica a OpenStreetMap la zona visible.

[Yamm V1 → Y11 · CSV](../docs/results/yamm-y11.csv)

![Rescate acuático y mapa de la flota](../docs/images/yamm-es.png)

## Athar A02 · Búsqueda y rescate terrestre con drones

Athar señala posibles personas en grabaciones de bosques y montañas. Compensa el movimiento del dron y compara el movimiento dentro del recuadro con el de su entorno. Revise todo el vídeo, incluso los fotogramas sin recuadros.

Con IoU ≥ 0,50, A02 acertó en 92 de 234 fotogramas de bosque y A01 en 31. Con menos del 20 % visible, A02 acertó en 3 de 34. Algunos vídeos se usaron en el desarrollo. En la prueba final con intervalos separados, A02 acertó en 15 de 63 y A01 en ninguno.

![Athar A02 muestra la grabación de un simulacro de rescate en Chipre](../docs/images/athar-es.png)

[Comparación · CSV](../docs/results/athar-a02.csv)

Windows protege las URL de vídeo guardadas para el usuario actual. Se excluyen de la exportación de la flota. Los archivos antiguos pueden contener credenciales. Manténgalos en privado.

[Seguridad y actualización](../SECURITY.md)

## Del vídeo a la revisión

Elige una grabación local, una cámara o una transmisión RTSP autorizada. Los modelos se cargan al inicio y se mantienen en memoria entre sesiones. Selecciona el modo automático, CPU o CUDA. El seguimiento empieza de nuevo con cada fuente.

La reproducción y el análisis funcionan por separado. Cada aviso nuevo emite de uno a cuatro pulsos según la puntuación. Silenciar el sonido conserva el registro.

Muestras de sonido　[25%](../docs/audio/alert-25.wav) · [55%](../docs/audio/alert-55.wav) · [78%](../docs/audio/alert-78.wav) · [95%](../docs/audio/alert-95.wav)

## ¿Qué cambió en 13 versiones?

Comparamos 50 vídeos y 4.689 muestras con los resultados guardados de las versiones anteriores. S12 y S13 generaron solicitudes en los mismos 35 vídeos. La agrupación redujo las solicitudes de 73 a 42. Quedó una falsa alarma en ocho vídeos negativos.

En una grabación de 131 segundos la primera solicitud se mantuvo en el segundo 20,35. Las solicitudes bajaron de ocho a una. La llama principal coincidió con 11 de los 15 recuadros de referencia elegidos con IoU ≥ 0,50. La reproducción alcanzó 29,9 fotogramas por segundo en el equipo de prueba.

> El archivo incluye material de entrenamiento y desarrollo. Las cifras no miden la precisión en campo. El vapor puede parecer humo, dos incidentes cercanos pueden agruparse y el movimiento rápido puede interrumpir el seguimiento. Un especialista debe revisar cada aviso. Nunca tomes decisiones de emergencia basándote únicamente en este prototipo.

|Versión|Vídeos positivos / 10|Falsas alarmas|Vídeos / 50|Solicitudes|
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

[Descargar datos](../docs/results/all-versions.csv)

## Notas de la versión

- **v1** · Detector inicial y registro
- **S02 → S03** · Ajuste con distintas tomas aéreas
- **S04** · Movimiento y dirección del humo
- **S05** · Clasificación de escenas
- **S06 → S07** · Regiones y nubes
- **S08** · Movimiento y rasgos espaciales
- **S09** · Regiones separadas de humo y vapor
- **S10** · Seguimiento con cámara en movimiento
- **S11** · Filtrado y mayor velocidad
- **S12** · Sensibilidad al humo tenue
- **S13** · Recuadros de llamas, niebla y agrupación

## Probar en Windows

[Descargar para Windows · EXE](https://github.com/SohelYousef/zimam/releases/download/v2.2.1/ZIMAM-Setup-2.2.1-x64.exe)

El EXE configura los tres modelos y su entorno de CPU en Windows 10 u 11 x64. Reserva 4 GB de espacio y una descarga inicial de unos 562 MB. Python se instala automáticamente. Después puedes analizar vídeos locales sin conexión.

### Instalación para desarrolladores

Usa Python 3.11–3.13 y versiones compatibles de PyTorch y torchvision. Ejecuta los comandos en PowerShell. La instalación verifica las huellas de los archivos y descarga DINOv2 Small una sola vez (88 MB). Usa tus propias grabaciones. Se excluyen vídeos de entrenamiento y configuraciones de flota. En Windows también puedes extraer el ZIP de la versión, ejecutar Install-ZIMAM.cmd una vez y abrir ZIMAM.cmd.

~~~powershell
git clone --branch v2.2.0 https://github.com/SohelYousef/zimam.git
cd zimam
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: torch==2.14.1 torchvision==0.29.1
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r zimam-v2/requirements-display.txt
.\.venv\Scripts\python.exe setup_models.py
.\.venv\Scripts\python.exe zimam/ZIMAM_V2.pyw
~~~

## Propietario del proyecto

**[Sohel Yousef](https://github.com/SohelYousef)**<br>
Fundador y responsable técnico de ZIMAM<br>
Desarrollador principal de software e investigador principal<br>
Inteligencia artificial aplicada, visión por computador y sistemas inteligentes

## Colaboradores

**[Soliman Soliman](https://github.com/solimansolimanss)**<br>
Investigador jurídico y responsable de ética de la IA y cumplimiento normativo<br>
Colaborador de investigación y desarrollo | Recopilación de conjuntos de datos y pruebas de modelos

**[Eng. Yosef Soliman](https://github.com/drwatson99)**<br>
Colaborador de investigación y desarrollo | Recopilación de conjuntos de datos y pruebas de modelos

## [Proponer una prueba](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml)

Para una prueba o consulta técnica, describe el caso de uso, la cámara y las condiciones en una incidencia pública de GitHub. Mantén en privado las grabaciones, direcciones de transmisión, credenciales y ubicaciones precisas.
