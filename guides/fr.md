[English](en.md) · [العربية](ar.md) · [简体中文](zh.md) · [Deutsch](de.md) · [Français](fr.md) · [Italiano](it.md) · [Español](es.md)

# ZIMAM v2 · Drones et IA pour la détection des feux de forêt et le secours aquatique

ZIMAM aide les opérateurs de drones à repérer les fumées, les flammes et les signes possibles de noyade. Consultez les résultats et préparez un essai local.

[Découvrir la version](https://github.com/SohelYousef/zimam/releases/tag/v2.2.1) · [Proposer un essai](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml) · [ZIMAM ↗](https://sohelyousef.github.io/zimam/fr/)

[Détection de fumée et de flammes en forêt](https://sohelyousef.github.io/zimam/fr/detection-feux-foret/) · [Suivi des baigneurs et signes de noyade](https://sohelyousef.github.io/zimam/fr/sauvetage-aquatique/)

## Sadeem S13 · Suivi de la fumée et des flammes

Sur cette image, Sadeem S13 encadre séparément deux flammes dans une zone de fumée plus vaste. Le modèle distingue la fumée légère du brouillard, compense le mouvement de la caméra et regroupe les observations liées au même événement. La première demande reste dans le journal. Les mises à jour associées restent silencieuses.

![Suivi de la fumée et des flammes](../docs/images/sadeem-fr.png)

## Yamm Y11 · Secours aquatique et carte de la flotte

Yamm Y11 a retrouvé le même identifiant après 20 interruptions sur 37, contre 11 pour Y10. La comparaison inclut des vidéos d’entraînement. Un score ne confirme pas une noyade. Ouvrez « Carte et flotte » à côté de la vidéo pour consulter jusqu’à 50 drones. Les positions illustrées sont simulées. La couche des rues transmet la zone visible à OpenStreetMap.

[Yamm V1 → Y11 · CSV](../docs/results/yamm-y11.csv)

![Secours aquatique et carte de la flotte](../docs/images/yamm-fr.png)

## Athar A02 · Recherche et sauvetage terrestres par drone

Athar signale des personnes possibles dans les vidéos de forêt et de montagne. Il compense le déplacement du drone et compare le mouvement dans le cadre à celui des alentours. Examinez toute la vidéo, y compris les images sans cadre.

Avec une IoU ≥ 0,50, A02 a obtenu 92 correspondances sur 234 images de forêt, contre 31 pour A01. Sous 20 % de visibilité, A02 en a obtenu 3 sur 34. Certaines séquences ont servi au développement. Sur les périodes distinctes du dernier test, A02 en a obtenu 15 sur 63 et A01 aucune.

![Athar A02 affiche un exercice de sauvetage filmé à Chypre](../docs/images/athar-fr.png)

[Comparaison · CSV](../docs/results/athar-a02.csv)

Windows protège les URL des flux pour le compte actuel. Les exports de flotte les excluent. Les anciens fichiers peuvent contenir des identifiants. Gardez-les confidentiels.

[Sécurité et mise à jour](../SECURITY.md)

## De la vidéo à la vérification

Choisissez un enregistrement local, une caméra ou un flux RTSP autorisé. Les modèles se chargent au démarrage et restent en mémoire. Choisissez le mode automatique, CPU ou CUDA. Le suivi repart de zéro pour chaque source.

La lecture et l’analyse sont indépendantes. Une à quatre impulsions sonores accompagnent chaque nouvelle demande selon le score. Le mode silencieux conserve le journal.

Extraits sonores　[25%](../docs/audio/alert-25.wav) · [55%](../docs/audio/alert-55.wav) · [78%](../docs/audio/alert-78.wav) · [95%](../docs/audio/alert-95.wav)

## Quelles évolutions en 13 versions ?

Nous avons comparé 50 séquences et 4 689 échantillons à partir des résultats enregistrés des versions antérieures. S12 et S13 ont signalé les mêmes 35 séquences. Le regroupement a réduit les demandes de 73 à 42. Il reste une fausse alerte sur huit séquences négatives.

Sur un enregistrement de 131 secondes, la première demande arrive toujours à 20,35 secondes. Le nombre de demandes passe de huit à une. La flamme principale correspond à 11 des 15 cadres de référence choisis avec une IoU ≥ 0,50. La lecture atteint 29,9 images par seconde sur le PC de test.

> Les archives comprennent des données de développement et d’entraînement. Ces chiffres ne mesurent pas la précision sur le terrain. La vapeur peut ressembler à la fumée, deux événements proches peuvent fusionner et un mouvement rapide peut interrompre le suivi. Un spécialiste doit vérifier chaque alerte. Ne fondez jamais une décision d’urgence sur ce seul prototype.

|Version|Séquences positives / 10|Fausses alertes|Séquences / 50|Demandes|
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

[Télécharger les données](../docs/results/all-versions.csv)

## Notes de version

- **v1** · Détecteur initial et journal
- **S02 → S03** · Ajustement sur diverses prises de vue
- **S04** · Mouvement et direction de la fumée
- **S05** · Classification des scènes
- **S06 → S07** · Zones et nuages
- **S08** · Mouvement et caractéristiques spatiales
- **S09** · Zones de fumée et de vapeur séparées
- **S10** · Suivi avec caméra mobile
- **S11** · Filtrage et accélération
- **S12** · Sensibilité aux fumées légères
- **S13** · Cadres de flamme, brouillard et regroupement

## Essayer sous Windows

[Télécharger pour Windows · EXE](https://github.com/SohelYousef/zimam/releases/download/v2.2.1/ZIMAM-Setup-2.2.1-x64.exe)

Le fichier EXE installe les trois modèles et leur environnement CPU sous Windows 10 ou 11 x64. Prévoyez 4 Go libres et environ 562 Mo à télécharger une fois. Python est configuré automatiquement. Les vidéos locales peuvent ensuite être analysées hors ligne.

### Installation pour les développeurs

Utilisez Python 3.11 à 3.13 et des versions compatibles de PyTorch et torchvision. Lancez ces commandes dans PowerShell. Le programme vérifie les empreintes des fichiers et télécharge DINOv2 Small une seule fois (88 Mo). Utilisez vos propres vidéos. Les vidéos d’entraînement et les paramètres de flotte sont exclus. Sous Windows, vous pouvez aussi extraire le fichier ZIP de la version, lancer Install-ZIMAM.cmd une fois, puis ouvrir ZIMAM.cmd.

~~~powershell
git clone --branch v2.2.0 https://github.com/SohelYousef/zimam.git
cd zimam
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: torch==2.14.1 torchvision==0.29.1
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r zimam-v2/requirements-display.txt
.\.venv\Scripts\python.exe setup_models.py
.\.venv\Scripts\python.exe zimam/ZIMAM_V2.pyw
~~~

## Propriétaire du projet

**[Sohel Yousef](https://github.com/SohelYousef)**<br>
Fondateur et responsable technique de ZIMAM<br>
Développeur logiciel principal et chercheur principal<br>
Intelligence artificielle appliquée, vision par ordinateur et systèmes intelligents

## Contributions

**[Soliman Soliman](https://github.com/solimansolimanss)**<br>
Chercheur en droit et responsable de l’éthique de l’IA et de la conformité<br>
Contributeur en recherche et développement | Collecte de jeux de données et tests des modèles

**[Eng. Yosef Soliman](https://github.com/drwatson99)**<br>
Contributeur en recherche et développement | Collecte de jeux de données et tests des modèles

## [Proposer un essai](https://github.com/SohelYousef/zimam/issues/new?template=pilot.yml)

Pour proposer un essai ou poser une question technique, décrivez le besoin, le type de caméra et les conditions dans un ticket GitHub public. Gardez confidentiels les vidéos, les adresses de flux, les identifiants et les lieux précis.
