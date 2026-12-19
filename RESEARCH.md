# ZIMAM v2 · Research notes

## What the archive measures

The comparison uses 50 clips and 4,689 source samples. We retained 600 historical clip/version records and applied S13 regional classification and incident grouping to the corresponding S12 track history. The [full table](docs/results/all-versions.csv) has 650 rows. [Summary](docs/results/summary.csv) counts requests, which may repeat within a clip. The ten historical positives and eight negatives are subsets of the archive. Version labels follow the existing comparison from v1 and S02 through S13. S01 was a separate pilot.

S13 preserves the S12 feature extractor. Two additional classifiers used 2,916 flame candidates (85 positive) and 571 smoke/fog regions (78 fog), with 200 optimization steps each. The 107 sampled training frames came from four windows of two IGNITE videos. One 21-frame window overlaps previously used material. Fog positives came from earlier project labels. Training used approximate regional annotations. The six fog and 37 smoke crops in a prior validation subset cannot establish full-frame performance in new weather.

The [15 flame references](docs/results/user-flame.csv) describe a selected development clip. The fire clip was excluded from fitting S13's new weights and used during threshold review. It is not a blind test. An IoU threshold of 0.50 yielded 11 matches in S13 and zero in S12. The 131-second run displayed 3,928 frames and analyzed 393. The observed 29.9 fps is local playback speed. CPU speed, camera motion, stream quality and new sites can change results.

## Reusing the work

- [Application and inference](zimam-v2/zimam_v2/) · [Tests](zimam-v2/tests/) · [Historical research scripts](zimam-v2/research/) · [Arabic technical record](zimam-v2/S13.ar.md)
- [S13 model components](checkpoints/) include the shared S12 stack and additional S13 classifiers. Public YOLO checkpoints have workstation paths removed from metadata. Tensor storage was checked byte-for-byte. The loader accepts the original or the corresponding public SHA-256 for each version, and checks before deserialization. Use only a trusted checkout.
- The release includes earlier experimental checkpoints in separate research archives. S07 through S12 share the S07 detector in `checkpoints/S12/selected`. S08 adds fusion, S09 adds mask and plume heads, S10 adds the mist model and context, S11 adds quality checks, and S12 adds light smoke recovery.
- Historical scripts are provided for inspection. They reference a working tree with private annotations, development videos, archived checks and intermediate caches. A public checkout cannot reproduce the entire original training job without these inputs. Some scripts download external material or write new training results. Use an isolated copy with your own authorized data.
- Both `zimam.py` and `zimam/ZIMAM_V2.pyw` open the integrated desktop. See [Map and fleet](FLEET.md) for telemetry and privacy details.

## Yamm Y11 evaluation

The [11-version table](docs/results/yamm-y11.csv) covers 23,486 samples from 60 recordings. Forty-eight [MOBDrone recordings](https://zenodo.org/records/5996890) have reference boxes. The remaining twelve contain marine and coastal scenes. An appearance counts once per sample at IoU ≥ 0.30, excluding centers within boats. A person can contribute many appearances. The edge subset uses a distance below 16 pixels. Dominant track counts appearances with the most frequent ID for each reference person. Misses can reduce ID changes.

Y11 applies track recovery to Y10 detections. Earlier runs supplied results for 51 recordings and the comparison added nine. Training and evaluation material overlap. The [recovery table](docs/results/yamm-recovery.csv) counts each gap once. The bright subset includes gaps with at least one high-brightness sample. Of 37 gaps longer than 0.75 s and at most 2.25 s between matches for a continuously annotated person, Y11 recovered the earlier ID 20 times and Y10 recovered it 11 times. The bright subset improved from 0/8 to 2/8. A gap can also reflect a missed detection or an unmatched box. The app shows no predicted box for a missing person.

Y10 and Y11 shared box positions and review timing. Arm raises are a simulated distress cue. A request had to match the person, event type and time interval. Both flagged 24/27 intervals, 17 within two seconds, with a median delay of 1.5 s among detected intervals. Neither flagged the 32 selected swimming intervals. At 50–60 m both flagged 14/17 arm-raise intervals and 0/17 swimming intervals. Other requests can still be false or repeated. These figures cannot establish rescue performance or a general false-alarm rate. V1 through Y03 predate the motion classifier.

The public Y11 bundle includes Y02 and Y03 checkpoints with local training paths removed and unchanged tensor storage. The Y11 application uses the Y03 detector, temporal and regional components and a track recovery layer. The [checksum manifest](checkpoints/Y11/sha256.json) covers all twelve files.

## Land search and rescue

See [Athar A01 and A02](ATHAR.md) for training, limitations, credits, checkpoint details and timing.

## Data and software credits

S13 used resized excerpts of UAV videos 0003 and 0004 from [IGNITE by Wang et al.](https://huggingface.co/datasets/Kyoma001/IGNITE-fire-dataset) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Research project](https://github.com/Ding-Research-Lab/IGNITE). The [public metadata](docs/results/) records source locations, ranges and digests for ridge, slope, front, burn and the held-out brush window from the same flight. Raw footage is excluded. Historical data sources and experimental limitations are recorded in the Arabic notes for [S03](zimam-v2/S03.ar.md), [S04](zimam-v2/S04.ar.md), [S05](zimam-v2/S05.ar.md), [S06](zimam-v2/S06.ar.md), [S07](zimam-v2/S07.ar.md), [S08](zimam-v2/S08.ar.md), [S09](zimam-v2/S09.ar.md), [S10](zimam-v2/S10.ar.md), [S11](zimam-v2/S11.ar.md), [S12](zimam-v2/S12.ar.md) and [S13](zimam-v2/S13.ar.md).

Review the applicable terms for each component and intended use, including [Ultralytics](https://www.ultralytics.com/license), [PyQt5](https://www.riverbankcomputing.com/software/pyqt/), [DINOv2 Small](https://huggingface.co/facebook/dinov2-small), [PyTorch](https://pytorch.org/), [Transformers](https://github.com/huggingface/transformers) for historical experiments, and [OpenCV](https://opencv.org/). This release does not grant a separate commercial license to third-party material.

The offline map uses simplified [Natural Earth 1:50m land polygons](https://www.naturalearthdata.com/downloads/50m-physical-vectors/50m-land/) in the [public domain](https://www.naturalearthdata.com/about/terms-of-use/). The optional street layer uses map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) and follows the [tile usage policy](https://operations.osmfoundation.org/policies/tiles/). Telemetry uses [pymavlink](https://github.com/ArduPilot/pymavlink). Map positions in the screenshots are simulated.

## Verification

From the repository root in an environment with the display dependencies installed, run the following.

~~~powershell
cd zimam-v2
python -B -m unittest discover -s tests -q
python -B -m unittest discover -s tests -p "qt_*.py" -q
~~~

To rebuild the static site and translated guides after editing `tools/locales.json` or `tools/topics.json`, run `python -B tools/site.py`. Each topic has a localized page and CSV worksheet. Run `python -B tools/check_site.py` to validate canonical links, reciprocal language links, navigation, page data and both sitemaps. After GitHub Pages deploys, add `--live` to compare the public files with the build. The site is served from `docs/`. It uses local images, regular links and no tracking scripts.
