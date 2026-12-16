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
- The four legacy root files remain in the original repository history and checkout. The v2 launcher is `zimam/ZIMAM_V2.pyw`. The external planner integration is disabled when its local installation is missing. The primary v2 workflows cover wildfire and water rescue video review.

## Data and software credits

S13 used resized excerpts of UAV videos 0003 and 0004 from [IGNITE by Wang et al.](https://huggingface.co/datasets/Kyoma001/IGNITE-fire-dataset) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Research project](https://github.com/Ding-Research-Lab/IGNITE). The [public metadata](docs/results/) records source locations, ranges and digests for ridge, slope, front, burn and the held-out brush window from the same flight. Raw footage is excluded. Historical data sources and experimental limitations are recorded in the Arabic notes for [S03](zimam-v2/S03.ar.md), [S04](zimam-v2/S04.ar.md), [S05](zimam-v2/S05.ar.md), [S06](zimam-v2/S06.ar.md), [S07](zimam-v2/S07.ar.md), [S08](zimam-v2/S08.ar.md), [S09](zimam-v2/S09.ar.md), [S10](zimam-v2/S10.ar.md), [S11](zimam-v2/S11.ar.md), [S12](zimam-v2/S12.ar.md) and [S13](zimam-v2/S13.ar.md).

Review the applicable terms for each component and intended use, including [Ultralytics](https://www.ultralytics.com/license), [PyQt5](https://www.riverbankcomputing.com/software/pyqt/), [DINOv2 Small](https://huggingface.co/facebook/dinov2-small), [PyTorch](https://pytorch.org/), [Transformers](https://github.com/huggingface/transformers), and [OpenCV](https://opencv.org/). This release does not grant a separate commercial license to third-party material.

## Verification

From the repository root in an environment with the display dependencies installed, run the following.

~~~powershell
cd zimam-v2
python -B -m unittest discover -s tests -q
~~~

To rebuild the static site and translated guides after editing `tools/locales.json`, run `python -B tools/site.py`. The site is served from `docs/`. It uses local images, regular links and no tracking scripts.
