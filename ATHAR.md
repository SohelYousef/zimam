# Athar A02 · Land search and rescue

[Arabic guide](guides/ar.md) · [English guide](guides/en.md) · [Frame counts](docs/results/athar-a02.csv) · [Clip counts](docs/results/athar-clips.csv) · [Still images](docs/results/athar-images.csv)

![The desktop identifies possible people in a recorded search exercise in Cyprus](docs/images/athar-en.png)

## What ships

Select Athar on the desktop and open an authorized video. A02 flags possible people for review. Animals have a separate label and do not request review. Keep examining the full frame. A missing box cannot rule out a missing person.

Both [A01 and A02](checkpoints/Athar/sha256.json) are included. A01 is the earlier detector and tracker. A02 fine-tunes A01 and uses both sets of weights on video up to 2,304 pixels on the longer edge. It combines matching boxes and downweights isolated candidates. Higher-resolution frames use overlapping A02 tiles, six at 5.4K. A sparse flow estimate compensates for drone movement. Native-resolution patch checks compare a candidate with its surroundings. Strong stationary evidence can still qualify. Tracks expire and do not project boxes over missing detections. No identity matching is performed between recordings.

The desktop runs A02 by default. For the original pipeline, use the [A01 module](zimam-v2/zimam_v2/athar_a01.py) with the public A01 checkpoint, or keep the earlier local desktop separately. The public checkpoints remove three local training paths each. Tensor storage matches the evaluated files byte for byte.

## Forest video results

| Condition | Frames | A01 matches | A02 matches |
|---|---:|---:|---:|
| All annotated frames | 234 | 31 | 92 |
| 90 m camera distance | 128 | 1 | 32 |
| 20–80% of the person visible | 165 | 28 | 77 |
| Under 20% visible | 34 | 0 | 3 |
| Final time-separated windows | 63 | 0 | 15 |

One labelled target per frame. A match requires bounding box IoU ≥ 0.50. Visibility and distance subsets overlap. These are repeated observations from 14 short windows. The five test participants were separate from training and calibration. The first 100 and following 71 frames informed development. The last 63 frames use separate intervals of the test participants' recordings. They do not measure transfer to new locations.

A02's single-frame pass matched 51 boxes with 21 unmatched predictions. After tracking, 92 matched with five unmatched, compared with four unmatched for A01. With the looser 24-pixel centre rule, A02 located 97 of 234 targets, A01 located 34. Only 15 sampled frames in the empty test clip were checked. Neither version issued a request there.

On the same 505 archive stills, A02 matched 381 of 936 people, up from 362. Unmatched predictions fell from 142 to 118. Matches on prone subjects fell from 133 to 131. One of 57 separate rock images produced a false person box, up from zero. On the Swiss mountain video, A02 matched two of ten hand-labelled references versus zero for A01. Cyprus exercise centre matches rose from 32 to 33 of 36.

On one RTX 3060 Laptop, median analysis time per 1080p sample rose from 19.6 to 60.6 ms, and at 5472 × 3078 from 91.2 to 248 ms. Timing excludes decoding and display. These archival observations are not an operational benchmark.

## Training record

A01 used [six](docs/results/athar-a01-stage1.csv) and [eight](docs/results/athar-a01-stage2.csv) training epochs. A02 started at its selected weights for [seven further epochs](docs/results/athar-a02-train.csv) using YOLOv8n, AdamW, initial learning rate 0.00027, batch size 8 and input size 640. Its 1,171 training samples included 234 crops from 117 forest frames, 16 crops without people, 15 Italian hiking frames, 26 mountain backgrounds and 880 retained or recropped training examples. The validation set had 146 samples. See the [training recipe](zimam-v2/research/Athar/train.py). Numeric logs and a recipe are included without footage, personal metadata or local datasets.

## Sources and credits

- [NOMAD, Bernal et al.](https://github.com/ArtRuss/NOMAD) · [WACV paper](https://openaccess.thecvf.com/content/WACV2024/papers/Bernal_NOMAD_A_Natural_Occluded_Multi-Scale_Aerial_Dataset_for_Emergency_Response_WACV_2024_paper.pdf). Short annotated forest excerpts at 50, 70 and 90 m.
- [Grignetta, Italy by Mark](https://commons.wikimedia.org/wiki/File:Aerial_view_of_Grignetta_in_Italy.webm), CC0. [Mount Hiei by Benlisquare](https://commons.wikimedia.org/wiki/File:Drone_flyover_video_of_Mount_Hiei.webm) and [Piz Toissa by Capricorn4049](https://commons.wikimedia.org/wiki/File:Piz_Toissa,_aerial_video.webm), CC BY-SA 4.0. Web-resolution frames were sampled, cropped or manually labelled.
- [HERIDAL](https://www.kaggle.com/datasets/ademarco02/heridal), [SARD](https://www.kaggle.com/datasets/nikolasgegenava/sard-2-search-and-rescue-dataset-extra-classes), [Wildlife Aerial Imagery](https://www.kaggle.com/datasets/sugamg/wildlife-aerial-imagery-dataset) and [AIR, Pyrrö and Nissinen](https://zenodo.org/records/5662512) contributed earlier data.
- The seven Athar screenshots include cropped or resized footage from [ARTION, KIOS, University of Cyprus](https://zenodo.org/records/5500655), with ZIMAM overlays. These screenshots are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See [third-party notices](RESEARCH.md) before deployment or redistribution.
