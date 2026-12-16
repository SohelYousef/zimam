"""File replay for audited v1 checkpoints and opt-in SADEEM experiments."""
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import shutil
import subprocess

from .core import Detection, LABELS, ReviewEngine
from .sadeem_scene import S05_SHA
from .sadeem_materials import S06_SHA, S07_SHA, NAMES, S07_NAMES, fire_candidates, regions


# Compare before deserialization. Only use trusted original local checkpoints.
Y03_SHA = "43c766b9ea587ada4cbcf90fe89a466891603c5348edacc0a3699eba117c7a8f"
Y02_SHA = "e56d3b289285d589a1da8d8d3b511c19fc5eaf4e937d61fa95398e5a84a92e34"
WEIGHTS = {
    "sadeem": "7a2657b184899233a7158cf1b840868d19d2266ee6a6f9a79442fc3978f74c3f",
    "yamm": "81712b51e2101ce8aa3d46f46ce18cc69a0be92ab80220c282e71e9b8ca03ea2",
}
S01_SHA = "dff8d449f11477bb6ed235e31a37439c6ab33a81bf278f1af87cffdd79bf7a87"
S02_SHA = "ad9b1fd0c089ec48540d9a4a560fbf69e03e520527c362babdc8896cd0fa2143"
S03_SHA = "335edb6faaf098add24de60b28546ebea000c92cff189f53559a586f677ece3f"
S04_SHA = "be9f07c8f55d2a7e23e0b5ceef21a811ffedac44e282a5c7e26679a376241802"


def complete_video(path, total, expected):
    """Require a full read. OpenCV estimates the count in some fragmented MP4s."""
    if not total:
        return False
    if not isfinite(expected) or expected <= 0 or total == round(expected):
        return True
    probe = shutil.which("ffprobe")
    if not probe or not Path(path).is_file() or Path(path).stat().st_size == 0:
        return False
    # Accept a different count only when the container has no declared count
    # and an independent full decode confirms the exact same number of pictures.
    try:
        check = subprocess.run(
            [probe, "-v", "error", "-select_streams", "v:0", "-count_frames",
             "-show_entries", "stream=nb_frames,nb_read_frames", "-of", "json",
             str(Path(path).resolve())], check=True, capture_output=True, timeout=300)
        info = json.loads(check.stdout)["streams"][0]
        return (not check.stderr.strip() and info.get("nb_frames") in (None, "N/A")
                and int(info["nb_read_frames"]) == total)
    except (OSError, subprocess.SubprocessError, ValueError, IndexError, KeyError):
        return False


def checkpoint_hash(module, pilot, s02=False, s03=False, s04=False, s05=False, s06=False, s07=False):
    if sum((pilot, s02, s03, s04, s05, s06, s07)) > 1:
        raise ValueError("Choose one checkpoint")
    if (pilot or s02 or s03 or s04 or s05 or s06 or s07) and module != "sadeem":
        raise ValueError("Experimental models are only available for sadeem")
    if s07:
        return S07_SHA
    if s06:
        return S06_SHA
    if s05:
        return S05_SHA
    if s04:
        return S04_SHA
    if s03:
        return S03_SHA
    if s02:
        return S02_SHA
    return S01_SHA if pilot else WEIGHTS[module]


# Public checkpoints omit local training paths. Keys identify the source models.
PUBLIC_CHECKPOINTS = {
    "43c766b9ea587ada4cbcf90fe89a466891603c5348edacc0a3699eba117c7a8f": "1ef3186ed69e93efaa83f2d5f20963f42d5313311946476e4ec9aec43d856bf2",
    "e56d3b289285d589a1da8d8d3b511c19fc5eaf4e937d61fa95398e5a84a92e34": "8b15cc289105fc2257ddfb5ebe90f87ab5d120ebc9a64394595aca92f091e12f",
    "dff8d449f11477bb6ed235e31a37439c6ab33a81bf278f1af87cffdd79bf7a87": "a003302c4e562b1bcf443f5c78ceb9bd4940564a71a94ef1de9a95feaa494c77",
    "ad9b1fd0c089ec48540d9a4a560fbf69e03e520527c362babdc8896cd0fa2143": "a8002e479c7ded6880c8ac345ccadabf12521f54fc13a982b17b5b7763595d1d",
    "335edb6faaf098add24de60b28546ebea000c92cff189f53559a586f677ece3f": "b8aa87361b3ab8efab21db928131272c443a3ceb91539dc2cd1686bc6b19d410",
    "be9f07c8f55d2a7e23e0b5ceef21a811ffedac44e282a5c7e26679a376241802": "58b16a9effad18d679f4480d6ab23850b811ae850f81a7dc5708ff821d656c12",
    "ba33d3aa25bc5500ec9380be51bf7c171f3aa3d2dc4916aad31c1590a74f1377": "24190effb9ca4c0791a1b86241dceea43f27fe7f4f98895e72f9262c3186f5cd",
    "17a63ac2902395a068c32501afc3c47eebd9c4fe79885ed96180dc4ff721cd5b": "2ae928cb1e8aa2738c8032e6e89387d48b38ba9f323d50ce12e9931ab4e9df65",
    "b6b94ffb77467bc40740d8b011b756b20467b13d04411da6d2810cc23a69f5a0": "c32cabf1ebeaab9897a8525b1215423d2b3daf903aa06e0dc99b1047ca1ea0a8"
}


def load_model(module: str, path: Path, *, pilot=False, s02=False, s03=False, s04=False,
               s05=False, s06=False, s07=False, y02=False, y03=False):
    if path.suffix.lower() != ".pt" or not path.is_file():
        raise ValueError("A trusted local .pt checkpoint is required")
    with path.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    expected = checkpoint_hash(module, pilot, s02, s03, s04, s05, s06, s07)
    if y03:
        if module!="yamm" or y02:
            raise ValueError("Invalid Y03 module or duplicate selection")
        expected = Y03_SHA
    if y02:
        if module != "yamm":
            raise ValueError("Invalid Y02 module")
        expected = Y02_SHA
    if fingerprint != expected and fingerprint != PUBLIC_CHECKPOINTS.get(expected):
        raise ValueError("Checkpoint differs from the audited model for this mode")
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    config = Path.cwd() / ".local"
    config.mkdir(exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config)
    from ultralytics import YOLO

    model = YOLO(path.resolve(), task="detect")
    if model.names != dict(enumerate(S07_NAMES if s07 else NAMES if s06 else LABELS[module])):
        raise ValueError("Model class map mismatch")
    return model


def predict(model, frame, score: float, *, size=640, device="cpu") -> list[Detection]:
    result = model.predict(frame, device=device, imgsz=size, conf=score,
                           save=False, verbose=False)[0]
    boxes = result.boxes.cpu()
    return [
        Detection(result.names[int(cls)], float(conf), tuple(coords))
        for cls, conf, coords in zip(boxes.cls.tolist(), boxes.conf.tolist(),
                                     boxes.xyxyn.tolist(), strict=True)
    ]


def replay(engine: ReviewEngine, video: Path, weights: Path, every: int | None, emit, *,
           pilot=False, s02=False, s03=False, s04=False, mode=None, s05=False, scene_weights=None,
           s06=False, region_weights=None, s07=False, s08=False, s09=False, s10=False,
           s11=False, s12=False, device=None):
    """Sample a constant-rate local recording and stream events to a callback."""
    if not video.is_file() or video.suffix.lower() not in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        raise ValueError("Expected a local video file")
    if every is not None and (type(every) is not int or every < 1):
        raise ValueError("every must be a positive integer")
    if mode is not None and (not s04 or mode not in {"raw","motion","detail","directional","filtered"}):
        raise ValueError("Choose an S04 video mode with --s04")
    if scene_weights is not None and not s05:
        raise ValueError("Scene weights require --s05")
    if s12:
        if s11:
            raise ValueError("Choose --s12 alone with its detector bundle")
        s11 = True
    if device is not None and not s11:
        raise ValueError("Device selection requires S11 or S12")
    if s11:
        if s10 or s09 or s08 or s07 or region_weights is not None:
            raise ValueError("Choose --s11 alone with its detector bundle")
        from .sadeem_s11 import select_device
        device = select_device(device or "auto")
        s10 = True
    else:
        device = "cpu"
    acceleration = {"device":device} if s11 else {}
    if s10:
        if s09 or s08 or s07 or region_weights is not None:
            raise ValueError("Choose --s10 alone with its detector bundle")
        s09 = True
    if s09:
        if s08 or s07 or region_weights is not None:
            raise ValueError("Choose --s09 alone with its detector bundle")
        s08 = True
    if s08:
        if s07 or region_weights is not None:
            raise ValueError("Choose --s08 alone with its detector bundle")
        s07 = True  # The exact same verified six-class detector is required.
    material_mode = s06 or s07
    if region_weights is not None and not material_mode:
        raise ValueError("Region weights require --s06 or --s07")
    mode = mode or ("directional" if s04 or s05 or material_mode else "raw")
    digest = checkpoint_hash(engine.module, pilot, s02, s03, s04, s05, s06, s07)
    size = 512 if pilot else 640
    model = load_model(engine.module, weights, pilot=pilot, s02=s02, s03=s03, s04=s04,
                       s05=s05, s06=s06, s07=s07)
    with Path(weights).open("rb") as stream:
        file_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    scene = None
    proposals = None
    if region_weights is not None:
        if s07:
            from .sadeem_patches import PatchModel, PATCH_SHA
            from .sadeem_dense import DenseModel, DENSE_SHA
            with region_weights.open("rb") as stream:
                region_digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if region_digest == DENSE_SHA:
                proposals = DenseModel(region_weights)
            elif region_digest == PATCH_SHA:
                proposals = PatchModel(region_weights)
            else:
                raise ValueError("Expected a verified S07 region model")
        else:
            from .sadeem_regions import RegionModel, REGION_SHA
            proposals = RegionModel(region_weights)
            region_digest = REGION_SHA
    if s05:
        from .sadeem_scene import SceneModel, SCENE_SHA, describe
        path = scene_weights or weights.resolve().parents[2]/"scene/classes.pt"
        scene = SceneModel(model, path)
    version = {S07_SHA:"s07-materials",S06_SHA:"s06-materials",S05_SHA:"s05-finetune",S04_SHA:"s04-finetune",S03_SHA:"s03-finetune",S02_SHA:"s02-finetune",
               S01_SHA:"s01-experimental"}.get(digest,"v1")
    assisted = None
    verifier = None
    fusion = None
    plumes = None
    moving = None
    if s08:
        from .sadeem_s08 import Fusion, FUSION_SHA, CLASSES, MOTION
        from .sadeem_patches import DINO_SHA
        fusion = Fusion(weights.resolve().parent, engine.policy, **acceleration)
        version = "s08-fusion"
        if s09:
            from .sadeem_s09 import PlumeReplay, CENTER_SHA, MASK_SHA, BOX_THRESHOLD, EARLY, MIN_STEAM_AREA
            plumes = PlumeReplay(weights.resolve().parent, fusion, **acceleration)
            version = "s09-plumes"
            if s10:
                from .sadeem_s10 import MovingSmoke, MIST_SHA, CONTEXT_SHA as REFERENCE_SHA
                if s11:
                    from .sadeem_s11 import StableSmoke, QUALITY_SHA
                    if s12:
                        from .sadeem_s12 import SensitiveSmoke, LIGHT_SHA
                        moving = SensitiveSmoke(weights.resolve().parent, engine, fusion, device)
                        version = "s12-light"
                    else:
                        moving = StableSmoke(weights.resolve().parent, engine, fusion, device)
                        version = "s11-stable"
                else:
                    moving = MovingSmoke(weights.resolve().parent, engine, fusion)
                    version = "s10-tracking"
    if mode!="raw":
        from .sadeem_motion import Assisted, WEAK, choose, crop, remap
        assisted=Assisted(engine)
        if mode=="filtered":
            from .sadeem_context import Verifier, CONTEXT_SHA
            verifier=Verifier(model,weights.resolve().parents[2]/"context.json")
    import cv2

    cap = cv2.VideoCapture(str(video.resolve()))
    total, sampled, requested = 0, 0, 0
    labels = Counter()
    failed = True
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not isfinite(fps) or fps <= 0:
            raise ValueError("Could not read video frame rate")
        if every is None:
            every = max(1,round(fps/3)) if s04 or s05 or material_mode else 10
        if every / fps > engine.policy.max_gap_s:
            raise ValueError("Sampling too sparse for this policy. Reduce --every")
        expected = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        emit({"event": "replay_started", "session": engine.session, "source": engine.source,
              "module": engine.module, "sha256": file_sha, "fps": fps,
              "model": version, "imgsz": size,
              "every": every, "policy": asdict(engine.policy),
              **({"mode":mode} if s04 or s05 or material_mode else {}),
              **({"classes":S07_NAMES if s07 else NAMES, "coordinates":"normalized_xyxy"}
                 if material_mode else {}),
              **({"regions_sha256":region_digest, "regions_threshold":proposals.threshold}
                 if proposals is not None else {}),
              **({"scene_sha256":SCENE_SHA} if scene else {}),
              **({"fusion_sha256":FUSION_SHA, "backbone_sha256":DINO_SHA,
                  "fusion_classes":CLASSES, "motion_features":MOTION} if fusion else {}),
              **({"center_sha256":CENTER_SHA, "mask_sha256":MASK_SHA,
                  "extra_thresholds":dict(BOX_THRESHOLD), "early_threshold":max(EARLY, engine.policy.score),
                  "min_steam_area":MIN_STEAM_AREA} if plumes else {}),
              **({"mist_sha256":MIST_SHA, "references_sha256":REFERENCE_SHA,
                  "early_hits":max(2, engine.policy.hits-1), "max_initial_requests":1} if moving else {}),
              **({"quality_sha256":QUALITY_SHA, "device":device, "smoke_display":"smoke_tracks",
                  "quality_cut":moving.quality.cut} if s11 else {}),
              **({"light_sha256":LIGHT_SHA, "light_cut":moving.light.cut} if s12 else {}),
              **({"context_sha256":CONTEXT_SHA} if verifier else {})})
        while True:
            if s11 and total % every:
                if not cap.grab():
                    break
                total += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            if total % every == 0:
                threshold = min(WEAK,engine.policy.score) if assisted else engine.policy.score
                detections = predict(model, frame, threshold, size=size, **acceleration)
                sampled += 1
                timestamp=total/fps
                if material_mode:
                    boxes = regions(detections, engine.policy.score)
                    labels.update(b["label"] for b in boxes)
                    emit(dict(event="material_boxes", frame=total, time_s=round(timestamp,4),
                              session=engine.session, source=engine.source, regions=boxes,
                              **({"smoke_diagnostic_only":True} if s11 else {})))
                    if proposals is not None:
                        # The exploratory classifier has its own fixed validation threshold.
                        # Never send its candidates to motion tracking or fire review.
                        candidates = proposals.predict([frame])[0]
                        emit(dict(event="region_proposals", frame=total, time_s=round(timestamp,4),
                                  session=engine.session, source=engine.source,
                                  regions=[dict(label=d["label"],score=d["score"],box_xyxy=d["box"])
                                           for d in candidates]))
                    if not fusion:
                        detections = fire_candidates(detections)
                else:
                    labels.update(d.label for d in detections)
                if scene:
                    context=describe(scene.classify([frame])[0])
                    emit(dict(event="scene_classified",time_s=round(timestamp,4),
                              session=engine.session,source=engine.source,**context))
                if assisted:
                    assisted.motion.update(frame,timestamp)
                    window=assisted.motion.window() if mode in {"detail","directional","filtered"} else None
                    extra=[]
                    if window is not None:
                        tile,extent=crop(frame,window)
                        extra=[remap(d,extent) for d in predict(model,tile,.23,size=size,**acceleration)]
                        if material_mode and not fusion:
                            extra = fire_candidates(extra)
                    if fusion:
                        if plumes:
                            events, trace, checks, found, conflicts = plumes.step(
                                assisted, timestamp, frame, detections, extra, moving=moving)
                            if moving:
                                emit(dict(event="smoke_tracks", frame=total, time_s=round(timestamp,4),
                                          session=engine.session, source=engine.source, **moving.trace))
                            emit(dict(event="plume_boxes", frame=total, time_s=round(timestamp,4),
                                      session=engine.session, source=engine.source, regions=found,
                                      conflicts=conflicts, **({"smoke_diagnostic_only":True} if s11 else {})))
                        else:
                            events, trace, checks = fusion.step(assisted, timestamp, frame, detections, extra)
                        if checks:
                            emit(dict(event="fusion_evidence", frame=total, time_s=round(timestamp,4),
                                      session=engine.session, source=engine.source, regions=checks))
                    elif verifier:
                        selected,trace=choose(assisted.motion,detections,extra,assisted.threshold)
                        kept,screen=verifier.screen(frame,selected)
                        if screen:
                            emit(dict(event="context_evidence",time_s=round(timestamp,4),
                                      session=engine.session,source=engine.source,regions=screen))
                        events=assisted.review.step(timestamp,kept)
                    else:
                        events,trace=assisted.step(timestamp,detections,extra,directional=mode=="directional")
                    if trace:
                        emit(dict(event="motion_evidence",time_s=round(timestamp,4),
                                  session=engine.session,source=engine.source,regions=trace))
                else:
                    events=engine.step(timestamp,detections)
                for event in events:
                    if scene and event["event"]=="review_requested":
                        event["scene_context"]=context
                    requested += event["event"] == "review_requested"
                    emit(event)
            total += 1
        if not complete_video(video, total, expected):
            raise ValueError("Video is empty or ended before its reported frame count")
        failed = False
    finally:
        cap.release()
        if moving and s12:
            for event in moving.recovery.finish(failed=failed):
                emit(event)
        if moving:
            for event in moving.review.finish(failed=failed):
                emit(event)
        for event in (assisted or engine).finish(failed=failed):
            emit(event)
        emit({"event": "replay_failed" if failed else "replay_finished",
              "session": engine.session, "frames": total, "sampled": sampled,
              "detections": dict(labels), "review_requests": requested})
