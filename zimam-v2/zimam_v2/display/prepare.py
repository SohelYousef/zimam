"""Build the bundled local previews. This CLI only reads the original checkpoints."""
import json
import os

from .common import CACHE, EXAMPLES, S12, digest, compact


def build(module, start, step, count, version="S13"):
    from .worker import Pipeline
    import cv2
    cv2.setNumThreads(2)
    pipe = Pipeline(module, "auto")
    pipe.select_version(version)
    file = EXAMPLES[module]
    dest = CACHE / ("s13" if module=="sadeem" and version=="S13" else module)
    dest.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(file))
    samples = []
    try:
        if not cap.isOpened() or (start and not cap.set(cv2.CAP_PROP_POS_FRAMES, start)):
            raise RuntimeError(f"Cannot open example for {module}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        for i in range(count):
            if i:
                for _ in range(step-1):
                    if not cap.grab():
                        raise RuntimeError("Unexpected end of example")
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Unreadable sample")
            idx = start + i*step
            boxes, events = pipe.step(frame, idx/fps)
            f = dest / f"{i}.jpg"
            if not cv2.imwrite(str(f), frame, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                raise OSError("Preview write failed")
            samples.append(dict(frame=idx, at=idx/fps, total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                                shape=list(frame.shape[1::-1]), boxes=boxes, events=compact(events),
                                preview_sha=digest(f)))
    finally:
        cap.release()
    end = compact(pipe.finish())
    if module == "sadeem":
        checks = [json.loads(line) for line in (S12/"checks/PALE12.jsonl").read_text("utf8").splitlines()]
        expected = [r for r in checks if r["event"] == "smoke_tracks"]
        for a, b in zip(samples, expected, strict=True):
            assert [r["track_id"] for r in a["boxes"] if r["label"] == "smoke"] == [
                r["track_id"] for r in b["regions"]]
        assert [e["time_s"] for s in samples for e in s["events"]
                if e["event"] == "review_requested"] == [4.0]
    doc = dict(module=module, version=version if module=="sadeem" else "A02" if module=="athar" else "Y11",
               samples=samples, sha=digest(file), device=pipe.device, end=end)
    (dest/"preview.json").write_text(json.dumps(doc, allow_nan=False), "utf8")
    print(module, len(samples), [len(s["boxes"]) for s in samples],
          [r["time_s"] for s in samples for r in s["events"] if r["event"] == "review_requested"])


if __name__ == "__main__":
    os.environ["YOLO_VERBOSE"] = "False"
    build("sadeem", 0, 1, 15)
    build("yamm", 2410, 5, 50)
    build("athar", 0, 5, 36, "A02")
