"""Run a synthetic demo or replay an offline recording."""
from argparse import ArgumentParser
from contextlib import nullcontext, redirect_stdout
import json
from pathlib import Path
import sys

from .core import Detection, LABELS, Policy, ReviewEngine
from .video import replay


def demo(emit):
    engine = ReviewEngine("yamm", "synthetic")
    box = (0.1, 0.2, 0.4, 0.7)
    normal = Detection("Person in water", 0.94, box)
    signal = Detection("Person drowning", 0.77, box)
    for index, detections in enumerate([[normal], [signal], [], [signal], [signal], [signal], [signal]]):
        for event in engine.step(index / 3, detections):
            emit(event)
    for event in engine.finish():
        emit(event)


def main(argv=None):
    parser = ArgumentParser(description="ZIMAM v2 • offline review only")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="Synthetic replay with no extra dependencies")
    video = commands.add_parser("video", help="Local constant-rate recording, CPU only")
    video.add_argument("--module", required=True, choices=sorted(LABELS))
    variant = video.add_mutually_exclusive_group()
    variant.add_argument("--pilot", action="store_true", help="Opt in to the experimental Sadeem S01 checkpoint")
    variant.add_argument("--s02", action="store_true", help="Opt in to the Sadeem S02 fine-tuned checkpoint")
    variant.add_argument("--s03", action="store_true", help="Opt in to the Sadeem S03 fine-tuned checkpoint")
    variant.add_argument("--s04", action="store_true", help="Opt in to the Sadeem S04 checkpoint")
    variant.add_argument("--s05", action="store_true", help="S05 detection with smoke, fog, steam and dust scene scores")
    variant.add_argument("--s06", action="store_true", help="S06 smoke, fog, steam, dust and flame boxes")
    variant.add_argument("--s07", action="store_true", help="S07 independent material and cloud boxes")
    variant.add_argument("--s08", action="store_true", help="S07 boxes with S08 local spatial and motion verification")
    variant.add_argument("--s09", action="store_true", help="S08 plus independent smoke and steam proposals")
    variant.add_argument("--s10", action="store_true", help="S09 plus motion-compensated smoke tracks and initial review")
    variant.add_argument("--s11", action="store_true", help="S10 with verified smoke regions, wide pans and CUDA support")
    variant.add_argument("--s12", action="store_true", help="S11 with a secondary light forest smoke tracker")
    video.add_argument("--device", choices=("auto", "cpu", "cuda"), help="S11 or S12 inference device (default auto)")
    video.add_argument("--region-weights", type=Path, help="Optional S06/S07 region proposals for inspection only")
    video.add_argument("--scene-weights", type=Path, help="Path to S05 scene/classes.pt in a relocated run")
    video.add_argument("--s04-mode", choices=["raw","motion","detail","directional","filtered"],
                       help="S04 full frame, motion, zoom, stricter rise/expansion, or experimental context verifier")
    video.add_argument("--weights", type=Path, required=True)
    video.add_argument("--video", type=Path, required=True)
    video.add_argument("--source-id", required=True)
    video.add_argument("--every", type=int, help="Analyze every Nth frame (S04-S12 default to about 3 Hz, older modes to N=10)")
    video.add_argument("--score", type=float, default=Policy.score)
    video.add_argument("--output", type=Path, help="Create a new JSONL file instead of stdout")
    args = parser.parse_args(argv)
    try:
        if args.command == "demo":
            demo(lambda event: print(json.dumps(event)))
            return 0
        if args.device and not (args.s11 or args.s12):
            parser.error("--device requires --s11 or --s12")
        if (args.pilot or args.s02 or args.s03 or args.s04 or args.s05 or args.s06 or args.s07 or args.s08 or args.s09 or args.s10 or args.s11 or args.s12) and args.module != "sadeem":
            parser.error("Experimental weights require --module sadeem")
        if args.scene_weights and not args.s05:
            parser.error("--scene-weights requires --s05")
        if args.region_weights and not (args.s06 or args.s07):
            parser.error("--region-weights requires --s06 or --s07")
        if args.s04_mode and not args.s04:
            parser.error("--s04-mode requires --s04")
        engine = ReviewEngine(args.module, args.source_id, Policy(score=args.score))
        if args.output and args.output.suffix.lower() != ".jsonl":
            parser.error("--output requires a new .jsonl file")
        target = args.output.open("x", encoding="utf-8") if args.output else nullcontext(sys.stdout)
        # Keep third-party startup messages out of the JSON stream.
        with target as out, redirect_stdout(sys.stderr):
            def emit(event):
                print(json.dumps(event, allow_nan=False), file=out, flush=True)

            replay(engine, args.video, args.weights, args.every, emit, pilot=args.pilot, s02=args.s02,
                   s03=args.s03, s04=args.s04, mode=args.s04_mode,
                   s05=args.s05, scene_weights=args.scene_weights,
                   s06=args.s06, region_weights=args.region_weights, s07=args.s07, s08=args.s08,
                   s09=args.s09, s10=args.s10, s11=args.s11, s12=args.s12, device=args.device)
        return 0
    except (OSError, ImportError, RuntimeError, ValueError) as exc:
        print(f"Replay error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
