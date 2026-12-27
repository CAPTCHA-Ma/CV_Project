"""Independently verify the detection and measurement interfaces on a raw camera, raw video, or rectified video."""

import argparse
import json
from collections import deque
from contextlib import closing
from pathlib import Path

import cv2

from calibration.undistortion import Undistorter
from .detector import DEFAULT_WEIGHTS, Detector
from .stabilization import FrameMap, prepare_frames


def frames(cap, rectified, limit):
    rectify = None if rectified else Undistorter()
    n = 0
    while not limit or n < limit:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame if rectified else rectify.undistort(frame)
        n += 1


def stabilized_stream(detector, seq, lookahead, stabilize):
    # YOLO lookahead delays output; always pair by frame index so the latest frame's displacement field is never used.
    pending = deque()
    with closing(prepare_frames(seq, stabilize)) as stream:

        def inputs():
            for index, prepared in enumerate(stream):
                pending.append((index, prepared.mapping, prepared.stabilize_ms))
                yield prepared.image

        for index, frame, results, ms in detector.stream(inputs(), lookahead):
            n, mapping, stabilize_ms = pending.popleft()
            if n != index:
                raise RuntimeError("Stabilization and detection frame indices do not match")
            yield index, frame, results, ms, mapping, stabilize_ms


def annotate(frame, results, measure, mapping=FrameMap(), contact_method="center"):
    if measure:
        from measurement.homography import pixel_to_ground
        from measurement.distance import calculate_distance
    canvas = frame.copy()
    for det in results:
        x, y, r, b = (round(v) for v in det["bbox"])
        text = f"bump {det['confidence']:.2f}"
        if measure:
            point, calibrated = mapping.contacts(
                frame, det["bbox"], method=contact_method
            )
            xy = pixel_to_ground(*calibrated) if calibrated is not None else None
            dist = calculate_distance(xy) if xy is not None else None
            det.update(contact=point, calibrated_contact=calibrated, distance=dist)
            if point is not None:
                cv2.circle(canvas, tuple(map(round, point)), 5, (0, 145, 255), -1)
            text += f"  {dist['forward']:.2f} m" if dist else "  invalid"
        cv2.rectangle(canvas, (x, y), (r, b), (80, 230, 30), 2)
        origin = (max(x, 0), max(24, y - 7))
        for color, thick in [((0, 0, 0), 4), ((80, 230, 30), 2)]:
            cv2.putText(
                canvas,
                text,
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                thick,
                cv2.LINE_AA,
            )
    return canvas


def run(a):
    detector = Detector(
        a.weights,
        imgsz=a.imgsz,
        conf=a.conf,
        device=a.device,
        temporal=a.temporal,
        low=a.low,
        max_gap=a.max_gap,
    )
    source = int(a.source) if a.source.isdecimal() else a.source
    cap = cv2.VideoCapture(source)
    writer = None
    stream = None
    if isinstance(source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    try:
        if not cap.isOpened():
            raise OSError(a.source)
        fps = cap.get(cv2.CAP_PROP_FPS) if a.output else None
        seq = frames(cap, a.rectified, a.max_frames)
        count = 0
        stabilize = not a.rectified if a.stabilize is None else a.stabilize
        stream = stabilized_stream(detector, seq, a.lookahead, stabilize)
        for i, frame, results, ms, mapping, stabilize_ms in stream:
            annotated = annotate(frame, results, a.measure, mapping, a.contact_method)
            if a.output:
                if writer is None:
                    if not 0 < fps < 1000:
                        raise ValueError("Cannot read source frame rate")
                    a.output.parent.mkdir(exist_ok=True, parents=True)
                    writer = cv2.VideoWriter(
                        str(a.output),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        fps,
                        frame.shape[1::-1],
                    )
                    if not writer.isOpened():
                        raise OSError(a.output)
                writer.write(annotated)
            count += 1
            print(
                json.dumps(
                    dict(
                        frame=i,
                        stabilize_ms=round(stabilize_ms, 2),
                        detect_ms=round(ms, 2),
                        detections=results,
                    )
                ),
                flush=True,
            )
            if a.display:
                cv2.imshow("Speed bump", annotated)
                if cv2.waitKey(1) & 255 in (27, ord("q")):
                    break
        if not count:
            raise OSError("No valid frames were read")
    finally:
        if stream is not None:
            stream.close()
        cap.release()
        if writer is not None:
            writer.release()
        if a.display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="Camera index or video path")
    parser.add_argument(
        "--rectified", action="store_true", help="Input is already rectified; skip undistortion"
    )
    parser.add_argument(
        "--measure", action="store_true", help="For raw camera frames matching the calibration only"
    )
    parser.add_argument(
        "--contact-method",
        choices=("p0", "center", "p1"),
        default="center",
        help="Distance reference point: p0 bottom-centre, center box diagonal intersection, p1 front-edge refinement",
    )
    parser.add_argument("--output", type=Path, help="Save annotated MP4")
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--low", type=float, default=0.10)
    parser.add_argument("--max-gap", type=int, default=3)
    parser.add_argument(
        "--stabilize",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Real-time stabilization before YOLO; enabled by default for raw input, disabled for --rectified",
    )
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--lookahead", type=int, default=0)
    args = parser.parse_args()
    if args.measure and args.rectified:
        parser.error("Stabilized frames may deviate from the ground calibration; use raw camera input for measurement")
    if args.max_frames < 0 or (args.output and args.output.exists()):
        parser.error("Frame limit must be non-negative and the output path must be a new file")
    run(args)
