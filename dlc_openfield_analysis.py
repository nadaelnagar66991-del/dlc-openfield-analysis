"""
NP5102 Final Report, Part I.2 - Behavioral Analysis with DeepLabCut
Mouse open-field video (DeepLabCut demo: m3v1mp4.mp4), pretrained
SuperAnimal-TopViewMouse model (hrnet_w32 + fasterrcnn_mobilenet_v3_large_fpn).

Pipeline:
  1. Track the mouse with deeplabcut.video_inference_superanimal (CPU).
  2. Export tracking coordinates to CSV.
  3. Compute behavioral measures from the body-center trajectory:
     locomotor speed, cumulative distance, and proportion of time in the
     center zone (central 25% of the trajectory bounding-box area).
  4. Render a labeled video and a representative overlay frame.

Environment used: Python 3.10, deeplabcut 3.0.3, torch 2.14.1+cpu, no GPU.
On this CPU-only box inference runs ~2 frames/s, so the video was processed
in short chunks and the per-chunk result files were merged with frame
offsets (offset bookkeeping shown in merge_results()).

Analyzed interval: 0-9 s (271 frames @ 30 fps). From ~9 s onward the
detector lost the animal on this clip without video adaptation
(video_adapt=False); only frames with reliable detections were analyzed.
"""

import deeplabcut
import pandas as pd
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FPS = 30.0
PCUTOFF = 0.6          # likelihood threshold; low-confidence frames are interpolated
VIDEO = "openfield.mp4"
SUPERANIMAL = "superanimal_topviewmouse"
MODEL = "hrnet_w32"
DETECTOR = "fasterrcnn_mobilenet_v3_large_fpn"

KEYPOINTS = ["nose", "left_ear", "right_ear", "neck", "mid_back",
             "mouse_center", "tail_base"]
SKELETON = [("nose", "neck"), ("neck", "mid_back"), ("mid_back", "mouse_center"),
            ("mouse_center", "tail_base"), ("left_ear", "nose"),
            ("right_ear", "nose"), ("tail_base", "tail1"), ("tail1", "tail2"),
            ("tail2", "tail3")]


def run_inference(videos, dest_folder="results"):
    """Track all videos with the pretrained SuperAnimal-TopViewMouse model."""
    deeplabcut.video_inference_superanimal(
        videos,
        superanimal_name=SUPERANIMAL,
        model_name=MODEL,
        detector_name=DETECTOR,
        video_adapt=False,          # pretrained weights only, no fine-tuning
        create_labeled_video=False, # labeled video is rendered by render_labeled()
        plot_trajectories=False,
        batch_size=8,
        detector_batch_size=4,
        max_individuals=1,          # single mouse in the arena
        device="cpu",
        dest_folder=dest_folder,
    )


def load_result(h5_path):
    df = pd.read_hdf(h5_path)
    ind = df.xs("animal0", level="individuals", axis=1)
    ind.columns = ind.columns.droplevel("scorer")
    return ind


def merge_results(h5_paths):
    """Concatenate per-chunk results, shifting frame indices by chunk length."""
    frames, offset = [], 0
    for p in h5_paths:
        ind = load_result(p)
        ind.index += offset
        offset += len(ind)
        frames.append(ind)
    data = pd.concat(frames).sort_index()
    data.index.name = "frame"
    return data


def export_csv(data, path="openfield_tracking_coordinates.csv"):
    out = data.copy()
    out.columns = [f"{bp}_{c}" for bp, c in out.columns]
    out.insert(0, "time_s", (out.index / FPS).round(4))
    out.to_csv(path)
    return out


def analyze(data):
    """Speed, distance, and center-zone time from the body-center trajectory."""
    mc = data["mouse_center"]
    low = mc["likelihood"] < PCUTOFF
    x = mc["x"].mask(low).interpolate(limit_direction="both")
    y = mc["y"].mask(low).interpolate(limit_direction="both")

    dist = np.sqrt(x.diff()**2 + y.diff()**2)
    speed = (dist * FPS).rolling(5, center=True, min_periods=1).median()

    xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
    w, h = xmax - xmin, ymax - ymin
    # Center zone: central 25% of area of the trajectory bounding box
    # (standard open-field convention; bounding box approximates the arena).
    cx1, cx2 = xmin + 0.25 * w, xmax - 0.25 * w
    cy1, cy2 = ymin + 0.25 * h, ymax - 0.25 * h
    in_center = x.between(cx1, cx2) & y.between(cy1, cy2)

    t = data.index / FPS
    print(f"frames below pcutoff: {low.sum()}/{len(mc)}")
    print(f"center time: {in_center.mean()*100:.1f}%")
    print(f"total distance: {dist.sum():.0f} px")
    print(f"mean speed: {speed.mean():.1f} px/s")

    fig, ax = plt.subplots(figsize=(6, 6))
    sc = ax.scatter(x, y, c=t, cmap="viridis", s=6)
    ax.add_patch(plt.Rectangle((cx1, cy1), cx2 - cx1, cy2 - cy1,
                 fill=False, edgecolor="red", lw=1.5, ls="--",
                 label="center zone"))
    ax.invert_yaxis()
    ax.set_xlabel("x (px)"); ax.set_ylabel("y (px)")
    ax.set_title("Mouse trajectory (body center)"); ax.legend()
    fig.colorbar(sc, label="time (s)"); fig.tight_layout()
    fig.savefig("trajectory.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, speed, lw=1)
    ax.set_xlabel("time (s)"); ax.set_ylabel("speed (px/s)")
    ax.set_title("Locomotor speed (rolling median, window 5 frames)")
    fig.tight_layout(); fig.savefig("speed.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t, dist.cumsum(), lw=1)
    ax.set_xlabel("time (s)"); ax.set_ylabel("cumulative distance (px)")
    ax.set_title("Cumulative distance traveled")
    fig.tight_layout(); fig.savefig("distance.png", dpi=150)


def render_labeled(data, video, out_path="openfield_labeled.mp4"):
    """Overlay predicted coordinates on the video frames."""
    cap = cv2.VideoCapture(video)
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                          FPS, (int(cap.get(3)), int(cap.get(4))))
    n = 0
    while n < len(data):
        ok, frame = cap.read()
        if not ok:
            break
        row = data.iloc[n]
        for bp in KEYPOINTS:
            x, y, l = row[bp]["x"], row[bp]["y"], row[bp]["likelihood"]
            if l >= PCUTOFF:
                cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 0), -1)
                cv2.putText(frame, bp, (int(x) + 5, int(y) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        for a, b in SKELETON:
            xa, ya, la = row[a]["x"], row[a]["y"], row[a]["likelihood"]
            xb, yb, lb = row[b]["x"], row[b]["y"], row[b]["likelihood"]
            if la >= PCUTOFF and lb >= PCUTOFF:
                cv2.line(frame, (int(xa), int(ya)), (int(xb), int(yb)),
                         (255, 0, 0), 1)
        out.write(frame)
        n += 1
    cap.release(); out.release()


if __name__ == "__main__":
    # 1. Inference (chunk the video on CPU; chunks are merged afterward)
    # run_inference(["chunk_0.mp4", "chunk_1.mp4", "chunk_2.mp4"])
    # 2. Merge + export
    # data = merge_results([f"results/chunk_{i}_{SUPERANIMAL}_{MODEL}_{DETECTOR}.h5"
    #                       for i in range(3)])
    # export_csv(data)
    # 3. Behavioral measures + plots
    # analyze(data)
    # 4. Labeled video
    # render_labeled(data, VIDEO)
    pass
