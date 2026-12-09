from pathlib import Path

import cv2

SAMPLES_DIR = Path(r"C:\Users\Beth2\Pictures\Camera Roll")
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv"}
MIN_AREA = 100
SHOW_WINDOW = True      # set to False to run fast with no window


def analyse_video(path):
    """Run frame differencing on one video. Returns (total_frames, motion_frames)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"  Could not open {path.name}")
        return 0, 0

    prev = None
    total = 0
    motion_frames = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        total += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)

        if prev is None:
            prev = gray
            continue

        diff = cv2.absdiff(prev, gray)
        thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        found = False
        for c in contours:
            if cv2.contourArea(c) < MIN_AREA:
                continue
            found = True
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, "BETH", (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if found:
            motion_frames += 1

        prev = gray

        if SHOW_WINDOW:
            cv2.imshow(path.name, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):   # q skips to the next video
                break

    cap.release()
    cv2.destroyAllWindows()
    return total, motion_frames


def main():
    videos = sorted(
        p for p in SAMPLES_DIR.iterdir() if p.suffix.lower() in VIDEO_TYPES
    )
    if not videos:
        raise SystemExit(f"No videos found in {SAMPLES_DIR.resolve()}")

    print(f"{'Video':<30}{'Frames':>8}{'With motion':>13}{'%':>7}")
    print("-" * 58)

    for video in videos:
        total, motion = analyse_video(video)
        pct = (motion / total * 100) if total else 0
        print(f"{video.name:<30}{total:>8}{motion:>13}{pct:>6.1f}%")


if __name__ == "__main__":
    main()