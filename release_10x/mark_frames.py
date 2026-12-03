"""Step through the original video to mark the feed stop or first invalid frame."""
import argparse
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    args = parser.parse_args()
    cap = cv2.VideoCapture(str(args.video.resolve()))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or count < 1:
        parser.exit(2, "Cannot seek in this video. Use an original constant-frame-rate recording.\n")
    title = "Feed marker / original frame index"
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.createTrackbar("frame", title, 0, max(1, count - 1), lambda pos: None)
    last = -1
    try:
        while cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 1:
            index = min(count - 1, cv2.getTrackbarPos("frame", title))
            if index != last:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Cannot read frame {index}")
                h,w = frame.shape[:2]
                scale = min(1, 1250 / w, 720 / h)
                frame = cv2.resize(frame, None, fx=scale, fy=scale)
                panel = cv2.copyMakeBorder(frame, 32, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(panel, f"Frame {index}    A/D: -/+1    J/L: -/+10    S: print index    Esc: close",
                            (5,22), 0, 0.54, (255,255,255), 1)
                cv2.imshow(title, panel)
                last = index
            key = cv2.waitKey(30) & 255
            if key == 27:
                break
            if key == ord("s"):
                print(f"{args.video.name}: {index}", flush=True)
            steps = {ord("a"):-1, ord("d"):1, ord("j"):-10, ord("l"):10}
            if key in steps:
                cv2.setTrackbarPos("frame", title, max(0, min(count-1, index + steps[key])))
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
