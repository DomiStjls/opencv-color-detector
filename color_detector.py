"""Find colored regions in a desktop OpenCV video or a synthetic frame."""

import argparse
from pathlib import Path

import cv2
import numpy as np


COLORS = {
    'red': (((0, 110, 110), (10, 255, 255)), ((170, 110, 110), (179, 255, 255))),
    'yellow': (((20, 110, 110), (35, 255, 255)),),
}
PALETTE = {'red': (0, 0, 255), 'yellow': (0, 220, 220)}


def find_regions(frame, min_area=500):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    kernel = np.ones((5, 5), np.uint8)
    regions = []
    for name, intervals in COLORS.items():
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for low, high in intervals:
            mask |= cv2.inRange(hsv, low, high)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions.extend((name, cv2.boundingRect(c)) for c in contours if cv2.contourArea(c) >= min_area)
    return regions


def draw_regions(frame, regions):
    result = frame.copy()
    for label, (x, y, w, h) in regions:
        color = PALETTE[label]
        cv2.rectangle(result, (x, y), (x + w - 1, y + h - 1), color, 2)
        cv2.putText(result, label, (x, max(y - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
    return result


def demo():
    frame = np.full((240, 360, 3), 235, dtype=np.uint8)
    cv2.rectangle(frame, (40, 55), (125, 160), (0, 0, 225), -1)
    cv2.circle(frame, (245, 110), 38, (0, 245, 245), -1)
    cv2.circle(frame, (200, 190), 2, (0, 0, 225), -1)
    regions = find_regions(frame)
    path = Path('demo-output.png')
    if not cv2.imwrite(str(path), draw_regions(frame, regions)):
        raise OSError(f'Could not write {path}')
    print(f'{len(regions)} regions: {", ".join(name for name, _ in regions)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--demo', action='store_true', help='save a synthetic example')
    source.add_argument('--video', help='use a video file instead of the default camera')
    args = parser.parse_args()
    if args.demo:
        demo()
        return
    cap = cv2.VideoCapture(args.video if args.video else 0)
    try:
        if not cap.isOpened():
            raise SystemExit('Cannot open video source')
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow('Color detection', draw_regions(frame, find_regions(frame)))
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
