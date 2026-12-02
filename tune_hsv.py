"""Tune one HSV interval against a webcam feed."""

import cv2


def main():
    window = 'HSV thresholds'
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            raise SystemExit('Cannot open webcam')
        cv2.namedWindow(window)
        channels = (('H', 0, 10, 179), ('S', 100, 255, 255), ('V', 100, 255, 255))
        for channel, low, high, limit in channels:
            for name, value in ((f'{channel} low', low), (f'{channel} high', high)):
                cv2.createTrackbar(name, window, value, limit, lambda _: None)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            low = tuple(cv2.getTrackbarPos(f'{c} low', window) for c, *_ in channels)
            high = tuple(cv2.getTrackbarPos(f'{c} high', window) for c, *_ in channels)
            mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), low, high)
            cv2.imshow(window, cv2.bitwise_and(frame, frame, mask=mask))
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
