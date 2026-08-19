import sys
import time
from collections import deque

import cv2

CAPTURE_BACKEND = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_DSHOW

# Regulation golf ball diameter, used to self-calibrate pixels-per-inch from
# the ball's own apparent size at rest (no separate calibration object needed).
BALL_DIAMETER_INCHES = 1.68
IN_PER_SEC_PER_MPH = 17.6

RESTING_DISPLACEMENT_PX = 3       # frame-to-frame jitter still counted as "at rest"
MIN_RESTING_SAMPLES = 10          # resting radius samples needed before trusting calibration
IMPACT_TRACK_FRAMES = 6           # frames to follow the ball after impact before computing speed
MAX_MISSED_FRAMES = 3             # consecutive lost-detection frames before finalizing early

# Swap this to switch hardware. Thresholds are scaled per-profile since
# resolution/fps change how big the ball looks and how far it moves per frame.
ACTIVE_PROFILE = "gopro"

CAMERA_PROFILES = {
    # Interim: GoPro in USB webcam mode (GoPro Webcam app required).
    # Live webcam mode tops out ~60fps, fine for getting the pipeline working
    # but not for precise impact-speed timing.
    "gopro": dict(
        index=0, width=1280, height=720, fps=60,
        min_ball_area=300, max_ball_area=8000,
        impact_displacement_px=25,
    ),
    # PS3 Eye over DirectShow, requesting its high-fps QVGA mode.
    # If frames still arrive at ~30fps, the CL-Eye Platform Driver isn't
    # installed/active, or the OS is silently falling back to a lower mode.
    "ps3eye": dict(
        index=0, width=320, height=240, fps=187,
        min_ball_area=15, max_ball_area=400,
        impact_displacement_px=12,
    ),
}

PROFILE = CAMERA_PROFILES[ACTIVE_PROFILE]
MIN_CIRCULARITY = 0.7


def open_camera():
    """Open the active profile's camera and request its target resolution/fps."""
    cap = cv2.VideoCapture(PROFILE["index"], CAPTURE_BACKEND)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, PROFILE["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, PROFILE["height"])
    cap.set(cv2.CAP_PROP_FPS, PROFILE["fps"])

    if not cap.isOpened():
        raise RuntimeError(
            "Could not open camera. Check that the PS3 Eye driver "
            "(CL-Eye Platform Driver) is installed and the camera is plugged in."
        )

    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Camera opened at {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
          f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {actual_fps:.1f}fps")
    return cap


def find_ball(frame, bg_subtractor):
    """Find the largest circular moving blob in the frame and return its (x, y, radius)."""
    fg_mask = bg_subtractor.apply(frame)
    _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, None)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_area = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area < PROFILE["min_ball_area"] or area > PROFILE["max_ball_area"]:
            continue
        perimeter = cv2.arcLength(c, True)
        if perimeter == 0:
            continue
        circularity = 4 * 3.14159 * area / (perimeter * perimeter)
        if circularity < MIN_CIRCULARITY:
            continue
        if area > best_area:
            (x, y), radius = cv2.minEnclosingCircle(c)
            best = (x, y, radius)
            best_area = area

    return best


def finalize_speed(impact_track, pixels_per_inch):
    """Convert a tracked post-impact position sequence into an mph speed estimate."""
    if len(impact_track) < 2 or pixels_per_inch is None:
        return None

    t0, x0, y0 = impact_track[0]
    t1, x1, y1 = impact_track[-1]
    dt = t1 - t0
    if dt <= 0:
        return None

    distance_px = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    distance_in = distance_px / pixels_per_inch
    speed_in_per_sec = distance_in / dt
    return speed_in_per_sec / IN_PER_SEC_PER_MPH


def main():
    """Run the live capture loop: detect the ball, calibrate at rest, and report speed on impact."""
    cap = open_camera()
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=25, detectShadows=False)

    last_pos = None
    last_time = None
    resting_radii = deque(maxlen=30)

    state = "IDLE"          # IDLE -> TRACKING -> IDLE
    impact_track = []
    missed_frames = 0

    print("Watching for ball impact. Press 'q' to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Frame grab failed, retrying...")
                continue

            ball = find_ball(frame, bg_subtractor)
            now = time.time()

            if ball is not None:
                x, y, radius = ball
                cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 0), 2)
                missed_frames = 0

                if state == "IDLE":
                    if last_pos is not None:
                        dx = x - last_pos[0]
                        dy = y - last_pos[1]
                        displacement = (dx ** 2 + dy ** 2) ** 0.5

                        if displacement <= RESTING_DISPLACEMENT_PX:
                            resting_radii.append(radius)
                        elif displacement > PROFILE["impact_displacement_px"]:
                            state = "TRACKING"
                            impact_track = [(last_time, last_pos[0], last_pos[1]), (now, x, y)]

                elif state == "TRACKING":
                    impact_track.append((now, x, y))
                    if len(impact_track) >= IMPACT_TRACK_FRAMES:
                        pixels_per_inch = None
                        if len(resting_radii) >= MIN_RESTING_SAMPLES:
                            avg_radius = sum(resting_radii) / len(resting_radii)
                            pixels_per_inch = (2 * avg_radius) / BALL_DIAMETER_INCHES

                        speed_mph = finalize_speed(impact_track, pixels_per_inch)
                        if speed_mph is not None:
                            print(f"[IMPACT] ball speed ~ {speed_mph:.1f} mph")
                        else:
                            print("[IMPACT] detected, but not enough calibration data for a speed estimate "
                                  "(let the ball sit still in frame for a moment before hitting it)")

                        state = "IDLE"
                        impact_track = []
                        resting_radii.clear()

                last_pos = (x, y)
                last_time = now

            else:
                if state == "TRACKING":
                    missed_frames += 1
                    if missed_frames >= MAX_MISSED_FRAMES and len(impact_track) >= 2:
                        pixels_per_inch = None
                        if len(resting_radii) >= MIN_RESTING_SAMPLES:
                            avg_radius = sum(resting_radii) / len(resting_radii)
                            pixels_per_inch = (2 * avg_radius) / BALL_DIAMETER_INCHES

                        speed_mph = finalize_speed(impact_track, pixels_per_inch)
                        if speed_mph is not None:
                            print(f"[IMPACT] ball speed ~ {speed_mph:.1f} mph (ball left frame)")

                        state = "IDLE"
                        impact_track = []
                        resting_radii.clear()
                        last_pos = None

            cv2.imshow("Fairway - Ball Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
