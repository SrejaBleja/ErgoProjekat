# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["mediapipe", "opencv-python", "numpy", "requests"]
# ///
import argparse
import json
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import requests
from mediapipe.tasks.python import BaseOptions, vision

HERE = Path(__file__).parent
MODEL = HERE / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
POSES = HERE / "poses.json"

MOTORS = ["m1", "m2", "m3", "m4", "m5", "m6"]
LOW = np.array([-150, -90, -90, -150, -90, -110], float) + 5
HIGH = np.array([150, 125, 90, 150, 90, 90], float) - 5

# Hand positions used for calibration, as a fraction of the image
LEFT, RIGHT, TOP, BOTTOM = 0.2, 0.8, 0.2, 0.8
CORNERS = [("top left", LEFT, TOP), ("top right", RIGHT, TOP),
           ("bottom left", LEFT, BOTTOM), ("bottom right", RIGHT, BOTTOM)]

SEND_HZ = 15
SMOOTH_SECONDS = 0.15


class Robot:
    def __init__(self, host):
        self.url = f"http://{host}:6969"
        self.http = requests.Session()

    def get(self, path):
        answer = self.http.get(self.url + path, timeout=2)
        answer.raise_for_status()
        return answer.text

    def set_all(self, register, values):
        self.get("/motors/set/registers/" + ";".join(
            f"{m}:{register}:{v}" for m, v in zip(MOTORS, values)))

    def read(self):
        text = self.get(f"/motors/{';'.join(MOTORS)}/get/present_position")
        return np.array([float(v) for v in text.split(";")])

    def move(self, angles):
        self.set_all("goal_position", [round(float(a), 1) for a in angles])

    def limp(self):
        self.set_all("compliant", [True] * 6)

    def stiff(self, speed):
        self.move(self.read())
        self.set_all("moving_speed", [speed] * 6)
        self.set_all("compliant", [False] * 6)


class FakeRobot:
    def __init__(self):
        self.angles = np.zeros(6)

    def read(self):
        return self.angles.copy()

    def move(self, angles):
        self.angles = np.array(angles, float)

    def limp(self):
        pass

    def stiff(self, speed):
        pass


class Camera:
    # Reads in the background so we always work on the newest frame
    def __init__(self, source, host):
        self.frame = None
        self.count = 0
        self.running = True
        if source == "robot":
            self.url = f"http://{host}:6969/frame.png"
            self.http = requests.Session()
            self.grab = self.grab_robot
        else:
            self.video = cv2.VideoCapture(int(source) if source.isdigit() else source)
            if not self.video.isOpened():
                raise SystemExit(f"Cannot open camera {source}. Try --camera 1, "
                                 "or allow camera access for your terminal.")
            self.grab = self.grab_local
        threading.Thread(target=self.loop, daemon=True).start()

    def grab_robot(self):
        try:
            data = self.http.get(self.url, timeout=2).content
            return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except (requests.RequestException, cv2.error):
            return None

    def grab_local(self):
        ok, frame = self.video.read()
        return frame if ok else None

    def loop(self):
        while self.running:
            frame = self.grab()
            if frame is None:
                time.sleep(0.05)
                continue
            self.frame = frame
            self.count += 1

    def wait_first(self):
        end = time.time() + 10
        while self.frame is None:
            if time.time() > end:
                raise SystemExit("The camera gives no picture.")
            time.sleep(0.05)


class HandFinder:
    def __init__(self):
        if not MODEL.exists():
            print("Downloading the hand model (about 8 MB, only once)...")
            part = MODEL.with_suffix(".part")
            urllib.request.urlretrieve(MODEL_URL, part)
            part.rename(MODEL)
        self.model = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=MODEL.read_bytes()),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1))
        self.last_ms = 0

    def find(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.last_ms = max(self.last_ms + 1, int(time.monotonic() * 1000))
        hands = self.model.detect_for_video(image, self.last_ms).hand_landmarks
        if not hands:
            return None
        palm = [hands[0][i] for i in (0, 5, 9, 13, 17)]
        return np.array([np.mean([p.x for p in palm]), np.mean([p.y for p in palm])])


def hand_to_angles(hand, poses):
    u = np.clip((hand[0] - LEFT) / (RIGHT - LEFT), 0, 1)
    v = np.clip((hand[1] - TOP) / (BOTTOM - TOP), 0, 1)
    tl, tr, bl, br = poses
    top = tl * (1 - u) + tr * u
    bottom = bl * (1 - u) + br * u
    return np.clip(top * (1 - v) + bottom * v, LOW, HIGH)


class Mover:
    # Sends in the background so a slow network does not freeze the picture
    def __init__(self, robot, speed):
        self.robot = robot
        self.speed = speed
        self.goal = None
        self.angles = robot.read()
        self.error = None
        self.running = True
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        last = time.monotonic()
        while self.running:
            time.sleep(1 / SEND_HZ)
            now = time.monotonic()
            dt, last = min(now - last, 0.2), now
            if self.goal is None:
                continue
            step = (self.goal - self.angles) * (1 - np.exp(-dt / SMOOTH_SECONDS))
            step = np.clip(step, -self.speed * dt, self.speed * dt)
            if np.abs(step).max() < 0.05:
                continue
            try:
                self.robot.move(self.angles + step)
                self.angles = self.angles + step
                self.error = None
            except requests.RequestException:
                self.error = "robot not answering"

    def stop(self):
        self.running = False
        self.thread.join()


def write(frame, text, line=0, color=(255, 255, 255)):
    place = (15, 30 + 28 * line)
    cv2.putText(frame, text, place, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
    cv2.putText(frame, text, place, cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 1)


def calibrate(robot, camera):
    input("The motors will go limp. HOLD THE ARM, then press Enter here... ")
    robot.limp()
    poses = []
    for name, x, y in CORNERS:
        while True:
            frame = camera.frame.copy()
            h, w = frame.shape[:2]
            cv2.circle(frame, (int(x * w), int(y * h)), 22, (0, 200, 255), 3)
            write(frame, f"Pose {len(poses) + 1}/4: where should the arm be")
            write(frame, f"when your hand is at the circle ({name})?", 1)
            write(frame, "Bend the arm there, then press SPACE (Q = quit)", 2)
            cv2.imshow("Ergo Jr", frame)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("q"):
                raise SystemExit("Calibration cancelled. The arm is still limp.")
            if key == ord(" "):
                poses.append(robot.read())
                print(name, poses[-1].round(1))
                break
    POSES.write_text(json.dumps([p.tolist() for p in poses], indent=2))
    print("Saved to", POSES)
    return poses


def follow(robot, camera, finder, poses, speed):
    robot.stiff(speed)
    mover = Mover(robot, speed)
    paused = False
    seen = -1
    hand = None
    print("Following. SPACE = pause, Q = quit")
    try:
        while True:
            if camera.count != seen:
                seen = camera.count
                frame = camera.frame.copy()
                hand = finder.find(frame)
                mover.goal = None if hand is None or paused else hand_to_angles(hand, poses)
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (int(LEFT * w), int(TOP * h)),
                              (int(RIGHT * w), int(BOTTOM * h)), (120, 120, 120), 1)
                if hand is not None:
                    cv2.circle(frame, (int(hand[0] * w), int(hand[1] * h)), 14, (0, 255, 0), 3)
                state = "PAUSED" if paused else "following" if hand is not None else "no hand"
                write(frame, mover.error or state)
                write(frame, " ".join(f"{m}:{a:.0f}" for m, a in zip(MOTORS, mover.angles)), 1)
                cv2.imshow("Ergo Jr", frame)
            key = cv2.waitKey(5) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                paused = not paused
                mover.goal = None
    finally:
        mover.stop()


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--host", default="poppy.local", help="robot address")
    args.add_argument("--camera", default="robot", help="robot, 0, 1, or a video file")
    args.add_argument("--calibrate", action="store_true", help="record the 4 poses again")
    args.add_argument("--speed", type=float, default=60, help="max degrees per second")
    args.add_argument("--sim", action="store_true", help="try it without the robot")
    args = args.parse_args()
    if args.speed <= 0:
        raise SystemExit("--speed must be above 0")

    if args.sim:
        robot = FakeRobot()
        source = "0" if args.camera == "robot" else args.camera
        poses = [np.array(p, float) for p in (
            [45, -20, 20, 0, 30, 0], [-45, -20, 20, 0, 30, 0],
            [45, 40, -20, 0, 30, 0], [-45, 40, -20, 0, 30, 0])]
    else:
        robot = Robot(args.host)
        source = args.camera
        try:
            print("Robot found:", robot.read().round(1))
        except (requests.RequestException, ValueError) as e:
            raise SystemExit(f"Cannot talk to the robot at {robot.url}. "
                             f"Is the Snap! server started?\n{e}")

    finder = HandFinder()
    camera = Camera(source, args.host)
    camera.wait_first()
    if not args.sim:
        if args.calibrate or not POSES.exists():
            poses = calibrate(robot, camera)
        else:
            poses = [np.array(p) for p in json.loads(POSES.read_text())]

    try:
        follow(robot, camera, finder, poses, args.speed)
    finally:
        camera.running = False
        cv2.destroyAllWindows()
        if not args.sim:
            input("The arm is holding still. HOLD IT, then press Enter to make it limp... ")
            robot.limp()


if __name__ == "__main__":
    main()
