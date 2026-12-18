import cv2
import mediapipe as mp
import time
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from sklearn.linear_model import LinearRegression
from eval import Evaluation, generate_evaluation_points
# Predefined MediaPipe landmark indices for the eye boundaries and irises.

LEFT_EYE = [33, 133, 159, 145]
RIGHT_EYE = [362, 263, 386, 374]

LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]

SCREEN_WIDTH = 800
SCREEN_HEIGHT = 500
EVALUATION_POINTS = generate_evaluation_points(SCREEN_WIDTH, SCREEN_HEIGHT)

CALIBRATION_POINTS = [
    (80, 50),
    (720, 50),
    (80, 450),
    (720, 450)
]

# Estimate gaze direction by calculating the normalized position of the iris center relative to the eye boundaries.
def estimate_gaze(landmarks, eye_indices, iris_indices):
    left, right, top, bottom = [
        landmarks[i] for i in eye_indices
    ]

    iris = landmarks[iris_indices[0]]

    eye_width = right.x - left.x
    eye_height = bottom.y - top.y

    if abs(eye_width) < 1e-6 or abs(eye_height) < 1e-6:
        return None

    gaze_x = (iris.x - left.x) / eye_width
    gaze_y = (iris.y - top.y) / eye_height

    return np.array([gaze_x, gaze_y])

def main():
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path="models/face_landmarker.task"
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1
    )

    landmarker = vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        print("Failed to open webcam")
        landmarker.close()
        return
    calibration_index = 0
    gaze_samples = []
    screen_samples = []
    model = LinearRegression()
    calibrated = False
    evaluation = None
    gaze = None
    while True:
        gaze = None
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )
        timestamp = time.monotonic_ns() // 1_000_000
        results = landmarker.detect_for_video(
            mp_image, timestamp
        )

        if results.face_landmarks:
            landmarks = results.face_landmarks[0]
            h, w, _ = frame.shape
            def draw_points(indices, color):
                for idx in indices:
                    point = landmarks[idx]
                    x = int(point.x * w)
                    y = int(point.y * h)

                    cv2.circle(frame, (x, y), 2, color, -1)

            draw_points(LEFT_EYE, (0, 255, 0))
            draw_points(RIGHT_EYE, (0, 255, 0))
            draw_points(LEFT_IRIS, (0, 0, 255))
            draw_points(RIGHT_IRIS, (0, 0, 255))
            left_gaze=estimate_gaze(
                landmarks,LEFT_EYE,LEFT_IRIS
            )
            right_gaze =estimate_gaze(
                landmarks, RIGHT_EYE, RIGHT_IRIS
            )
            if left_gaze is not None and right_gaze is not None:
                gaze = (left_gaze+right_gaze) / 2
                gaze_x, gaze_y = gaze
                cv2.putText(
                    frame,
                    f"Gaze X: {gaze_x:.3f} | Y: {gaze_y:.3f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )
        cv2.imshow("Eye Mouse", frame)
        screen = np.zeros(
            (SCREEN_HEIGHT, SCREEN_WIDTH, 3),
            dtype=np.uint8
        )
        if not calibrated:
            point = CALIBRATION_POINTS[calibration_index]
            cv2.circle(screen, point, 10, (0, 255, 0), -1)
            cv2.putText(
                screen,
                f"Look at point {calibration_index + 1} and press SPACE",
                (100, 250),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
        elif evaluation is not None:
            target = evaluation.target
            cv2.circle(screen, target, 10, (0, 0, 255), -1)
            cv2.circle(screen, target, 2, (255, 255, 255), -1)

            status = ("Press SPACE when ready" if evaluation.start_time is None else "Hold steady")
            cv2.putText(screen, status, (20, 490), cv2.FONT_HERSHEY_SIMPLEX,0.6, (255, 255, 255), 1)

            prediction = None
            if gaze is not None and np.isfinite(gaze).all(): prediction = model.predict(gaze.reshape(1, -1))[0]
            evaluation.update(prediction, time.monotonic())

            if evaluation.target is None:
                mean, rmse = evaluation.summary()
                print(f"Overall mean error: {mean:.1f} px")
                print(f"Overall RMSE: {rmse:.1f} px")

                evaluation.print_extra_metrics((SCREEN_WIDTH, SCREEN_HEIGHT))
                evaluation = None
        elif gaze is not None:
            # Predict screen coordinates from the current gaze features
            prediction = model.predict(gaze.reshape(1, -1))[0]

            # Restrict predicted coordinates to the screen boundaries
            x = int(np.clip(prediction[0], 0, SCREEN_WIDTH - 1))
            y = int(np.clip(prediction[1], 0, SCREEN_HEIGHT - 1))

            # Display the predicted gaze position
            cv2.circle(screen, (x, y), 12, (0, 255, 0), -1)

            cv2.putText(
                screen,
                f"Predicted position: ({x}, {y})",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
        cv2.imshow("Calibration", screen)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("e") and calibrated:
            if evaluation is None:
                evaluation = Evaluation(EVALUATION_POINTS)
                print("Press SPACE when ready. Press E to cancel.")
            else:
                evaluation = None
                print("Evaluation cancelled.")

        elif key == ord(" ") and evaluation is not None:
            if evaluation.target == target:
                evaluation.start_target(time.monotonic())
        if key == ord(" ") and not calibrated:
            if gaze is not None:
                gaze_samples.append(gaze.copy())
                screen_samples.append(
                    CALIBRATION_POINTS[calibration_index]
                )
                print(
                    f"Recorded point {calibration_index + 1}: "
                    f"{gaze}"
                )
                calibration_index += 1
                if calibration_index==len(CALIBRATION_POINTS):
                    model.fit(
                        np.array(gaze_samples),
                        np.array(screen_samples))
                    calibrated = True
                    print("Calibration complete!")
            else:
                print("No gaze detected. Try again.")

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()