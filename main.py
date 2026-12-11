import cv2
import mediapipe as mp
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Predefined MediaPipe landmark indices for the eye boundaries and irises.

LEFT_EYE = [33, 133, 159, 145]
RIGHT_EYE = [362, 263, 386, 374]

LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]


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

    while True:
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

        cv2.imshow("Eye Mouse", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()