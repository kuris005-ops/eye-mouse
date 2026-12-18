import cv2
import mediapipe as mp
import time
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from scipy.spatial.transform import Rotation
import openvino as ov
import pyautogui
pyautogui.PAUSE = 0.01
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 500
from eval import Evaluation, generate_evaluation_points
EVALUATION_POINTS = generate_evaluation_points(SCREEN_WIDTH, SCREEN_HEIGHT)
# Predefined MediaPipe landmark indices for the eye boundaries and irises.

LEFT_EYE = [362, 263, 386, 374]
RIGHT_EYE = [33, 133, 159, 145]

LEFT_IRIS = [473, 474, 475, 476, 477]
RIGHT_IRIS = [468, 469, 470, 471, 472]


GAZE_TO_SCREEN = np.array([
    [-1, 0, 0],
    [0, -1, 0],
    [0, 0, 1]
],dtype = np.float64)

CALIBRATION_POINTS = [
    (80, 50),   (400, 50),   (720, 50),
    (80, 250),  (400, 250),  (720, 250),
    (80, 450),  (400, 450),  (720, 450)
]
HEAD_LANDMARKS = [
    33, 133, 362, 263,  # eye corners
    168, 6, 197, 1,    # nose region
    10, 151,           # forehead
    234, 454           # sides of face
]
def calculate_eye_openness(landmarks, eye_indices, frame):
    h, w = frame.shape[:2]
    left, right, top, bottom = np.array([[landmarks[i].x * w, landmarks[i].y * h]
        for i in eye_indices])
    
    width = np.linalg.norm(right - left)
    height = np.linalg.norm(bottom - top)
    if width < 1e-6: return None

    return height / width
def get_head_displacement(reference_points, current_points, frame, reference_depth):
    movement = np.median(np.linalg.norm( current_points-reference_points, axis=1))
   
   # iggnore minor landmark jitter
    if movement < 3: return np.zeros(3)
    camera_matrix = get_camera_matrix(frame)

    R, t = estimate_head_motion(reference_points,current_points,camera_matrix)
    if t is None:return None

    points_3d = triangulate_head_points(reference_points, current_points,
                                        R, t, camera_matrix)
    displacement = calculate_head_displacement(points_3d, R, t, reference_depth)
    if displacement is None: return None

    if not np.isfinite(displacement).all(): return None
    # reject extreme large displacement estimates
    if np.linalg.norm(displacement)>reference_depth * 0.35: return None
    return displacement

def calculate_head_displacement(points_3d, R, t, reference_depth):
    if len(points_3d) < 8: return None
    reconstructed_depth = np.median(points_3d[:, 2])
    if reconstructed_depth <= 1e-6: return None
    scale = reference_depth / reconstructed_depth
    current_points = (R @ points_3d.T).T + t
    displacement = np.median(current_points - points_3d, axis=0)
    displacement *= scale
    # Convert camera coordinates to screen coordinates
    displacement[0] *= -1
    return displacement
def triangulate_head_points(previous_points, current_points, R, t, camera_matrix):
    P1 = camera_matrix @ np.hstack([ np.eye(3), np.zeros((3, 1))])
    P2 = camera_matrix @ np.hstack([R, t.reshape(3, 1)])

    points_4d = cv2.triangulatePoints( P1, P2, previous_points.T, current_points.T)
    valid = np.abs(points_4d[3]) > 1e-6
    points_3d = (points_4d[:3, valid] / points_4d[3, valid]).T
    # Reject points behind either camera viewpoint
    transformed = (R @ points_3d.T).T + t
    valid_depth = ((points_3d[:, 2] > 0) & (transformed[:, 2] > 0))
    return points_3d[valid_depth]
def extract_head_points(landmarks, frame):
    h,w =frame.shape[:2]
    return np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in HEAD_LANDMARKS], dtype=np.float64)
# Estimate gaze direction by calculating the normalized position of the iris center relative to the eye boundaries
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
# convert mediapipe ehad orientation to OpenVINO's convention
def estimate_head_pose(matrix):
    rotation_matrix = np.array(matrix)[:3, :3]
    basis = np.array([
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, 0]
    ])
    converted = basis @ rotation_matrix @ basis.T
    rotation = Rotation.from_matrix(converted)
    roll, pitch, yaw = rotation.as_euler(
        "xyz", degrees=True
    )
    return yaw, pitch, -roll
# Isolate a square image of the eye using facial landmarks
def extract_eye(frame, landmarks, eye_indices):
    h, w = frame.shape[:2]
    points = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in eye_indices])
    center =(points[0] + points[1])/2
    eye_width = np.linalg.norm(points[1] - points[0])
    size=int(eye_width*1.5)
    if size < 2:
        print(f"Invalid eye size: {size}")
        return None
    x1 = int(center[0] - size / 2)
    y1 = int(center[1] - size / 2)
    x2 = x1 + size
    y2 = y1 + size
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        print(f"Crop outside frame: {x1}, {y1}, {x2}, {y2}")
        return None
    eye = frame[y1:y2, x1:x2]
    return cv2.resize(eye, (60, 60))
# Convert eye images to the input format required by the CNN
def prepare_eye(eye):
    eye = eye.transpose(2, 0, 1)
    eye = np.expand_dims(eye, axis=0)
    return eye.astype(np.float32)

# Predict a normalized 3D gaze direction vector
def estimate_gaze_3d(model, left_eye, right_eye, head_angles):
    inputs = {
        "left_eye_image": prepare_eye(left_eye),
        "right_eye_image": prepare_eye(right_eye),
        "head_pose_angles": np.array(
            [head_angles], dtype=np.float32
        )
    }

    result = model(inputs)
    gaze_vector = result[model.output(0)].flatten()
    magnitude = np.linalg.norm(gaze_vector)
    if magnitude < 1e-6:
        return None
    return gaze_vector / magnitude
# Project a 3D gaze ray onto the screen plane
def project_gaze(gaze_vector,translation):
    direction =GAZE_TO_SCREEN@gaze_vector
    if abs(direction[2])<1e-6:
        return None
    scale = -translation[2]/direction[2]
    if scale <=0:
        return None
    point =translation+scale* direction

    return point[:2]

def filter_gaze_outliers(samples):
    if len(samples) < 10: return samples
    gazes = np.asarray(samples, dtype=np.float64)
    center = np.median(gazes, axis=0)
    distances = np.linalg.norm(gazes-center,axis=1)

    typical = np.median(distances)
    mad = np.median(np.abs(distances - typical))

    cutoff = typical + 4.5 * max(mad, 1e-6)
    return list(gazes[distances <= cutoff])

# Estimate the gaze-to-screen translation with least squares
def calibrate_geometry(gaze_samples, screen_samples):
    A = []
    b = []
    for gaze, point in zip(gaze_samples, screen_samples):
        dx, dy,dz = GAZE_TO_SCREEN @ gaze
        if abs(dz) < 1e-6: continue
        x, y=point
        A.append([1,0,-dx / dz])
        A.append([0,1,-dy / dz])
        b.extend([x,y])
    if len(A) < 3: return None
    translation, _, rank, _ = np.linalg.lstsq(np.array(A),np.array(b),rcond=None)
    if rank<3: return None
    return translation
def get_camera_matrix(frame):
    h, w = frame.shape[:2]
    focal_length = w
    return np.array([
        [focal_length, 0, w / 2],
        [0, focal_length, h / 2],
        [0, 0, 1]], dtype=np.float64)

def estimate_head_motion(previous_points, current_points, camera_matrix):
    E, mask = cv2.findEssentialMat(previous_points, current_points, camera_matrix,
        method=cv2.RANSAC,
        prob=0.999,
        threshold=1.0)

    if E is None or E.shape != (3, 3): return None, None
    inliers, R, t, _ = cv2.recoverPose(E, previous_points, current_points, camera_matrix,mask=mask)
    if inliers < 8: return None, None
    return R, t.flatten()

# Calculate a local translation for each calibration point
def calculate_local_translations(gaze_samples, screen_samples, translation):
    local_translations =[]
    screen_samples = np.array(screen_samples)
    gaze_samples = np.array(gaze_samples)

    for point in CALIBRATION_POINTS:
        point = np.array(point)
        mask = np.all(screen_samples == point, axis=1)
        samples = gaze_samples[mask]

        representative_gaze = np.median(samples, axis=0)
        predicted = project_gaze(representative_gaze, translation)

        correction = point - predicted
        local_translation = translation.copy()
        local_translation[:2] += correction
        local_translations.append(local_translation)
    return np.array(local_translations)

# Combine global and local geometric gaze predictions
def project_gaze_corrected(gaze_vector, translation, local_translations):
    initial_prediction = project_gaze(gaze_vector, translation)
    if initial_prediction is None: return None
    distances = np.linalg.norm(np.array(CALIBRATION_POINTS) - initial_prediction,axis=1)

    weights = 1.0/ (distances**4 +1e-6)
    weights /= np.sum(weights)
    weighted_translation = np.average(local_translations, axis=0, weights=weights)
    local_prediction = project_gaze(gaze_vector, weighted_translation)

    if local_prediction is None: return initial_prediction
    return 0.25 * initial_prediction + 0.75 * local_prediction
def main():
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path="models/face_landmarker.task"
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_facial_transformation_matrixes=True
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
    translation = None
    sample_start = None
    point_gazes = []
    CALIBRATION_DURATION = 2.0
    calibrated = False
    evaluation = None
    gaze = None
    cv2.namedWindow("Left Eye")
    cv2.namedWindow("Right Eye")

    cv2.moveWindow("Left Eye", 50, 100)
    cv2.moveWindow("Right Eye", 350, 100)
    core = ov.Core()

    gaze_model = core.compile_model(
        "models/gaze-estimation-adas-0002.xml",
        "CPU")
    print("Gaze estimation model loaded successfully")

    reference_head_points = None
    head_compensation_enabled = False
    compensation_reference = None

    smoothed_prediction = None
    alpha = 0.15

    BLINK_THRESHOLD = 0.10
    BLINK_DURATION = 0.5
    blink_start = None

    mouse_enabled = False
    desktop_width, desktop_height = pyautogui.size()
    last_mouse_position = None
    while True:
        gaze_3d = None
        head_points = None
        gaze = None
        openness = None
        blink_detected = False
        ret, frame = cap.read()
        if not ret:
            break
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
            left_eye = extract_eye(frame, landmarks, LEFT_EYE)
            right_eye = extract_eye(frame, landmarks, RIGHT_EYE)
            head_points = extract_head_points(landmarks, frame)

            left_openness = calculate_eye_openness(landmarks, LEFT_EYE, frame)
            right_openness = calculate_eye_openness(landmarks, RIGHT_EYE, frame)

            if left_openness is not None and right_openness is not None:
                openness = (left_openness + right_openness) / 2

                cv2.putText(frame, f"Eye openness: {openness:.3f}",(20, 160),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7, (0, 255, 255), 2)

            if results.facial_transformation_matrixes:
                matrix = results.facial_transformation_matrixes[0]
                yaw, pitch, roll = estimate_head_pose(matrix)
                cv2.putText(frame, 
                            f"Yaw: {yaw:.1f} | Pitch: {pitch:.1f} | Roll: {roll:.1f}",
                            (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 0), 2)
                if left_eye is not None and right_eye is not None:
                    cv2.imshow("Left Eye", cv2.resize(left_eye, (240, 240)))
                    cv2.imshow("Right Eye", cv2.resize(right_eye, (240, 240)))
                    gaze_3d = estimate_gaze_3d(
                        gaze_model,
                        left_eye,
                        right_eye,
                        [yaw, pitch, roll]
                    )
    
                    if gaze_3d is not None:
                        gx, gy, gz = gaze_3d
    
                        cv2.putText(
                            frame,
                            f"3D Gaze: ({gx:.2f}, {gy:.2f}, {gz:.2f})",
                            (20, 120),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 0, 255),
                            2
                        )
                else:
                    print("Eye extraction failed")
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
            draw_points(HEAD_LANDMARKS, (255, 0, 0))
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
        if openness is None:
            blink_start =None
            last_mouse_position =None
        elif openness < BLINK_THRESHOLD:
            if blink_start is None: blink_start = time.monotonic()

        elif openness >= 0.20:
            if blink_start is not None:
                duration = time.monotonic() - blink_start
                if duration >= BLINK_DURATION:
                    blink_detected = True
                    if calibrated and mouse_enabled and last_mouse_position is not None:
                        try:
                            pyautogui.click(*last_mouse_position)
                            print("Left click")
                        except pyautogui.FailSafeException:
                            mouse_enabled = False
                blink_start = None
        if not calibrated and sample_start is not None:
            if (gaze_3d is not None and np.isfinite(gaze_3d).all() and gaze_3d[2] < -0.1
                and openness is not None
                and openness >= 0.20
                and time.monotonic() - sample_start >= 0.3):
                point_gazes.append(gaze_3d.copy())
            if time.monotonic() - sample_start >= CALIBRATION_DURATION:
                original_count =len(point_gazes)
                point_gazes =filter_gaze_outliers(point_gazes)
                print(f"Removed {original_count - len(point_gazes)} outliers")
                if len(point_gazes) >= 10:
                    gaze_samples.extend(point_gazes)
                    screen_samples.extend([CALIBRATION_POINTS[calibration_index]] * len(point_gazes))
                    print(f"Point {calibration_index + 1}: " f"Collected {len(point_gazes)} samples")
                    
                    calibration_index += 1
                    if calibration_index == len(CALIBRATION_POINTS):
                        translation = calibrate_geometry(gaze_samples, screen_samples)

                        if translation is not None and translation[2] > 0:
                            local_translations = calculate_local_translations(
                                gaze_samples,
                                screen_samples,
                                translation
                            )
                            calibrated = True
                            if head_points is not None:
                                compensation_reference = head_points.copy()
                            print("Calibration complete!")
                            print("Translation:", translation)
                        else:
                            print("Calibration failed. Try again.")
                            calibration_index = 0
                            gaze_samples.clear()
                            screen_samples.clear()
                else:
                    print("Insufficient samples.Try this point again.")
                sample_start = None
                point_gazes = []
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
                f"Look at point {calibration_index + 1}/{len(CALIBRATION_POINTS)} and press SPACE",(100, 490),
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
            cv2.putText(
                screen, status, (20, 490),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1
            )
            prediction = None

            if (gaze_3d is not None and np.isfinite(gaze_3d).all() 
                and openness is not None and openness >= 0.20
                and not blink_detected):
                prediction = project_gaze_corrected(gaze_3d, translation, local_translations)
            evaluation.update(prediction, time.monotonic())

            if evaluation.target is None:
                mean, rmse = evaluation.summary()
                print(f"Overall mean error: {mean:.1f} px")
                print(f"Overall RMSE: {rmse:.1f} px")
                evaluation.print_extra_metrics((SCREEN_WIDTH, SCREEN_HEIGHT))
                evaluation = None
        elif (gaze_3d is not None and openness is not None and openness >= 0.20 and not blink_detected):
            # Predict screen coordinates from the current gaze features
            displacement = np.zeros(3)
            if (head_compensation_enabled and compensation_reference is not None 
                and head_points is not None):
                estimated_displacement=get_head_displacement(
                    compensation_reference,head_points,frame,translation[2])
                if estimated_displacement is not None:
                    displacement =estimated_displacement
            prediction = project_gaze_corrected(gaze_3d,translation +displacement,
                local_translations +displacement)
            if prediction is not None and np.isfinite(prediction).all():
                if smoothed_prediction is None: smoothed_prediction = prediction.copy()
                else:
                    smoothed_prediction =(alpha * prediction +(1 - alpha)*smoothed_prediction)
                x = int(np.clip(smoothed_prediction[0], 0, SCREEN_WIDTH - 1))
                y = int(np.clip(smoothed_prediction[1], 0, SCREEN_HEIGHT - 1))

                if mouse_enabled:
                    mouse_x =int(x /(SCREEN_WIDTH - 1)*(desktop_width - 1))
                    mouse_y =int(y /(SCREEN_HEIGHT - 1)*(desktop_height - 1))

                    mouse_x =int(np.clip(mouse_x, 5, desktop_width - 6))
                    mouse_y =int(np.clip(mouse_y, 5, desktop_height - 6))
                    try:
                        pyautogui.moveTo(mouse_x, mouse_y)
                        last_mouse_position = (mouse_x, mouse_y)
                    except pyautogui.FailSafeException:
                        mouse_enabled =False
                        last_mouse_position =None
                # Display the predicted gaze position
                cv2.circle(screen, (x, y), 12, (0, 255, 0), -1)

                cv2.putText(
                    screen,
                    f"Predicted position: ({x}, {y})",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255), 2)
        cv2.imshow("Calibration", screen)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("e") and calibrated:
            mouse_enabled = False
            last_mouse_position = None
            blink_start = None
            smoothed_prediction = None

            if evaluation is None:
                evaluation = Evaluation(EVALUATION_POINTS)
                print("Press SPACE when ready. Press E to cancel.")
            else:
                evaluation = None
                print("Evaluation cancelled.")
        if evaluation is not None:
            if key == ord(" ") and evaluation.target == target:
                evaluation.start_target(time.monotonic())
            continue
        if key == ord("m") and calibrated:
            mouse_enabled = not mouse_enabled
            last_mouse_position = None
            blink_start = None
            print("Mouse control:", mouse_enabled)
        if key == ord(" ") and not calibrated:
            if sample_start is None:
                sample_start = time.monotonic()
                point_gazes = []
                print(f"Collecting samples for point {calibration_index + 1}")

        if key == ord("r") and head_points is not None:
            reference_head_points = head_points.copy()
            print("Reference head position saved")
        if key == ord("h"):
            head_compensation_enabled = not head_compensation_enabled
            print("Head compensation:", head_compensation_enabled)

        if key == ord("t") and head_points is not None:
            if reference_head_points is not None:
                R, t = estimate_head_motion(reference_head_points, head_points,get_camera_matrix(frame))

                if t is not None:
                    print("Head translation:", t)
                    points_3d = triangulate_head_points(
                        reference_head_points,
                        head_points, R, t, get_camera_matrix(frame))
                    print("Reconstructed points:", len(points_3d))

                    if len(points_3d) > 0:
                        print("Median position:", np.median(points_3d, axis=0))
                        if calibrated:
                            displacement = calculate_head_displacement(
                                points_3d,R, t, translation[2])
                            if displacement is not None:
                                print("Scaled displacement:", displacement)
                else: print("Head motion estimation failed")
    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()