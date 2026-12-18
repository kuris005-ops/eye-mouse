import numpy as np

def generate_evaluation_points(width, height, seed=42):
    rng = np.random.default_rng(seed)
    points = []

    for row in range(3):
        for col in range(3):
            x = rng.integers(col * width // 3 + 30, (col + 1) * width // 3 - 30)
            y = rng.integers(row * height // 3 + 30, (row + 1) * height // 3 - 30)

            points.append((int(x), int(y)))
    rng.shuffle(points)
    return points


def calculate_errors(predictions, target):
    if len(predictions) == 0:return None

    offsets = np.asarray(predictions, dtype=float) - target
    distances = np.linalg.norm(offsets, axis=1)

    mean_error = np.mean(distances)
    rmse = np.sqrt(np.mean(distances ** 2))
    return mean_error, rmse

class Evaluation:
    def __init__(self, points):
        self.points = points
        self.results = []
        self.predictions = []
        self.start_time = None
        self.frames = 0
        self.total_frames = 0
        self.valid_frames = 0
        self.trials = []

    @property
    def target(self):
        index = len(self.results)
        return self.points[index] if index < len(self.points) else None

    def start_target(self, now):
        if self.target is not None and self.start_time is None:
            self.start_time = now
    def update(self, prediction, now):
        if self.target is None or self.start_time is None: return

        elapsed = now - self.start_time

        # allow gaze to stabilize after pressing SPACE
        if elapsed < 0.3: return

        # collect predictions for two seconds
        if elapsed < 2.3:
            self.frames += 1
            if prediction is not None and np.isfinite(prediction).all():
                self.predictions.append(np.array(prediction, copy=True))
            return
        count = len(self.predictions)
        self.total_frames += self.frames
        self.valid_frames += count
        print(f"Target {self.target}: {count}/{self.frames} valid frames")
        if count < 10:
            print("Too few samples. Press SPACE to retry.")
        else:
            mean,rmse = calculate_errors(self.predictions, self.target)
            self.trials.append((self.target, np.asarray(self.predictions)))
            self.results.append((mean, rmse))

            print(f"Mean error: {mean:.1f} px | RMSE: {rmse:.1f} px")

        self.predictions.clear()
        self.frames = 0
        self.start_time = None

    def print_extra_metrics(self, canvas_px):
        if not self.total_frames:return
        availability = 100 * self.valid_frames / self.total_frames
        print(f"Tracking availability: {availability:.1f}%")

        if not self.trials: return
        # approximate fullscreen canvas dimensions in mm
        width, height = 290, 181

        scale = np.array([width, height]) / canvas_px
        errors = []

        for target, predictions in self.trials:
            offsets = (predictions - target) * scale
            squared_mm = np.sum(offsets ** 2, axis=1)
            errors.append(squared_mm.mean())
        mm = np.sqrt(np.mean(errors))
        print(f"Estimated physical RMSE: {mm:.2f} mm")

    def summary(self):
        if self.target is not None or not self.results: return None
        means, rmses = np.asarray(self.results).T
        return np.mean(means), np.sqrt(np.mean(rmses ** 2))