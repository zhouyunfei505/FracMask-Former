import numpy as np
from medpy.metric import binary
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix


class SegmentationMetrics:
    def __init__(self):
        self.tp = self.fp = self.fn = 0
        self.distances = []

    def update(self, prediction, target):
        prediction = prediction > 0
        target = target > 0
        self.tp += np.count_nonzero(prediction & target)
        self.fp += np.count_nonzero(prediction & ~target)
        self.fn += np.count_nonzero(~prediction & target)
        if prediction.any() and target.any():
            options = {"voxelspacing": (1.0, 1.0), "connectivity": 1}
            self.distances.append(binary.hd95(prediction, target, **options))

    def result(self):
        tp, fp, fn = self.tp, self.fp, self.fn
        hd95 = float(np.mean(self.distances)) if self.distances else float("nan")
        return {
            "DSC": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0,
            "IoU": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
            "HD95": hd95,
        }


def segmentation_metrics(prediction, target):
    metric = SegmentationMetrics()
    metric.update(prediction, target)
    return metric.result()


def classification_metrics(probabilities, labels):
    predicted = probabilities.argmax(axis=1)
    confusion = confusion_matrix(labels, predicted)
    with np.errstate(invalid="ignore"):
        average_accuracy = np.nanmean(np.diag(confusion) / confusion.sum(axis=1))
    return {
        "OA": accuracy_score(labels, predicted),
        "AA": average_accuracy,
        "Kappa": cohen_kappa_score(labels, predicted),
    }
