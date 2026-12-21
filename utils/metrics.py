import numpy as np
from medpy.metric import binary
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)


class SegmentationMetrics:
    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0
        self.distances = []

    def update(self, prediction, target):
        prediction = prediction > 0
        target = target > 0
        tp = np.count_nonzero(prediction & target)
        fp = np.count_nonzero(prediction & ~target)
        fn = np.count_nonzero(~prediction & target)
        self.tp += tp
        self.fp += fp
        self.fn += fn
        self.tn += target.size - tp - fp - fn
        if prediction.any() and target.any():
            options = {"voxelspacing": (1.0, 1.0), "connectivity": 1}
            self.distances.append((
                binary.hd(prediction, target, **options),
                binary.hd95(prediction, target, **options),
                binary.asd(prediction, target, **options),
            ))

    def result(self):
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        hd, hd95, asd = np.mean(self.distances, axis=0) if self.distances else [float("nan")] * 3
        return {
            "DSC": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0,
            "IoU": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
            "HD95": float(hd95),
            "HD": float(hd),
            "ASD": float(asd),
            "Accuracy": (tp + tn) / (tp + tn + fp + fn),
            "Precision": tp / (tp + fp) if tp + fp else 0.0,
            "Recall": tp / (tp + fn) if tp + fn else 0.0,
            "Specificity": tn / (tn + fp) if tn + fp else 0.0,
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
        "AUC": roc_auc_score(labels, probabilities[:, 1]) if len(np.unique(labels)) == 2 else float("nan"),
        "F1": f1_score(labels, predicted, average="macro"),
        "Precision": precision_score(labels, predicted, average="macro"),
        "Recall": recall_score(labels, predicted, average="macro"),
        "Kappa": cohen_kappa_score(labels, predicted),
    }
