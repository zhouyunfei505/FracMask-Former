from .config import get_r50_b16_config
from .model import FracMaskFormerClassification, FracMaskFormerSegmentation
from .pretraining import FracMaskFormerPretraining


def build_fracmask_former(dataset, *, pretraining=False):
    config = get_r50_b16_config()
    config.patches.grid = (16, 16)
    config.in_channels = 60
    config.n_classes = 2
    config.n_skip = 3
    if pretraining:
        return FracMaskFormerPretraining(config)
    if dataset == "MHCS":
        return FracMaskFormerSegmentation(config, img_size=256, num_classes=2)
    return FracMaskFormerClassification(config, img_size=256, num_classes=2)
