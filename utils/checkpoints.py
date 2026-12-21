from importlib import import_module
from pickle import UnpicklingError

import numpy as np
import torch

from models.fracmask_former import FracMaskFormerPretraining

LEGACY_FSSE = "encoder.transformer.embeddings_encoder.hybrid_model."


def checkpoint_state(path, *, pretraining=False):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except UnpicklingError:
        if not pretraining:
            raise
        multiarray = import_module("numpy._core.multiarray" if hasattr(np, "_core") else "numpy.core.multiarray")
        rng_globals = [
            np.ndarray,
            np.dtype,
            type(np.dtype(np.uint32)),
            (multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
            (multiarray._reconstruct, "numpy._core.multiarray._reconstruct"),
        ]
        with torch.serialization.safe_globals(rng_globals):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("format") != "TPAMI_R2_3_v1" or checkpoint.get("stage") != "pretrain":
            raise
    state = checkpoint.get("model", checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint)))
    if state and all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    return checkpoint, state


def load_model(model, path):
    pretraining = isinstance(model, FracMaskFormerPretraining)
    checkpoint, state = checkpoint_state(path, pretraining=pretraining)
    if pretraining and any(key.startswith(LEGACY_FSSE) for key in state):
        mapped = {
            "fsse." + key.removeprefix(LEGACY_FSSE) if key.startswith(LEGACY_FSSE) else key: value
            for key, value in state.items()
        }
        if len(mapped) != len(state):
            raise ValueError("Ambiguous FSSE keys in the checkpoint")
        state = mapped
    model.load_state_dict(state, strict=True)
    return checkpoint


def transfer_fsse(model, pretrained_model):
    source = pretrained_model.fsse.state_dict()
    target = model.transformer.embeddings_encoder.hybrid_model
    target.load_state_dict(source, strict=True)
    return len(source)
