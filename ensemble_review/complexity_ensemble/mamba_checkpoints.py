"""Training provenance for regional Mamba checkpoints."""

from dataclasses import asdict
import hashlib

from .serialization import json_safe


MAMBA_ARCHITECTURES = ("mamba", "mamba2", "mamba3")


def training_data_digest(data):
    digest = hashlib.sha256()
    for tensor in (data.train.inputs, data.train.static_inputs, data.train.targets,
                   data.feature_mean, data.feature_scale, data.discharge_scale):
        array = tensor.cpu().contiguous().numpy()
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(memoryview(array.reshape(-1)).cast("B"))
    names = (data.feature_names, data.static_feature_names, data.training_basins)
    digest.update(repr(names).encode())
    return digest.hexdigest()


def training_contract(config, seed, data_digest):
    hp = config.hyperparameters
    return json_safe({
        "model": asdict(config.model), "physics": asdict(config.physics), "seed": seed,
        "training_dates": asdict(config.dates.train), "epochs": config.strategy.epochs,
        "training_options": {name: getattr(hp, name) for name in (
            "sequence_length", "batch_size", "learning_rate", "training_noise",
            "complexity_percentile", "gate_temperature", "physics_weight", "routing_weight",
            "interface_weight", "compute_weight",
        )},
        "training_data_sha256": data_digest,
    })


def standalone_mamba_contract(config, seed, data_digest):
    return {"format": "standalone_mamba_v1", **training_contract(config, seed, data_digest)}
