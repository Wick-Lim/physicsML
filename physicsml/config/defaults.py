from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    dim: int = 3
    latent_dim: int = 128
    num_mp_steps: int = 10
    mlp_hidden_dim: int = 128
    mlp_num_layers: int = 2
    input_sequence_length: int = 6
    particle_type_embedding_dim: int = 16
    num_particle_types: int = 9
    connectivity_radius: float = 0.015
    noise_std: float = 0.0003


@dataclass
class TrainConfig:
    lr: float = 1e-4
    batch_size: int = 2
    num_epochs: int = 20
    noise_std: float = 0.0003
    gradient_clip_norm: float = 1.0
    checkpoint_every: int = 5
    device: str = "cuda"
    mlflow_experiment_name: str = "gns-physics"
    checkpoint_dir: str = "checkpoints"


@dataclass
class DataConfig:
    data_dir: str = "data/raw"
    split: str = "train"
    input_sequence_length: int = 6
    num_workers: int = 4
    prefetch_factor: int = 2
    # normalization stats (populated from metadata.json at runtime)
    vel_mean: list[float] = field(default_factory=list)
    vel_std: list[float] = field(default_factory=list)
    acc_mean: list[float] = field(default_factory=list)
    acc_std: list[float] = field(default_factory=list)
