"""End-to-end runner for forecasting experiments."""

import json
import platform
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from models.ASTGCN.adapter import ASTGCNForecastAdapter, prepare_astgcn_data
from models.ASTGCN.model import ASTGCN
from models.DCRNN.adapter import prepare_dcrnn_data
from models.DCRNN.model import DCRNN
from models.GraphWaveNet.adapter import (
    GraphWaveNetForecastAdapter,
    prepare_graph_wavenet_data,
)
from models.GraphWaveNet.model import GraphWaveNet
from models.MTGNN.adapter import MTGNNForecastAdapter, prepare_mtgnn_data
from models.MTGNN.model import MTGNN
from pipeline.config import (
    ASTGCNParameters,
    DCRNNParameters,
    ForecastConfig,
    GraphWaveNetParameters,
    MTGNNParameters,
    SELECTION_METRIC,
)
from pipeline.forecast import (
    PROJECT_ROOT,
    EvaluationResult,
    FitResult,
    create_dataloaders,
    evaluate,
    fit,
    load_forecast_data,
)
from shared.data.data_processor import PreparedForecastData
from shared.data.reader import RawData


@dataclass(frozen=True, slots=True)
class ForecastRunResult:
    """Location and in-memory results of one completed experiment."""

    run_dir: Path
    fit: FitResult
    test: EvaluationResult


def run_forecast_config(
    config: ForecastConfig,
    *,
    dry_run: bool = False,
    progress: bool = True,
) -> tuple[Path, ...]:
    """Validate and execute every seed from one forecasting configuration."""

    if not isinstance(config, ForecastConfig):
        raise TypeError("config must be a ForecastConfig")
    if not isinstance(dry_run, bool):
        raise ValueError("dry_run must be a boolean")
    if not isinstance(progress, bool):
        raise ValueError("progress must be a boolean")
    if config.selection_metric != SELECTION_METRIC:
        raise ValueError(f"selection_metric must be {SELECTION_METRIC!r}")
    _validate_config_model(config)

    torch_device = resolve_device(config.device)
    data = load_forecast_data(
        config.dataset,
        backbone=config.backbone,
        data_root=config.data_root,
    )
    run_dirs = tuple(
        _run_directory(
            config.output_root,
            config.dataset,
            config.backbone,
            seed,
            model=config.model,
        )
        for seed in config.seeds
    )
    existing = tuple(path for path in run_dirs if path.exists())
    if existing:
        paths = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"forecast runs already exist: {paths}")

    if dry_run:
        condition = "original" if config.backbone is None else config.backbone
        print(
            f"forecast-plan | dataset={config.dataset} | condition={condition}"
            f" | model={config.model} | device={torch_device}"
        )
        print(
            f"execution | seeds={','.join(str(seed) for seed in config.seeds)}"
            f" | epochs={config.epochs}"
        )
        print(
            f"data | steps={data.series.shape[0]} | nodes={data.node_ids.size}"
            f" | history={config.history} | horizon={config.horizon}"
            f" | batch={config.batch_size}"
        )
        print(f"outputs | root={config.output_root}")
        return ()

    return tuple(
        _run_forecast_seed(config, seed=seed, progress=progress).run_dir
        for seed in config.seeds
    )


def run_dcrnn_forecast(
    dataset: str,
    *,
    seed: int,
    backbone: str | Path | None = None,
    data_root: str | Path = PROJECT_ROOT / "data",
    output_root: str | Path = PROJECT_ROOT / "outputs" / "forecasting2",
    device: str = "cpu",
    history: int = 12,
    horizon: int = 12,
    batch_size: int = 64,
    epochs: int = 100,
    hidden_dim: int = 64,
    num_layers: int = 2,
    max_diffusion_step: int = 2,
    progress: bool = True,
) -> ForecastRunResult:
    """Train and test one DCRNN condition, saving only essential artifacts."""

    config = ForecastConfig(
        config_file=Path("<direct-run>"),
        dataset=dataset,
        backbone=None if backbone is None else str(backbone),
        model="DCRNN",
        seeds=(seed,),
        device=device,
        history=history,
        horizon=horizon,
        batch_size=batch_size,
        epochs=epochs,
        selection_metric=SELECTION_METRIC,
        model_parameters=DCRNNParameters(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            max_diffusion_step=max_diffusion_step,
        ),
        data_root=Path(data_root),
        output_root=Path(output_root),
    )
    return _run_forecast_seed(config, seed=seed, progress=progress)


def run_mtgnn_forecast(
    dataset: str,
    *,
    seed: int,
    backbone: str | Path | None = None,
    data_root: str | Path = PROJECT_ROOT / "data",
    output_root: str | Path = PROJECT_ROOT / "outputs" / "forecasting",
    device: str = "cpu",
    history: int = 12,
    horizon: int = 12,
    batch_size: int = 64,
    epochs: int = 100,
    gcn_depth: int = 2,
    layers: int = 3,
    dropout: float = 0.3,
    dilation_exponential: int = 1,
    conv_channels: int = 32,
    residual_channels: int = 32,
    skip_channels: int = 64,
    end_channels: int = 128,
    propalpha: float = 0.05,
    progress: bool = True,
) -> ForecastRunResult:
    """Train and test MTGNN with the predefined directed adjacency."""

    config = ForecastConfig(
        config_file=Path("<direct-run>"),
        dataset=dataset,
        backbone=None if backbone is None else str(backbone),
        model="MTGNN",
        seeds=(seed,),
        device=device,
        history=history,
        horizon=horizon,
        batch_size=batch_size,
        epochs=epochs,
        selection_metric=SELECTION_METRIC,
        model_parameters=MTGNNParameters(
            graph_mode="predefined",
            gcn_depth=gcn_depth,
            layers=layers,
            dropout=dropout,
            dilation_exponential=dilation_exponential,
            conv_channels=conv_channels,
            residual_channels=residual_channels,
            skip_channels=skip_channels,
            end_channels=end_channels,
            propalpha=propalpha,
        ),
        data_root=Path(data_root),
        output_root=Path(output_root),
    )
    return _run_forecast_seed(config, seed=seed, progress=progress)


def run_graph_wavenet_forecast(
    dataset: str,
    *,
    seed: int,
    backbone: str | Path | None = None,
    data_root: str | Path = PROJECT_ROOT / "data",
    output_root: str | Path = PROJECT_ROOT / "outputs" / "forecasting",
    device: str = "cpu",
    history: int = 12,
    horizon: int = 12,
    batch_size: int = 64,
    epochs: int = 100,
    hidden_dim: int = 32,
    blocks: int = 4,
    layers: int = 2,
    kernel_size: int = 2,
    diffusion_order: int = 2,
    dropout: float = 0.3,
    progress: bool = True,
) -> ForecastRunResult:
    """Train and test Graph WaveNet with the predefined directed graph."""

    config = ForecastConfig(
        config_file=Path("<direct-run>"),
        dataset=dataset,
        backbone=None if backbone is None else str(backbone),
        model="GraphWaveNet",
        seeds=(seed,),
        device=device,
        history=history,
        horizon=horizon,
        batch_size=batch_size,
        epochs=epochs,
        selection_metric=SELECTION_METRIC,
        model_parameters=GraphWaveNetParameters(
            graph_mode="predefined",
            hidden_dim=hidden_dim,
            blocks=blocks,
            layers=layers,
            kernel_size=kernel_size,
            diffusion_order=diffusion_order,
            dropout=dropout,
        ),
        data_root=Path(data_root),
        output_root=Path(output_root),
    )
    return _run_forecast_seed(config, seed=seed, progress=progress)


def run_astgcn_forecast(
    dataset: str,
    *,
    seed: int,
    backbone: str | Path | None = None,
    data_root: str | Path = PROJECT_ROOT / "data",
    output_root: str | Path = PROJECT_ROOT / "outputs" / "forecasting",
    device: str = "cpu",
    history: int = 12,
    horizon: int = 12,
    batch_size: int = 32,
    epochs: int = 80,
    blocks: int = 2,
    chebyshev_order: int = 3,
    spatial_channels: int = 64,
    temporal_channels: int = 64,
    progress: bool = True,
) -> ForecastRunResult:
    """Train and test ASTGCN-r with the predefined directed graph."""

    config = ForecastConfig(
        config_file=Path("<direct-run>"),
        dataset=dataset,
        backbone=None if backbone is None else str(backbone),
        model="ASTGCN-r",
        seeds=(seed,),
        device=device,
        history=history,
        horizon=horizon,
        batch_size=batch_size,
        epochs=epochs,
        selection_metric=SELECTION_METRIC,
        model_parameters=ASTGCNParameters(
            graph_mode="predefined",
            blocks=blocks,
            chebyshev_order=chebyshev_order,
            spatial_channels=spatial_channels,
            temporal_channels=temporal_channels,
        ),
        data_root=Path(data_root),
        output_root=Path(output_root),
    )
    return _run_forecast_seed(config, seed=seed, progress=progress)


def prepare_model_data(
    config: ForecastConfig, data: RawData
) -> PreparedForecastData:
    """Prepare one model's inputs using the shared split protocol."""

    _validate_config_model(config)
    parameters = _data_parameters(config.history, config.horizon)
    if config.model == "DCRNN":
        return prepare_dcrnn_data(data, **parameters)
    if config.model == "GraphWaveNet":
        return prepare_graph_wavenet_data(data, **parameters)
    if config.model == "MTGNN":
        return prepare_mtgnn_data(data, **parameters)
    if config.model == "ASTGCN-r":
        return prepare_astgcn_data(data, **parameters)
    raise ValueError(f"unsupported model: {config.model}")


def build_forecast_model(
    config: ForecastConfig, data: RawData
) -> torch.nn.Module:
    """Build the explicitly configured forecasting model."""

    _validate_config_model(config)
    parameters = config.model_parameters
    if isinstance(parameters, DCRNNParameters):
        return DCRNN(
            data.adjacency,
            input_dim=2,
            hidden_dim=parameters.hidden_dim,
            output_dim=1,
            horizon=config.horizon,
            num_layers=parameters.num_layers,
            max_diffusion_step=parameters.max_diffusion_step,
            cl_decay_steps=2000,
            use_curriculum_learning=True,
        )
    if isinstance(parameters, GraphWaveNetParameters):
        return GraphWaveNetForecastAdapter(
            GraphWaveNet(
                data.adjacency,
                input_dim=2,
                history=config.history,
                horizon=config.horizon,
                hidden_dim=parameters.hidden_dim,
                blocks=parameters.blocks,
                layers=parameters.layers,
                kernel_size=parameters.kernel_size,
                diffusion_order=parameters.diffusion_order,
                dropout=parameters.dropout,
            )
        )
    if isinstance(parameters, ASTGCNParameters):
        return ASTGCNForecastAdapter(
            ASTGCN(
                data.adjacency,
                input_dim=1,
                history=config.history,
                horizon=config.horizon,
                blocks=parameters.blocks,
                chebyshev_order=parameters.chebyshev_order,
                spatial_channels=parameters.spatial_channels,
                temporal_channels=parameters.temporal_channels,
            )
        )
    return MTGNNForecastAdapter(
        MTGNN(
            data.adjacency,
            input_dim=2,
            history=config.history,
            horizon=config.horizon,
            gcn_depth=parameters.gcn_depth,
            layers=parameters.layers,
            dropout=parameters.dropout,
            dilation_exponential=parameters.dilation_exponential,
            conv_channels=parameters.conv_channels,
            residual_channels=parameters.residual_channels,
            skip_channels=parameters.skip_channels,
            end_channels=parameters.end_channels,
            propalpha=parameters.propalpha,
        )
    )


def forecast_training_parameters(config: ForecastConfig) -> dict:
    """Return the reference optimizer and curriculum settings for one model."""

    _validate_config_model(config)
    if config.model == "DCRNN":
        return {
            "epochs": config.epochs,
            "learning_rate": 0.01,
            "adam_epsilon": 0.001,
            "learning_rate_steps": (20, 30, 40, 50),
            "learning_rate_decay": 0.1,
            "min_learning_rate": 2e-6,
            "patience": 50,
            "max_grad_norm": 5.0,
            "null_value": 0.0,
        }
    if config.model == "GraphWaveNet":
        return {
            "epochs": config.epochs,
            "learning_rate": 0.001,
            "adam_epsilon": 1e-8,
            "weight_decay": 0.0001,
            "learning_rate_steps": (),
            "learning_rate_decay": 1.0,
            "min_learning_rate": 0.001,
            "patience": None,
            "max_grad_norm": 5.0,
            "null_value": 0.0,
        }
    if config.model == "ASTGCN-r":
        return {
            "epochs": config.epochs,
            "learning_rate": 0.001,
            "adam_epsilon": 1e-8,
            "weight_decay": 0.0,
            "learning_rate_steps": (),
            "learning_rate_decay": 1.0,
            "min_learning_rate": 0.001,
            "patience": None,
            "max_grad_norm": None,
            "null_value": 0.0,
            "training_loss": "mse",
        }
    return {
        "epochs": config.epochs,
        "learning_rate": 0.001,
        "adam_epsilon": 1e-8,
        "weight_decay": 0.0001,
        "learning_rate_steps": (),
        "learning_rate_decay": 1.0,
        "min_learning_rate": 0.001,
        "patience": None,
        "max_grad_norm": 5.0,
        "null_value": 0.0,
        "curriculum_step_size": 2500,
    }


def _run_forecast_seed(
    config: ForecastConfig, *, seed: int, progress: bool
) -> ForecastRunResult:
    _validate_config_model(config)
    seed = _validate_seed(seed)
    _validate_positive_integer(config.epochs, "epochs")
    if not isinstance(progress, bool):
        raise ValueError("progress must be a boolean")
    torch_device = resolve_device(config.device)
    data = load_forecast_data(
        config.dataset,
        backbone=config.backbone,
        data_root=config.data_root,
    )
    run_dir = _run_directory(
        config.output_root,
        config.dataset,
        config.backbone,
        seed,
        model=config.model,
    )
    if run_dir.exists():
        raise FileExistsError(f"forecast run already exists: {run_dir}")

    run_started_at = time.perf_counter()
    condition = "original" if config.backbone is None else config.backbone
    if progress:
        print(
            f"forecast | dataset={config.dataset} | condition={condition}"
            f" | model={config.model} | seed={seed} | device={torch_device}",
            flush=True,
        )

    set_seed(seed, torch_device)
    data_parameters = _data_parameters(config.history, config.horizon)
    training_parameters = forecast_training_parameters(config)
    configuration = {
        "dataset": config.dataset,
        "backbone": config.backbone,
        "data_root": str(config.data_root),
        "model": config.model,
        "seed": seed,
        "device": str(torch_device),
        "selection_metric": SELECTION_METRIC,
        "data": {**data_parameters, "batch_size": config.batch_size},
        "model_parameters": asdict(config.model_parameters),
        "training": training_parameters,
    }

    prepared = prepare_model_data(config, data)
    data_loaders = create_dataloaders(
        prepared,
        batch_size=config.batch_size,
        seed=seed,
        pin_memory=torch_device.type == "cuda",
    )
    if progress:
        print(
            f"data | steps={data.series.shape[0]} | nodes={data.node_ids.size}"
            f" | windows={len(prepared.train.inputs)}/"
            f"{len(prepared.validation.inputs)}/{len(prepared.test.inputs)}"
            f" | batch={config.batch_size}",
            flush=True,
        )
    model = build_forecast_model(config, data).to(torch_device)

    run_dir.mkdir(parents=True)
    fit_result = fit(
        model,
        data_loaders,
        prepared.scaler,
        target_feature=prepared.target_feature,
        checkpoint_path=run_dir / "best.pt",
        progress=progress,
        **training_parameters,
    )
    test_result = evaluate(
        model,
        data_loaders.test,
        prepared.scaler,
        target_feature=prepared.target_feature,
    )
    _validate_evaluation_alignment(
        test_result,
        prepared.test.target_timestamps,
        data.node_ids,
    )
    if progress:
        metrics = test_result.overall
        print(
            f"test | mae={metrics.mae:.4f} | rmse={metrics.rmse:.4f}"
            f" | mape={100 * metrics.mape:.2f}%",
            flush=True,
        )
    _save_run(
        run_dir,
        configuration=configuration,
        num_steps=data.series.shape[0],
        node_ids=data.node_ids,
        target_timestamps=prepared.test.target_timestamps,
        fit_result=fit_result,
        test_result=test_result,
    )
    if progress:
        elapsed = time.perf_counter() - run_started_at
        print(
            f"done | elapsed={elapsed:.1f}s | artifacts={run_dir}",
            flush=True,
        )
    return ForecastRunResult(
        run_dir=run_dir,
        fit=fit_result,
        test=test_result,
    )


def _data_parameters(history: int, horizon: int) -> dict:
    return {
        "history": history,
        "horizon": horizon,
        "train_ratio": 0.7,
        "validation_ratio": 0.1,
        "test_ratio": 0.2,
        "target_feature": 0,
    }


def _validate_config_model(config: ForecastConfig) -> None:
    if config.model == "DCRNN" and isinstance(
        config.model_parameters, DCRNNParameters
    ):
        return
    if config.model == "MTGNN" and isinstance(
        config.model_parameters, MTGNNParameters
    ):
        if config.model_parameters.graph_mode != "predefined":
            raise ValueError("MTGNN graph_mode must be 'predefined'")
        return
    if config.model == "GraphWaveNet" and isinstance(
        config.model_parameters, GraphWaveNetParameters
    ):
        if config.model_parameters.graph_mode != "predefined":
            raise ValueError("GraphWaveNet graph_mode must be 'predefined'")
        return
    if config.model == "ASTGCN-r" and isinstance(
        config.model_parameters, ASTGCNParameters
    ):
        if config.model_parameters.graph_mode != "predefined":
            raise ValueError("ASTGCN-r graph_mode must be 'predefined'")
        return
    raise TypeError(f"model_parameters do not match model {config.model!r}")


def set_seed(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def _run_directory(
    output_root: str | Path,
    dataset: str,
    backbone: str | Path | None,
    seed: int,
    *,
    model: str = "DCRNN",
) -> Path:
    output_root = Path(output_root)
    if output_root.exists() and not output_root.is_dir():
        raise ValueError("output_root must be a directory")
    condition = Path("original") if backbone is None else Path(backbone)
    return output_root / dataset / condition / model / f"seed_{seed}"


def resolve_device(device: str) -> torch.device:
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be 'cpu' or a CUDA device")
    try:
        resolved = torch.device(device)
    except (RuntimeError, ValueError) as error:
        raise ValueError("device must be 'cpu' or a CUDA device") from error
    if resolved.type not in {"cpu", "cuda"}:
        raise ValueError("device must be 'cpu' or a CUDA device")
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if (
        resolved.type == "cuda"
        and resolved.index is not None
        and resolved.index >= torch.cuda.device_count()
    ):
        raise ValueError(f"CUDA device index is not available: {resolved.index}")
    return resolved


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be a non-negative integer")
    if int(seed) < 0:
        raise ValueError("seed must be a non-negative integer")
    return int(seed)


def _validate_positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    if int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _validate_evaluation_alignment(
    result: EvaluationResult,
    target_timestamps: np.ndarray,
    node_ids: np.ndarray,
) -> None:
    expected_shape = (
        target_timestamps.shape[0],
        target_timestamps.shape[1],
        node_ids.size,
        1,
    )
    if result.predictions.shape != expected_shape or result.targets.shape != expected_shape:
        raise ValueError("evaluation arrays are not aligned with timestamps and nodes")


def _save_run(
    run_dir: Path,
    *,
    configuration: dict,
    num_steps: int,
    node_ids: np.ndarray,
    target_timestamps: np.ndarray,
    fit_result: FitResult,
    test_result: EvaluationResult,
) -> None:
    np.save(run_dir / "predictions.npy", test_result.predictions)
    np.save(run_dir / "targets.npy", test_result.targets)
    np.save(run_dir / "target_timestamps.npy", target_timestamps)
    np.save(run_dir / "node_ids.npy", node_ids)

    manifest = {
        "config": configuration,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pytorch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "pytorch_cuda": torch.version.cuda,
        },
        "data": {
            "num_steps": num_steps,
            "num_nodes": int(node_ids.size),
            "num_test_samples": int(test_result.predictions.shape[0]),
        },
        "fit": {
            "train_losses": list(fit_result.train_losses),
            "validation_losses": list(fit_result.validation_losses),
            "learning_rates": list(fit_result.learning_rates),
            "best_epoch": fit_result.best_epoch,
            "best_validation_loss": fit_result.best_validation_loss,
            "batches_seen": fit_result.batches_seen,
            "stopped_early": fit_result.stopped_early,
        },
        "test": {
            "overall": asdict(test_result.overall),
            "by_horizon": [
                {"horizon": index, **asdict(metrics)}
                for index, metrics in enumerate(test_result.by_horizon, start=1)
            ],
        },
        "artifacts": {
            "checkpoint": "best.pt",
            "predictions": "predictions.npy",
            "targets": "targets.npy",
            "target_timestamps": "target_timestamps.npy",
            "node_ids": "node_ids.npy",
        },
    }
    with (run_dir / "run.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)
        file.write("\n")
