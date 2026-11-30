"""Strict loading of forecasting and backbone-sweep JSON configurations."""

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_DATASETS = ("metr-la", "pems-bay")
SUPPORTED_MODELS = (
    "DCRNN",
    "GraphWaveNet",
    "MTGNN",
    "ASTGCN-r",
)
SELECTION_METRIC = "val_mae"
SUPPORTED_BACKBONE_METHODS = ("disp_fil", "nois_corr")

_REQUIRED_FIELDS = {
    "dataset",
    "backbone",
    "model",
    "seeds",
    "device",
    "history",
    "horizon",
    "batch_size",
    "epochs",
    "selection_metric",
    "model_parameters",
}
_OPTIONAL_FIELDS = {"data_root", "output_root"}
_DCRNN_PARAMETER_FIELDS = {
    "hidden_dim",
    "num_layers",
    "max_diffusion_step",
}
_MTGNN_PARAMETER_FIELDS = {
    "graph_mode",
    "gcn_depth",
    "layers",
    "dropout",
    "dilation_exponential",
    "conv_channels",
    "residual_channels",
    "skip_channels",
    "end_channels",
    "propalpha",
}
_GRAPH_WAVENET_PARAMETER_FIELDS = {
    "graph_mode",
    "hidden_dim",
    "blocks",
    "layers",
    "kernel_size",
    "diffusion_order",
    "dropout",
}
_ASTGCN_PARAMETER_FIELDS = {
    "graph_mode",
    "blocks",
    "chebyshev_order",
    "spatial_channels",
    "temporal_channels",
}
_SWEEP_REQUIRED_FIELDS = {"forecast_config", "method"}
_SWEEP_OPTIONAL_FIELDS = {"alpha_values", "delta_values", "output_root"}
_SWEEP_EXPERIMENT_FIELDS = {
    "model",
    "forecast_configs",
    "alpha_values",
    "delta_values",
    "output_root",
}


@dataclass(frozen=True, slots=True)
class DCRNNParameters:
    """DCRNN parameters exposed by the forecasting configuration."""

    hidden_dim: int
    num_layers: int
    max_diffusion_step: int


@dataclass(frozen=True, slots=True)
class MTGNNParameters:
    """Parameters for the predefined-graph MTGNN experiment."""

    graph_mode: str
    gcn_depth: int
    layers: int
    dropout: float
    dilation_exponential: int
    conv_channels: int
    residual_channels: int
    skip_channels: int
    end_channels: int
    propalpha: float


@dataclass(frozen=True, slots=True)
class GraphWaveNetParameters:
    """Parameters for Graph WaveNet with a predefined directed graph."""

    graph_mode: str
    hidden_dim: int
    blocks: int
    layers: int
    kernel_size: int
    diffusion_order: int
    dropout: float


@dataclass(frozen=True, slots=True)
class ASTGCNParameters:
    """Parameters for the predefined directed ASTGCN-r experiment."""

    graph_mode: str
    blocks: int
    chebyshev_order: int
    spatial_channels: int
    temporal_channels: int


@dataclass(frozen=True, slots=True)
class ForecastConfig:
    """One dataset, graph condition and model evaluated over one or more seeds."""

    config_file: Path
    dataset: str
    backbone: str | None
    model: str
    seeds: tuple[int, ...]
    device: str
    history: int
    horizon: int
    batch_size: int
    epochs: int
    selection_metric: str
    model_parameters: (
        DCRNNParameters
        | GraphWaveNetParameters
        | MTGNNParameters
        | ASTGCNParameters
    )
    data_root: Path
    output_root: Path


@dataclass(frozen=True, slots=True)
class SweepConfig:
    """One validation-only search over one backbone parameter."""

    config_file: Path
    forecast: ForecastConfig
    method: str
    parameter_name: str
    values: tuple[float, ...]
    output_root: Path


@dataclass(frozen=True, slots=True)
class SweepExperimentConfig:
    """All dataset-method sweeps for one forecasting model."""

    config_file: Path
    model: str
    forecasts: tuple[ForecastConfig, ...]
    alpha_values: tuple[float, ...]
    delta_values: tuple[float, ...]
    output_root: Path


def load_forecast_config(config_file: str | Path) -> ForecastConfig:
    """Load one forecasting config without coercing JSON value types."""

    path = _config_path(config_file)
    payload = _load_json_object(path)
    _validate_fields(payload, _REQUIRED_FIELDS, _OPTIONAL_FIELDS, "configuration")

    dataset = _string(payload["dataset"], "dataset")
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"dataset must be one of: {', '.join(SUPPORTED_DATASETS)}")

    model = _string(payload["model"], "model")
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"model must be one of: {', '.join(SUPPORTED_MODELS)}")

    selection_metric = _string(payload["selection_metric"], "selection_metric")
    if selection_metric != SELECTION_METRIC:
        raise ValueError(f"selection_metric must be {SELECTION_METRIC!r}")

    history = _integer(payload["history"], "history", minimum=1)
    model_parameters = _model_parameters(model, payload["model_parameters"])

    return ForecastConfig(
        config_file=path,
        dataset=dataset,
        backbone=_backbone(payload["backbone"]),
        model=model,
        seeds=_seeds(payload["seeds"]),
        device=_device(payload["device"]),
        history=history,
        horizon=_integer(payload["horizon"], "horizon", minimum=1),
        batch_size=_integer(payload["batch_size"], "batch_size", minimum=1),
        epochs=_integer(payload["epochs"], "epochs", minimum=1),
        selection_metric=selection_metric,
        model_parameters=model_parameters,
        data_root=_optional_path(
            payload.get("data_root"),
            path=path,
            default=PROJECT_ROOT / "data",
            name="data_root",
        ),
        output_root=_optional_path(
            payload.get("output_root"),
            path=path,
            default=PROJECT_ROOT / "outputs" / "forecasting",
            name="output_root",
        ),
    )


def load_sweep_config(config_file: str | Path) -> SweepConfig:
    """Load a strict sweep config and its original-graph forecast config."""

    path = _config_path(config_file)
    payload = _load_json_object(path)
    _validate_fields(
        payload,
        _SWEEP_REQUIRED_FIELDS,
        _SWEEP_OPTIONAL_FIELDS,
        "sweep configuration",
    )

    forecast_path = Path(_string(payload["forecast_config"], "forecast_config"))
    if not forecast_path.is_absolute():
        forecast_path = path.parent / forecast_path
    forecast = load_forecast_config(forecast_path)
    if forecast.backbone is not None:
        raise ValueError("sweep forecast_config must use the original graph")

    method = _string(payload["method"], "method")
    if method not in SUPPORTED_BACKBONE_METHODS:
        methods = ", ".join(SUPPORTED_BACKBONE_METHODS)
        raise ValueError(f"method must be one of: {methods}")

    if method == "disp_fil":
        if "delta_values" in payload:
            raise ValueError("disp_fil does not accept delta_values")
        parameter_name = "alpha"
        values = _parameter_values(
            payload.get("alpha_values"),
            "alpha_values",
            minimum=0.0,
            maximum=1.0,
            minimum_inclusive=False,
        )
    else:
        if "alpha_values" in payload:
            raise ValueError("nois_corr does not accept alpha_values")
        parameter_name = "delta"
        values = _parameter_values(
            payload.get("delta_values"),
            "delta_values",
            minimum=0.0,
            minimum_inclusive=True,
        )

    return SweepConfig(
        config_file=path,
        forecast=forecast,
        method=method,
        parameter_name=parameter_name,
        values=values,
        output_root=_optional_path(
            payload.get("output_root"),
            path=path,
            default=PROJECT_ROOT / "outputs" / "sweeps",
            name="output_root",
        ),
    )


def load_sweep_experiment_config(
    config_file: str | Path,
) -> SweepExperimentConfig:
    """Load the two datasets and cutoff grids for one model experiment."""

    path = _config_path(config_file)
    payload = _load_json_object(path)
    _validate_fields(
        payload,
        _SWEEP_EXPERIMENT_FIELDS,
        set(),
        "sweep experiment configuration",
    )

    model = _string(payload["model"], "model")
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"model must be one of: {', '.join(SUPPORTED_MODELS)}")

    configured_forecasts = payload["forecast_configs"]
    if not isinstance(configured_forecasts, dict):
        raise ValueError("forecast_configs must be a JSON object")
    expected_datasets = set(SUPPORTED_DATASETS)
    configured_datasets = set(configured_forecasts)
    if configured_datasets != expected_datasets:
        missing = sorted(expected_datasets - configured_datasets)
        unknown = sorted(configured_datasets - expected_datasets)
        details = []
        if missing:
            details.append(f"missing: {', '.join(missing)}")
        if unknown:
            details.append(f"unknown: {', '.join(unknown)}")
        raise ValueError(
            "forecast_configs must contain metr-la and pems-bay"
            f" ({'; '.join(details)})"
        )

    forecasts = []
    for dataset in SUPPORTED_DATASETS:
        forecast_path = Path(
            _string(configured_forecasts[dataset], f"forecast_configs.{dataset}")
        )
        if not forecast_path.is_absolute():
            forecast_path = path.parent / forecast_path
        forecast = load_forecast_config(forecast_path)
        if forecast.dataset != dataset:
            raise ValueError(
                f"forecast config for {dataset} declares dataset {forecast.dataset}"
            )
        if forecast.model != model:
            raise ValueError(
                f"forecast config for {dataset} declares model {forecast.model}"
            )
        if forecast.backbone is not None:
            raise ValueError(
                f"forecast config for {dataset} must use the original graph"
            )
        forecasts.append(forecast)

    return SweepExperimentConfig(
        config_file=path,
        model=model,
        forecasts=tuple(forecasts),
        alpha_values=_parameter_values(
            payload["alpha_values"],
            "alpha_values",
            minimum=0.0,
            maximum=1.0,
            minimum_inclusive=False,
        ),
        delta_values=_parameter_values(
            payload["delta_values"],
            "delta_values",
            minimum=0.0,
            minimum_inclusive=True,
        ),
        output_root=_optional_path(
            payload["output_root"],
            path=path,
            default=PROJECT_ROOT / "outputs" / "sweeps",
            name="output_root",
        ),
    )


def forecast_config_payload(
    config: ForecastConfig, *, backbone: str | None
) -> dict[str, Any]:
    """Return a JSON-ready forecast configuration with one graph condition."""

    if not isinstance(config, ForecastConfig):
        raise TypeError("config must be a ForecastConfig")
    validated_backbone = _backbone(backbone)
    parameters = _model_parameters_payload(config.model_parameters)
    return {
        "dataset": config.dataset,
        "backbone": validated_backbone,
        "model": config.model,
        "seeds": list(config.seeds),
        "device": config.device,
        "history": config.history,
        "horizon": config.horizon,
        "batch_size": config.batch_size,
        "epochs": config.epochs,
        "selection_metric": config.selection_metric,
        "model_parameters": parameters,
        "data_root": str(config.data_root),
        "output_root": str(config.output_root),
    }


def _config_path(config_file: str | Path) -> Path:
    if not isinstance(config_file, (str, Path)):
        raise TypeError("config_file must be a path")
    if isinstance(config_file, str) and not config_file.strip():
        raise ValueError("config_file cannot be empty")
    path = Path(config_file).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"forecast configuration not found: {path}")
    return path


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as file:
            payload = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"invalid JSON in {path}: line {error.lineno}, column {error.colno}"
        ) from error
    except OSError as error:
        raise ValueError(f"could not read forecast configuration: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError("forecast configuration root must be a JSON object")
    return payload


def _validate_fields(
    payload: dict[str, Any],
    required: set[str],
    optional: set[str],
    name: str,
) -> None:
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"{name} is missing fields: {', '.join(missing)}")
    unknown = sorted(payload.keys() - required - optional)
    if unknown:
        raise ValueError(f"{name} has unknown fields: {', '.join(unknown)}")


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if value != value.strip():
        raise ValueError(f"{name} cannot have surrounding whitespace")
    return value


def _integer(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer greater than or equal to {minimum}")
    return value


def _seeds(value: Any) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("seeds must be a non-empty JSON array")
    seeds = tuple(_integer(seed, "seed", minimum=0) for seed in value)
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds cannot contain duplicates")
    return seeds


def _parameter_values(
    value: Any,
    name: str,
    *,
    minimum: float,
    minimum_inclusive: bool,
    maximum: float | None = None,
) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty JSON array")
    values = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{name} must contain only finite numbers")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"{name} must contain only finite numbers")
        above_minimum = number >= minimum if minimum_inclusive else number > minimum
        if not above_minimum or (maximum is not None and number > maximum):
            if maximum is None:
                raise ValueError(f"{name} values must be greater than or equal to 0")
            raise ValueError(f"{name} values must satisfy 0 < value <= {maximum:g}")
        values.append(number)
    if len(set(values)) != len(values):
        raise ValueError(f"{name} cannot contain duplicates")
    return tuple(sorted(values))


def _device(value: Any) -> str:
    device = _string(value, "device")
    if re.fullmatch(r"cpu|cuda(?::[0-9]+)?", device) is None:
        raise ValueError("device must be 'cpu', 'cuda' or 'cuda:N'")
    return device


def _backbone(value: Any) -> str | None:
    if value is None:
        return None
    backbone = _string(value, "backbone")
    path = Path(backbone)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("backbone must be relative to the dataset backbones directory")
    return path.as_posix()


def _dcrnn_parameters(value: Any) -> DCRNNParameters:
    if not isinstance(value, dict):
        raise ValueError("model_parameters must be a JSON object")
    _validate_fields(value, _DCRNN_PARAMETER_FIELDS, set(), "model_parameters")
    return DCRNNParameters(
        hidden_dim=_integer(value["hidden_dim"], "hidden_dim", minimum=1),
        num_layers=_integer(value["num_layers"], "num_layers", minimum=1),
        max_diffusion_step=_integer(
            value["max_diffusion_step"], "max_diffusion_step", minimum=0
        ),
    )


def _model_parameters(
    model: str, value: Any
) -> (
    DCRNNParameters
    | GraphWaveNetParameters
    | MTGNNParameters
    | ASTGCNParameters
):
    if model == "DCRNN":
        return _dcrnn_parameters(value)
    if model == "GraphWaveNet":
        return _graph_wavenet_parameters(value)
    if model == "ASTGCN-r":
        return _astgcn_parameters(value)
    return _mtgnn_parameters(value)


def _graph_wavenet_parameters(value: Any) -> GraphWaveNetParameters:
    if not isinstance(value, dict):
        raise ValueError("model_parameters must be a JSON object")
    _validate_fields(
        value,
        _GRAPH_WAVENET_PARAMETER_FIELDS,
        set(),
        "model_parameters",
    )
    graph_mode = _string(value["graph_mode"], "graph_mode")
    if graph_mode != "predefined":
        raise ValueError("graph_mode must be 'predefined'")
    return GraphWaveNetParameters(
        graph_mode=graph_mode,
        hidden_dim=_integer(value["hidden_dim"], "hidden_dim", minimum=1),
        blocks=_integer(value["blocks"], "blocks", minimum=1),
        layers=_integer(value["layers"], "layers", minimum=1),
        kernel_size=_integer(value["kernel_size"], "kernel_size", minimum=1),
        diffusion_order=_integer(
            value["diffusion_order"], "diffusion_order", minimum=1
        ),
        dropout=_number_between(
            value["dropout"], "dropout", upper_inclusive=False
        ),
    )


def _mtgnn_parameters(value: Any) -> MTGNNParameters:
    if not isinstance(value, dict):
        raise ValueError("model_parameters must be a JSON object")
    _validate_fields(value, _MTGNN_PARAMETER_FIELDS, set(), "model_parameters")
    graph_mode = _string(value["graph_mode"], "graph_mode")
    if graph_mode != "predefined":
        raise ValueError("graph_mode must be 'predefined'")
    conv_channels = _integer(value["conv_channels"], "conv_channels", minimum=1)
    if conv_channels % 4 != 0:
        raise ValueError("conv_channels must be divisible by 4")
    return MTGNNParameters(
        graph_mode=graph_mode,
        gcn_depth=_integer(value["gcn_depth"], "gcn_depth", minimum=1),
        layers=_integer(value["layers"], "layers", minimum=1),
        dropout=_number_between(
            value["dropout"], "dropout", upper_inclusive=False
        ),
        dilation_exponential=_integer(
            value["dilation_exponential"], "dilation_exponential", minimum=1
        ),
        conv_channels=conv_channels,
        residual_channels=_integer(
            value["residual_channels"], "residual_channels", minimum=1
        ),
        skip_channels=_integer(
            value["skip_channels"], "skip_channels", minimum=1
        ),
        end_channels=_integer(
            value["end_channels"], "end_channels", minimum=1
        ),
        propalpha=_number_between(
            value["propalpha"], "propalpha", upper_inclusive=True
        ),
    )


def _astgcn_parameters(value: Any) -> ASTGCNParameters:
    if not isinstance(value, dict):
        raise ValueError("model_parameters must be a JSON object")
    _validate_fields(value, _ASTGCN_PARAMETER_FIELDS, set(), "model_parameters")
    graph_mode = _string(value["graph_mode"], "graph_mode")
    if graph_mode != "predefined":
        raise ValueError("graph_mode must be 'predefined'")
    return ASTGCNParameters(
        graph_mode=graph_mode,
        blocks=_integer(value["blocks"], "blocks", minimum=1),
        chebyshev_order=_integer(
            value["chebyshev_order"], "chebyshev_order", minimum=1
        ),
        spatial_channels=_integer(
            value["spatial_channels"], "spatial_channels", minimum=1
        ),
        temporal_channels=_integer(
            value["temporal_channels"], "temporal_channels", minimum=1
        ),
    )


def _model_parameters_payload(
    parameters: (
        DCRNNParameters
        | GraphWaveNetParameters
        | MTGNNParameters
        | ASTGCNParameters
    ),
) -> dict[str, Any]:
    if not isinstance(
        parameters,
        (
            DCRNNParameters,
            GraphWaveNetParameters,
            MTGNNParameters,
            ASTGCNParameters,
        ),
    ):
        raise TypeError("unsupported model_parameters type")
    return asdict(parameters)


def _number_between(value: Any, name: str, *, upper_inclusive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    number = float(value)
    upper_valid = number <= 1 if upper_inclusive else number < 1
    if not math.isfinite(number) or number < 0 or not upper_valid:
        bracket = "]" if upper_inclusive else ")"
        raise ValueError(f"{name} must be in [0, 1{bracket}")
    return number


def _optional_path(
    value: Any,
    *,
    path: Path,
    default: Path,
    name: str,
) -> Path:
    if value is None:
        return default.resolve()
    raw_path = Path(_string(value, name))
    if not raw_path.is_absolute():
        raw_path = path.parent / raw_path
    return raw_path.resolve()
