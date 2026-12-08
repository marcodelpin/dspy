from __future__ import annotations

import copyreg
import logging
import sys
from collections import ChainMap
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, cast

import cloudpickle
import orjson

if TYPE_CHECKING:
    from dspy.primitives.module import Module

logger = logging.getLogger(__name__)

UNSAFE_PROGRAM_LM_CONFIG_KEYS = frozenset({"api_key", "api_base", "base_url", "model_list"})
AUTH_HEADER_NAMES = frozenset({"authorization", "proxy-authorization", "api-key", "x-api-key", "cookie", "set-cookie"})


def _sanitize_program_lm_config(config: dict[str, Any]) -> dict[str, Any]:
    """Remove known unsafe values from DSPy-owned LM configuration."""
    sanitized = {key: value for key, value in config.items() if key not in UNSAFE_PROGRAM_LM_CONFIG_KEYS}
    for header_field in ("headers", "extra_headers"):
        headers = sanitized.get(header_field)
        if isinstance(headers, dict):
            sanitized[header_field] = {
                key: value for key, value in headers.items() if str(key).lower() not in AUTH_HEADER_NAMES
            }
    return sanitized


# copyreg.__newobj__ is the pickle protocol-2 constructor; typeshed does not declare it.
_NEWOBJ = vars(copyreg)["__newobj__"]


def _reduce_program_lm(lm):
    # __getstate__ drops the engine lock/store (not picklable); __dict__ would carry them.
    state = lm.__getstate__()
    state["history"] = []
    state["kwargs"] = _sanitize_program_lm_config(state.get("kwargs") or {})
    return _NEWOBJ, (type(lm),), state


def _reduce_program_predict(predict):
    state = predict.__getstate__()
    state["config"] = _sanitize_program_lm_config(state.get("config") or {})
    return _NEWOBJ, (type(predict),), state


def dump_program(program: Module, file: BinaryIO) -> None:
    """Serialize a program while sanitizing known DSPy-owned LM configuration."""
    from dspy.clients.lm import LM
    from dspy.predict.predict import Predict

    class ProgramPickler(cloudpickle.CloudPickler):
        # new_child on the LIVE table: a reducer a library registers during the dump (a lazy import in
        # __getstate__) must still be found; a dict() snapshot would miss it (codex dspy-1j6-r1 P2).
        dispatch_table = cast("ChainMap[Any, Any]", cloudpickle.CloudPickler.dispatch_table).new_child(
            {
                LM: _reduce_program_lm,
                Predict: _reduce_program_predict,
            }
        )

    ProgramPickler(file).dump(program)


def get_dependency_versions() -> dict[str, str]:
    import dspy

    cloudpickle_version = ".".join(cloudpickle.__version__.split(".")[:2])

    return {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "dspy": dspy.__version__,
        "cloudpickle": cloudpickle_version,
    }


def load(path: str | Path, allow_pickle: bool = False) -> Module:
    """Load saved DSPy model.

    This method is used to load a saved DSPy model with `save_program=True`, i.e., the model is saved with cloudpickle.

    Args:
        path (str | Path): Path to the saved model.
        allow_pickle (bool): Whether to allow loading the model with pickle. This is dangerous and should only be used if you are sure you trust the source of the model.

    Returns:
        The loaded model, a `dspy.Module` instance.
    """
    if not allow_pickle:
        raise ValueError(
            "Loading with pickle is not allowed. Please set `allow_pickle=True` if you are sure you trust the source of the model."
        )

    target_path = Path(path)
    if not target_path.exists():
        raise FileNotFoundError(f"The path '{target_path}' does not exist.")

    with open(target_path / "metadata.json") as f:
        metadata = orjson.loads(f.read())

    dependency_versions = get_dependency_versions()
    saved_dependency_versions = metadata["dependency_versions"]
    for key, saved_version in saved_dependency_versions.items():
        if dependency_versions[key] != saved_version:
            logger.warning(
                f"There is a mismatch of {key} version between saved model and current environment. You saved with "
                f"`{key}=={saved_version}`, but now you have `{key}=={dependency_versions[key]}`. This might cause "
                "errors or performance downgrade on the loaded model, please consider loading the model in the same "
                "environment as the saving environment."
            )

    with open(target_path / "program.pkl", "rb") as f:
        return cast("Module", cloudpickle.load(f))
