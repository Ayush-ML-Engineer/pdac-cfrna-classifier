"""Model settings (configs/model.yaml or configs/models/<name>.yaml).

`type` picks the model family from `classifiers.CLASSIFIERS`; `params` holds that family's own
settings. Unknown or misspelt settings are errors, and the defaults of settings you leave out are
filled in, so a saved run records every value that was used.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pdac_cfrna.classifiers import check_params


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    description: str = ""
    type: str
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _fill_params(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        kind = data.get("type")
        if not isinstance(kind, str):
            raise ValueError("a model config needs a 'type', for example random_forest")
        try:
            params = check_params(kind, dict(data.get("params") or {}))
        except ValueError as exc:
            raise ValueError(f"model.params for type {kind}: {exc}") from exc
        return {**data, "params": params}
