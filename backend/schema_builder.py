"""Build the request schema at runtime from model metadata.

A model-agnostic API cannot hardcode ``IrisInput``. FastAPI resolves a route's
body model at decoration time, but the feature schema is not known until a model
is loaded -- and loading must be allowed to fail so the API can answer 503.

So the route accepts a permissive body and validates against a model generated
here. ``app.openapi()`` is overridden to splice the real schema into /docs, which
keeps Swagger honest without making a missing model an import-time crash.
"""

import re
from typing import Any

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, create_model

from src.model_metadata import ModelMetadata

_NON_WORD = re.compile(r"[^0-9a-zA-Z]+")


def slugify(name: str) -> str:
    """'sepal length (cm)' -> 'sepal_length_cm'."""
    return _NON_WORD.sub("_", name).strip("_").lower()


def build_request_model(meta: ModelMetadata, serving: dict | None = None) -> type[BaseModel]:
    serving = serving or {}
    reject = serving.get("reject_out_of_bounds", True)
    accept_aliases = serving.get("accept_slug_aliases", True)

    fields: dict[str, Any] = {}
    for spec in meta.features:
        constraints: dict[str, Any] = {}
        if reject and spec.allowed_min is not None:
            constraints["ge"] = spec.allowed_min
        if reject and spec.allowed_max is not None:
            constraints["le"] = spec.allowed_max

        if accept_aliases:
            alternatives = {spec.name, slugify(spec.name), *spec.aliases}
            if len(alternatives) > 1:
                constraints["validation_alias"] = AliasChoices(*sorted(alternatives, key=lambda a: a != spec.name))

        annotation = float if "float" in spec.dtype or "int" in spec.dtype else str
        fields[spec.name] = (annotation, Field(..., **constraints))

    return create_model(
        "PredictRequest",
        __config__=ConfigDict(extra="ignore", populate_by_name=True),
        **fields,
    )


def out_of_distribution_warnings(values: dict[str, Any], meta: ModelMetadata) -> list[str]:
    """Flag values inside the widened bounds but outside the observed training
    range. Rejecting the absurd while flagging the merely unusual is also the
    first drift signal this project has."""
    warnings: list[str] = []
    for spec in meta.features:
        if spec.observed_min is None or spec.observed_max is None:
            continue
        value = values.get(spec.name)
        if not isinstance(value, (int, float)):
            continue
        if value < spec.observed_min or value > spec.observed_max:
            warnings.append(
                f"{spec.name}={value} is outside the training range " f"[{spec.observed_min:g}, {spec.observed_max:g}]"
            )
    return warnings


def example_payload(meta: ModelMetadata) -> dict[str, Any]:
    example: dict[str, Any] = {}
    for spec in meta.features:
        if spec.observed_min is not None and spec.observed_max is not None:
            example[spec.name] = round((spec.observed_min + spec.observed_max) / 2, 2)
        else:
            example[spec.name] = 0.0
    return example
