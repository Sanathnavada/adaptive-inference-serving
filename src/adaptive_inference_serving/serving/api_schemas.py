"""HTTP request and response schemas. Strict: unknown fields are rejected, sizes are bounded before decode."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,64}$"


class FixtureInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["fixture"]
    fixture_id: str = Field(pattern=r"^[a-z0-9_]{1,32}$")  # a seed salt, never a path
    seed: int = Field(ge=0, lt=2**31)


class TensorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["tensor"]
    dtype: Literal["float32", "float16"]
    shape: list[Annotated[int, Field(ge=1, le=1 << 20)]] = Field(min_length=1, max_length=6)
    data_b64: str = Field(max_length=24 * 1024 * 1024)


class InferRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    input: Annotated[FixtureInput | TensorInput, Field(discriminator="kind")]
    samples: int = Field(default=1, ge=1, le=1024)
    traffic_class: Literal["critical", "background"] = "critical"
    deadline_ms: float | None = Field(default=None, gt=0, le=3_600_000)
    # How long before this request was sent the client intended to send it. Lets an open-loop client keep deadlines
    # anchored to the intended time instead of the arrival time (coordinated-omission correction); 0 for ordinary use.
    intended_lag_ms: float = Field(default=0.0, ge=0, le=3_600_000)
    request_id: str | None = Field(default=None, pattern=ID_PATTERN)
    output_mode: Literal["tensor", "digest"] = "tensor"

    @model_validator(mode="after")
    def _critical_needs_deadline(self):
        if self.traffic_class == "critical" and self.deadline_ms is None:
            raise ValueError("critical requests need deadline_ms")
        return self


class OutputTensor(BaseModel):
    dtype: str
    shape: list[int]
    data_b64: str | None = None
    sha256: str | None = None


class InferResponse(BaseModel):
    request_id: str
    status: str
    device: str | None
    deadline_met: bool | None
    output: OutputTensor | None
    timing_ms: dict[str, float | None]


class ErrorBody(BaseModel):
    request_id: str | None
    code: str
    message: str
    retryable: bool
