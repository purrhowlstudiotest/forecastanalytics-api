"""
ForecastAnalytics API
=====================

This FastAPI application implements a simple service for evaluating and
aggregating probabilistic forecasts.  The API is intended as a niche tool for
prediction‑market builders and forecasters who need to score and calibrate
binary probability forecasts.  It offers endpoints to calculate Brier scores
and Brier skill scores, compute log loss, generate reliability diagrams for
calibration, and aggregate multiple probability estimates into a single
forecast.  The Brier score is a widely used metric for evaluating the
accuracy of probabilistic forecasts; it measures the mean squared error
between predicted probabilities and binary outcomes.

To run the API locally, install dependencies (``fastapi`` and ``uvicorn``)
with ``pip install fastapi uvicorn`` and start the server using
``uvicorn main:app --reload``.  Detailed documentation of each
endpoint is provided below.  The API returns JSON responses and uses
standard HTTP status codes to signal success or input errors.
"""

from __future__ import annotations

from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import numpy as np


app = FastAPI(
    title="ForecastAnalytics API",
    description=(
        "A lightweight API for scoring and combining probabilistic forecasts. "
        "Endpoints support the Brier score, Brier skill score, log loss, "
        "calibration analysis, and simple aggregation of multiple forecasts."
    ),
    version="1.0.0",
)

@app.get("/")
def root():
    return {"name": "ForecastAnalytics API", "status": "ok", "docs": "/docs"}

class ScoreRequest(BaseModel):
    """Request body for scoring endpoints.

    The API accepts a list of predicted probabilities and a list of
    corresponding binary outcomes.  Basic validation (value ranges and
    matching lengths) is performed in the endpoint functions rather than via
    Pydantic validators to ensure compatibility with Pydantic v2.
    """

    probabilities: List[float] = Field(
        ...,
        description="List of predicted probabilities between 0 and 1",
        json_schema_extra={"examples": [[0.9, 0.8, 0.3, 0.1]]},
    )
    outcomes: List[int] = Field(
        ...,
        description="List of binary outcomes (0 or 1) matching probabilities",
        json_schema_extra={"examples": [[1, 1, 0, 0]]},
    )


class BrierSkillRequest(ScoreRequest):
    """Request body for the Brier skill score endpoint.

    The optional `baseline_probability` field specifies a reference probability
    used to compute the Brier skill score.  If omitted, the baseline defaults
    to the mean of the provided outcomes.
    """

    baseline_probability: Optional[float] = Field(
        None,
        description=(
            "Baseline probability used to compute the Brier skill score. "
            "If omitted, the average of the outcomes is used as the baseline."
        ),
    )


class CalibrationRequest(ScoreRequest):
    """Request body for the calibration endpoint.

    The optional `num_bins` parameter controls the granularity of the reliability
    diagram.  It must be at least 1 and defaults to 10 bins.
    """

    num_bins: int = Field(10, description="Number of bins for calibration analysis")


class AggregateRequest(BaseModel):
    """Request body for the aggregation endpoint.

    `forecasts` must be a list of forecast series, each a list of floats between
    0 and 1.  All series must have the same length.  The optional `weights`
    field assigns non‑negative weights to each series.  Validation for
    probability ranges, matching lengths, and weight consistency is performed
    inside the endpoint function.
    """

    forecasts: List[List[float]] = Field(
        ...,
        description="List of forecast series from multiple forecasters",
        json_schema_extra={"examples": [[[0.9, 0.3, 0.7], [0.8, 0.4, 0.6]]]},
    )
    weights: Optional[List[float]] = Field(
        None,
        description="Optional weights for each forecaster; must be non-negative",
        json_schema_extra={"examples": [[2.0, 1.0]]},
    )


@app.post("/brier", summary="Compute Brier score")
def brier_score(req: ScoreRequest) -> dict:
    """Compute the Brier score for a list of binary probabilistic forecasts.

    The Brier score is defined as the mean squared error between a forecast
    probability and the corresponding binary outcome.  A
    perfect forecast yields a score of 0, while the worst possible score is 1.

    Returns a JSON object containing the Brier score.
    """
    # Validate input lengths and ranges
    if len(req.probabilities) != len(req.outcomes):
        raise HTTPException(
            status_code=422,
            detail="probabilities and outcomes must have the same length",
        )
    probs_arr = []
    outs_arr = []
    for p, o in zip(req.probabilities, req.outcomes):
        if not 0.0 <= p <= 1.0:
            raise HTTPException(
                status_code=422,
                detail=f"Probability values must be between 0 and 1; got {p}",
            )
        if o not in (0, 1):
            raise HTTPException(
                status_code=422,
                detail=f"Outcomes must be 0 or 1; got {o}",
            )
        probs_arr.append(p)
        outs_arr.append(o)
    probs = np.array(probs_arr)
    outcomes = np.array(outs_arr)
    score = np.mean((probs - outcomes) ** 2)
    return {"brier_score": float(score)}


@app.post("/brier_skill", summary="Compute Brier skill score")
def brier_skill(req: BrierSkillRequest) -> dict:
    """Compute the Brier skill score relative to a baseline forecast.

    The Brier skill score (BSS) compares a forecast’s Brier score against a
    reference forecast.  It is defined as 1 – (BS_forecast / BS_reference),
    where BS_reference is the Brier score of the baseline probability repeated
    for each event.  A positive BSS indicates better performance than the
    reference; negative values indicate worse performance.

    If `baseline_probability` is not supplied, the baseline is taken as the
    empirical mean of the outcomes.

    Returns a JSON object with the Brier score, reference Brier score, and
    skill score.
    """
    # Reuse brier_score validation logic
    # Validate input lengths and ranges
    if len(req.probabilities) != len(req.outcomes):
        raise HTTPException(
            status_code=422,
            detail="probabilities and outcomes must have the same length",
        )
    probs_arr = []
    outs_arr = []
    for p, o in zip(req.probabilities, req.outcomes):
        if not 0.0 <= p <= 1.0:
            raise HTTPException(
                status_code=422,
                detail=f"Probability values must be between 0 and 1; got {p}",
            )
        if o not in (0, 1):
            raise HTTPException(
                status_code=422,
                detail=f"Outcomes must be 0 or 1; got {o}",
            )
        probs_arr.append(p)
        outs_arr.append(o)
    probs = np.array(probs_arr)
    outcomes = np.array(outs_arr)
    # baseline probability; default to mean outcome frequency
    baseline_prob = req.baseline_probability
    if baseline_prob is not None and not 0.0 <= baseline_prob <= 1.0:
        raise HTTPException(
            status_code=422,
            detail="baseline_probability must be between 0 and 1",
        )
    if baseline_prob is None:
        baseline_prob = float(np.mean(outcomes))
    baseline = np.full_like(probs, baseline_prob, dtype=float)
    # Compute Brier scores
    bs_forecast = np.mean((probs - outcomes) ** 2)
    bs_reference = np.mean((baseline - outcomes) ** 2)
    # Avoid division by zero
    if bs_reference == 0:
        skill = float("nan") if bs_forecast != 0 else 0.0
    else:
        skill = 1.0 - (bs_forecast / bs_reference)
    return {
        "brier_score": float(bs_forecast),
        "reference_brier_score": float(bs_reference),
        "brier_skill_score": float(skill),
        "baseline_probability": float(baseline_prob),
    }


@app.post("/log_loss", summary="Compute log loss for binary forecasts")
def log_loss(req: ScoreRequest) -> dict:
    """Compute the binary cross‑entropy (log loss) for probabilistic forecasts.

    Log loss is calculated as the negative mean of y*log(p) + (1–y)*log(1–p),
    where p is the predicted probability and y is the binary outcome.  A lower
    log loss indicates better calibrated and more confident predictions.  An
    epsilon of 1e-15 is applied to probabilities to avoid taking the log of zero.

    Returns a JSON object containing the log loss.
    """
    # Validate inputs
    if len(req.probabilities) != len(req.outcomes):
        raise HTTPException(
            status_code=422,
            detail="probabilities and outcomes must have the same length",
        )
    probs_arr = []
    outs_arr = []
    for p, o in zip(req.probabilities, req.outcomes):
        if not 0.0 <= p <= 1.0:
            raise HTTPException(
                status_code=422,
                detail=f"Probability values must be between 0 and 1; got {p}",
            )
        if o not in (0, 1):
            raise HTTPException(
                status_code=422,
                detail=f"Outcomes must be 0 or 1; got {o}",
            )
        probs_arr.append(p)
        outs_arr.append(o)
    probs = np.array(probs_arr)
    outcomes = np.array(outs_arr)
    # clip probabilities to avoid log(0)
    eps = 1e-15
    probs = np.clip(probs, eps, 1 - eps)
    loss = -np.mean(outcomes * np.log(probs) + (1 - outcomes) * np.log(1 - probs))
    return {"log_loss": float(loss)}


@app.post("/calibration", summary="Generate calibration statistics")
def calibration(req: CalibrationRequest) -> dict:
    """Generate calibration data for reliability analysis.

    This endpoint bins forecasts into `num_bins` equal‑width intervals between 0
    and 1.  For each bin it returns the average predicted probability, the
    observed frequency of the event (mean of outcomes), and the count of
    predictions in that bin.  These statistics can be used to plot a reliability
    diagram and assess calibration.

    Returns a JSON object containing a list of bins with their statistics.
    """
    # Validate inputs
    if len(req.probabilities) != len(req.outcomes):
        raise HTTPException(
            status_code=422,
            detail="probabilities and outcomes must have the same length",
        )
    # Validate num_bins
    if req.num_bins < 1:
        raise HTTPException(status_code=422, detail="num_bins must be at least 1")
    probs_list = []
    outs_list = []
    for p, o in zip(req.probabilities, req.outcomes):
        if not 0.0 <= p <= 1.0:
            raise HTTPException(
                status_code=422,
                detail=f"Probability values must be between 0 and 1; got {p}",
            )
        if o not in (0, 1):
            raise HTTPException(
                status_code=422,
                detail=f"Outcomes must be 0 or 1; got {o}",
            )
        probs_list.append(p)
        outs_list.append(o)
    probs = np.array(probs_list)
    outcomes = np.array(outs_list)
    num_bins = req.num_bins
    # define bin edges from 0 to 1 inclusive
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    bin_stats = []
    # use numpy digitize to assign bins (bins are right exclusive except the last)
    # adjust to ensure probabilities exactly equal to 1 fall into last bin
    bin_indices = np.digitize(probs, bin_edges, right=False) - 1
    # clip indices to valid range
    bin_indices = np.clip(bin_indices, 0, num_bins - 1)
    for i in range(num_bins):
        bin_mask = bin_indices == i
        if np.any(bin_mask):
            bin_probs = probs[bin_mask]
            bin_outs = outcomes[bin_mask]
            avg_prob = float(np.mean(bin_probs))
            freq = float(np.mean(bin_outs))
            count = int(len(bin_probs))
        else:
            avg_prob = float((bin_edges[i] + bin_edges[i + 1]) / 2)
            freq = float("nan")
            count = 0
        bin_stats.append(
            {
                "bin_lower": float(bin_edges[i]),
                "bin_upper": float(bin_edges[i + 1]),
                "predicted_mean": avg_prob,
                "observed_frequency": freq,
                "count": count,
            }
        )
    return {"calibration": bin_stats}


@app.post("/aggregate", summary="Aggregate multiple probability forecasts")
def aggregate(req: AggregateRequest) -> dict:
    """Aggregate probabilistic forecasts from multiple sources.

    This endpoint supports simple arithmetic averaging and optional weighted
    averaging of forecasts.  It accepts a list of forecast series (each a list
    of probabilities) and, optionally, a corresponding list of weights.  When
    weights are provided, they are normalized to sum to one.  The output is a
    list of aggregated probabilities for each event index.

    Returns a JSON object containing the aggregated forecast series.
    """
    # Validate forecasts: all series same length and values between 0 and 1
    if not req.forecasts:
        raise HTTPException(status_code=422, detail="forecasts must contain at least one series")
    length = len(req.forecasts[0])
    for i, series in enumerate(req.forecasts):
        if len(series) != length:
            raise HTTPException(
                status_code=422,
                detail=f"All forecast series must have the same length; series 0 has length {length}, series {i} has length {len(series)}",
            )
        for p in series:
            if not 0.0 <= p <= 1.0:
                raise HTTPException(
                    status_code=422,
                    detail=f"Probability values must be between 0 and 1; got {p} in series {i}",
                )
    forecasts_array = np.array(req.forecasts, dtype=float)
    n_series, n_events = forecasts_array.shape
    # Validate weights
    if req.weights is None:
        weights = np.full(n_series, 1 / n_series)
    else:
        if len(req.weights) != n_series:
            raise HTTPException(
                status_code=422,
                detail=f"Number of weights ({len(req.weights)}) must match number of forecast series ({n_series})",
            )
        if any(w < 0 for w in req.weights):
            raise HTTPException(status_code=422, detail="Weights must be non-negative")
        weights = np.array(req.weights, dtype=float)
        weights_sum = weights.sum()
        if weights_sum == 0:
            raise HTTPException(status_code=422, detail="Sum of weights must be positive")
        weights = weights / weights_sum
    aggregated = np.dot(weights, forecasts_array)
    return {"aggregated_probabilities": aggregated.tolist()}
