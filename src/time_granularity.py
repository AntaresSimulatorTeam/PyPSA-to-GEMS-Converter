# Copyright (c) 2026, RTE (https://www.rte-france.com)
#
# See AUTHORS.txt
#
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at http://mozilla.org/MPL/2.0/.
#
# SPDX-License-Identifier: MPL-2.0
#
# This file is part of the Antares project.
"""Mapping of PyPSA snapshot weightings onto the GEMS time-granularity parameters.

PyPSA stores the time resolution in ``network.snapshot_weightings``, a DataFrame with three columns
that enter the optimisation problem differently:

===============  ======================================================================
Column           Where PyPSA reads it
===============  ======================================================================
``objective``    scales ``marginal_cost``, ``marginal_cost_storage`` and ``spill_cost``
                 in the objective (never ``capital_cost``)
``stores``       elapsed hours in the ``Store`` **and** ``StorageUnit`` energy balances
                 (there is no ``storage_units`` column)
``generators``   weights ``e_sum_min``/``e_sum_max`` and the CO2 primary-energy constraint
===============  ======================================================================

Each GEMS model reads the column PyPSA reads for the same component: ``hours_per_time_step`` is
``generators`` for the generator model and ``stores`` for the storage models, and ``objective_weighting``
is ``objective`` everywhere. The columns may differ from each other and may vary over snapshots (temporal
clustering, segmentation): a constant column is written as a scalar, a varying one as a single data series
shared by every component.

The granularity is read from ``snapshot_weightings`` only, never inferred from the spacing of the
snapshot index: PyPSA itself treats a weighting of 1 as one hour whatever the index says.

PyPSA applies the standing loss of storage as ``(1 - standing_loss) ** stores_weighting``. Antares Modeler only
accepts constant exponents, which a time-varying weighting is not, so the converter computes this
``standing_efficiency`` itself.
"""

import numpy as np
import pandas as pd
from pypsa import Network

HOURS_PER_TIME_STEP = "hours_per_time_step"
OBJECTIVE_WEIGHTING = "objective_weighting"
STANDING_EFFICIENCY = "standing_efficiency"

# For each component type with time-granularity parameters in its GEMS model: the parameters and the
# snapshot_weightings column each one is read from. Add a type here when its GEMS model gains one of them.
TIME_WEIGHT_COMPONENTS: dict[str, dict[str, str]] = {
    "generators": {HOURS_PER_TIME_STEP: "generators", OBJECTIVE_WEIGHTING: "objective"},
    "links": {OBJECTIVE_WEIGHTING: "objective"},
    "storage_units": {HOURS_PER_TIME_STEP: "stores", OBJECTIVE_WEIGHTING: "objective"},
    "stores": {HOURS_PER_TIME_STEP: "stores", OBJECTIVE_WEIGHTING: "objective"},
}

_PYPSA_CLASS = {"stores": "Store", "storage_units": "StorageUnit"}


def _has_components(pypsa_network: Network, *component_types: str) -> bool:
    return any(len(getattr(pypsa_network, component_type)) > 0 for component_type in component_types)


def _relevant_columns(pypsa_network: Network) -> set[str]:
    """snapshot_weightings columns PyPSA actually reads for this network."""
    columns: set[str] = set()
    for component_type, params in TIME_WEIGHT_COMPONENTS.items():
        if _has_components(pypsa_network, component_type):
            columns.update(params.values())
    return columns


# Tight enough that weightings that really vary are not written as a constant (PyPSA uses the exact values),
# loose enough to ignore floating-point rounding such as 0.1 + 0.2 vs 0.3.
_CONSTANT_RTOL = 1e-12


def _is_constant(values: pd.Series) -> bool:
    """Constant over snapshots, up to floating-point rounding."""
    return bool(np.isclose(values, values.iloc[0], rtol=_CONSTANT_RTOL, atol=0.0).all())


def resolve_time_weights(pypsa_network: Network) -> None:
    """Validate the snapshot weightings the network actually reads.

    A column no component reads cannot make the conversion fail: a network without storage never reads
    "stores", and one without generators never reads "generators".

    Raises:
        ValueError: if a relevant column has a NaN or infinite value, if a physical duration ("stores",
            "generators") is not positive, or if the objective weighting is negative.
    """
    weightings = pypsa_network.snapshot_weightings
    for column in sorted(_relevant_columns(pypsa_network)):
        values = weightings[column].astype(float)
        if not np.isfinite(values).all():
            raise ValueError(f"snapshot_weightings.{column} with NaN or infinite values (only finite weightings)")
        if column == "objective":
            if (values < 0).any():
                raise ValueError(
                    f"snapshot_weightings.objective with negative values (minimum {values.min()}; "
                    "only non-negative weightings)"
                )
        elif (values <= 0).any():
            raise ValueError(
                f"snapshot_weightings.{column} with non-positive time step durations (minimum {values.min()}; "
                "only positive durations)"
            )


def shared_series_key(column: str) -> str:
    """Key of the shared data series holding a time-varying snapshot_weightings column."""
    return f"snapshot_weightings_{column}"


def add_time_weights(pypsa_network: Network) -> None:
    """Add the time-granularity parameters as static columns on every component type that needs them.

    The static column holds the first snapshot's value. A column that varies over snapshots is written
    once as a shared data series instead (see shared_time_weight_params and time_weight_series).
    """
    weightings = pypsa_network.snapshot_weightings
    for component_type, params in TIME_WEIGHT_COMPONENTS.items():
        if not _has_components(pypsa_network, component_type):
            continue
        static = getattr(pypsa_network.components, component_type).static
        for param, column in params.items():
            static[param] = float(weightings[column].iloc[0])


def shared_time_weight_params(pypsa_network: Network) -> dict[str, dict[str, str]]:
    """{component_type: {param: shared series key}} for the time-granularity parameters that vary over snapshots."""
    weightings = pypsa_network.snapshot_weightings
    shared: dict[str, dict[str, str]] = {}
    for component_type, params in TIME_WEIGHT_COMPONENTS.items():
        for param, column in params.items():
            if not _is_constant(weightings[column].astype(float)):
                shared.setdefault(component_type, {})[param] = shared_series_key(column)
    return shared


def time_weight_series(pypsa_network: Network) -> dict[str, list[float]]:
    """Values of every time-varying snapshot_weightings column the network reads, keyed by shared series key."""
    weightings = pypsa_network.snapshot_weightings
    return {
        shared_series_key(column): weightings[column].astype(float).tolist()
        for column in sorted(_relevant_columns(pypsa_network))
        if not _is_constant(weightings[column].astype(float))
    }


def add_standing_efficiency(pypsa_network: Network, component_type: str) -> None:
    """Add ``standing_efficiency = (1 - standing_loss) ** stores_weighting`` to stores or storage units.

    The static column holds the first snapshot's value; only the components whose value varies over
    snapshots (time-varying standing loss or weighting) get a dynamic column.
    """
    if not _has_components(pypsa_network, component_type):
        return
    component = getattr(pypsa_network.components, component_type)
    static = component.static
    standing_loss = pypsa_network.get_switchable_as_dense(_PYPSA_CLASS[component_type], "standing_loss")
    hours = pypsa_network.snapshot_weightings["stores"].astype(float)
    efficiency = (1.0 - standing_loss).pow(hours, axis=0).reindex(columns=static.index)
    first = efficiency.iloc[0]
    static[STANDING_EFFICIENCY] = first.to_numpy()
    varying = ~np.isclose(
        efficiency.to_numpy(), first.to_numpy()[None, :], rtol=_CONSTANT_RTOL, atol=0.0, equal_nan=True
    ).all(axis=0)
    if varying.any():
        dynamic = efficiency.loc[:, varying]
        dynamic.columns.names = static.index.names
        component.dynamic[STANDING_EFFICIENCY] = dynamic
