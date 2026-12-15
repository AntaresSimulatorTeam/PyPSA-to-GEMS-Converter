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

import logging
import shutil
from pathlib import Path

import pytest
import yaml
from pypsa import Network

from src.pypsa_converter import PyPSAStudyConverter
from src.study_type import StudyType
from src.utils import write_benders_lp_weights

logger = logging.getLogger(__name__)


def test_converter_deterministic_study() -> None:
    logger.info("Running test_converter_deterministic_study")
    network = Network(name="Simple_Network", snapshots=[i for i in range(10)])
    network.add("Carrier", "carrier", co2_emissions=0)
    network.add("Bus", "bus 1", v_nom=1, carrier="carrier")
    network.add("Load", "static_load", bus="bus 1", p_set=100, q_set=10)
    network.add(
        "Load",
        "timeseries_load",
        bus="bus 1",
        p_set=[100 + 10 * i for i in range(10)],
        q_set=[20 + 5 * i for i in range(10)],
    )
    network.add(
        "Generator",
        "gen1",
        bus="bus 1",
        p_nom_extendable=False,
        marginal_cost=50,
        p_nom=200,
        p_max_pu=[0.9 + 0.01 * i for i in range(10)],
    )
    network.add(
        "Generator",
        "gen2",
        bus="bus 1",
        p_nom_extendable=False,
        marginal_cost=50,
        p_nom=200,
        p_max_pu=[0.9 + 0.01 * i for i in range(10)],
    )
    network.add("Generator", "gen3", bus="bus 1", p_nom_extendable=False, marginal_cost=50, p_nom=200, p_max_pu=0.9)

    PyPSAStudyConverter(network, Path("tmp") / "test_one", "csv").to_gems_study()
    logger.info("Converted deterministic study to test_one")

    # Operational study: sequential-subproblems optim-config.yml (Benders / Xpansion only for extendable capacity).
    optim_config = Path("tmp") / "test_one" / "systems" / "input" / "optim-config.yml"
    assert yaml.safe_load(optim_config.read_text(encoding="utf-8"))["resolution"] == {
        "mode": "sequential-subproblems",
        "block-length": 10,
    }

    network.set_scenarios({"low": 0.5, "high": 0.5})
    PyPSAStudyConverter(network, Path("tmp") / "test_two", "csv").to_gems_study()
    logger.info("Converted scenario study to test_two")

    # Multi-scenario but no extendable capacity -> non-investment study: sequential-subproblems optim-config.yml.
    # Hybrid Antares study is skipped when the horizon is not a multiple of 168 hours.
    optim_config = Path("tmp") / "test_two" / "systems" / "input" / "optim-config.yml"
    assert yaml.safe_load(optim_config.read_text(encoding="utf-8"))["resolution"] == {
        "mode": "sequential-subproblems",
        "block-length": 10,
    }
    assert not (Path("tmp") / "test_two" / "Simple_Network").is_dir()


@pytest.mark.parametrize(("with_store", "hybrid_written"), [(False, True), (True, False)])
def test_hybrid_study_longer_than_a_week_is_skipped_when_time_steps_are_coupled(
    with_store: bool, hybrid_written: bool, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Antares solves the hybrid study one week at a time: storage could not carry energy between weeks."""
    network = Network(name="Two_Weeks", snapshots=range(336))
    network.add("Bus", "bus", v_nom=1)
    network.add("Load", "load", bus="bus", p_set=100)
    network.add("Generator", "gen", bus="bus", p_nom=200, marginal_cost=50)
    if with_store:
        network.add("Store", "store", bus="bus", e_nom=100, e_cyclic=True)
    network.set_scenarios({"low": 0.5, "high": 0.5})

    with caplog.at_level(logging.WARNING):
        PyPSAStudyConverter(network, tmp_path / "study", "csv").to_gems_study()

    assert (tmp_path / "study" / "Two_Weeks").is_dir() is hybrid_written
    assert ("store couple the time steps" in caplog.text) is not hybrid_written
    assert (tmp_path / "study" / "systems" / "input" / "system.yml").is_file()


def test_converter_single_scenario_investment_study_is_solved_by_antares_modeler() -> None:
    """One scenario: antares-modeler solves capacities and operation in one problem, with any solver."""
    network = Network(name="Simple_Network", snapshots=range(168))
    network.add("Carrier", "carrier", co2_emissions=0)
    network.add("Bus", "bus 1", v_nom=1, carrier="carrier")
    network.add("Load", "static_load", bus="bus 1", p_set=100, q_set=10)
    network.add(
        "Generator",
        "gen1",
        bus="bus 1",
        p_nom_extendable=True,
        p_nom_min=100,
        marginal_cost=50,
        p_nom=100,
        p_max_pu=0.9,
        capital_cost=1000,
    )

    study_dir = Path("tmp") / "test_investment_one_scenario"
    shutil.rmtree(study_dir, ignore_errors=True)
    converter = PyPSAStudyConverter(network, study_dir, "csv")  # default solver: HiGHS
    assert converter.study_type is StudyType.INVESTMENT_SINGLE_SCENARIO
    converter.to_gems_study()

    optim_config = study_dir / "systems" / "input" / "optim-config.yml"
    assert yaml.safe_load(optim_config.read_text(encoding="utf-8")) == {
        "resolution": {"mode": "sequential-subproblems", "block-length": 168},
        "models": [],
    }
    # 168 snapshots: before, a hybrid study and Antares-Xpansion inputs were written too.
    assert [p.name for p in study_dir.iterdir()] == ["systems"]
    assert not (study_dir / "systems" / "user").exists()


def test_converter_multiscenario_investment_study_prepares_xpansion_launcher() -> None:
    network = Network(name="Simple_Network", snapshots=range(10))
    network.add("Carrier", "carrier", co2_emissions=0)
    network.add("Bus", "bus 1", v_nom=1, carrier="carrier")
    network.add("Load", "static_load", bus="bus 1", p_set=100, q_set=10)
    network.add(
        "Generator",
        "gen1",
        bus="bus 1",
        p_nom_extendable=True,
        p_nom_min=100,
        marginal_cost=50,
        p_nom=100,
        p_max_pu=0.9,
        capital_cost=1000,
    )
    network.set_scenarios({"low": 0.5, "high": 0.5})

    study_dir = Path("tmp") / "test_investment_xpansion"
    PyPSAStudyConverter(network, study_dir, "csv", solver_name="coin").to_gems_study()

    # The GEMS study + optim-config.yml drive the Antares-Xpansion launcher
    assert (study_dir / "systems" / "input" / "optim-config.yml").exists()
    settings_ini = study_dir / "systems" / "user" / "expansion" / "settings.ini"
    assert settings_ini.exists()
    settings_text = settings_ini.read_text(encoding="utf-8")
    assert "yearly-weights" in settings_text
    weights_file = study_dir / "systems" / "user" / "expansion" / "weights" / "weights.txt"
    assert weights_file.exists()
    weights = [float(x) for x in weights_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(weights) == 2
    assert sum(weights) == pytest.approx(1.0)


def test_converter_multiscenario_investment_study_rejects_unsupported_solver() -> None:
    network = Network(name="Simple_Network", snapshots=range(10))
    network.add("Carrier", "carrier", co2_emissions=0)
    network.add("Bus", "bus 1", v_nom=1, carrier="carrier")
    network.add("Load", "static_load", bus="bus 1", p_set=100, q_set=10)
    network.add(
        "Generator",
        "gen1",
        bus="bus 1",
        p_nom_extendable=True,
        p_nom_min=100,
        marginal_cost=50,
        p_nom=100,
        p_max_pu=0.9,
        capital_cost=1000,
    )
    network.set_scenarios({"low": 0.5, "high": 0.5})

    with pytest.raises(ValueError, match="coin'.*xpress"):
        PyPSAStudyConverter(network, Path("tmp") / "test_investment_invalid_solver", "csv", solver_name="highs")


def test_write_benders_lp_weights_maps_each_week_to_its_mc_year(tmp_path: Path) -> None:
    lp_dir = tmp_path / "lp"
    lp_dir.mkdir()
    (lp_dir / "structure.txt").write_text(
        "problem-1-1--optim-nb-1\tgenerator_gen1.p_nom\t0\n"
        "problem-1-2--optim-nb-1\tgenerator_gen1.p_nom\t10\n"
        "problem-2-1--optim-nb-1\tgenerator_gen1.p_nom\t0\n"
        "problem-2-2--optim-nb-1\tgenerator_gen1.p_nom\t10\n"
        "master\tgenerator_gen1.p_nom\t0\n",
        encoding="utf-8",
    )
    weights_path = write_benders_lp_weights(lp_dir, [0.2, 0.8])
    assert weights_path.read_text(encoding="utf-8") == (
        "problem-1-1--optim-nb-1 0.2\n"
        "problem-1-2--optim-nb-1 0.2\n"
        "problem-2-1--optim-nb-1 0.8\n"
        "problem-2-2--optim-nb-1 0.8\n"
        "WEIGHT_SUM 1.0\n"
    )
