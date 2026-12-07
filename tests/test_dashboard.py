"""Headless tests of the Streamlit dashboard using Streamlit's AppTest harness."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from hybrid_power.presentation.dashboard import PRESETS, KpiDelta

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


@pytest.fixture
def app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    return at


def test_dashboard_renders_without_errors(app: AppTest) -> None:
    assert not app.exception
    assert app.title[0].value == "Hybrid Power Optimiser"
    labels = [metric.label for metric in app.metric]
    assert "Operating cost" in labels
    assert "Diesel used" in labels
    assert "Cost per kWh" in labels
    banner = next(md.value for md in app.markdown if "hp-banner" in md.value)
    assert "Recommended" in banner
    assert "<code>optimizer</code> selected" in banner
    assert "lower operating cost at full reliability" in banner
    # Equal reliability is reported as a neutral "no change", not a red "+0.0".
    unmet = next(metric for metric in app.metric if metric.label == "Unmet demand")
    assert unmet.delta == "no change"
    cost = next(metric for metric in app.metric if metric.label == "Operating cost")
    assert cost.delta.startswith("-")


def test_changing_inputs_reruns_simulation(app: AppTest) -> None:
    app.slider(key="default:days").set_value(5).run()
    assert not app.exception
    steps = next(metric for metric in app.metric if metric.label == "Time steps")
    assert steps.value == "120"


def test_depleted_battery_start_is_accepted(app: AppTest) -> None:
    app.slider(key="default:win").set_value((0.5, 0.55)).run()
    app.slider(key="default:init").set_value(0.1).run()
    # An initial SoC below min_soc models a depleted battery and is a valid scenario.
    assert not app.exception
    assert not app.error
    assert app.metric


@pytest.mark.parametrize("preset", list(PRESETS))
def test_every_preset_simulates(app: AppTest, preset: str) -> None:
    app.selectbox(key="preset").set_value(preset).run()
    assert not app.exception
    assert not app.error
    days = app.slider(key=f"{PRESETS[preset].key}:days")
    assert days.value == 30


def test_decision_log_filters_combine(app: AppTest) -> None:
    app.button_group(key="log_filters").set_value(["Grid outage", "Unmet demand"]).run()
    assert not app.exception


def test_heatmap_tab_switches_metric(app: AppTest) -> None:
    app.selectbox(key="heat_metric").set_value("Generator output (kWh)").run()
    assert not app.exception


def test_fleet_study_runs_from_form(app: AppTest) -> None:
    next(s for s in app.slider if s.label == "Base stations (largest fleet)").set_value(5)
    next(s for s in app.slider if s.label == "Days simulated per site").set_value(7)
    next(b for b in app.button if b.label == "Run fleet study").click().run()
    assert not app.exception
    labels = [metric.label for metric in app.metric]
    assert "Mean cost saving" in labels
    sites = next(metric for metric in app.metric if metric.label == "Sites simulated")
    assert sites.value == "5"
    banner = [md.value for md in app.markdown if "hp-banner" in md.value][-1]
    assert "across 5 sites" in banner
    assert any(tag in banner for tag in ("Consistent", "Direction holds", "Inconsistent"))


@pytest.mark.parametrize(
    ("change", "decimals", "lower_is_better", "expected"),
    [
        (0.0, 1, True, KpiDelta("no change", "off", "off")),
        (0.04, 1, True, KpiDelta("no change", "off", "off")),
        (-0.4, 0, True, KpiDelta("no change", "off", "off")),
        (-310.2, 0, True, KpiDelta("-310 USD", "inverse", "auto")),
        (2.5, 1, True, KpiDelta("+2.5 USD", "inverse", "auto")),
        (47.0, 0, False, KpiDelta("+47 USD", "normal", "auto")),
    ],
)
def test_kpi_delta_formatting(
    change: float, decimals: int, lower_is_better: bool, expected: KpiDelta
) -> None:
    assert KpiDelta.of(change, "USD", decimals, lower_is_better=lower_is_better) == expected
