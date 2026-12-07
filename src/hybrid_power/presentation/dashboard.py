"""Interactive Streamlit dashboard.

Run with ``streamlit run streamlit_app.py`` (or ``hybrid-power dashboard``).
The dashboard is a thin presentation layer: it collects inputs, calls
:class:`~hybrid_power.service.SimulationService` and renders the outcome.
Styling lives in :mod:`hybrid_power.presentation.theme`.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from hybrid_power.analytics.comparison import RELIABILITY_TOLERANCE_KWH
from hybrid_power.config import (
    BatteryConfig,
    FleetConfig,
    GeneratorConfig,
    GeneratorMode,
    GridConfig,
    OptimizerConfig,
    ProfileConfig,
    ScenarioConfig,
    SolarConfig,
)
from hybrid_power.data.repository import CsvProfileRepository
from hybrid_power.exceptions import HybridPowerError
from hybrid_power.fleet import FleetStudyOutcome, run_fleet_study
from hybrid_power.fleet.consistency import ConsistencyReport
from hybrid_power.presentation import theme
from hybrid_power.presentation.charts import (
    HEATMAP_METRICS,
    SOURCE_COLOURS,
    STRATEGY_COLOURS,
    ChartFactory,
)
from hybrid_power.service import SimulationOutcome, SimulationService

_DECISION_COLUMNS = [
    "demand_kwh",
    "grid_available",
    "tariff",
    "solar_available_kwh",
    "battery_to_load",
    "generator_on",
    "soc",
    "unmet_kwh",
    "total_cost",
    "reasons",
]

_PLOT_CONFIG: dict[str, Any] = {"displaylogo": False, "displayModeBar": "hover"}


@st.cache_data(show_spinner="Simulating strategies...", max_entries=16)
def _simulate(config_json: str, profile_csv: bytes | None) -> SimulationOutcome:
    """Run every registered strategy (cached on the serialised inputs)."""
    config = ScenarioConfig.from_json(config_json)
    provider = CsvProfileRepository(io.BytesIO(profile_csv)) if profile_csv is not None else None
    return SimulationService().run(config, provider=provider)


@st.cache_data(show_spinner="Simulating the fleet (about 0.1 s per site)...", max_entries=8)
def _simulate_fleet(template_json: str, fleet_json: str) -> FleetStudyOutcome:
    """Run a fleet consistency study (cached on the serialised inputs)."""
    template = ScenarioConfig.from_json(template_json)
    return run_fleet_study(template, FleetConfig.from_json(fleet_json))


def _plot(figure: go.Figure) -> None:
    st.plotly_chart(figure, config=_PLOT_CONFIG)


def _card(key: str) -> DeltaGenerator:
    """A white card surface (see ``theme``: keys starting with ``card`` are styled)."""
    return st.container(key=f"card-{key}")


@dataclass(frozen=True)
class KpiDelta:
    """A KPI's change against the baseline, formatted for ``st.metric``.

    Changes that round to zero at the displayed precision are shown as a
    neutral "no change" without an arrow, instead of a coloured "+0.0".
    """

    text: str
    color: Literal["normal", "inverse", "off"]
    arrow: Literal["auto", "off"]

    @classmethod
    def of(
        cls, change: float, unit: str, decimals: int = 0, *, lower_is_better: bool = True
    ) -> KpiDelta:
        """Format ``change`` (candidate minus baseline) in ``unit``."""
        if round(change, decimals) == 0:
            return cls("no change", "off", "off")
        colour: Literal["normal", "inverse"] = "inverse" if lower_is_better else "normal"
        return cls(f"{change:+,.{decimals}f} {unit}", colour, "auto")


@dataclass(frozen=True)
class Preset:
    """A named starting scenario: overrides applied to the default configuration."""

    key: str
    summary: str
    profile: Mapping[str, Any] = field(default_factory=dict)
    solar: Mapping[str, Any] = field(default_factory=dict)
    battery: Mapping[str, Any] = field(default_factory=dict)

    def apply(self, base: ScenarioConfig) -> ScenarioConfig:
        """``base`` with this preset's overrides."""
        return replace(
            base,
            profile=replace(base.profile, **self.profile),
            solar=replace(base.solar, **self.solar),
            battery=replace(base.battery, **self.battery),
        )


PRESETS: Mapping[str, Preset] = {
    "Reference site": Preset("default", "Grid-tied · 1.2 outages/day · 2.2–4.0 kW"),
    "Rural · weak grid": Preset(
        "rural",
        "2 outages/day of ~5 h · light load · strong sun",
        profile={
            "outages_per_day": 2.0,
            "mean_outage_hours": 5.0,
            "base_load_kw": 1.6,
            "peak_load_kw": 3.0,
            "solar_mean_clearness": 0.78,
        },
    ),
    "Urban · stable grid": Preset(
        "urban",
        "Rare short outages · heavy load · small array",
        profile={
            "outages_per_day": 0.3,
            "mean_outage_hours": 1.5,
            "base_load_kw": 3.2,
            "peak_load_kw": 6.0,
            "solar_mean_clearness": 0.6,
        },
        solar={"rated_kw": 5.0},
    ),
    "High outage": Preset(
        "outage",
        "3 outages/day of ~6 h · battery-critical",
        profile={"outages_per_day": 3.0, "mean_outage_hours": 6.0},
        battery={"capacity_kwh": 45.0},
    ),
    "Cloudy season": Preset(
        "cloudy",
        "Low, erratic irradiance",
        profile={"solar_mean_clearness": 0.4, "solar_variability": 0.6},
    ),
}


@dataclass(frozen=True)
class DashboardInputs:
    """Validated user inputs collected from the sidebar."""

    config: ScenarioConfig
    profile_csv: bytes | None


class SidebarForm:
    """Render the sidebar controls and turn them into a :class:`ScenarioConfig`.

    The essentials (site and equipment size) are always open; tuning
    parameters sit in collapsed "Advanced" groups. Widget keys are scoped to
    the active preset or loaded scenario, so switching either resets them.
    """

    def __init__(self) -> None:
        self._defaults = ScenarioConfig()
        self._key = "default"

    def render(self) -> DashboardInputs:
        """Draw every control and return the validated inputs."""
        sb = st.sidebar
        sb.markdown('<p class="hp-brand">Scenario</p>', unsafe_allow_html=True)
        preset_box = sb.container()
        site_box = sb.expander("Site & demand", expanded=True, icon=":material/cell_tower:")
        equipment_box = sb.expander("Equipment", expanded=True, icon=":material/bolt:")
        sb.markdown('<p class="hp-side-label">Advanced</p>', unsafe_allow_html=True)
        advanced = {
            "profile": sb.expander("Tariffs & solar resource"),
            "battery": sb.expander("Battery limits"),
            "generator": sb.expander("Generator & fuel"),
            "optimizer": sb.expander("Dispatch rules"),
        }
        data_box = sb.expander("Data import", icon=":material/upload_file:")

        # Data import decides the defaults, so it runs first although it is drawn last.
        with data_box:
            loaded = self._load_saved_scenario()
            wants_csv, profile_csv = self._profile_source()
        if wants_csv and profile_csv is None:
            theme.empty_state(
                "Waiting for a profile CSV",
                "Upload it under Data import in the sidebar, or switch back to Synthetic.",
                [
                    (
                        "Columns",
                        "timestamp, demand_kw, solar_factor, grid_available, tariff_per_kwh",
                    ),
                    ("Resolution", "Any fixed step; hourly is typical."),
                    ("Sample", "data/sample_profile_30d.csv in the repository."),
                ],
            )
            st.stop()
        with preset_box:
            self._choose_preset(loaded)

        d = self._defaults
        with site_box:
            profile = self._site_controls(d.profile, synthetic=profile_csv is None)
        with equipment_box:
            pv_kw, capacity, gen_kw, diesel = self._equipment_controls(d)
        with advanced["profile"]:
            profile = self._profile_advanced(profile, synthetic=profile_csv is None)
        with advanced["battery"]:
            battery = self._battery_advanced(replace(d.battery, capacity_kwh=capacity))
        with advanced["generator"]:
            generator = self._generator_advanced(
                replace(d.generator, rated_kw=gen_kw, fuel_price_per_l=diesel)
            )
        with advanced["optimizer"]:
            optimizer = self._optimizer_advanced(d.optimizer)
        config = ScenarioConfig(
            name=d.name,
            currency=d.currency,
            profile=profile,
            solar=SolarConfig(rated_kw=pv_kw, om_cost_per_kwh=d.solar.om_cost_per_kwh),
            grid=GridConfig(
                max_import_kw=d.grid.max_import_kw,
                emission_factor_kg_per_kwh=d.grid.emission_factor_kg_per_kwh,
            ),
            battery=battery,
            generator=generator,
            optimizer=optimizer,
        )
        return DashboardInputs(config=config, profile_csv=profile_csv)

    # ------------------------------------------------------------------ #
    # Sources of defaults
    # ------------------------------------------------------------------ #
    def _k(self, name: str) -> str:
        """Widget key scoped to the active preset or loaded scenario."""
        return f"{self._key}:{name}"

    def _load_saved_scenario(self) -> bool:
        upload = st.file_uploader("Scenario (JSON)", type=["json"])
        if upload is None:
            return False
        raw = upload.getvalue()
        self._defaults = ScenarioConfig.from_json(raw.decode("utf-8"))
        self._key = hashlib.sha1(raw, usedforsecurity=False).hexdigest()[:8]
        return True

    def _choose_preset(self, loaded: bool) -> None:
        if loaded:
            st.caption(":material/description: Using the uploaded scenario file.")
            return
        name = st.selectbox("Preset", list(PRESETS), key="preset")
        preset = PRESETS[str(name)]
        st.caption(preset.summary)
        self._defaults = preset.apply(self._defaults)
        self._key = preset.key

    def _profile_source(self) -> tuple[bool, bytes | None]:
        """Whether a CSV profile was chosen, and its bytes once uploaded."""
        choice = st.radio(
            "Operating profile",
            ["Synthetic", "Upload CSV"],
            horizontal=True,
            help="CSV columns: timestamp, demand_kw, solar_factor, grid_available, tariff_per_kwh",
        )
        if choice != "Upload CSV":
            return False, None
        upload = st.file_uploader("Profile (CSV)", type=["csv"])
        return True, None if upload is None else upload.getvalue()

    # ------------------------------------------------------------------ #
    # Essentials
    # ------------------------------------------------------------------ #
    def _site_controls(self, d: ProfileConfig, *, synthetic: bool) -> ProfileConfig:
        if not synthetic:
            st.caption("Demand, solar and grid come from the uploaded CSV.")
            return d
        days = st.slider("Simulation days", 1, 90, d.days, key=self._k("days"))
        base, peak = st.slider(
            "Site load (kW)",
            0.5,
            12.0,
            (d.base_load_kw, d.peak_load_kw),
            step=0.1,
            key=self._k("load"),
            help="Night-time base to evening peak.",
        )
        outages = st.slider(
            "Grid outages per day", 0.0, 6.0, d.outages_per_day, 0.1, key=self._k("outages")
        )
        duration = st.slider(
            "Mean outage duration (h)", 1.0, 12.0, d.mean_outage_hours, 0.5, key=self._k("dur")
        )
        clearness = st.slider(
            "Mean sky clearness",
            0.1,
            1.0,
            d.solar_mean_clearness,
            0.05,
            key=self._k("clear"),
            help="1.0 = clear sky every day.",
        )
        return replace(
            d,
            days=days,
            base_load_kw=base,
            peak_load_kw=peak,
            outages_per_day=outages,
            mean_outage_hours=duration,
            solar_mean_clearness=clearness,
        )

    def _equipment_controls(self, d: ScenarioConfig) -> tuple[float, float, float, float]:
        pv = st.slider("PV array (kWp)", 0.0, 30.0, d.solar.rated_kw, 0.5, key=self._k("pv"))
        capacity = st.slider(
            "Battery capacity (kWh)", 5.0, 120.0, d.battery.capacity_kwh, 1.0, key=self._k("cap")
        )
        gen = st.slider(
            "Generator rating (kW)", 2.0, 40.0, d.generator.rated_kw, 0.5, key=self._k("gen")
        )
        price = st.number_input(
            f"Diesel price ({d.currency}/L)",
            0.0,
            5.0,
            d.generator.fuel_price_per_l,
            0.05,
            key=self._k("price"),
        )
        return pv, capacity, gen, float(price)

    # ------------------------------------------------------------------ #
    # Advanced
    # ------------------------------------------------------------------ #
    def _profile_advanced(self, d: ProfileConfig, *, synthetic: bool) -> ProfileConfig:
        if not synthetic:
            st.caption("Set by the uploaded CSV.")
            return d
        left, right = st.columns(2)
        offpeak = left.number_input(
            "Off-peak /kWh", 0.0, 2.0, d.offpeak_tariff, 0.01, key=self._k("off")
        )
        peak_price = right.number_input(
            "Peak /kWh", 0.0, 2.0, d.peak_tariff, 0.01, key=self._k("peak")
        )
        peak_start, peak_end = st.slider(
            "Peak tariff hours", 0, 24, (d.peak_start_hour, d.peak_end_hour), key=self._k("peakh")
        )
        variability = st.slider(
            "Day-to-day cloud variability",
            0.0,
            0.9,
            d.solar_variability,
            0.05,
            key=self._k("var"),
        )
        seed = st.number_input(
            "Random seed",
            0,
            1_000_000,
            d.seed,
            key=self._k("seed"),
            help="Same seed, same weather and outage pattern.",
        )
        return replace(
            d,
            peak_tariff=float(peak_price),
            offpeak_tariff=float(offpeak),
            peak_start_hour=min(peak_start, 23),
            peak_end_hour=peak_end,
            solar_variability=variability,
            seed=int(seed),
        )

    def _battery_advanced(self, d: BatteryConfig) -> BatteryConfig:
        min_soc, max_soc = st.slider(
            "Allowed SoC window", 0.0, 1.0, (d.min_soc, d.max_soc), 0.05, key=self._k("win")
        )
        initial = st.slider("Initial SoC", 0.0, 1.0, d.initial_soc, 0.05, key=self._k("init"))
        power = st.slider(
            "Max charge/discharge (kW)", 1.0, 40.0, d.max_charge_kw, 0.5, key=self._k("bpow")
        )
        return replace(
            d,
            initial_soc=min(initial, max_soc),
            min_soc=min_soc,
            max_soc=max_soc,
            max_charge_kw=power,
            max_discharge_kw=power,
        )

    def _generator_advanced(self, d: GeneratorConfig) -> GeneratorConfig:
        tank = st.slider(
            "Tank capacity (L)", 20.0, 1000.0, d.tank_capacity_l, 10.0, key=self._k("tank")
        )
        fuel = st.slider(
            "Initial fuel (L)", 0.0, tank, min(d.initial_fuel_l, tank), 5.0, key=self._k("fuel")
        )
        default_days = (d.refuel_interval_hours or 0) // 24
        refuel_days = st.number_input(
            "Refuel interval (days, 0 = never)", 0, 60, default_days, key=self._k("refuel")
        )
        return replace(
            d,
            tank_capacity_l=tank,
            initial_fuel_l=fuel,
            refuel_interval_hours=int(refuel_days) * 24 if refuel_days else None,
        )

    def _optimizer_advanced(self, d: OptimizerConfig) -> OptimizerConfig:
        modes = list(GeneratorMode)
        mode = st.selectbox(
            "Generator control",
            modes,
            index=modes.index(d.generator_mode),
            format_func=lambda m: m.value.replace("_", " ").title(),
            key=self._k("mode"),
            help="Load following runs at demand; cycle charging also charges the battery.",
        )
        reserve = st.slider(
            "Outage reserve SoC",
            0.0,
            1.0,
            d.reserve_soc,
            0.05,
            key=self._k("reserve"),
            help="Charge held back for grid outages; not used for tariff arbitrage.",
        )
        target = st.slider(
            "Off-peak charge target SoC",
            0.0,
            1.0,
            d.grid_charge_target_soc,
            0.05,
            key=self._k("target"),
        )
        left, right = st.columns(2)
        peak_threshold = left.number_input(
            "Discharge ≥ /kWh",
            0.0,
            2.0,
            d.peak_tariff_threshold,
            0.01,
            key=self._k("pt"),
            help="Use the battery when the tariff is at or above this.",
        )
        charge_threshold = right.number_input(
            "Grid-charge ≤ /kWh",
            0.0,
            2.0,
            d.grid_charge_tariff_threshold,
            0.01,
            key=self._k("ct"),
            help="Charge from the grid when the tariff is at or below this.",
        )
        return replace(
            d,
            reserve_soc=reserve,
            peak_tariff_threshold=float(peak_threshold),
            grid_charge_tariff_threshold=float(charge_threshold),
            grid_charge_target_soc=target,
            generator_mode=mode,
        )


class ResultsView:
    """Render KPIs, charts, the decision log and exports for an outcome."""

    def __init__(self, outcome: SimulationOutcome, candidate: str = "optimizer") -> None:
        self._outcome = outcome
        self._report = outcome.report
        self._candidate = (
            candidate if candidate in outcome.results else outcome.report.best().strategy_name
        )
        self._currency = outcome.config.currency
        self._charts = ChartFactory(currency=self._currency, titles=False)

    def render(self) -> None:
        """Draw the full results page."""
        self._render_scenario_chips()
        self._render_recommendation()
        self._render_kpis()
        tabs = st.tabs(
            [
                ":material/compare_arrows: Comparison",
                ":material/show_chart: Power flow",
                ":material/grid_on: Heatmaps",
                ":material/list_alt: Decision log",
                ":material/hub: Fleet study",
                ":material/timeline: Input profile",
                ":material/download: Export",
            ]
        )
        with tabs[0]:
            self._render_comparison()
        with tabs[1]:
            self._render_power_flow()
        with tabs[2]:
            self._render_heatmaps()
        with tabs[3]:
            self._render_decision_log()
        with tabs[4]:
            FleetStudyView(self._outcome.config, self._charts).render()
        with tabs[5]:
            self._render_profile()
        with tabs[6]:
            self._render_exports()

    # ------------------------------------------------------------------ #
    # Header area
    # ------------------------------------------------------------------ #
    def _render_scenario_chips(self) -> None:
        config, profile = self._outcome.config, self._outcome.profile
        hours = len(profile) * profile.step_hours
        load = profile.load.values
        theme.chips(
            [
                (f"{hours / 24:,.0f} days <em>· {len(profile):,} steps</em>", None),
                (f"Load {load.min():.1f}–{load.max():.1f} kW", SOURCE_COLOURS["demand"]),
                (f"Grid {profile.grid_availability_ratio:.1%} available", SOURCE_COLOURS["grid"]),
                (f"PV {config.solar.rated_kw:g} kWp", SOURCE_COLOURS["solar"]),
                (f"Battery {config.battery.capacity_kwh:g} kWh", SOURCE_COLOURS["battery"]),
                (f"Genset {config.generator.rated_kw:g} kW", SOURCE_COLOURS["generator"]),
                (f"Diesel {config.generator.fuel_price_per_l:.2f} {self._currency}/L", None),
            ]
        )

    def _render_recommendation(self) -> None:
        best = self._report.best()
        name, base = best.strategy_name, self._report.baseline_name
        comparison = self._report.comparison(name)
        if name == base:
            theme.banner(
                "Baseline holds",
                f"<code>{base}</code> remains the best option — no strategy is as reliable "
                "and cheaper.",
                "Ranked by unmet demand, then operating cost.",
                tone="neutral",
            )
            return
        unmet_change = comparison.unmet_energy_change_kwh
        if best.unmet_energy_kwh <= RELIABILITY_TOLERANCE_KWH:
            reliability = "full reliability"
        elif unmet_change < -RELIABILITY_TOLERANCE_KWH:
            reliability = f"{-unmet_change:,.1f} kWh less unmet demand"
        else:
            reliability = "equal reliability"
        pct = comparison.cost_savings_pct
        if pct is None:
            cost = "the same operating cost"
        elif pct >= 0:
            cost = f"{pct:.0f}% lower operating cost"
        else:
            cost = f"{-pct:.0f}% higher operating cost"
        days = len(self._outcome.profile) * self._outcome.profile.step_hours / 24
        theme.banner(
            "Recommended",
            f"<code>{name}</code> selected — {cost} at {reliability}.",
            f"Saves {comparison.cost_savings:,.0f} {self._currency}, "
            f"{comparison.fuel_savings_l:,.0f} L diesel and "
            f"{comparison.emissions_reduction_kg:,.0f} kg CO₂ over {days:,.0f} days vs "
            f"<code>{base}</code>. Ranked by unmet demand, then cost.",
        )

    def _render_kpis(self) -> None:
        comparison = self._report.comparison(self._candidate)
        c, b = comparison.candidate, comparison.baseline
        cur = self._currency
        st.markdown(
            '<div class="hp-legend">'
            f"<span>KPIs for <b>{self._candidate}</b> · change vs <b>{b.strategy_name}</b></span>"
            '<span><span class="hp-up">▼▲</span> better</span>'
            '<span><span class="hp-down">▼▲</span> worse</span></div>',
            unsafe_allow_html=True,
        )
        groups = (
            (
                "cost",
                "Cost",
                (
                    (
                        "Operating cost",
                        f"{c.total_cost:,.0f} {cur}",
                        KpiDelta.of(-comparison.cost_savings, cur),
                        "Grid energy + diesel and maintenance + battery wear.",
                    ),
                    (
                        "Cost per kWh",
                        f"{c.cost_per_kwh_served:.3f}",
                        KpiDelta.of(c.cost_per_kwh_served - b.cost_per_kwh_served, cur, 3),
                        f"{cur} per kWh of demand actually served.",
                    ),
                ),
            ),
            (
                "fuel",
                "Fuel & emissions",
                (
                    (
                        "Diesel used",
                        f"{c.fuel_used_l:,.0f} L",
                        KpiDelta.of(-comparison.fuel_savings_l, "L"),
                        None,
                    ),
                    (
                        "CO2 emitted",
                        f"{c.emissions_kg:,.0f} kg",
                        KpiDelta.of(-comparison.emissions_reduction_kg, "kg"),
                        "Diesel combustion plus grid emission factor.",
                    ),
                    (
                        "Generator hours",
                        f"{c.generator_hours:,.0f} h",
                        KpiDelta.of(-comparison.generator_hours_reduction, "h"),
                        None,
                    ),
                ),
            ),
            (
                "reliability",
                "Reliability & renewables",
                (
                    (
                        "Unmet demand",
                        f"{c.unmet_energy_kwh:,.1f} kWh",
                        KpiDelta.of(comparison.unmet_energy_change_kwh, "kWh", decimals=1),
                        f"LPSP {c.loss_of_power_supply_probability:.2%} of demand not served.",
                    ),
                    (
                        "Renewable share",
                        f"{c.renewable_fraction:.0%}",
                        KpiDelta.of(
                            (c.renewable_fraction - b.renewable_fraction) * 100,
                            "pp",
                            lower_is_better=False,
                        ),
                        "Solar share of energy generated.",
                    ),
                ),
            ),
        )
        for column, (key, title, metrics) in zip(
            st.columns([2.1, 3, 2.1], gap="small"), groups, strict=True
        ):
            with column, _card(f"kpi-{key}"):
                theme.group_label(title)
                for cell, (label, value, delta, help_text) in zip(
                    st.columns(len(metrics), gap="small"), metrics, strict=True
                ):
                    cell.metric(
                        label,
                        value,
                        delta.text,
                        delta_color=delta.color,
                        delta_arrow=delta.arrow,
                        help=help_text,
                    )

    # ------------------------------------------------------------------ #
    # Tabs
    # ------------------------------------------------------------------ #
    def _render_comparison(self) -> None:
        metrics = list(self._report.metrics.values())
        ranking = [m.strategy_name for m in self._report.ranking()]
        for cell, result in zip(
            st.columns(len(self._outcome.results)), self._outcome.results.values(), strict=True
        ):
            m = self._report.metrics[result.strategy_name]
            colour = STRATEGY_COLOURS.get(result.strategy_name, theme.MUTED)
            with cell, _card(f"strategy-{result.strategy_name}"):
                rank = ranking.index(result.strategy_name) + 1
                theme.chips(
                    [
                        (f"<b>{result.strategy_name}</b>", colour),
                        (f"#{rank}", None),
                        (f"{m.total_cost:,.0f} {self._currency}", None),
                        (f"{m.fuel_used_l:,.0f} L", None),
                    ]
                )
                theme.caption(result.strategy_description)
        left, right = st.columns(2)
        with left, _card("cost-breakdown"):
            theme.section("Operating cost breakdown", self._currency)
            _plot(self._charts.cost_breakdown(metrics))
        with right, _card("energy-mix"):
            theme.section("Energy mix", "kWh supplied by source")
            _plot(self._charts.energy_mix(metrics))
        with _card("cumulative"):
            theme.section("Cumulative operating cost", "where the strategies diverge")
            _plot(self._charts.cumulative_cost(self._outcome.results))
        left, right = st.columns([3, 2])
        with left, _card("impact"):
            theme.section("Fuel, run-hours and emissions")
            _plot(self._charts.environmental_impact(metrics))
        with right, _card("kpi-table"):
            theme.section("All KPIs")
            table = self._charts.metrics_table(metrics)
            st.dataframe(table.style.format("{:,.2f}"), height=388)

    def _strategy_picker(self, key: str) -> str:
        names = list(self._outcome.results)
        choice = st.segmented_control(
            "Strategy", names, default=self._candidate, key=key, selection_mode="single"
        )
        return str(choice) if choice in names else self._candidate

    def _day_window(self, key: str) -> tuple[pd.Timestamp, pd.Timestamp]:
        stamps = self._outcome.profile.timestamps
        days = max(1, len(stamps) // 24)
        first, last = st.slider("Days", 1, days, (1, min(days, 7)), key=key) if days > 1 else (1, 1)
        start = stamps[0] + pd.Timedelta(days=first - 1)
        end = stamps[0] + pd.Timedelta(days=last)
        return start, end

    def _render_power_flow(self) -> None:
        with _card("flow"):
            controls = st.columns([2, 3], gap="large", vertical_alignment="bottom")
            with controls[0]:
                name = self._strategy_picker("flow_strategy")
            with controls[1]:
                start, end = self._day_window("flow_days")
            result = self._outcome.results[name]
            try:
                windowed = result.between(start.to_pydatetime(), end.to_pydatetime())
            except HybridPowerError:
                st.warning("No data in the selected window.")
                return
            theme.section(
                "How the load was served",
                f"{name} · {start:%d %b} – {end - pd.Timedelta(hours=1):%d %b} · kWh per step",
            )
            _plot(self._charts.power_flow(windowed))
        left, right = st.columns(2)
        with left, _card("soc"):
            theme.section("Battery state of charge", "all strategies, full period")
            _plot(self._charts.battery_soc(self._outcome.results))
        with right, _card("daily"):
            theme.section("Daily energy by source", f"{name}, full period")
            _plot(self._charts.daily_energy(result))

    def _render_heatmaps(self) -> None:
        with _card("heat-controls"):
            col1, col2 = st.columns([2, 2], gap="large", vertical_alignment="bottom")
            with col1:
                name = self._strategy_picker("heat_strategy")
            metric = str(
                col2.selectbox("Metric", list(HEATMAP_METRICS), index=1, key="heat_metric")
            )
        result = self._outcome.results[name]
        base_name = self._report.baseline_name
        left, right = st.columns(2)
        with left, _card("calendar"):
            theme.section(f"Daily {metric.lower()}", name)
            _plot(self._charts.calendar_heatmap(result, metric))
        with right, _card("savings"):
            if name != base_name:
                theme.section(
                    "Daily cost saved", f"{name} vs {base_name} · green = cheaper, red = dearer"
                )
                _plot(self._charts.savings_calendar(self._outcome.results[base_name], result))
            else:
                theme.section("Daily cost saved")
                theme.empty_state(
                    "Baseline selected",
                    "Pick another strategy to see its day-by-day saving against the baseline.",
                    [],
                )
        with _card("hourly"):
            theme.section(f"Hourly {metric.lower()}", f"{name} · day × hour of day")
            _plot(self._charts.hourly_heatmap(result, metric))

    def _render_decision_log(self) -> None:
        with _card("log"):
            controls = st.columns([2, 3], gap="large", vertical_alignment="bottom")
            with controls[0]:
                name = self._strategy_picker("log_strategy")
            filters = controls[1].pills(
                "Show only hours with",
                ["Grid outage", "Unmet demand", "Generator running"],
                selection_mode="multi",
                key="log_filters",
            )
            full = self._outcome.results[name].frame
            frame = full
            if "Grid outage" in filters:
                frame = frame[~frame["grid_available"]]
            if "Unmet demand" in filters:
                frame = frame[frame["unmet_kwh"] > 0]
            if "Generator running" in filters:
                frame = frame[frame["generator_on"]]
            step = self._outcome.profile.step_hours
            theme.chips(
                [
                    (f"<b>{len(frame):,}</b> of {len(full):,} steps", None),
                    (
                        f"{(~frame['grid_available']).sum() * step:,.0f} outage h",
                        SOURCE_COLOURS["grid"],
                    ),
                    (
                        f"{frame['generator_on'].sum() * step:,.0f} generator h",
                        SOURCE_COLOURS["generator"],
                    ),
                    (
                        f"{(frame['unmet_kwh'] > 0).sum() * step:,.0f} unmet-demand h",
                        SOURCE_COLOURS["unmet"],
                    ),
                    (f"{frame['total_cost'].sum():,.2f} {self._currency}", None),
                ]
            )
            theme.caption("Energy in kWh per step. Hover a reasoning cell to read it in full.")
            num = st.column_config.NumberColumn
            view = frame[_DECISION_COLUMNS].copy()
            view["soc"] = view["soc"] * 100
            st.dataframe(
                view,
                height=520,
                column_config={
                    "timestamp": st.column_config.DatetimeColumn(
                        "Time", format="ddd DD MMM HH:mm", pinned=True, width=120
                    ),
                    "demand_kwh": num("Demand", format="%.2f", width=64),
                    "grid_available": st.column_config.CheckboxColumn("Grid", width=44),
                    "tariff": num("Tariff", format="%.3f", width=56),
                    "solar_available_kwh": num("Solar", format="%.2f", width=56),
                    "battery_to_load": num("Batt→load", format="%.2f", width=72),
                    "generator_on": st.column_config.CheckboxColumn("Gen", width=40),
                    "soc": st.column_config.ProgressColumn(
                        "SoC", min_value=0, max_value=100, format="%.0f%%", width=80
                    ),
                    "unmet_kwh": num("Unmet", format="%.2f", width=56),
                    "total_cost": num(f"Cost {self._currency}", format="%.3f", width=72),
                    "reasons": st.column_config.TextColumn(
                        "Dispatch reasoning", width=560, help="Why each source was chosen."
                    ),
                },
            )

    def _render_profile(self) -> None:
        profile = self._outcome.profile
        demand = profile.load.total_energy_kwh(profile.step_hours)
        days = len(profile) * profile.step_hours / 24
        with _card("profile-kpis"):
            cols = st.columns(6)
            cols[0].metric("Time steps", f"{len(profile):,}", help=f"{profile.step_hours:g} h each")
            cols[1].metric("Energy demand", f"{demand:,.0f} kWh")
            cols[2].metric("Mean daily demand", f"{demand / days:,.1f} kWh")
            cols[3].metric("Peak load", f"{profile.load.peak_kw:,.2f} kW")
            cols[4].metric("Grid availability", f"{profile.grid_availability_ratio:.1%}")
            cols[5].metric("Outage hours", f"{profile.outage_hours:,.0f} h")
        with _card("profile"):
            theme.section(
                "Operating profile",
                f"demand vs PV potential ({self._outcome.config.solar.rated_kw:g} kWp), "
                "grid status, tariff",
            )
            _plot(self._charts.profile_overview(profile, self._outcome.config.solar.rated_kw))

    def _render_exports(self) -> None:
        profile_frame = self._outcome.profile.to_frame()
        scenario = self._outcome.config.to_json()
        profile_csv = profile_frame.to_csv(index=False)
        kpis = self._report.to_frame()
        kpi_csv = kpis.to_csv()
        cols = st.columns(3)
        with cols[0], _card("export-inputs"):
            theme.section("Scenario & profile", "inputs")
            theme.file_header(
                "scenario.json",
                theme.human_size(len(scenario.encode())),
                "Every parameter of this run. Reload it under Data import to reproduce it.",
            )
            _download("Scenario (JSON)", scenario, "scenario.json", "application/json")
            theme.file_header(
                "profile.csv",
                f"{len(profile_frame):,} rows · {theme.human_size(len(profile_csv.encode()))}",
                "Demand, solar factor, grid availability and tariff for every step.",
            )
            _download("Operating profile (CSV)", profile_csv, "profile.csv", "text/csv")
        with cols[1], _card("export-kpis"):
            theme.section("KPI summary", "one row per strategy")
            theme.file_header(
                "metrics.csv",
                f"{len(kpis)} rows · {len(kpis.columns)} columns",
                "Cost split, energy by source, diesel, CO₂, generator hours and starts, "
                "unmet energy, LPSP and SoC statistics.",
            )
            _download("KPI summary (CSV)", kpi_csv, "metrics.csv", "text/csv")
        with cols[2], _card("export-results"):
            theme.section("Hourly results", "one file per strategy")
            theme.caption("Energy flows, SoC, fuel, costs and dispatch reasoning for every step.")
            for name, result in self._outcome.results.items():
                csv = result.frame.to_csv()
                theme.file_header(
                    f"results_{name}.csv",
                    f"{len(result.frame):,} rows · {theme.human_size(len(csv.encode()))}",
                    "",
                )
                _download(
                    f"Hourly results - {name} (CSV)",
                    csv,
                    f"results_{name}.csv",
                    "text/csv",
                    key=f"dl_{name}",
                )


def _download(label: str, data: str, file_name: str, mime: str, key: str | None = None) -> None:
    st.download_button(
        label,
        data,
        file_name=file_name,
        mime=mime,
        key=key,
        icon=":material/download:",
        width="stretch",
        on_click="ignore",
    )


class FleetStudyView:
    """Inputs and results of the few-versus-many base stations study."""

    def __init__(self, template: ScenarioConfig, charts: ChartFactory) -> None:
        self._template = template
        self._charts = charts

    def render(self) -> None:
        """Draw the study form and, once run, its results."""
        with _card("fleet-config"):
            theme.section(
                "Fleet configuration",
                "sidebar equipment on every site · per-site demand, grid and sky drawn from "
                "the ranges below",
            )
            with st.form("fleet_form", border=False):
                fleet_col, ranges_col = st.columns([1, 2], gap="large")
                with fleet_col:
                    theme.group_label("Fleet")
                    sites = st.slider("Base stations (largest fleet)", 5, 100, 50, 5)
                    days = st.slider(
                        "Days simulated per site", 7, 60, min(30, self._template.profile.days)
                    )
                    seed = st.number_input("Fleet seed", 0, 1_000_000, 2026)
                with ranges_col:
                    theme.group_label("Site variation (min – max)")
                    col4, col5 = st.columns(2)
                    load = col4.slider("Load scale", 0.3, 2.5, (0.7, 1.4), 0.05)
                    clearness = col5.slider("Sky clearness", 0.1, 1.0, (0.5, 0.85), 0.05)
                    outages = col4.slider("Outages per day", 0.0, 8.0, (0.2, 3.0), 0.1)
                    duration = col5.slider("Mean outage hours", 1.0, 24.0, (1.0, 6.0), 0.5)
                submitted = st.form_submit_button(
                    "Run fleet study", type="primary", icon=":material/play_arrow:"
                )
        if submitted:
            fleet = FleetConfig.with_sites(
                sites,
                load_scale=list(load),
                solar_mean_clearness=list(clearness),
                outages_per_day=list(outages),
                mean_outage_hours=list(duration),
                seed=int(seed),
            )
            template = replace(self._template, profile=replace(self._template.profile, days=days))
            st.session_state["fleet_request"] = (template.to_json(), fleet.to_json())
        request = st.session_state.get("fleet_request")
        if request is None:
            theme.empty_state(
                "Does one site's result hold across a fleet?",
                "A saving measured on a single site can be luck. The study re-runs every "
                "strategy on many simulated sites and checks the answer is stable.",
                [
                    (
                        "Generate sites",
                        "Each site draws its own load, outage pattern and sky from the ranges.",
                    ),
                    (
                        "Nest fleets",
                        "Smaller fleets are the first sites of the largest, so sizes compare "
                        "directly.",
                    ),
                    (
                        "Check consistency",
                        "Mean saving, 95% CI and win rate per fleet size, plus a "
                        "direction/magnitude verdict.",
                    ),
                ],
            )
            return
        self._render_results(_simulate_fleet(*request))

    @staticmethod
    def _verdict(report: ConsistencyReport) -> tuple[str, str, str, theme.Tone]:
        """Tag, headline, detail and tone summarising the study."""
        ref = report.reference
        ci = ref.savings_pct
        interval = (
            f" (95% CI {ci.ci_low:.1f}–{ci.ci_high:.1f}%)"
            if ci.ci_low is not None and ci.ci_high is not None
            else ""
        )
        headline = (
            f"<code>{report.candidate}</code> saves {ci.mean:.1f}%{interval} vs "
            f"<code>{report.baseline}</code> across {ref.size} sites, winning at "
            f"{ref.win_rate:.0%}."
        )
        if report.direction_consistent:
            direction = f"Every fleet size recommends {ref.recommended_strategy}."
        else:
            choices = ", ".join(f"{s.size}: {s.recommended_strategy}" for s in report.summaries)
            direction = f"Recommendation changes with fleet size ({choices})."
        if report.magnitude_consistent:
            magnitude = "Every fleet mean lies inside the reference interval."
        else:
            reliable = report.smallest_reliable_size
            magnitude = "Small fleets misstate the size of the saving" + (
                f"; stable from {reliable} sites." if reliable else "."
            )
        tone: theme.Tone
        if report.direction_consistent and report.magnitude_consistent:
            tag, tone = "Consistent", "good"
        elif report.direction_consistent:
            tag, tone = "Direction holds", "warn"
        else:
            tag, tone = "Inconsistent", "bad"
        return tag, headline, f"{direction} {magnitude}", tone

    def _render_results(self, study: FleetStudyOutcome) -> None:
        report, fleet = study.report, study.fleet
        ref = report.reference
        tag, headline, detail, tone = self._verdict(report)
        theme.banner(tag, headline, detail, tone=tone)
        with _card("fleet-kpis"):
            cols = st.columns(5)
            cols[0].metric("Sites simulated", f"{len(fleet)}")
            cols[1].metric("Mean cost saving", f"{ref.savings_pct.mean:.1f}%")
            half = ref.savings_pct.ci_half_width
            cols[2].metric("95% CI half-width", f"±{half:.1f} pp" if half is not None else "n/a")
            cols[3].metric("Optimiser win rate", f"{ref.win_rate:.0%}")
            cols[4].metric("Diesel saved / site", f"{ref.fuel_savings_l.mean:,.0f} L")
        with _card("fleet-convergence"):
            theme.section(
                "Saving by fleet size",
                "mean ± 95% CI · shaded band = largest fleet's interval · amber = outside it",
            )
            _plot(self._charts.fleet_convergence(report))
        left, right = st.columns(2)
        with left, _card("fleet-distribution"):
            theme.section("Per-site saving", f"{len(fleet)} sites, vs {fleet.baseline}")
            _plot(self._charts.fleet_distribution(fleet))
        with right, _card("fleet-drivers"):
            theme.section("What drives the saving", "marker size = average load")
            _plot(self._charts.fleet_drivers(fleet, report.candidate))
        with _card("fleet-table"):
            theme.section("Summary by fleet size")
            pct = st.column_config.NumberColumn
            # A one-site fleet has no confidence interval: show a dash, not "None".
            table = report.to_frame().style.format(
                "{:.1f}", subset=["ci_low_pct", "ci_high_pct"], na_rep="–"
            )
            st.dataframe(
                table,
                column_config={
                    "_index": st.column_config.NumberColumn("Sites", pinned=True),
                    "mean_saving_pct": pct("Mean saving %", format="%.1f"),
                    "std_saving_pct": pct("Std dev pp", format="%.1f"),
                    "ci_low_pct": pct("CI low %", format="%.1f"),
                    "ci_high_pct": pct("CI high %", format="%.1f"),
                    "min_saving_pct": pct("Min %", format="%.1f"),
                    "max_saving_pct": pct("Max %", format="%.1f"),
                    "mean_fuel_saved_l": pct("Diesel saved L", format="%.1f"),
                    "win_rate": st.column_config.ProgressColumn(
                        "Win rate", min_value=0, max_value=1, format="percent"
                    ),
                    "recommended": st.column_config.TextColumn("Recommended"),
                    "agrees_with_reference": st.column_config.CheckboxColumn("Within ref. CI"),
                },
            )
            _download(
                "Per-site results (CSV)",
                fleet.to_frame().to_csv(index=False),
                "fleet_sites.csv",
                "text/csv",
            )


class DashboardApp:
    """Top-level Streamlit application."""

    TITLE = "Hybrid Power Optimiser"
    SUBTITLE = (
        "Dispatch decision support for hybrid telecom sites — solar PV, grid, battery and diesel."
    )

    def __init__(self, form: SidebarForm | None = None) -> None:
        self._form = form or SidebarForm()

    def run(self) -> None:
        """Render the page."""
        st.set_page_config(
            page_title=self.TITLE,
            page_icon=":material/electric_bolt:",
            layout="wide",
            initial_sidebar_state="expanded",
        )
        theme.inject()
        st.title(self.TITLE, anchor=False)
        st.markdown(f'<p class="hp-subtitle">{self.SUBTITLE}</p>', unsafe_allow_html=True)
        try:
            inputs = self._form.render()
            outcome = _simulate(inputs.config.to_json(), inputs.profile_csv)
        except HybridPowerError as exc:
            st.error(f"Invalid input: {exc}", icon=":material/error:")
            st.stop()
        ResultsView(outcome).render()


def main() -> None:
    """Entry point used by ``streamlit_app.py``."""
    DashboardApp().run()
