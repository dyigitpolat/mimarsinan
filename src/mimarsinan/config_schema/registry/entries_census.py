"""Registry entries: the opt-in censuses of the deployed program: its events (U-S) and its distinct weight cells."""

from __future__ import annotations

from mimarsinan.chip_simulation.window_firing import derived_census_samples
from mimarsinan.config_schema.registry.relevance import Relevance as R
from mimarsinan.config_schema.registry.types import (
    Category,
    ConfigKeySchema as _E,
    FieldType as T,
    frozen_default as _frozen,
)

ENTRIES = (
    _E("event_census_samples", domain="event", group="deployment_target",
       owner="pipelining/pipeline_steps/verification/event_census_step", type=T.INT,
       category=Category.ADVANCED, exposure="user", bounds=(0, None),
       label="Event Census Samples",
       effect="Measures the deployed program's synaptic events on this many validation samples",
       doc="The opt-in event census: the first N validation samples (never the test split) run through the "
           "deployed program on the Hard Core Mapping executor, one sample at a time, and each sample's "
           "synaptic events (per core, the recorded input spikes times the used columns) are counted; the "
           "record seals their mean per inference as the energy fragment's synaptic_events, which prices the "
           "record's spike-dependent energy. 0 runs no census. Absent, a run that integrates then emits (which no "
           "external backend executes) takes SANA-FE's sample count, and every other run takes 0.",
       relevant=R.when("spiking_mode", in_=("lif", "ttfs_cycle_based")),
       provenance="derivation rule", derived_default=derived_census_samples,
       empty_means="the executor of record's census where no external backend executes the point (integrate then "
                   "emit), else none: the record's energy fragment is SANA-FE's or absent, byte for byte"),
    _E("weight_cell_census", group="deployment_target", owner="mapping/crossbar_utilization", type=T.BOOL,
       category=Category.ADVANCED, exposure="user", label="Weight Cell Census",
       effect="Seals how many cells hold the network's weights once",
       doc="true counts the distinct weight cells of the deployed graph (a shared kernel once, whatever the copies the "
           "mapping makes) into the record's crossbar fragment, the weight capacity a chip is compared with. false or "
           "absent seals no such field. A count, nothing decides on it.",
       provenance="consumer frozen default", derived_default=_frozen(False),
       empty_means="no census: the record's bytes are unchanged"),
)
