# ODIN on the FPGA: platform physics profile

The published ODIN core (Frenkel et al., IEEE TBioCAS 2019: 256 rows, 256 neurons, 4-bit synapses) on an AMD Alveo
U55C card, clocked at 100 MHz and run pass by pass by the card's sequencer. The profile `odin` describes the 28 nm
chip. It is unchanged and prices compute time per synaptic operation. This profile states the time of the card.

## The pass-time law

`pass_time_law` names the measured law of the published core. The device cycles of one pass are

- 519 for each input event (a sweep of 512 cycles and 7 for its delivery),
- 12 for each output spike,
- 172 for each write of the CLEAR prefix,
- the cycles of the declared barrier,
- 12 for each time step and 3 for the pass,
- 6,345,252 if the pass streams its program.

The constants were solved on calibration records of 18 time steps. The cost of a time step came from a run at 10 time
steps, and a run at 6 time steps was predicted before it ran. The law gives every one of these passes to the cycle.
`chip_simulation/odin_hacc/pass_time_law.py` holds the law and its record, and
`tests/unit/chip_simulation/test_odin_pass_time_law.py` holds measured passes.

`t_device_cycle` is one cycle of the 100 MHz clock, 10 ns.

The law is exact on the events that a pass receives and emits. An estimate before the run models them from the
declared `activity_factor`, and it takes the export's bound for the barrier.

## What the profile does not state

No energy, no static power and no area. The figures of the 28 nm chip do not hold on the card, so the energy and the
area are refused by name.

## How a run names it

    "platform_constraints": {
        "target": "odin",
        "target_overrides": {"platform_physics_profile": {"value": "odin_fpga", "note": "the core on the FPGA card"}}}

A generated core of another geometry follows another law, which reads the geometry: a run declares it with
`platform_physics.pass_time.pass_time_block("generated", clock_hz, source)` among its override blocks.
