"""The card's pass-time law against passes measured on the card (records of 2026-12-10, strengthening campaign)."""

import pytest

from mimarsinan.chip_simulation.odin_hacc.pass_time_law import (
    GENERATED_CHIPS,
    LAWS,
    OP_AER,
    OP_END,
    OP_TAG,
    OP_WAIT,
    PassTimeLawError,
    generated_core_clear_writes,
    generated_core_law,
    law_for,
    pass_cycles,
    stimulus_census,
)

#: Slurm 73017 (1,024 x 64), 73022 (1,024 x 512) and 73042 (512 x 16), the closed loop's generated cores.
#: (chip, input events, output spikes, CLEAR prefix words, time steps, barrier cycles, streams program, measured
#: device cycles): passes the card ran (Slurm 72983 published core odin_1 alone, S = 16; Slurm 73009, S = 8;
#: Slurm 73010, S = 4, predicted before it ran; Slurm 72997 widened core, the 40-core mapping).
MEASURED = [
    ("odin_stock_256x256", 675, 855, 1448, 18, 2_704_446, False, 3_127_514),
    ("odin_stock_256x256", 1646, 58, 128, 18, 2_443_824, False, 3_304_517),
    ("odin_stock_256x256", 364, 71, 152, 10, 1_330_580, False, 1_527_007),
    ("odin_stock_256x256", 803, 29, 128, 6, 836_490, False, 1_259_174),
    ("odin_stock_256x256", 126, 567, 1448, 6, 882_744, True, 7_362_533),
    ("odin_wide_1024x256_mb16", 314, 11, 1290, 19, 152, False, 86_924),
    ("odin_wide_1024x256_mb16", 1352, 22, 1290, 19, 152, False, 367_272),
    ("odin_wide_1024x256_mb16", 356, 12, 1290, 19, 152, True, 558_830),
    ("odin_gen_512x16_mb16", 215, 100, 90, 18, 144, False, 7_613),
    ("odin_gen_512x16_mb16", 288, 17, 90, 19, 152, False, 9_152),
    ("odin_gen_512x16_mb16", 208, 109, 90, 19, 152, True, 21_950),
    ("odin_gen_1024x64_mb16", 271, 347, 330, 18, 144, False, 24_613),
    ("odin_gen_1024x64_mb16", 759, 39, 330, 18, 144, True, 175_363),
    ("odin_gen_1024x64_mb16", 252, 155, 330, 19, 152, False, 21_608),
    ("odin_gen_1024x64_mb16", 347, 147, 330, 19, 152, True, 144_104),
    ("odin_gen_1024x512_mb16", 308, 872, 2570, 18, 144, False, 172_819),
    ("odin_gen_1024x512_mb16", 315, 768, 2570, 18, 144, True, 1_096_771),
    ("odin_gen_1024x512_mb16", 316, 120, 2570, 19, 152, False, 171_024),
    ("odin_gen_1024x512_mb16", 424, 2931, 2570, 19, 152, True, 1_171_422),
    ("odin_wide_1024x256_mb16", 228, 816, 1290, 18, 144, False, 70_131),
]


@pytest.mark.parametrize("chip,e_in,e_out,clear_words,steps,barrier,streams,measured", MEASURED)
def test_the_law_reproduces_measured_passes_to_the_cycle(chip, e_in, e_out, clear_words, steps, barrier, streams,
                                                         measured):
    census = {"aer_spikes": e_in, "aer_trefs": 0, "clear_prefix_words": clear_words, "wait_cycles": barrier,
              "tag_ops": steps}
    assert pass_cycles(chip, census, output_spikes=e_out, streams_program=streams) == measured


def test_a_generated_core_s_constants_follow_from_its_geometry():
    """One set of constants for the four measured geometries: the CLEAR writes every neuron and two gates at 7 cycles
    each, so an idle pass of 19 steps costs 7 n + 112 cycles, and the program writes its memories at the same 7."""
    for (axons, neurons, bits), idle, stream in (((512, 16, 8), 224, 14_462), ((1024, 64, 8), 560, 115_150),
                                                 ((1024, 256, 8), 1_904, 460_558), ((1024, 512, 8), 3_696, 921_102)):
        law = generated_core_law(axons, neurons, bits)
        assert law.cycles(input_events=0, output_spikes=0, clear_writes=generated_core_clear_writes(neurons),
                          barrier_cycles=0, time_steps=19) == idle == 7 * neurons + 112
        assert law.program_stream == stream


def test_the_measured_generated_chips_are_the_fabric_s_own_geometries():
    from mimarsinan.chip_simulation.odin_fpga.chip_configs import chip_config_named

    for name, (axons, neurons, bits) in GENERATED_CHIPS.items():
        spec = chip_config_named(name).core_spec
        assert (spec.max_axons, spec.max_neurons, spec.weight_bits) == (axons, neurons, bits), name
        assert LAWS[name].program_stream == 7 * (spec.synapse_depth + neurons + 2)
        assert LAWS[name] == generated_core_law(axons, neurons, bits)


def test_the_census_counts_each_kind_of_word():
    tref = 0x7F
    clear = [1, 0, 5, 9] * 3
    cycle = [OP_TAG, 1, OP_AER, 0, 4, OP_AER, 0, 4, OP_AER, 0, tref, OP_WAIT, 100]
    tokens = clear + cycle + cycle + [OP_END]
    census = stimulus_census(tokens, clear_prefix_words=len(clear), tref_word=tref)
    assert census == {"clear_prefix_words": 12, "tag_ops": 2, "aer_spikes": 4, "aer_trefs": 2,
                      "wait_ops": 2, "wait_cycles": 200, "end_ops": 1, "words": len(tokens)}


def test_a_word_outside_the_grammar_refuses():
    with pytest.raises(PassTimeLawError):
        stimulus_census([9, 0, 0], clear_prefix_words=0)


def test_an_unmeasured_chip_refuses_instead_of_borrowing_a_law():
    with pytest.raises(PassTimeLawError):
        law_for("odin_gen_1024x128_mb16")


def test_every_law_names_its_source():
    assert all(law.source for law in LAWS.values())
