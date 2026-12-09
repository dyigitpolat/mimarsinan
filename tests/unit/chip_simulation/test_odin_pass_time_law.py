"""The card's pass-time law against passes measured on the card (records of 2026-12-10, strengthening campaign)."""

import pytest

from mimarsinan.chip_simulation.odin_hacc.pass_time_law import (
    LAWS,
    OP_AER,
    OP_END,
    OP_TAG,
    OP_WAIT,
    PassTimeLawError,
    law_for,
    pass_cycles,
    stimulus_census,
)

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
]


@pytest.mark.parametrize("chip,e_in,e_out,clear_words,steps,barrier,streams,measured", MEASURED)
def test_the_law_reproduces_measured_passes_to_the_cycle(chip, e_in, e_out, clear_words, steps, barrier, streams,
                                                         measured):
    census = {"aer_spikes": e_in, "aer_trefs": 0, "clear_writes": clear_words // 4, "wait_cycles": barrier,
              "tag_ops": steps}
    assert pass_cycles(chip, census, output_spikes=e_out, streams_program=streams) == measured


def test_a_window_the_widened_core_was_not_measured_at_refuses():
    census = {"aer_spikes": 1, "aer_trefs": 0, "clear_writes": 0, "wait_cycles": 8, "tag_ops": 10}
    with pytest.raises(PassTimeLawError):
        pass_cycles("odin_wide_1024x256_mb16", census, output_spikes=0)


def test_the_census_counts_each_kind_of_word():
    tref = 0x7F
    clear = [1, 0, 5, 9] * 3
    cycle = [OP_TAG, 1, OP_AER, 0, 4, OP_AER, 0, 4, OP_AER, 0, tref, OP_WAIT, 100]
    tokens = clear + cycle + cycle + [OP_END]
    census = stimulus_census(tokens, clear_prefix_words=len(clear), tref_word=tref)
    assert census == {"clear_prefix_words": 12, "clear_writes": 3, "tag_ops": 2, "aer_spikes": 4, "aer_trefs": 2,
                      "wait_ops": 2, "wait_cycles": 200, "end_ops": 1, "words": len(tokens)}


def test_a_word_outside_the_grammar_refuses():
    with pytest.raises(PassTimeLawError):
        stimulus_census([9, 0, 0], clear_prefix_words=0)


def test_an_unmeasured_chip_refuses_instead_of_borrowing_a_law():
    with pytest.raises(PassTimeLawError):
        law_for("odin_gen_1024x64_mb16")


def test_every_law_names_its_source():
    assert all(law.source for law in LAWS.values())
