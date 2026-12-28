"""Physics rows: arithmetic lanes beside the array, routers, tiles and hops."""

from __future__ import annotations

from typing import Tuple

from mimarsinan.deployment_record.platform_physics.rows.groups import COMPUTE, INTERCONNECT, Row
from mimarsinan.deployment_record.units import AREA, ENERGY, TIME

ROWS: Tuple[Row, ...] = (
    # --- compute: arithmetic lanes beside the array (on-chip capability levels) ---------
    ("area_per_lane", COMPUTE, AREA, "um^2", "lanes_per_tile x tiles",
     "Silicon area of one output arithmetic lane of a tile at the program's capability level."),
    ("e_lane_op", COMPUTE, ENERGY, "pJ", "lane_ops",
     "Energy of one element operation on an arithmetic lane."),
    ("t_lane_op", COMPUTE, TIME, "ns", "lane_ops",
     "Standalone wall of one element operation on one lane; a tile's lanes run in parallel, "
     "so the lane pass takes t_lane_op x lane_ops / (lanes_per_tile x tiles)."),
    # --- interconnect: routers, tiles, hops -------------------------------------------
    ("area_per_router", INTERCONNECT, AREA, "um^2", "tiles",
     "Silicon area of one NoC router."),
    ("area_per_tile_fixed", INTERCONNECT, AREA, "um^2", "tiles",
     "Fixed per-tile area that is neither array, neuron logic nor router."),
    ("e_intra_tile_packet", INTERCONNECT, ENERGY, "pJ", "noc_intra_tile_packets",
     "Energy to deliver one spike packet within a tile."),
    ("e_inter_tile_hop", INTERCONNECT, ENERGY, "pJ", "noc_total_hops",
     "Energy of one packet traversal of one inter-tile link."),
    ("t_hop", INTERCONNECT, TIME, "ns", "noc_total_hops",
     "Wall time of one packet traversal of one inter-tile link."),
    ("e_noc_value_per_byte_hop", INTERCONNECT, ENERGY, "pJ", "noc_value_bytes",
     "Energy to move one byte of a value-domain activation across one inter-tile link: the "
     "value-domain twin of the spike-packet hop, priced on byte-hops rather than packets."),
)
