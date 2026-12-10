from __future__ import annotations

from dataclasses import dataclass
from typing import Final

NUM_NODES: Final[int] = 20
NUM_EDGES: Final[int] = 32
NUM_SUBNETS: Final[int] = 4
NUM_CONTROLS: Final[int] = 8

P_SUPPLY_BAR: Final[float] = 7.5
T_SUPPLY_K: Final[float] = 365.0
P_ATM_BAR: Final[float] = 1.0
T_AMB_K: Final[float] = 295.0
T_REF_K: Final[float] = 330.0
BETA_VISC: Final[float] = 1.8
CP_FLUID: Final[float] = 1.2

# Edges: (u, v) for e = 0..31
# 0..5: subnet-0 intra; 6..11: subnet-1 intra; 12..17: subnet-2 intra; 18..23: subnet-3 intra
# 24..31: cross-subnet tie-lines
EDGES: Final[tuple[tuple[int, int], ...]] = (
    # subnet-0 (nodes 0..4)
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 0),
    (0, 2),
    # subnet-1 (nodes 5..9)
    (5, 6),
    (6, 7),
    (7, 8),
    (8, 9),
    (9, 5),
    (5, 7),
    # subnet-2 (nodes 10..14)
    (10, 11),
    (11, 12),
    (12, 13),
    (13, 14),
    (14, 10),
    (10, 12),
    # subnet-3 (nodes 15..19)
    (15, 16),
    (16, 17),
    (17, 18),
    (18, 19),
    (19, 15),
    (15, 17),
    # cross-subnet tie-lines (24..31)
    (1, 5),   # 24: S0 -> S1 (owned by subnet-0, cv_0)
    (3, 10),  # 25: S0 -> S2 (owned by subnet-0)
    (4, 7),   # 26: S0 -> S1 (owned by subnet-1, pump_1)
    (11, 7),  # 27: S2 -> S1 (owned by subnet-1, cv_1)
    (2, 11),  # 28: S0 -> S2 (owned by subnet-2, pump_2)
    (6, 13),  # 29: S1 -> S2 (owned by subnet-2, cv_2)
    (9, 15),  # 30: S1 -> S3 (owned by subnet-3, pump_3)
    (14, 16), # 31: S2 -> S3 (owned by subnet-3, cv_3)
)

SUBNET_NODE_RANGES: Final[tuple[tuple[int, ...], ...]] = (
    (0, 1, 2, 3, 4),
    (5, 6, 7, 8, 9),
    (10, 11, 12, 13, 14),
    (15, 16, 17, 18, 19),
)

SUBNET_EDGE_INDICES: Final[tuple[tuple[int, ...], ...]] = (
    (0, 1, 2, 3, 4, 5, 24, 25),
    (6, 7, 8, 9, 10, 11, 26, 27),
    (12, 13, 14, 15, 16, 17, 28, 29),
    (18, 19, 20, 21, 22, 23, 30, 31),
)

PUMP_EDGE_BY_SUBNET: Final[tuple[int, ...]] = (0, 26, 28, 30)
VALVE_EDGE_BY_SUBNET: Final[tuple[int, ...]] = (2, 8, 14, 20)
CHECK_VALVE_EDGE_BY_SUBNET: Final[tuple[int, ...]] = (24, 27, 29, 31)

DEMAND_NODES: Final[tuple[int, ...]] = (1, 3, 5, 7, 10, 12, 15, 17)
RETURN_OUTLET_NODES: Final[tuple[int, ...]] = (18, 19)
HEATER_NODE_BY_SUBNET: Final[tuple[int, ...]] = (4, 8, 13, 16)

PARAM_KEYS: Final[tuple[str, ...]] = tuple(f"g_{e:02d}" for e in range(NUM_EDGES))
CONTROL_KEYS: Final[tuple[str, ...]] = tuple(
    [f"pump_{s}" for s in range(NUM_SUBNETS)] + [f"valve_{s}" for s in range(NUM_SUBNETS)]
)


@dataclass(frozen=True, slots=True)
class NetworkTopology:
    """Immutable descriptor of the 20-node, 32-edge, 4-subnetwork graph."""

    num_nodes: int = NUM_NODES
    num_edges: int = NUM_EDGES
    num_subnets: int = NUM_SUBNETS
    edges: tuple[tuple[int, int], ...] = EDGES
    subnet_nodes: tuple[tuple[int, ...], ...] = SUBNET_NODE_RANGES
    subnet_edges: tuple[tuple[int, ...], ...] = SUBNET_EDGE_INDICES
    pump_edges: tuple[int, ...] = PUMP_EDGE_BY_SUBNET
    valve_edges: tuple[int, ...] = VALVE_EDGE_BY_SUBNET
    check_valve_edges: tuple[int, ...] = CHECK_VALVE_EDGE_BY_SUBNET


DEFAULT_TOPOLOGY: Final[NetworkTopology] = NetworkTopology()
