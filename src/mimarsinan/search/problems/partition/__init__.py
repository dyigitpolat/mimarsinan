"""Partitioning a program larger than the chip into groups that share a load, on one time model."""

from mimarsinan.search.problems.partition.instance import ChipCores, PartitionError, PlanTimes
from mimarsinan.search.problems.partition.plan import Group, PartitionPlan
from mimarsinan.search.problems.partition.planners import PLANNERS, PartitionProblem

__all__ = ["PLANNERS", "ChipCores", "Group", "PartitionError", "PartitionPlan", "PartitionProblem", "PlanTimes"]
