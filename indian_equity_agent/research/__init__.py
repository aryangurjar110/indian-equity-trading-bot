"""ApexQuant Statistical Research, Event Study, and Experiment Management Package."""

from .statistics import (
    StatisticalResearchEngine,
    betainc,
    student_t_two_tailed_p,
    normal_two_tailed_p,
    chi2_upper_tail_p,
)
from .event_study import EventStudyEngine, EventWindowConfig
from .experiments import ExperimentTracker

__all__ = [
    "StatisticalResearchEngine",
    "EventStudyEngine",
    "EventWindowConfig",
    "ExperimentTracker",
    "betainc",
    "student_t_two_tailed_p",
    "normal_two_tailed_p",
    "chi2_upper_tail_p",
]
