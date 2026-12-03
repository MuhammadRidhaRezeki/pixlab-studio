"""Algorithm registration entry point for IMAGE PROCESSING LAB."""

from algorithms.fundamentals import register_fundamentals
from algorithms.spatial_filters import register_spatial_filters
from algorithms.geometric import register_geometric
from algorithms.edge_detection import register_edge_detection
from algorithms.morphology import register_morphology
from algorithms.point_processing import register_point_processing
from algorithms.frequency import register_frequency
from algorithms.segmentation import register_segmentation
from algorithms.object_analysis import register_object_analysis

_REGISTERED = False


def register_all_algorithms() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    register_fundamentals()
    register_spatial_filters()
    register_geometric()
    register_edge_detection()
    register_morphology()
    register_point_processing()
    register_frequency()
    register_segmentation()
    register_object_analysis()
    _REGISTERED = True
