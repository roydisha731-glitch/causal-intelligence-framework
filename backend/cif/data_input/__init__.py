"""Stage 1: Multi-Source Data Input module."""

from cif.data_input.interface import DataInputInterface
from cif.data_input.placeholder import PlaceholderDataInput
from cif.data_input.service import DataIngestionService

__all__ = ["DataIngestionService", "DataInputInterface", "PlaceholderDataInput"]
