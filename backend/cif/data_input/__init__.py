"""Stage 1: Multi-Source Data Input module."""

from cif.data_input.interface import DataInputInterface
from cif.data_input.placeholder import PlaceholderDataInput

__all__ = ["DataInputInterface", "PlaceholderDataInput"]
