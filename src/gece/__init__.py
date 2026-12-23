from importlib.metadata import version

from gece.audio import SAMPLE_RATE
from gece.synthesizer import Gece

__all__ = ["SAMPLE_RATE", "Gece"]
__version__ = version("gece")
