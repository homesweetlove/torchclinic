"""TorchClinic: diagnostics for PyTorch neural networks.

TorchClinic measures structure, compute cost, memory, activation utilisation and
training stability of a PyTorch model and turns the measurements into
evidence-annotated findings and recommendations.  It never modifies the model
it analyses.
"""

from torchclinic._version import __version__
from torchclinic.core.config import AnalysisConfig
from torchclinic.core.doctor import Doctor
from torchclinic.core.result import AnalysisResult

__all__ = ["Doctor", "AnalysisConfig", "AnalysisResult", "__version__"]
