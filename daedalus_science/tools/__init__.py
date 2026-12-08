from .expressions import Hypothesis, ExpressionError, parse_hypothesis, ALLOWED_FUNCTIONS
from .dimensions import check_dimensions, dims_of, DimensionError
from .fitting import fit, predict, FitResult
from .stats import error_metrics, residual_correlations, bic, recognize_constant
