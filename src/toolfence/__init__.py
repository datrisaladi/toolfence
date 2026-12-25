"""toolfence: scan untrusted text for prompt injection before an agent reads it."""
from .canonical import canonicalise
from .detectors import LinearDetector, RuleDetector
from .guard import Guard, Policy, Verdict

__all__ = ["Guard", "Policy", "Verdict", "RuleDetector", "LinearDetector", "canonicalise"]
__version__ = "0.1.0"
