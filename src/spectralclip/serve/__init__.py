"""SpectralCLIP serving layer: the reusable inference engine + a portable
patch-archive index that the CLI and the FastAPI service are both built on.

The product value (multi-label land-cover classification with strong tail
recall, and open-vocabulary text->image search over a Sentinel-2 archive) lives
here, decoupled from any UI so it can be used as a library, from the command
line, or behind the REST API.
"""

from spectralclip.serve.engine import SpectralCLIPEngine

__all__ = ["SpectralCLIPEngine"]
