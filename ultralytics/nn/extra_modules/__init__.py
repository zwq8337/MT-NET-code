# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
"""Additional modules used by the MT-NET paper configurations."""
from .downsample.ADown import ADown
from .neck.FDPN import FocusFeature
__all__ = ("ADown", "FocusFeature")
