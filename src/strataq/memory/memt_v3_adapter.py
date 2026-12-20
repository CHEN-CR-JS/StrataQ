"""Backward-compatibility re-export shim for ``strataq.memory.strataq_adapter``."""

from strataq.memory.strataq_adapter import *  # noqa: F401, F403
from strataq.memory.strataq_adapter import (  # noqa: F401
    MEMT_V3_ADAPTER_FORMAT,
    STRATAQ_ADAPTER_FORMAT,
    MemTV3AdapterStack,
    MemTV3QSAOverlayBlock,
    StrataQAdapterStack,
    StrataQQSAOverlayBlock,
    _ActiveMemTV3Context,
    _ActiveStrataQContext,
    __all__,
    expected_memt_v3_param_count,
    expected_strataq_param_count,
)
