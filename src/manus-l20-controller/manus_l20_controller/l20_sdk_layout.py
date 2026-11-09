"""Convert the project L20 command layout to the installed SDK's input layout."""
from __future__ import annotations

import numpy as np


COMMAND_LENGTH = 20
THUMB_ROLL_SLOT = 5
THUMB_YAW_SLOT = 10


def sdk_command_from_control_command(command: np.ndarray) -> np.ndarray:
    """Adapt canonical L20 bytes to the SDK's swapped thumb roll/yaw groups.

    The MANUS-L20 controller, calibrations, and vendor command documentation define
    slot 5 as thumb roll and slot 10 as thumb yaw. The installed L20 SDK sends
    slots 10..14 with ROLL_POS and slots 5..9 with YAW_POS, so its input
    requires these two thumb values in the opposite slots.
    """
    values = np.asarray(command, dtype=np.uint8)
    if values.shape != (COMMAND_LENGTH,):
        raise ValueError(f"L20 command must have shape ({COMMAND_LENGTH},), got {values.shape}")
    result = values.copy()
    result[THUMB_ROLL_SLOT], result[THUMB_YAW_SLOT] = (
        values[THUMB_YAW_SLOT],
        values[THUMB_ROLL_SLOT],
    )
    return result
