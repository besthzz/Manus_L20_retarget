# manus_l20_retargeting

This ROS 2 package contains the analytical MANUS-to-L20 retargeting library.
The importable source is kept under `manus_l20_retargeting/` and is installed
by `colcon`.

The L20 configuration enables the analytical optimizer for all five fingers
with `retarget.ik_fingers`. This mask is part of the
`AdaptiveOptimizerAnalytical` implementation and is therefore versioned with
this workspace.

`AdaptiveOptimizerAnalytical` with the native-25 objective is the only
optimizer selected by the MANUS-L20 launch files. The generic `VectorOptimizer`
is retained as an optional experiment through `optimizer.type` and an explicit
`retarget.key_vectors` configuration; it does not add another MANUS landmark
layout or change the active L20 mapping.

The package deliberately does not install or select a Python environment for
Pinocchio/NLopt. Source the environment that provides those dependencies
before launching the MANUS-L20 controller. Once the workspace is built,
`import manus_l20_retargeting` resolves
from this workspace's installed package.

The runtime requirements are listed in `requirements.txt`. See
`THIRD_PARTY_NOTICES.md` for the inherited optimizer components and license
information.
