# MANUS L20 haptics

This package polls the L20 tactile protocol through the bundled LinkerHand
SDK and maps five fingertip force values to the five MANUS vibration motors.

The tactile reader uses `hand_joint=L20`, matching the physical hand and its
`0x20` through `0x23` force query frames. `read_mode=auto` selects matrix
queries only when the SDK reports a matrix sensor; otherwise it uses the
scalar force queries.

For a tactile-only smoke test:

```bash
./scripts/run.sh haptics \
  hand_side:=left can:=can0 glove_id:=1
```

Use `mock:=true` to verify the ROS topic and vibration mapping without CAN.
The integrated hardware launch enables the same two nodes with
`enable_haptics:=true`.
