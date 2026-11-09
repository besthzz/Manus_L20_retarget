# Local L20 description

This package supplies the L20 URDF and meshes used by the local MANUS
retargeting workspace. The assets are vendor-provided and remain local unless
their redistribution terms are confirmed.

The package keeps both hand variants in one description package:

```text
l20_description/
├── urdf/
│   ├── linkerhand_L20v10.1_left.urdf
│   └── linkerhand_L20v10.1_right.urdf
└── meshes/
    ├── left/
    └── right/
```

The left and right mesh files intentionally use the same vendor filenames, so
they are separated by side-specific directories. The URDFs refer to
`meshes/left/...` and `meshes/right/...` respectively. The dual-hand launch
uses the local right URDF by default; `L20_RIGHT_URDF` can override it.
