"""Adapter from Wuji's 21-point retargeter to LinkerHand L20 commands.

The adapter deliberately keeps the two vendor boundaries separate: Wuji only
sees a normal URDF and MediaPipe-format landmarks; LinkerHand only receives its
native 20-slot 0..255 command.  This makes either SDK replaceable without
changing the optimization algorithm.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import yaml

from .mapping import clamp_u8


FINGERS = ("thumb", "index", "middle", "ring", "pinky")
_URDF_LINK_ALIASES = {"thumb_proximal": "thumb_middle"}


class WujiL20Retargeter:
    """Run Wuji ``AdaptiveOptimizerAnalytical`` and emit L20 SDK commands."""

    def __init__(
        self,
        *,
        config_path: str,
        hand_side: str,
        mjcf_path: str,
        wuji_retargeting_root: str,
        linkerhand_sdk_root: str,
        urdf_path: str = "",
        hand_family: str = "L20",
    ) -> None:
        self.hand_side = hand_side.lower()
        if self.hand_side not in {"left", "right"}:
            raise ValueError(f"hand_side must be left or right, got {hand_side!r}")

        self.mjcf_path = Path(mjcf_path).expanduser().resolve()
        requested_urdf = Path(urdf_path).expanduser().resolve() if urdf_path else None
        if requested_urdf is not None and not requested_urdf.exists():
            raise FileNotFoundError(f"L20 URDF not found: {requested_urdf}")
        source_urdf = requested_urdf or ensure_l20_urdf(self.mjcf_path)
        self.urdf_path = ensure_wuji_compatible_urdf(source_urdf)
        self._joint_index = {
            name: index for index, name in enumerate(_urdf_revolute_joint_names(self.urdf_path))
        }
        self._mapping_module = _load_linkerhand_mapping(linkerhand_sdk_root)
        self._hand_family = hand_family.upper()

        wuji_root = Path(wuji_retargeting_root).expanduser().resolve()
        if not (wuji_root / "wuji_retargeting").exists():
            raise FileNotFoundError(
                "Wuji retargeting source was not found under "
                f"{wuji_root}; set wuji_retargeting_root to the SDK checkout."
            )
        if str(wuji_root) not in sys.path:
            sys.path.insert(0, str(wuji_root))
        from wuji_retargeting import Retargeter

        config_file = Path(config_path).expanduser().resolve()
        if not config_file.exists():
            raise FileNotFoundError(f"Wuji L20 retarget config not found: {config_file}")
        config = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
        config["__yaml_dir"] = str(config_file.parent)
        optimizer = config.setdefault("optimizer", {})
        optimizer["urdf_path"] = str(self.urdf_path)
        optimizer["link_naming"] = self._link_naming()
        self.retargeter = Retargeter.from_config(config, self.hand_side)

    def command_from_keypoints(self, keypoints: np.ndarray) -> list[int]:
        keypoints = np.asarray(keypoints, dtype=np.float64)
        if keypoints.shape != (21, 3):
            raise ValueError(f"expected MANUS landmarks with shape (21, 3), got {keypoints.shape}")
        return self.qpos_to_l20_command(self.retargeter.retarget(keypoints))

    def qpos_to_l20_command(self, qpos: np.ndarray) -> list[int]:
        """Map URDF joint order to the documented LinkerHand 20-slot order."""
        sdk_arc = np.asarray(
            [
                self._joint(qpos, "thumb_cmc_pitch"),
                self._joint(qpos, "index_mcp_pitch"),
                self._joint(qpos, "middle_mcp_pitch"),
                self._joint(qpos, "ring_mcp_pitch"),
                self._joint(qpos, "pinky_mcp_pitch"),
                self._joint(qpos, "thumb_cmc_roll"),
                self._joint(qpos, "index_mcp_roll"),
                self._joint(qpos, "middle_mcp_roll"),
                self._joint(qpos, "ring_mcp_roll"),
                self._joint(qpos, "pinky_mcp_roll"),
                self._joint(qpos, "thumb_cmc_yaw"),
                0.0, 0.0, 0.0, 0.0,
                self._joint(qpos, "thumb_dip", "thumb_ip", "thumb_mcp"),
                self._joint(qpos, "index_dip"),
                self._joint(qpos, "middle_dip"),
                self._joint(qpos, "ring_dip"),
                self._joint(qpos, "pinky_dip"),
            ],
            dtype=np.float64,
        )
        convert = (
            self._mapping_module.arc_to_range_left
            if self.hand_side == "left"
            else self._mapping_module.arc_to_range_right
        )
        command = [clamp_u8(value) for value in convert(sdk_arc, self._hand_family)]
        if len(command) != 20:
            raise RuntimeError(f"LinkerHand SDK returned {len(command)} command slots, expected 20")
        command[11:15] = [255] * 4
        return command

    def _link_naming(self) -> dict[str, Any]:
        links = _urdf_link_names(self.urdf_path)
        tip_template = "{finger}_distal_tip" if "index_distal_tip" in links else "{finger}_tip"
        palm = "base_link" if "base_link" in links else "hand_base_link"
        required = [
            palm,
            *(tip_template.format(finger=finger) for finger in FINGERS),
            *(f"{finger}_middle" for finger in FINGERS),
            *(f"{finger}_distal" for finger in FINGERS),
            *(f"{finger}_metacarpals" for finger in FINGERS),
        ]
        missing = sorted(set(required) - links)
        if missing:
            raise ValueError(f"L20 URDF is missing links required by Wuji retargeting: {missing}")
        return {
            "prefix": "",
            "palm": palm,
            "fingers": list(FINGERS),
            "tip": tip_template,
            "pip": "{finger}_middle",
            "dip": "{finger}_distal",
            "link1": "{finger}_metacarpals",
        }

    def _joint(self, qpos: np.ndarray, *names: str) -> float:
        values = np.asarray(qpos, dtype=np.float64)
        for name in names:
            index = self._joint_index.get(name)
            if index is not None and index < values.size:
                return float(values[index])
        return 0.0


def ensure_l20_urdf(mjcf_path: Path) -> Path:
    """Create the minimal kinematic URDF needed by Pinocchio from the L20 MJCF."""
    if not mjcf_path.exists():
        raise FileNotFoundError(f"L20 MJCF not found: {mjcf_path}")
    generated_dir = mjcf_path.parent / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    urdf_path = generated_dir / f"{mjcf_path.parent.name}.urdf"
    if not urdf_path.exists() or urdf_path.stat().st_mtime < mjcf_path.stat().st_mtime:
        urdf_path.write_text(_mjcf_to_pinocchio_urdf(mjcf_path), encoding="utf-8")
    return urdf_path


def ensure_wuji_compatible_urdf(urdf_path: Path) -> Path:
    """Normalize the vendor thumb-proximal name expected as Wuji's thumb PIP.

    LinkerHand's supplied URDF calls this link ``thumb_proximal`` while its
    MJCF calls it ``thumb_middle``.  The optimizer requires one uniform
    thumb..pinky template, so create a sibling kinematic copy rather than
    changing a vendor asset in place.
    """
    root = ET.parse(urdf_path).getroot()
    links = {link.attrib["name"] for link in root.findall("link")}
    if "thumb_proximal" not in links or "thumb_middle" in links:
        return urdf_path
    compatible = urdf_path.with_name(f"{urdf_path.stem}_wuji_compatible.urdf")
    if compatible.exists() and compatible.stat().st_mtime >= urdf_path.stat().st_mtime:
        return compatible
    for element in root.iter():
        for key, value in tuple(element.attrib.items()):
            if value == "thumb_proximal":
                element.set(key, "thumb_middle")
    ET.indent(root, space="  ")
    compatible.write_text(ET.tostring(root, encoding="unicode", xml_declaration=True), encoding="utf-8")
    return compatible


def _mjcf_to_pinocchio_urdf(mjcf_path: Path) -> str:
    root = ET.parse(mjcf_path).getroot()
    robot = ET.Element("robot", {"name": root.attrib.get("model", mjcf_path.stem)})
    _add_link(robot, "base_link")
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError(f"MJCF worldbody not found: {mjcf_path}")
    for body in worldbody.findall("body"):
        _convert_body(robot, body, "base_link")
    ET.indent(robot, space="  ")
    return ET.tostring(robot, encoding="unicode", xml_declaration=True)


def _convert_body(robot: ET.Element, body: ET.Element, parent_link: str) -> None:
    name = _URDF_LINK_ALIASES.get(body.attrib["name"], body.attrib["name"])
    _add_link(robot, name)
    joints = body.findall("joint")
    if len(joints) > 1:
        raise ValueError(f"only one MJCF joint per body is supported: {name}")
    joint = joints[0] if joints else None
    joint_el = ET.SubElement(robot, "joint", {
        "name": joint.attrib["name"] if joint is not None else f"{parent_link}_to_{name}_fixed",
        "type": "revolute" if joint is not None else "fixed",
    })
    ET.SubElement(joint_el, "origin", {"xyz": body.attrib.get("pos", "0 0 0"), "rpy": _quat_to_rpy(body)})
    ET.SubElement(joint_el, "parent", {"link": parent_link})
    ET.SubElement(joint_el, "child", {"link": name})
    if joint is not None:
        lower, upper = (float(value) for value in joint.attrib.get("range", "-3.14159 3.14159").split())
        ET.SubElement(joint_el, "axis", {"xyz": joint.attrib.get("axis", "0 0 1")})
        ET.SubElement(joint_el, "limit", {"lower": str(lower), "upper": str(upper), "effort": "1", "velocity": "10"})
    for site in body.findall("site"):
        site_name = site.attrib["name"]
        _add_link(robot, site_name)
        fixed = ET.SubElement(robot, "joint", {"name": f"{site_name}_fixed", "type": "fixed"})
        ET.SubElement(fixed, "origin", {"xyz": site.attrib.get("pos", "0 0 0"), "rpy": _quat_to_rpy(site)})
        ET.SubElement(fixed, "parent", {"link": name})
        ET.SubElement(fixed, "child", {"link": site_name})
    for child in body.findall("body"):
        _convert_body(robot, child, name)


def _add_link(robot: ET.Element, name: str) -> None:
    link = ET.SubElement(robot, "link", {"name": name})
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ET.SubElement(inertial, "mass", {"value": "0.001"})
    ET.SubElement(inertial, "inertia", {"ixx": "1e-8", "ixy": "0", "ixz": "0", "iyy": "1e-8", "iyz": "0", "izz": "1e-8"})


def _quat_to_rpy(element: ET.Element) -> str:
    values = [float(value) for value in element.attrib.get("quat", "1 0 0 0").split()]
    if len(values) != 4:
        raise ValueError(f"invalid MJCF quaternion: {element.attrib.get('quat')!r}")
    w, x, y, z = values
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm <= 1e-12:
        return "0 0 0"
    w, x, y, z = (value / norm for value in values)
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    sinp = 2 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2, sinp) if abs(sinp) >= 1 else math.asin(sinp)
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return f"{roll:.12g} {pitch:.12g} {yaw:.12g}"


def _urdf_link_names(urdf_path: Path) -> set[str]:
    return {link.attrib["name"] for link in ET.parse(urdf_path).getroot().findall("link")}


def _urdf_revolute_joint_names(urdf_path: Path) -> list[str]:
    return [
        joint.attrib["name"]
        for joint in ET.parse(urdf_path).getroot().findall("joint")
        if joint.attrib.get("type") in {"revolute", "continuous"}
    ]


def _load_linkerhand_mapping(sdk_root: str):
    mapping_path = Path(sdk_root).expanduser().resolve() / "LinkerHand" / "utils" / "mapping.py"
    if not mapping_path.exists():
        raise FileNotFoundError(f"LinkerHand mapping module not found: {mapping_path}")
    spec = importlib.util.spec_from_file_location("wuji_l20_linkerhand_mapping", mapping_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load LinkerHand mapping module: {mapping_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    spec.loader.exec_module(module)
    return module
