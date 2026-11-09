from pathlib import Path

import yaml

from manus_l20_retargeting.opt import BaseOptimizer, VectorOptimizer


def test_vector_optimizer_is_registered_for_explicit_experiments():
    repo_root = Path(__file__).resolve().parents[3]
    config_path = repo_root / "src/manus-l20-controller/config/retarget_manus_l20_left.yaml"
    config = yaml.safe_load(config_path.read_text())

    config["optimizer"]["type"] = "VectorOptimizer"
    config["optimizer"]["urdf_path"] = str(
        repo_root
        / "src/l20_description/urdf/linkerhand_L20v10.1_left.urdf"
    )
    config["retarget"]["key_vectors"] = [
        {
            "origin": "hand_base_link",
            "task": "index_proximal",
            "origin_kp": 0,
            "task_kp": 6,
        },
    ]

    optimizer = BaseOptimizer.from_config(config)

    assert isinstance(optimizer, VectorOptimizer)
    assert optimizer.num_vectors == 1
