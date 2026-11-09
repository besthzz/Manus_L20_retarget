from manus_l20_haptics.tactile_source_node import TactileSourceNode


class _L20StyleHand:
    """Minimal L20 SDK double: queries update caches and return None."""

    normal_force = [11.0, 12.0, 13.0, 14.0, 15.0]
    tangential_force = [21.0, 22.0, 23.0, 24.0, 25.0]
    tangential_force_dir = [31.0, 32.0, 33.0, 34.0, 35.0]
    approach_inc = [41.0, 42.0, 43.0, 44.0, 45.0]

    def get_normal_force(self):
        return None

    def get_tangential_force(self):
        return None

    def get_tangential_force_dir(self):
        return None

    def get_approach_inc(self):
        return None


def test_l20_force_queries_use_updated_sdk_caches():
    assert TactileSourceNode._read_force(_L20StyleHand()) == [
        [11.0, 12.0, 13.0, 14.0, 15.0],
        [21.0, 22.0, 23.0, 24.0, 25.0],
        [31.0, 32.0, 33.0, 34.0, 35.0],
        [41.0, 42.0, 43.0, 44.0, 45.0],
    ]
