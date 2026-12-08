"""Deterministic checks for availability and UUID selection."""
from unittest.mock import patch

from runtime import IdleWindow, gpu_info


def main():
    window = IdleWindow(required=3072, seconds=6)
    sample = {"free_mib": 7000, "utilization": 5}
    assert window.observe(sample, 0)[0]
    assert window.observe(dict(sample, utilization=24), 4)[0]
    assert window.observe(sample, 6)[0]
    assert window.observe(sample, 10)[0]
    assert window.observe(sample, 12) == (None, False)
    unknown = dict(sample, utilization=None)
    assert window.observe(unknown, 13)[1]
    assert window.observe(unknown, 13, manual=True) == (None, False)
    assert window.observe(dict(unknown, free_mib=None), 14, manual=True)[0]
    assert not window.observe(dict(unknown, free_mib=2000), 15, manual=True)[1]
    first = dict(sample, uuid="GPU-00000000-0000-0000-0000-000000000001",
                 capability="12.0", driver="616.92", total_mib=8192, name="Test GPU")
    other = dict(first, uuid="GPU-00000000-0000-0000-0000-000000000002", free_mib=1900)
    with patch("runtime.gpu_samples", return_value=[first, other]):
        assert gpu_info(lambda **_: None, other["uuid"], lender=True) == other


if __name__ == "__main__":
    main()
