import pytest

from humanoid_locomotion.model import model_available

requires_model = pytest.mark.skipif(
    not model_available(), reason="G1 MJCF not fetched (run scripts/fetch_model.sh)"
)
