"""Chạy thật app demo (không cần trình duyệt); bỏ qua nếu chưa có mô hình."""
import pytest
from streamlit.testing.v1 import AppTest

from src.config import INDEX, MODELS, ROOT

pytestmark = pytest.mark.skipif(not (MODELS / "density_scene.pt").exists(), reason="chưa có mô hình")


def start():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    return at


def test_app_starts():
    start()


@pytest.mark.skipif(not INDEX.exists(), reason="chưa có dữ liệu")
def test_every_method_on_sample():
    at = start()
    method = at.selectbox[1]
    for name in method.options:
        at = at.selectbox[1].select(name).run()
        assert not at.exception
        assert abs(int(at.metric[0].value) - int(at.metric[1].value)) <= 6, name
    at.button[0].click().run()
    assert not at.exception and len(at.dataframe[0].value) == 7
