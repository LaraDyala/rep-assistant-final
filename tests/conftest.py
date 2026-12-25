# tests/conftest.py – pytest виконує цей файл першим.
# Лог тестів іде в тимчасовий файл, щоб не змішуватися зі справжнім app.log.
import tempfile
from pathlib import Path

import prepare

prepare.LOG_FILE = Path(tempfile.gettempdir()) / "rep_assistant_tests.log"
