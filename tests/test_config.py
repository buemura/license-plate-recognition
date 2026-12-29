from app.core.config import Settings


def test_env_file_with_removed_settings_still_loads(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("PLATE_DETECTION_MODEL=yolov8n.pt\nOCR_ACCEPT_CONFIDENCE=0.95\n")

    settings = Settings(_env_file=env_file)

    assert settings.ocr_accept_confidence == 0.95
