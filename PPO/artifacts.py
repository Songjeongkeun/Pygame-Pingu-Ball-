"""Locate the configuration saved alongside a model."""
import json
from pathlib import Path


def model_config(model_path):
    model_path = Path(model_path).resolve()
    for folder in (model_path.parent, model_path.parent.parent):
        path = folder / 'config.json'
        if path.is_file():
            return json.loads(path.read_text(encoding='utf-8'))
    raise ValueError('PPO 실행 폴더의 모델과 config.json이 필요합니다')


def save_model(model, path, curriculum=None):
    path = Path(path)
    model.save(path)
    if curriculum is not None:
        path.with_suffix('.curriculum.json').write_text(
            json.dumps(curriculum.snapshot(), indent=2), encoding='utf-8')


def require_current_schema(config):
    from .observations import OBSERVATION_SCHEMA
    if config.get('observation_schema') != OBSERVATION_SCHEMA:
        raise ValueError('이전 고정 맵 모델은 새 공통 입력 구조와 호환되지 않습니다. '
                         '기존 파일은 보관하고 새로 학습하세요.')
