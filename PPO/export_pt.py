"""Export actor and critic weights: python -m PPO.export_pt MODEL.zip."""
import argparse
import json
from pathlib import Path


def export_parameters(model_path, output_path=None):
    import torch
    from stable_baselines3 import PPO
    from .artifacts import model_config, require_current_schema

    source = Path(model_path).resolve()
    output = Path(output_path).resolve() if output_path else source.with_suffix('.pt')
    if source.suffix != '.zip' or not source.is_file():
        raise ValueError('저장된 PPO 모델 .zip 파일이 필요합니다')
    if output.suffix != '.pt':
        raise ValueError('출력 파일의 확장자는 .pt여야 합니다')
    config = model_config(source)
    require_current_schema(config)
    if config['training'].get('use_curriculum', False):
        raise ValueError('튜토리얼 2만 학습한 모델을 선택하세요')
    torch.set_num_threads(1)
    model = PPO.load(source, device='cpu')
    # Plain state_dict permits torch.load(..., weights_only=True) and includes
    # both feature encoders, the actor and critic, without pickled model objects.
    parameters = {name: value.detach().cpu().clone()
                  for name, value in model.policy.state_dict().items()}
    metadata = {
        'format': 'pytorch-policy-state-dict',
        'source_model': str(source),
        'training_steps': int(model.num_timesteps),
        'includes': ['actor', 'critic', 'feature_extractors'],
        'configuration': config,
        'parameter_shapes': {name: list(value.shape) for name, value in parameters.items()},
    }
    metrics = source.parent/'metrics.json'
    if source.name == 'best_model.zip' and metrics.is_file():
        metadata['evaluation'] = json.loads(metrics.read_text(encoding='utf-8'))
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(parameters, output)
    loaded = torch.load(output, map_location='cpu', weights_only=True)
    if set(loaded) != set(parameters) or any(
            not torch.equal(parameters[name], loaded[name]) for name in parameters):
        raise RuntimeError('내보낸 파라미터가 원본과 일치하지 않습니다')
    model.policy.load_state_dict(loaded, strict=True)
    output.with_suffix('.pt.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description='튜토리얼 2 PPO 파라미터를 .pt로 저장')
    parser.add_argument('model', type=Path, help='저장된 PPO 모델 .zip')
    parser.add_argument('--output', type=Path, help='출력 .pt 경로 (기본: 원본 옆)')
    args = parser.parse_args(argv)
    print(f'파라미터 저장 완료: {export_parameters(args.model, args.output)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
