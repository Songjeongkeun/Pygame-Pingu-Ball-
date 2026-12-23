"""`python -m tutorial_4 ...` 진입점.

import를 __name__ 검사 안에 두어, 병렬 환경 하위 프로세스(spawn)가 이 파일을 다시 불러올 때
torch와 학습 코드를 불러오지 않게 한다. 사용법은 tutorial_4/train.py 참고.
"""
if __name__ == '__main__':
    from tutorial_4.train import cli
    cli()
