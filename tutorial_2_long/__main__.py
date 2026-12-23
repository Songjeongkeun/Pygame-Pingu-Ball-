"""`python -m tutorial_2_long ...` 진입점.

import를 __name__ 검사 안에 두어, 병렬 환경 하위 프로세스(spawn)가 torch를 불러오지 않게 한다.
"""
if __name__ == '__main__':
    from tutorial_2_long.train import cli
    cli()
