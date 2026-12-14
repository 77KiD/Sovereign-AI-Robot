from pathlib import Path
import yaml

def main() -> None:
    cfg = yaml.safe_load((Path(__file__).resolve().parent / '04_Shared/Config/system.yaml').read_text(encoding='utf-8'))
    if cfg['system']['mode'] != 'simulation' or cfg['safety']['allow_real_robot']:
        raise RuntimeError('Physical robot control is not implemented')
    print('Research scaffold ready; ASR implementation pending.')

if __name__ == '__main__':
    main()
