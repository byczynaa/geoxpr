from pathlib import Path, PurePath


PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGE_ROOT = PurePath(PROJECT_ROOT, Path('data'), Path('images'))
OUTPUTS_ROOT = PurePath(PROJECT_ROOT, Path('outputs'))
MODEL_ROOT = PurePath(PROJECT_ROOT, Path('src'), Path('models'))
WEIGHTS_ROOT = PROJECT_ROOT / 'data' / 'weights'