import importlib
import importlib.util
from importlib.machinery import ModuleSpec
import types
import os
from collections import deque
import datetime

import torch
import torch.distributed as dist
import signal
import sys

def close_ddp_env():
    dist.destroy_process_group()
    torch.cuda.empty_cache()

def signal_handler(sig, frame):
    print('Ctrl+C pressed, stopping training...')
    close_ddp_env()
    sys.exit(0)

def init_ddp_env(backend='nccl', gpus = [0,1]):
    signal.signal(signal.SIGINT, signal_handler)
    dist.init_process_group(backend=backend, init_method='env://', timeout=datetime.timedelta(days=1))
    world_size = dist.get_world_size()
    global_rank = dist.get_rank()
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(gpus[local_rank])
    return world_size, global_rank, local_rank

def format_time_hms(current_time, start_time=0):
    total_seconds = current_time - start_time
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return total_seconds, seconds, f"{int(hours)}h {int(minutes)}m {int(seconds)}s"

def save_checkpoint(iter, model, optimizer, lr_scheduler, 
                    save_root, ckpt_name, save_model_only=True, metrics=None):
    os.makedirs(save_root, exist_ok=True)
    state_dict = model.state_dict()
    # Handle torch.compile
    for key in list(state_dict.keys()):
        if key.startswith('_orig_mod.'):
            state_dict[key.replace('_orig_mod.', '')] = state_dict.pop(key)
    if save_model_only:
        torch.save(state_dict, os.path.join(save_root, f"Model_{ckpt_name}.pth"))
    else:
        ckpt_dict = {
            'iter': iter,
            'metrics': metrics,
            'model': state_dict,
            'optimizer': optimizer.state_dict(),
            'lr_scheduler': lr_scheduler.state_dict(),
        }
        torch.save(ckpt_dict, os.path.join(save_root, f"{ckpt_name}.pth"))

def override_modules_from_dir(code_dir: str, planner_only: bool=True):
    """Load code files from a directory and register them under package names so that
    downstream imports resolve to these versions instead of the repo defaults.

    Expected files if present in code_dir:
      - MetaTask.py -> models.components.MetaTask
      - ActionHead.py -> models.components.ActionHead
      - MidPlanner.py -> models.MidPlanner
    """
    print(f"\n[override start] Using code from: {code_dir}")
    if not os.path.isdir(code_dir):
        print(f"[override failed] code_dir not found: {code_dir}")
        return

    # Purge any previously imported 'models' modules to avoid stale bindings
    for k in list(sys.modules.keys()):
        if k == 'models' or k.startswith('models.'):
            sys.modules.pop(k, None)

    # Ensure base packages exist without executing their __init__ (avoid importing models.factory prematurely)
    # __file__ is utils/tools.py; project root is the parent directory of 'utils'
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(project_root, 'models')
    components_dir = os.path.join(models_dir, 'components')

    if 'models' not in sys.modules:
        pkg = types.ModuleType('models')
        pkg.__path__ = [models_dir]
        spec = ModuleSpec('models', loader=None, is_package=True)
        spec.submodule_search_locations = [models_dir]
        pkg.__spec__ = spec
        sys.modules['models'] = pkg

    if 'models.components' not in sys.modules:
        subpkg = types.ModuleType('models.components')
        subpkg.__path__ = [components_dir]
        subspec = ModuleSpec('models.components', loader=None, is_package=True)
        subspec.submodule_search_locations = [components_dir]
        subpkg.__spec__ = subspec
        sys.modules['models.components'] = subpkg
        # attach to parent for relative imports
        if hasattr(sys.modules['models'], '__dict__'):
            sys.modules['models'].__dict__['components'] = subpkg

    mapping = {
        'models.components.LatentDynamics': os.path.join(code_dir, 'LatentDynamics.py'),
        'models.Planner': os.path.join(code_dir, 'Planner.py'),
    }
    if not planner_only:
        policy_mapping = {
        'models.components.ActionHead': os.path.join(code_dir, 'ActionHead.py'),
        'models.Policy': os.path.join(code_dir, 'Policy.py')
        }
        mapping.update(policy_mapping)

    for fullname, filepath in mapping.items():
        if os.path.isfile(filepath):
            try:
                # Remove any pre-existing module to avoid stale bindings
                sys.modules.pop(fullname, None)
                spec = importlib.util.spec_from_file_location(fullname, filepath)
                if spec is None or spec.loader is None:
                    print(f"[override failed] Failed to load spec for {fullname} from {filepath}")
                    continue
                module = importlib.util.module_from_spec(spec)
                # Set __package__ to enable relative imports inside the module
                pkg = fullname.rsplit('.', 1)[0]
                module.__package__ = pkg
                sys.modules[fullname] = module  # pre-register to satisfy circular imports
                spec.loader.exec_module(module)
                print(f"[override success] Loaded {fullname} from {filepath}")
            except Exception as e:
                # If any issue occurs, remove partial registration to avoid inconsistent state
                sys.modules.pop(fullname, None)
                print(f"[override failed] Error loading {fullname} from {filepath}: {e}")
        else:
            # Not all four are required; load whichever exists
            pass
    # Invalidate caches so subsequent imports see these modules
    importlib.invalidate_caches()


class SmoothedValue(object):
    def __init__(self, window_size=20):
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.deque.append(value)
        self.count += n
        self.total += value * n

    @property
    def median(self):
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        return self.total / self.count

    @property
    def max(self):
        return max(self.deque)

    @property
    def value(self):
        return self.deque[-1]

    def __str__(self):
        return (f"median: {self.median}, "
                f"avg: {self.avg}, "
                f"global_avg: {self.global_avg}, "
                f"max: {self.max}, "
                f"value: {self.value}, ")
