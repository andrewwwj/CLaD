import os
import torch
from utils import RoboModelWrapper, override_modules_from_dir
import json
import argparse
from datasets import create_engine


def bootstrap_libero_config():
    import os
    import libero.libero as lp
    from libero.libero import set_libero_default_path
    pkg_root = os.path.dirname(os.path.abspath(lp.__file__))
    set_libero_default_path(custom_location=pkg_root)
    print("Initialized LIBERO config at:", os.environ.get("LIBERO_CONFIG_PATH", os.path.expanduser("~/.libero")))


def main():
    print(f"Setting CUDA device to: {args.gpu}")
    torch.cuda.set_device(args.gpu)
    ckpt_path = args.ckpt_path
    if not os.path.isdir(ckpt_path):
        print(f"Error: Checkpoint directory not found at '{ckpt_path}'")
        return
    files = os.listdir(ckpt_path)
    pth_files = sorted([f for f in files if f.startswith('Model_ckpt_') and f.endswith('.pth')], key=lambda x: int(x.split('_')[-1].replace('.pth', '')), reverse=True)[:args.num_ckpt]
    if not pth_files:
        print(f"No checkpoint files found in '{ckpt_path}'.")
        return

    # Optionally override code from checkpoint folder or a custom directory BEFORE importing factory
    code_dir = None
    if args.code_override_dir is not None:
        code_dir = args.code_override_dir
    if code_dir is not None:
        override_modules_from_dir(code_dir, planner_only=False)

    # Import factory AFTER potential overrides so it picks up injected modules
    from models.factory import create_model

    for file in sorted(pth_files):
        print(f"\n--- Evaluating checkpoint: {file} ---")
        json_file = os.path.join(ckpt_path, 'config.json')
        if not os.path.exists(json_file):
            print(f"Error: 'config.json' not found in '{ckpt_path}'. Skipping checkpoint.")
            continue
        with open(json_file, 'r') as f:
            config = json.load(f)
        config['dataset_path'] = args.dataset_path if args.dataset_path else config['dataset_path']
        config['is_train'] = False

        # Ensure history_length to be 2
        history_length = config.get('history_length', 2)
        config['history_length'] = history_length

        model = create_model(**config)
        ckpt_file = os.path.join(ckpt_path, file)
        state_dict = torch.load(ckpt_file, map_location='cpu', weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        model.compile(mode="max-autotune-no-cudagraphs", dynamic=False) if args.compile else model
        model = RoboModelWrapper(model)
        _, agent = create_engine(**config)
        bootstrap_libero_config()
        from datasets.LiberoEngine import eval_libero
        agent.set_policy(model)
        result_path = os.path.join(config['output_dir'], f"Eval_{os.path.basename(ckpt_file).split('.')[0]}")
        print(f"Results will be saved to: {result_path}")
        eval_libero(agent,
                    result_path,
                    seed=config['seed'],
                    task_suites=args.task_name,
                    num_episodes=args.num_episodes,)

    print("\nAll evaluations finished.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate a trained model checkpoint.')
    parser.add_argument('--benchmark', type=str)
    parser.add_argument('--num_episodes', type=int, default=10)
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID to use.')
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--dataset_path', type=str)
    parser.add_argument('--ckpt_path', type=str, required=True, help='Path to the checkpoint directory')
    parser.add_argument('--num_ckpt', type=int, default=1)
    parser.add_argument('--task_name', nargs='+', help='List of task suites to evaluate on.')
    parser.add_argument('--code_override_dir', type=str, default=None)
    args = parser.parse_args()
    if args.num_episodes == -1:
        args.num_episodes = 10 if args.benchmark.lower().startswith('libero') else 18
    main()