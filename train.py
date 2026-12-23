import os
import json
import time
import torch
import torch._dynamo
from torch.optim import AdamW
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.amp import autocast, GradScaler
import random
import argparse
import numpy as np
from utils import init_ddp_env, close_ddp_env, save_checkpoint, override_modules_from_dir
from utils import Logger, SmoothedValue, format_time_hms
from utils import RoboModelWrapper, DataLoaderWithTimeWrapper
from utils import CycleLR

def bootstrap_libero_config():
    import os
    import libero.libero as lp
    from libero.libero import set_libero_default_path
    pkg_root = os.path.dirname(os.path.abspath(lp.__file__))
    set_libero_default_path(custom_location=pkg_root)
    print("Initialized LIBERO config at:", os.environ.get("LIBERO_CONFIG_PATH", os.path.expanduser("~/.libero")))

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def prepare_training_components(config):
    from datasets import create_engine
    from models.factory import create_model
    train_loader, agent = create_engine(**config)
    train_loader = DataLoaderWithTimeWrapper(train_loader, total_iters=config['num_iters'])

    model = create_model(**config)

    if config['compile']:
        model.compile(
            mode="max-autotune-no-cudagraphs",
            # Balances performance and stability, avoids CUDAGraphs for better reproducibility
            dynamic=False,  # Assumes fixed input shapes for better cache efficiency and reproducibility
        )
        os.makedirs(config['compile_cache_dir'], exist_ok=True)
    model = RoboModelWrapper(model)
    # build optimizer and lr_scheduler
    optimizer = AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    lr_scheduler = CycleLR(optimizer,
                           total_steps=config['num_iters'],
                           warmup_steps=config['warm_steps'],
                           max_lr=config['learning_rate'],
                           min_lr=config['eta_min_lr'])
    # setup ddp
    if config['use_ddp']:
        model = DistributedDataParallel(model)
    return model, train_loader, optimizer, lr_scheduler, agent

def evaluate_tasks(agent, eval_task_ids, num_episodes, seed, result_path, benchmark='libero_10'):
    # LIBERO evaluation
    try:
        os.environ.setdefault('MUJOCO_GL', 'glx')
    except Exception:
        pass
    from datasets.LiberoEngine import LIBEROEval, LIBERO_DATASETS_HORIZON
    horizon = LIBERO_DATASETS_HORIZON.get(benchmark)
    evaluator = LIBEROEval(task_suite_name=benchmark,
                           eval_horizon=horizon,
                           num_episodes=num_episodes,
                           seed=seed,)
    evaluator._make_dir(result_path)
    evaluator.step = 0

    success_rates = []
    for task_suite in evaluator.task_suite_list:
        for tid in eval_task_ids:
            succ_rate = evaluator._rollout(task_suite, agent, task_id=tid)
            success_rates.append(succ_rate)
    avg = round(sum(success_rates) / len(success_rates), 2)
    try:
        with open(f"{result_path}/results.json", "a+") as f:
            json.dump({f"{benchmark}_subset": avg}, f, indent=4)
    except Exception:
        pass


def train(config, logger, model, train_loader, optimizer, lr_scheduler, agent):
    start_time = time.time()
    loss_recod = SmoothedValue(window_size=10)
    scaler = GradScaler() if config['amp'] else None
    for ep_iter, (batch, data_time) in enumerate(train_loader, start=1):
        iter_start_time = time.time()
        batch['ep_iter'] = ep_iter
        batch['logger'] = logger
        batch['log_interval'] = config['log_interval']
        optimizer.zero_grad(set_to_none=True)
        # calculate loss and update model
        if not config['amp']:
            loss, loss_metric = model(**batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        else:
            with autocast(device_type='cuda', dtype=torch.bfloat16):
                loss, loss_metric = model(**batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        base_model = model.module.unwrap() if config['use_ddp'] else model.unwrap()
        for m in base_model.modules():
            if hasattr(m, 'update_ema') and callable(getattr(m, 'update_ema')):
                m.update_ema()
        lr_scheduler.step()
        loss_recod.update(loss.item())

        with torch.no_grad():
            # log training message
            for k, v in loss_metric.items():
                if isinstance(v, torch.Tensor):
                    loss_metric[k] = v.item()
            loss_metric.update({'iter': ep_iter,
                                'smoothed_loss': loss_recod.avg,
                                'lr': lr_scheduler.get_last_lr()[0]})
            logger.log_metric(loss_metric)
            if ep_iter % config['log_interval'] == 0 or ep_iter == len(train_loader):
                current_time = time.time()
                _, elapsed_time_sec, elapsed_time = format_time_hms(current_time, start_time)
                iter_time_sec, _, iter_time = format_time_hms(current_time, iter_start_time)
                _, _, eta = format_time_hms(iter_time_sec * (len(train_loader) - ep_iter))
                logger.log_msg_every(
                    f"Iter [{ep_iter}/{len(train_loader)}], "
                    f"loss: {loss_metric['loss']:.4f}, "
                    f"lr: {loss_metric['lr']:.1e}, "
                    f"elapsed_time: {elapsed_time}, "
                    f"eta: {eta}, ")

        # save checkpoint
        save_flag = (ep_iter % (config['save_interval'] * ((ep_iter < (0.5 * config['num_iters'])) + 1)) == 0) or ep_iter == len(train_loader)
        if save_flag:
            logger.log_msg(f"Saving ckpt : [{ep_iter}]")
            if config['use_ddp']:
                unwraped_model = model.module.unwrap()
                if config['global_rank'] == 0:
                    save_checkpoint(ep_iter, unwraped_model, optimizer, lr_scheduler,
                                    config['output_dir'], f"ckpt_{ep_iter}", True)
                dist.barrier()
            else:
                unwraped_model = model.unwrap()
                save_checkpoint(ep_iter, unwraped_model, optimizer, lr_scheduler,
                                config['output_dir'], f"ckpt_{ep_iter}", True)
            logger.log_msg(f"Save ok")

            # Evaluation
            do_eval = config.get('eval')
            is_master = (config.get('global_rank', 0) == 0) if config.get('use_ddp', False) else True
            start_eval = do_eval and is_master
            if start_eval:
                with torch.no_grad():
                    # Make sure agent uses the current policy wrapper (not the DDP wrapper)
                    policy_wrapper = model.module if config['use_ddp'] else model
                    bench = config.get('benchmark')

                    agent.set_policy(policy_wrapper)
                    # Parse 1-based ids to 0-based once
                    eval_task_ids = config.get('eval_task_ids')
                    if isinstance(eval_task_ids, str):
                        eval_task_ids = [max(0, int(x.strip()) - 1) for x in eval_task_ids.split(',') if x.strip()]

                    result_path = os.path.join(config['output_dir'], f"Eval_Model_ckpt_{ep_iter}")
                    os.makedirs(result_path, exist_ok=True)
                    num_eps = int(config.get('eval_num_episodes', 4))
                    logger.log_msg(f"Start eval (benchmark={bench}, tasks={eval_task_ids}, episodes={num_eps})")
                    evaluate_tasks(
                        agent=agent,
                        eval_task_ids=eval_task_ids,
                        num_episodes=num_eps,
                        seed=config['seed'],
                        result_path=result_path,
                        benchmark=bench,
                    )
                    logger.log_msg("Eval finished")

def main(config):
    # torch.autograd.set_detect_anomaly(True)
    torch._dynamo.config.suppress_errors = True
    # torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    if config['use_ddp']:
        world_size, global_rank, local_rank = init_ddp_env(gpus=config['gpus'])
        config['world_size'] = world_size
        config['global_rank'] = global_rank
        config['local_rank'] = local_rank

    # Optional code override (must happen BEFORE importing models.factory or datasets engine)
    if config['code_override']:
        code_dir = os.path.dirname(config['imaginator_ckpt_path'])
        override_modules_from_dir(code_dir, planner_only=True)

    logger = Logger(**config)
    logger.log_msg_every("init env ok")
    logger.log_msg_every(f"current device is: {torch.cuda.current_device()}")
    logger.log_msg_every(f"current seed is: {config['seed']}")

    # logger settings
    seed_everything(config['seed'])

    # training
    model, train_loader, optimizer, lr_scheduler, agent = prepare_training_components(config)
    train(config, logger, model, train_loader, optimizer, lr_scheduler, agent)
    if config['compile']:
        torch._dynamo.reset()
    logger.finish()
    if config['use_ddp']:
        close_ddp_env()


def get_args_parser():
    parser = argparse.ArgumentParser('training script', add_help=False)

    # Base Setting (shared or essential)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--logger_type', default='wandb', help='select wandb or tensorboard')
    parser.add_argument('--output_dir', type=str)

    parser.add_argument('--benchmark', type=str, required=True)
    parser.add_argument('--num_demos', default=100, type=int, help='Number of demos to load for RLBench')

    parser.add_argument('--gpus', default='0', help='List of available gpus')
    parser.add_argument('--action_size', type=int)
    parser.add_argument('--chunk_length', default=6, type=int)  # shared by engine and model
    parser.add_argument('--proprio_dim', type=int)

    # Training Setting (essential)
    parser.add_argument('--use_ddp', action='store_true')
    parser.add_argument('--amp', default=False, type=lambda x: x.lower() == 'true')
    parser.add_argument('--compile', default=False, type=lambda x: x.lower() == 'true')
    parser.add_argument('--learning_rate', '-lr', type=float, default=3e-4, help='learning rate (default: 3e-4)')
    parser.add_argument('--weight_decay', '-wd', default=0, type=float, help='Weight decay (default: 0)')
    parser.add_argument('--eta_min_lr', type=float, default=1e-6, help='Minimum learning rate (default: 0)')
    parser.add_argument('--num_iters', default=200000, type=int)
    parser.add_argument('--save_interval', default=50000, type=int)
    parser.add_argument('--warm_steps', default=2000, type=int)
    parser.add_argument('--log_interval', default=100, type=int, help='(default: 50 iter)')
    parser.add_argument('--resume_ckpt', default="", help='resume from checkpoint')
    parser.add_argument('--compile_cache_dir', type=str, default='./compile_cache')

    # Model Setting
    parser.add_argument('--model_name', default="policy", type=str)
    parser.add_argument('--imaginator_ckpt_path', type=str)
    parser.add_argument('--vlm', default='decisionnce', help='type of VLM')
    parser.add_argument('--num_views', default=2, type=int)
    parser.add_argument('--diffusion_input_key', type=str, default='qw', help='Input modalities for diffusion (q=proprio_goal, w=vision_goal)')
    parser.add_argument('--w_cfg', type=float, default=2.0)
    parser.add_argument('--code_override', action='store_true', help='Optional directory containing override code files')

    # Engine Setting
    parser.add_argument('--dataset_path', type=str)
    parser.add_argument('--img_size', default=224, type=int)
    parser.add_argument('--batch_size', default=4, type=int)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--shuffle', default=True, type=lambda x: x.lower() == 'true')
    parser.add_argument('--pin_mem', default=True, type=lambda x: x.lower() == 'true')
    parser.add_argument('--drop_last', default=True, type=lambda x: x.lower() == 'true')
    parser.add_argument('--use_ac', default=True, type=lambda x: x.lower() == 'true')
    parser.add_argument('--history_length', default=2, type=int, help='Length of observation history')

    # Distributed Training Parameters
    parser.add_argument("--local_rank", default=0, type=int, help='local rank')
    parser.add_argument('--backend', default='nccl')

    # Evaluation
    parser.add_argument('--eval', default=False, type=lambda x: x.lower() == 'true', help='Run evaluation when a checkpoint is saved')
    parser.add_argument('--eval_task_ids', type=str, default='2,4,5,9',
                        help='Comma-separated 1-based task ids to evaluate')
    parser.add_argument('--eval_suite', type=str, default='libero_10', help='LIBERO suite to evaluate on')
    parser.add_argument('--eval_num_episodes', type=int, default=4, help='Episodes per task during eval-on-save')
    parser.add_argument('--eval_ood', action='store_true')

    cfg = parser.parse_args()

    if cfg.benchmark.lower() in ['libero_object', 'libero_spatial', 'libero_goal', 'libero_10']:
        # Libero configuration
        bootstrap_libero_config()
        cfg.engine_name = 'build_libero_engine'
        cfg.action_size = 7
        cfg.proprio_dim = 9
    elif cfg.benchmark.lower() == 'rlbench':
        # RLBench configuration
        cfg.engine_name = 'build_rlbench_engine'
        cfg.action_size = 10  # original: 7D gripper pose + 1D gripper open / R6D: 9D gripper pose + 1D gripper open
        cfg.proprio_dim = 8  # 7D joint positions + 1D gripper
    else:
        raise ValueError(f"Unknown benchmark: {cfg.benchmark}")
    cfg.benchmark = cfg.benchmark.lower()
    return cfg


if __name__ == '__main__':
    cfg = get_args_parser()
    cfg.gpus = list(map(int, cfg.gpus.split(',')))
    config = vars(cfg)
    main(config)