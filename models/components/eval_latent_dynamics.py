import argparse
import os
import re
import time
import json
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from umap import UMAP

import matplotlib.pyplot as plt
import numpy as np
import random
from einops import rearrange, repeat
from utils import override_modules_from_dir
from datasets.LiberoEngine import build_libero_dataloader, build_libero_processor, build_dataset_statistics
import DecisionNCE
import pickle

# ===== Occlusion-based visualization helpers =====
def _l2n(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    return x / (x.norm(dim=dim, keepdim=True) + eps)

@torch.no_grad()
def _forward_subgoals_eval(model, v_history, p_history, prev_action, lang):
    """
    Run LatentDynamics in inference mode to get current embeddings and subgoals.
    Returns: p_curr, s_curr, p_subgoal, v_subgoal
    """
    was_training = model.training
    model.eval()
    p_curr, s_curr, p_sg, v_sg = model(
        v_history=v_history,
        p_history=p_history,
        prev_action=prev_action,
        lang=lang,
        p_next=None,
        v_next=None,
    )
    model.train(was_training)
    return p_curr, s_curr, p_sg, v_sg

def _score(p_curr, s_curr, p_sg, v_sg, target: str) -> torch.Tensor:
    """
    Return a scalar per-sample score for attribution.
    - 'v_subgoal': cosine(s_curr, v_subgoal)
    - 'p_subgoal': cosine(p_curr, p_subgoal)
    """
    if target == 'v_subgoal':
        return F.cosine_similarity(_l2n(s_curr), _l2n(v_sg), dim=-1)
    elif target == 'p_subgoal':
        return F.cosine_similarity(_l2n(p_curr), _l2n(p_sg), dim=-1)
    else:
        raise ValueError(f'Unknown target={target}')

class VLProjector:
    """
    Lightweight helper that mirrors MidPlanner.DnceLatentProj for evaluation,
    but allows choosing device from CLI.
    It loads a pre-trained DecisionNCE model and normalizes per-view latents
    using statistics stored in assets/libero.pkl.
    """

    def __init__(self, device: torch.device, latent_info_file: str = 'assets/libero.pkl'):
        self.device = device
        # Load pretrained DecisionNCE model
        self.dnce = DecisionNCE.load("DecisionNCE-T", device=str(device))
        self.dnce.requires_grad_(False)
        # Load latent distribution stats for both views
        if not os.path.isfile(latent_info_file):
            raise FileNotFoundError(
                f"Latent info file not found at {latent_info_file}. Ensure assets/libero.pkl exists.")
        with open(latent_info_file, "rb") as f:
            data = pickle.load(f)
        img0 = data['img_latents_dnce']['image0']
        img1 = data['img_latents_dnce']['image1']
        self.register_stats(
            img0_mean=torch.tensor(img0['mean'], device=self.device, dtype=torch.float32),
            img0_std=torch.tensor(img0['std'], device=self.device, dtype=torch.float32),
            img1_mean=torch.tensor(img1['mean'], device=self.device, dtype=torch.float32),
            img1_std=torch.tensor(img1['std'], device=self.device, dtype=torch.float32),
        )

    def register_stats(self, img0_mean, img0_std, img1_mean, img1_std):
        # Use buffers-like attributes for simplicity in this standalone helper
        self.img0_mean = img0_mean
        self.img0_std = img0_std.clamp_min(1e-6)
        self.img1_mean = img1_mean
        self.img1_std = img1_std.clamp_min(1e-6)

    @torch.no_grad()
    def encode_images(self, images_btvc: torch.Tensor) -> torch.Tensor:
        """
        Encode a batch of images with shape [(B*T*V), C, H, W] -> [(B*T*V), D]
        and apply per-view normalization (the caller must prepare view indices).
        """
        # DecisionNCE model expects images on the same device
        z = self.dnce.model.encode_image(images_btvc)
        return z

    @torch.no_grad()
    def lang_proj(self, lang) -> torch.Tensor:
        """
        Encode a batch of images with shape [(B*T*V), C, H, W] -> [(B*T*V), D]
        and apply per-view normalization (the caller must prepare view indices).
        """
        # DecisionNCE model expects images on the same device
        z = self.dnce.encode_text(lang)
        return z

def compute_vl_latents(projector: VLProjector,
                       images_history: torch.Tensor,
                       next_image: torch.Tensor,
                       instruction: torch.Tensor,
                       slot_lst: list=None,) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute DecisionNCE latents for image history and next image with per-view normalization.

    Args:
      projector: VLProjector with DNCE model and stats on proper device
      images_history: [B, T, V, C, H, W]
      next_image: [B, V, C, H, W]
      use_last_two: select the last two frames from history for the dynamics model

    Returns:
      v_history: [B, 2, V, D]
      v_next: [B, V, D]
    """
    B, T, V, C, H, W = images_history.shape
    device = projector.device

    # Select last two timesteps from history for the model
    assert T == 2, f"images_history must have at least 2 steps, got T={T}"
    imgs = images_history

    # Flatten and encode history
    imgs_flat = imgs.reshape(B * T * V, C, H, W).to(device)
    z_flat = projector.encode_images(imgs_flat)  # [(B*Tsel*V), D]

    # Per-view normalization
    D = z_flat.shape[-1]
    view_means = torch.stack([projector.img0_mean, projector.img1_mean], dim=0)  # [V, D]
    view_stds = torch.stack([projector.img0_std, projector.img1_std], dim=0)     # [V, D]

    # Indices for each view across the flattened tensor
    idx = torch.arange(V, device=device).unsqueeze(0).expand(B * T, V).reshape(-1)
    means = view_means[idx]
    stds = view_stds[idx]
    z_flat = (z_flat - means) / stds
    v_history = z_flat.reshape(B, T, V, D).to(dtype=torch.float32)

    # Next image latents
    next_flat = next_image.reshape(B * V, C, H, W).to(device)
    z_next = projector.encode_images(next_flat)  # [(B*V), D]
    idx_next = torch.arange(V, device=device).unsqueeze(0).expand(B, V).reshape(-1)
    means_next = view_means[idx_next]
    stds_next = view_stds[idx_next]
    z_next = (z_next - means_next) / stds_next
    v_next = z_next.reshape(B, V, D).to(dtype=torch.float32)

    lang = projector.lang_proj(instruction)

    return v_history, v_next, lang


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_ckpt_config(ckpt_path: str) -> Dict:
    """Load model/training config from <ckpt_dir>/config.json if present."""
    cfg = {}
    if not ckpt_path:
        return cfg
    ckpt_dir = os.path.dirname(ckpt_path)
    cfg_path = os.path.join(ckpt_dir, 'config.json')
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, 'r') as f:
                cfg = json.load(f)
            print(f"[ckpt-config] Loaded {cfg_path}")
        except Exception as e:
            print(f"[ckpt-config] Failed to read {cfg_path}: {e}")
    else:
        print(f"[ckpt-config] No config.json found in {ckpt_dir}, using CLI args")
    return cfg


def _sanitize_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Remove common prefixes like 'module.' or '_orig_mod.' for compatibility."""
    new_sd = {}
    for k, v in state_dict.items():
        nk = k
        if nk.startswith('module.'):
            nk = nk[len('module.'):]
        if nk.startswith('_orig_mod.'):
            nk = nk[len('_orig_mod.'):]
        new_sd[nk] = v
    return new_sd


def _strip_prefix(state_dict: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    if not prefix:
        return dict(state_dict)
    pref = prefix if prefix.endswith('.') else prefix + '.'
    out = {}
    for k, v in state_dict.items():
        if k.startswith(pref):
            out[k[len(pref):]] = v
    return out if out else dict(state_dict)


def _infer_arch_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, int]:
    """Infer hidden_dim and num_latents from state_dict shapes when config is missing."""
    inferred = {}
    qp = None
    for key in ['latent_p_query', 'latent_v_query']:
        if key in state_dict:
            qp = state_dict[key]
            break
    if qp is not None and qp.ndim == 3:
        # expected shape [1, L, H]
        inferred['num_latents'] = int(qp.shape[1])
        inferred['hidden_dim'] = int(qp.shape[2])
    return inferred


@torch.enable_grad()
def _encode_single_image_grad(projector: VLProjector, img: torch.Tensor, view_idx: int) -> torch.Tensor:
    """
    Encode a single image [1,3,H,W] with gradients and per-view normalization.
    """
    z = projector.dnce.model.encode_image(img)
    if view_idx == 0:
        mean, std = projector.img0_mean, projector.img0_std
    else:
        mean, std = projector.img1_mean, projector.img1_std
    return (z - mean) / std.clamp_min(1e-6)

@torch.enable_grad()
def integrated_gradients_subgoal(
    projector: VLProjector,
    model,
    images_history: torch.Tensor,
    p_history: torch.Tensor,
    p_next,
    v_next,
    prev_action: torch.Tensor,
    instruction,
    view_idx: int = 0,
    time_idx: int = 1,
    target: str = 'v_subgoal',        # 'v_subgoal' or 'p_subgoal'
    n_steps: int = 32,
    baseline_mode: str = 'mean',      # 'mean' or 'zero'
    score_type: str = 'dot',          # 'dot' or 'cosine'
):
    """
    Integrated Gradients attribution of current image pixels to subgoal alignment.
    Returns: (heatmap [H,W] in [0,1], overlay [3,H,W] in [0,1])
    """
    assert images_history.dim() == 6, 'images_history must be [B,T,V,C,H,W]'
    B, T, V, C, H, W = images_history.shape
    assert B == 1, 'Use B=1 for IG; slice batch before calling'
    device = projector.device

    img_target = images_history[:, time_idx, view_idx].to(device)  # [1,3,H,W]
    if baseline_mode == 'mean':
        baseline = img_target.mean(dim=(2, 3), keepdim=True).expand_as(img_target)
    else:
        baseline = torch.zeros_like(img_target)

    # Precompute fixed v_history and language (kept constant across IG steps)
    with torch.no_grad():
        v_hist_base, _, lang = compute_vl_latents(
            projector,
            images_history.to(device),
            images_history[:, -1].to(device),  # dummy next_image (unused downstream)
            instruction,
        )
        v_hist_base = v_hist_base.to(dtype=torch.float32)
    was_training = model.training
    model.eval()

    grads = []
    for alpha in torch.linspace(0, 1, steps=n_steps, device=device):
        img_i = (baseline + alpha * (img_target - baseline)).detach().requires_grad_(True)
        z_i = _encode_single_image_grad(projector, img_i, view_idx)  # [1,D]
        v_hist_step = v_hist_base.clone()
        v_hist_step[:, time_idx, view_idx] = z_i.to(v_hist_step.dtype)
        if hasattr(model, 'film'):
            vl_next = model.film(rearrange(v_next, 'B V D -> B (V D)'), repeat(lang, 'B D-> B (V D)', V=2))
        elif hasattr(model, 'vl_film'):
            vl_next = model.vl_film(rearrange(v_next, 'B V D -> B (V D)'), lang)
        else:
            raise ValueError('Model must have either film or vl_film')
        s_next = model.v_backbone(vl_next)
        p_curr, s_curr, p_sg, v_sg = model(
            v_history=v_hist_step,
            p_history=p_history.to(device),
            prev_action=prev_action.to(device),
            lang=lang,
            p_next=None,
            v_next=None,
        )
        if target == 'v_subgoal':
            if score_type == 'cosine':
                score = F.cosine_similarity(_l2n(s_next), _l2n(v_sg), dim=-1).mean()
            else:
                score = (s_next * v_sg).sum(dim=-1).mean()
        elif target == 'p_subgoal':
            if score_type == 'cosine':
                score = F.cosine_similarity(_l2n(p_curr), _l2n(p_sg), dim=-1).mean()
            else:
                score = (p_curr * p_sg).sum(dim=-1).mean()
        else:
            raise ValueError(f'Unknown target={target}')

        grad = torch.autograd.grad(score, img_i, retain_graph=False, create_graph=False)[0]  # [1,3,H,W]
        grads.append(grad)

    model.train(was_training)
    avg_grad = torch.stack(grads, dim=0).mean(dim=0)  # [1,3,H,W]
    attr = (img_target - baseline) * avg_grad
    heat = attr.abs().sum(dim=1).squeeze(0)  # [H,W]
    # heat = heat / (heat.max() + 1e-8)
    q_hi = torch.quantile(heat, 0.98)
    q_lo = torch.quantile(heat, 0.02)
    heat = (heat - q_lo) / (q_hi - q_lo + 1e-8)
    heat = heat.clamp(0, 1)
    # Optional smoothing (3x3 or 5x5)
    heat = F.avg_pool2d(heat.unsqueeze(0).unsqueeze(0), kernel_size=5, stride=1, padding=2).squeeze()

    return heat.detach()


def evaluate_latent_dynamics(args):
    device = torch.device(args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
    set_seed(args.seed)

    # Optional code override (must happen BEFORE importing MetaTask)
    code_dir = os.path.dirname(args.ckpt)
    print(f"[override] Using code from: {code_dir}")
    override_modules_from_dir(code_dir, planner_only=True)
    from models.components.LatentDynamics import LatentDynamics

    # Build processor and dataloader
    stat = build_dataset_statistics(args.dataset)
    processor = build_libero_processor(stat=stat,
                                       img_size=args.img_size,
                                       training=args.aug)  # augmentation off for eval by default
    dataloader = build_libero_dataloader(
        dataset_path=args.dataset,
        processor=processor,
        chunk_length=args.chunk_length,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_mem=True,
        drop_last=True,
        world_size=1,
        global_rank=0,
        history_length=args.history_length,
    )

    # Build projector and model (align architecture to ckpt config, like training)
    projector = VLProjector(device=device, latent_info_file=args.latent_info)

    # Load checkpoint first (for potential arch inference)
    if not os.path.isfile(args.ckpt):
        search_dir = os.path.dirname(args.ckpt)
        candidates = [f for f in os.listdir(search_dir) if
                      os.path.isfile(os.path.join(search_dir, f)) and f.startswith('Model_ckpt_')]
        if not candidates:
            raise FileNotFoundError(f"No checkpoint starting with 'Model_ckpt_' found in {search_dir}")
        def _num_from_name(name):
            m = re.search(r'Model_ckpt_(\d+)', name)
            return int(m.group(1)) if m else -1
        best_name = max(candidates, key=_num_from_name)
        args.ckpt = os.path.join(search_dir, best_name)

    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    state_dict = ckpt.get('state_dict', ckpt)
    state_dict = _sanitize_state_dict(state_dict)
    ckpt_cfg = _load_ckpt_config(args.ckpt)
    inferred = _infer_arch_from_state_dict(state_dict)

    proprio_dim = int(ckpt_cfg.get('proprio_dim', getattr(processor, 'proprio_length', args.vl_dim)))
    hidden_dim = int(ckpt_cfg.get('hidden_dim', ckpt_cfg.get('p_goal_dim', inferred.get('hidden_dim', args.hidden_dim))))
    vl_dim = int(ckpt_cfg.get('vl_dim', ckpt_cfg.get('latent_dim', args.vl_dim)))
    action_size = int(ckpt_cfg.get('action_size', args.action_size))
    chunk_length = int(ckpt_cfg.get('chunk_length', args.chunk_length))
    print(f"[arch] proprio_dim={proprio_dim}, hidden_dim={hidden_dim}, vl_dim={vl_dim}, "
          f"action_dim={action_size*chunk_length}")

    model = LatentDynamics(
        proprio_dim=proprio_dim,
        vl_dim=vl_dim,
        hidden_dim=hidden_dim,
        action_dim=action_size * chunk_length,
    ).to(device)

    # Strict checkpoint load with prefix handling
    try:
        model.load_state_dict(state_dict, strict=False)
    except RuntimeError:
        tried = []
        for pref in [
            'latent_dynamics',
            'module.latent_dynamics',
            '_orig_mod.latent_dynamics',
        ]:
            sd2 = _strip_prefix(state_dict, pref)
            if sd2 is state_dict:
                continue
            tried.append(pref)
            try:
                model.load_state_dict(sd2, strict=True)
                print(f"[state_dict] Stripped prefix '{pref}' for strict load")
                break
            except RuntimeError:
                continue
        else:
            sample_keys = list(state_dict.keys())[:10]
            raise RuntimeError(f"Strict load failed. Tried prefixes {tried}. Sample keys: {sample_keys}")
    # model.load_state_dict(state_dict)
    print(f"Loaded ckpt: {args.ckpt}")

    # Set to training mode to expose loss_dict in forward (no optimizer/backward)
    # model.train()

    # Metrics accumulators
    agg: Dict[str, float] = {
        'loss_p': 0.0,
        'loss_p_recon': 0.0,
        'loss_v': 0.0,
        'loss_v_recon': 0.0,
        'loss_l_recon': 0.0,
    }
    n_samples = 0

    # UMAP buffers
    umap_latents = []
    umap_labels = []
    task_dict = {"Task 1": "put both the alphabet soup and the tomato sauce in the basket",
                 "Task 2": "put both the cream cheese box and the butter in the basket",
                 "Task 3": "turn on the stove and put the moka pot on it",
                 "Task 4": "put the black bowl in the bottom drawer of the cabinet and close it",
                 "Task 5": "put the white mug on the left plate and put the yellow and white mug on the right plate",
                 "Task 6": "pick up the book and place it in the back compartment of the caddy",
                 "Task 7": "put the white mug on the plate and put the chocolate pudding to the right of the plate",
                 "Task 8": "put both the alphabet soup and the cream cheese box in the basket",
                 "Task 9": "put both moka pots on the stove",
                 "Task 10": "put the yellow and white mug in the microwave and close it"}
    task_items = list(task_dict.items())
    desc2pref = {desc: f"{task_key}.  {desc}" for task_key, desc in task_items}
    umap_instr2id = {desc2pref[desc]: idx for idx, (task_key, desc) in enumerate(task_items)}
    umap_id2label = {idx: desc2pref[desc] for idx, (task_key, desc) in enumerate(task_items)}
    umap_label_counts = {idx: 0 for idx in range(len(task_items))}
    # start = time.time()
    for batch_idx, batch in enumerate(dataloader):
        # if args.max_batches is not None and batch_idx >= args.max_batches:
        #     break
        # Unpack batch
        images_history = batch['images_history']        # [B, T, V, C, H, W]
        next_image = batch['next_image']                # [B, V, C, H, W]
        proprios_history = batch['proprios_history']    # [B, T, P]
        next_proprio = batch['next_proprio']            # [B, P]
        prev_action = batch['prev_action']              # [B, A]
        instruction = batch['instruction']
        if (not args.umap) and instruction[0] not in ["put both the alphabet soup and the tomato sauce in the basket",
                               "put both moka pots on the stove"]:
            continue
        B = proprios_history.shape[0]
        # Move scalar inputs to device with float32 dtype
        proprios_history = proprios_history.to(device=device, dtype=torch.float32)
        p_next = next_proprio.to(device=device, dtype=torch.float32)
        prev_action = prev_action.to(device=device, dtype=torch.float32)

        # Compute latents
        v_history, v_next, lang = compute_vl_latents(projector,
                                                     images_history,
                                                     next_image,
                                                     instruction)
        v_history = v_history.to(dtype=torch.float32)
        v_next = v_next.to(dtype=torch.float32)

        # Prepare proprio history (last two)
        assert proprios_history.shape[1] >= 2, "Need at least two proprio history steps"
        p_history = proprios_history[:, -2:, :]

        # Forward pass (training mode to get loss_dict)
        loss_dict = model(
            v_history=v_history,
            p_history=p_history,
            prev_action=prev_action,
            p_next=p_next,
            v_next=v_next,
            lang=lang,
        )

        # Aggregate built-in losses
        for k in ['loss_p', 'loss_p_recon', 'loss_v', 'loss_v_recon', 'loss_l_recon']:
            if k in loss_dict:
                agg[k] += loss_dict[k].item() * B

        n_samples += B

        # Collect latents for UMAP (eval-only)
        if args.umap and len(umap_latents) < args.umap_max_points:
            with torch.no_grad():
                was_training = model.training
                model.eval()
                out = model(
                    v_history=v_history,
                    p_history=p_history,
                    prev_action=prev_action,
                    lang=lang,
                    p_next=None,
                    v_next=None,
                    return_latent=True,
                )
                model.train(was_training)
            latent = out[-1]
            latent = latent.detach().cpu()
            instr_list = instruction if isinstance(instruction, (list, tuple)) else [instruction]
            for i in range(latent.shape[0]):
                if len(umap_latents) >= args.umap_max_points:
                    break
                instr_raw = instr_list[i]
                instr_pref = desc2pref.get(instr_raw)
                if instr_pref is None:
                    continue
                lid = umap_instr2id[instr_pref]
                if umap_label_counts.get(lid, 0) >= args.umap_per_instr:
                    continue
                umap_latents.append(latent[i])
                umap_labels.append(lid)
                umap_label_counts[lid] = umap_label_counts.get(lid, 0) + 1

        # Visualization (if enabled)
        viz_count = 0
        cam_index = 0  # 0: main, 1: wrist
        prev_instr = ''
        if args.viz and viz_count < args.viz_max_samples: # Visualize first batch only
            os.makedirs(args.viz_output, exist_ok=True)
            limit = min(B, args.viz_max_samples - viz_count)

            for i in range(limit):
                imgs_i = images_history[i:i + 1]
                p_hist_i = p_history[i:i + 1]
                prev_i = prev_action[i:i + 1]
                instr_i = instruction[i:i + 1] if isinstance(instruction, (list, tuple)) else [instruction[i]]
                print(instr_i) if prev_instr != instr_i else None
                prev_instr = instr_i
                heat = integrated_gradients_subgoal(
                    projector=projector,
                    model=model,
                    images_history=imgs_i,
                    p_history=p_hist_i,
                    p_next=p_next,
                    v_next=v_next,
                    prev_action=prev_i,
                    instruction=instr_i,
                    view_idx=cam_index,
                    time_idx=1,  # current frame (matches LatentDynamics s_curr/p_curr)
                    target='v_subgoal',  # 'v_subgoal' or 'p_subgoal'
                    n_steps=args.viz_n_steps,
                    baseline_mode='mean',
                    score_type='cosine',
                )
                heat_np = heat.detach().cpu().numpy()
                img_ov = imgs_i[0, 1, cam_index].detach().cpu()  # [3,H,W]
                imin = img_ov.amin(dim=(1, 2), keepdim=True)
                imax = img_ov.amax(dim=(1, 2), keepdim=True)
                img_ov = ((img_ov - imin) / (imax - imin + 1e-8)).permute(1, 2, 0).numpy()  # [H,W,3]
                # visualize
                fig = plt.figure(figsize=(8, 4))
                ax1 = fig.add_subplot(1, 2, 1)
                ax1.set_title('Heatmap')
                ax1.imshow(heat_np, cmap='jet')
                ax1.axis('off')

                ax2 = fig.add_subplot(1, 2, 2)
                ax2.set_title('Overlay')
                ax2.imshow(img_ov, alpha=0.9)  # original image
                ax2.imshow(heat_np, cmap='jet', alpha=0.5)  # heatmap overlay
                ax2.axis('off')

                fig.tight_layout()
                plt.tight_layout()
                plt.show()
                fname = f"{instr_i[0]}_b{batch_idx:04d}_i{i:04d}"
                plt.imsave(os.path.join(args.viz_output, fname + '_heatmap.png'), heat_np, cmap='jet')
                viz_count += 1

        if (batch_idx + 1) % args.log_every == 0:
            denom = max(n_samples, 1)
            print(f"[Batch {batch_idx+1}] "
                  f"p_recon={agg['loss_p_recon']/denom:.4f}  p={agg['loss_p']/denom:.4f}  "
                  f"v_recon={agg['loss_v_recon']/denom:.4f}  v={agg['loss_v']/denom:.4f}  "
                  f"l_recon={agg['loss_l_recon']/denom:.4f}")

    denom = max(n_samples, 1)
    # elapsed = time.time() - start
    print("\n===== LatentDynamics Eval Summary =====")
    # print(f"Samples: {n_samples}  Time: {elapsed:.1f}s  ({n_samples/elapsed:.1f} samples/s)")
    print(f"loss_p:        {agg['loss_p']/denom:.4f}")
    print(f"loss_p_recon:  {agg['loss_p_recon']/denom:.4f}")
    print(f"loss_v:        {agg['loss_v']/denom:.4f}")
    print(f"loss_v_recon:  {agg['loss_v_recon']/denom:.4f}")
    if 'loss_l_recon' in agg:
        print(f"loss_l_recon:  {agg['loss_l_recon']/denom:.4f}")

    # UMAP projection and plot
    if args.umap and len(umap_latents) > 0:
        X = torch.stack(umap_latents, dim=0)
        id2instr = umap_id2label
        labels_np = np.array(umap_labels)
        L = int(labels_np.max()) + 1
        # ---------- DEBUG ----------
        import ipdb; ipdb.set_trace()
        # ---------------------------
        n_neighbors_list = [7, 8, 9]; min_dist_list = np.arange(0.05, 0.8, 0.05)

        for n_neighbors in n_neighbors_list:
            for min_dist in min_dist_list:
                reducer = UMAP(
                    n_neighbors=n_neighbors,
                    min_dist=min_dist,
                    metric=args.umap_metric,
                    n_components=3, # 2D / 3 if 3D
                    random_state=args.seed,
                )
                emb_np = reducer.fit_transform(X.numpy())

                mean = emb_np.mean(axis=0)
                emb_np_c = emb_np - mean
                fig = plt.figure(figsize=(10, 6)); ax = fig.add_subplot(111, projection='3d'); cmap = plt.get_cmap('gist_rainbow', L) # 3D
                for label in range(L):
                    mask = (labels_np == label)
                    if not mask.any():
                        continue
                    color_val = max(label, 0) / (L - 1)
                    ax.scatter(emb_np_c[mask, 0], emb_np_c[mask, 1],
                               emb_np_c[mask, 2], # if 3D
                               label=id2instr.get(label), s=20, color=cmap(color_val), linewidth=0.05, alpha=0.08)
                max_range = np.abs(emb_np_c).max() + 3; ax.set_box_aspect([1, 1, 1]); ax.set_axis_off(); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([]); ax.grid(False); ax.xaxis.pane.set_visible(False); ax.yaxis.pane.set_visible(False); ax.zaxis.pane.set_visible(False); ax.plot([-max_range, max_range], [0, 0], [0, 0], color='k'); ax.plot([0, 0], [-max_range, max_range], [0, 0], color='k'); ax.plot([0, 0], [0, 0], [-max_range, max_range], color='k')
                leg = ax.legend(loc='lower center', fontsize=8, markerscale=1.5, frameon=False)
                for lh in leg.legendHandles: lh.set_alpha(1.0)
                fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0, hspace=0)
                ax.set_position([0, 0, 1, 1])
                plt.savefig(f"viz_umap/abl_neigh{n_neighbors}_dist{min_dist:.2f}.png", dpi=200, bbox_inches='tight', pad_inches=0); plt.close(fig)

        print(f"[UMAP] Saved scatter to {args.umap_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate LatentDynamics prediction quality on LIBERO batches.")
    parser.add_argument('--dataset', type=str, default='/home/andrew/pyprojects/datasets/libero_10', help='Path to LIBERO dataset root')
    parser.add_argument('--img-size', type=int, default=224)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--history-length', type=int, default=2)
    parser.add_argument('--chunk-length', type=int, default=6)
    parser.add_argument('--action-size', type=int, default=7)

    parser.add_argument('--hidden-dim', type=int, default=1024)
    parser.add_argument('--vl-dim', type=int, default=1024)
    parser.add_argument('--num-latents', type=int, default=32)

    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'])
    parser.add_argument('--latent-info', type=str, default='assets/libero.pkl')
    parser.add_argument('--ckpt', type=str, default=None, help='Path to LatentDynamics checkpoint to load')
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--max-batches', type=int, default=1000)
    parser.add_argument('--log-every', type=int, default=100)
    parser.add_argument('--aug', action='store_true', help='Use data augmentation during evaluation')

    # parser.add_argument('--viz', action='store_true', help='Run occlusion-based subgoal visualization')
    parser.add_argument('--viz-target', type=str, default='v_subgoal', choices=['v_subgoal', 'p_subgoal'])
    parser.add_argument('--viz-time', type=int, default=1)
    parser.add_argument('--viz-patch', type=int, default=32)
    parser.add_argument('--viz-stride', type=int, default=8)
    parser.add_argument('--viz-mask-batch', type=int, default=8)
    parser.add_argument('--viz-max-samples', type=int, default=100)
    parser.add_argument('--viz-output', type=str, default='viz_IG')
    parser.add_argument('--viz-method', type=str, default='integrated_gradients',
                        choices=['integrated_gradients', 'decomposed', 'attention', 'occlusion'],
                        help='Attribution method to use')
    parser.add_argument('--viz-n-steps', type=int, default=256,
                        help='Number of interpolation steps for Integrated Gradients')
    parser.add_argument('--viz', action='store_true', help='Enable visualization')

    # UMAP options
    parser.add_argument('--umap', action='store_true', help='Enable UMAP visualization of latent_dyn colored by instruction')
    parser.add_argument('--umap-max-points', type=int, default=50000, help='Maximum total samples to plot')
    parser.add_argument('--umap-max-instr', type=int, default=10, help='Maximum number of unique instructions (classes)')
    parser.add_argument('--umap-per-instr', type=int, default=5000, help='Maximum samples per instruction')
    # parser.add_argument('--umap-n-neighbors', type=int, default=10)
    # parser.add_argument('--umap-min-dist', type=float, default=0.18)
    parser.add_argument('--umap-metric', type=str, default='cosine')
    parser.add_argument('--umap-output', type=str, default='umap_latent_dyn.png')

    parser.add_argument('--frame-stride', type=int, default=1, help='Take every N-th dataset sample during evaluation')

    args = parser.parse_args()
    evaluate_latent_dynamics(args)
