import os
import re
import torch
import torch.nn as nn
from einops import rearrange, repeat
from .components.ActionHead import BaseHead, DDPMHead
from .components.Attentions import SelfAttnBlock
from .components.MlpResNet import FilmMLP, MlpResNet
from .components.ResNet import FilmResNet
from .Planner import planner


class Policy(nn.Module):
    def __init__(
            self,
            imaginator_ckpt_path=None,
            # proprio_hidden_dim = 32,
            policy_num_blocks=3,
            policy_hidden_dim=256,
            latent_dim=1024,
            num_views=2,
            decoder_head='base',
            loss_func=nn.MSELoss,
            loss_func_config=dict(reduction='mean'),
            num_attn_layers=3,
            diffusion_input_key: str = 'pvg',
            **kwargs,
    ):
        super().__init__()
        self.num_views = num_views  # image views
        self.latent_dim = latent_dim
        self.action_size = kwargs.get('action_size')
        self.chunk_length = kwargs.get('chunk_length')
        self.proprio_dim = kwargs.get('proprio_dim')
        ckpt_path = imaginator_ckpt_path
        if not os.path.isfile(ckpt_path):
            search_dir = os.path.dirname(ckpt_path)
            candidates = [f for f in os.listdir(search_dir) if
                          os.path.isfile(os.path.join(search_dir, f)) and f.startswith('Model_ckpt_')]
            if not candidates:
                raise FileNotFoundError(f"No checkpoint starting with 'Model_ckpt_' found in {search_dir}")

            def _num_from_name(name):
                m = re.search(r'Model_ckpt_(\d+)', name)
                return int(m.group(1)) if m else -1

            best_name = max(candidates, key=_num_from_name)
            ckpt_path = os.path.join(search_dir, best_name)
        state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        self.imaginator = planner(num_views=num_views, **kwargs)
        self.imaginator.load_state_dict(state_dict, strict=True)  # load trained planner
        self.imaginator.eval()
        self.imaginator.requires_grad_(False)  # Freeze pre-trained planner
        self.imaginator.compile(mode="max-autotune-no-cudagraphs", dynamic=False) if kwargs['compile'] else self.imaginator

        self.p_encoder = MlpResNet(input_dim=self.proprio_dim, hidden_dim=self.latent_dim, output_size=self.latent_dim)
        self.v_encoder = FilmResNet(image_dim=3, cond_dim=self.latent_dim, backbone_name="resnet34")
        self.p_film = FilmMLP(input_dim=self.latent_dim, cond_dim=self.latent_dim, output_size=self.latent_dim)
        self.v_film = FilmMLP(input_dim=self.latent_dim, cond_dim=self.latent_dim, output_size=self.latent_dim)
        self.sg_attn = SelfAttnBlock(embed_dim=self.latent_dim, num_layers=num_attn_layers)

        # Vision
        self.vision_dim = 512 * self.num_views  # self.vision_encoder.vision_dim * self.num_views

        # Proprio
        self.proprio_dim = self.proprio_dim

        # action decoder
        self.decoder_head = decoder_head
        if decoder_head == 'base':
            self.head = BaseHead(num_blocks=policy_num_blocks,
                                 input_dim=self.vision_dim + self.proprio_dim + self.latent_dim,
                                 hidden_dim=policy_hidden_dim, action_size=self.action_size * self.chunk_length)
        elif decoder_head == 'ddpm':
            self.head = DDPMHead(
                num_blocks=policy_num_blocks,
                pvg_dim=self.proprio_dim + self.vision_dim + self.latent_dim,
                hidden_dim=policy_hidden_dim,
                action_size=self.action_size * self.chunk_length,
                guidance_mode=kwargs.get('guidance_mode', 'cg'),
                proprio_dim=self.proprio_dim,
                vl_latent_dim=self.vision_dim,
                latent_goal_dim=self.latent_dim,
                p_goal_dim=self.imaginator.p_goal_dim,
                diffusion_input_key=diffusion_input_key,
                w_cfg=kwargs['w_cfg']
            )
        self.loss_func = loss_func(**loss_func_config)
        self.num_iters = kwargs.get('num_iters')

    def train(self, mode: bool = True):
        super().train(mode)
        self.imaginator.eval()  # keep imaginator in eval mode
        return self

    def forward(self, cur_images, cur_proprios, cur_actions, **kwargs):
        instruction = kwargs["instruction"]
        image_history = kwargs['images_history']
        proprios_history = kwargs['proprios_history']  # [B, T, P]
        prev_action = kwargs['prev_action']  # [B, A]
        # ep_iter = kwargs['ep_iter']
        # progress = ep_iter / self.num_iters

        p_subgoal, v_subgoal, details = self.imaginator.generate(image_history, instruction,
                                                                                       proprios_history, prev_action)

        subgoals = torch.cat([p_subgoal.unsqueeze(1), v_subgoal.unsqueeze(1)], dim=1)
        subgoals = self.sg_attn(subgoals)

        cur_p = self.p_encoder(cur_proprios)

        lang = details['lang_emb']
        lang = repeat(lang, 'B D -> (B V) D', V=2)
        cur_img = rearrange(cur_images, 'B V C H W -> (B V) C H W', V=self.num_views)
        cur_s = self.v_encoder(cur_img, lang)
        cur_s = rearrange(cur_s, '(B V) D -> B (V D)', V=self.num_views)

        p2sg = self.p_film(subgoals, cur_p).mean(1)
        v2sg = self.v_film(subgoals, cur_s).mean(1)

        policy_inputs = [p2sg, v2sg]

        all_obs = tuple(item.squeeze(1) for item in policy_inputs)

        diffusion_loss = self.head(all_obs, cur_actions)

        info_dict = dict(loss=diffusion_loss, )

        return diffusion_loss, info_dict

    def generate(self, cur_images, cur_proprios, **kwargs):
        # B = cur_images.shape[0]

        instruction = kwargs["instruction"]
        image_history = kwargs['images_history']
        proprios_history = kwargs['proprios_history']  # [B, T, P]
        prev_action = kwargs['prev_action']  # [B, A]

        p_subgoal, v_subgoal, details = self.imaginator.generate(image_history, instruction, proprios_history, prev_action)

        subgoals = torch.cat([p_subgoal.unsqueeze(1), v_subgoal.unsqueeze(1)], dim=1)
        subgoals = self.sg_attn(subgoals)

        cur_p = self.p_encoder(cur_proprios)

        lang = details['lang_emb']
        lang = repeat(lang, 'B D -> (B V) D', V=2)
        cur_img = rearrange(cur_images, 'B V C H W -> (B V) C H W', V=self.num_views)
        cur_s = self.v_encoder(cur_img, lang)
        cur_s = rearrange(cur_s, '(B V) D -> B (V D)', V=self.num_views)

        p2sg = self.p_film(subgoals, cur_p).mean(1)
        v2sg = self.v_film(subgoals, cur_s).mean(1)

        policy_inputs = [p2sg, v2sg]

        all_obs = tuple(item.squeeze(1) for item in policy_inputs)

        pred_actions = self.head.generate(all_obs)

        return pred_actions, dict(actions=pred_actions)

    @staticmethod
    def _norm_sensitivity(grad, x_raw, eps=1e-6):
        """
        Compute normalized gradient sensitivity similar to MetaTask._norm_sensitivity.
        Returns a scalar tensor on the same device as inputs.
        """
        if grad is None:
            return torch.tensor(0.0, device=x_raw.device)
        assert grad.size(0) == x_raw.size(0)
        g_flat = grad.reshape(grad.size(0), -1)
        sens = g_flat.norm(dim=1).mean()
        # x_flat = x_raw.reshape(x_raw.size(0), -1)
        # x_std = x_flat.std(dim=0).mean().clamp_min(eps)
        return sens


def policy(imaginator_ckpt_path, **kwargs):
    return Policy(decoder_head='ddpm',
                     num_attn_layers=3,
                     imaginator_ckpt_path=imaginator_ckpt_path,
                     policy_num_blocks=3,
                     policy_hidden_dim=256,
                     **kwargs)