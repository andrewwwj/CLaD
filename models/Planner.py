from einops import rearrange
import torch
import torch.nn as nn
from .components.LatentDynamics import LatentDynamics
import DecisionNCE

def init_weight(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)

# class VLM(nn.Module):
#     def __init__(self, model_name='decisionnce', latent_info_file='assets/libero.pkl'):
#         super().__init__()
#         import DecisionNCE
#         import pickle
#         self.vlm = DecisionNCE.load("DecisionNCE-T", device="cuda")  # Load pre-trained model
#         self.vlm.requires_grad_(False)  # Freeze pre-trained model
#         self.latent_dim = self.vlm.model.visual.output_dim
#         with open(latent_info_file, "rb") as f:
#             data = pickle.load(f)
#         img0_mean = torch.tensor(data['img_latents_dnce']['image0']['mean'])
#         img0_std = torch.tensor(data['img_latents_dnce']['image0']['std'])
#         img1_mean = torch.tensor(data['img_latents_dnce']['image1']['mean'])
#         img1_std = torch.tensor(data['img_latents_dnce']['image1']['std'])
#         view_means = torch.stack([img0_mean, img1_mean], dim=0)  # [V, D]
#         view_stds = torch.stack([img0_std, img1_std], dim=0)  # [V, D]
#         self.register_buffer('view_means', view_means)
#         self.register_buffer('view_stds', view_stds)
#
#     def encode_image(self, x, idx):
#         means = self.view_means.to(x.device, x.dtype)[idx]
#         stds = self.view_stds.to(x.device, x.dtype)[idx]
#         x = self.vlm.model.encode_image(x)
#         x = (x - means) / stds.clamp_min(1e-6)
#         return x
#
#     def encode_text(self, x):
#         x = self.vlm.encode_text(x)
#         return x


class VLM(nn.Module):
    def __init__(self, model_name, device="cuda"):
        super().__init__()
        self.device = device
        self.model_name = model_name.lower()

        if self.model_name == 'decisionnce':
            self.vlm = DecisionNCE.load("DecisionNCE-T", device=self.device)
            self.vlm.requires_grad_(False)
            self.latent_dim = self.vlm.model.visual.output_dim
        else:
            raise ValueError(f"Unknown VLM: {model_name}")

    @torch.no_grad()
    def encode_text(self, text_input):
        return self.vlm.encode_text(text_input)

    @torch.no_grad()
    def encode_image(self, image_input):
        return self.vlm.model.encode_image(image_input)


class Imaginator(nn.Module):
    def __init__(
            self,
            action_size=7,
            action_chunk_length=6,
            proprio_dim=9,
            hidden_dim=1024,
            loss_func=nn.MSELoss,
            loss_func_conig=dict(reduction='mean'),
            # latent_info_file='assets/libero.pkl',
            **kwargs
    ):
        super().__init__()
        self.device = 'cuda'
        self.p_goal_dim = hidden_dim
        self.loss_func = loss_func(**loss_func_conig)
        self.vlm = VLM(model_name=kwargs.get('vlm'),)
        self.latent_dynamics = LatentDynamics(
            proprio_dim=proprio_dim,
            vl_dim=self.vlm.latent_dim,
            hidden_dim=hidden_dim,
            action_dim=action_size * action_chunk_length,
        )

    def forward(self, instruction, **kwargs):

        images_history = kwargs['images_history']            # [B, T, V, C, H, W]
        proprios_history = kwargs['proprios_history']        # [B, T, P]
        prev_action = kwargs['prev_action']                  # [B, A]
        proprio_next = kwargs['next_proprio']                # [B, V, C, H, W]
        image_next = kwargs['next_image']

        loss_dict = {}

        lang = self.vlm.encode_text(instruction)

        images = torch.cat([images_history, image_next.unsqueeze(1)], dim=1)
        B, T, V, _, _, _ = images.shape
        history_len = images_history.shape[1]
        imgs_flat = rearrange(images, 'b t v c h w -> (b t v) c h w')  # [(B*T*V), C, H, W]
        z = self.vlm.encode_image(imgs_flat)
        img_latents = rearrange(z, '(b t v) d -> b t v d', v=V, t=T)

        loss_dict_latent_dynamics = self.latent_dynamics(
            lang=lang,
            p_history=proprios_history,
            p_next=proprio_next,
            v_history=img_latents[:, :history_len, ...],
            v_next=img_latents[:, history_len, ...],
            prev_action=prev_action,
        )

        loss_dict.update(loss_dict_latent_dynamics)
        losses = [v for k, v in loss_dict.items() if 'debug' not in k]
        total_loss = sum(losses) / len(losses)
        loss_dict['loss'] = total_loss

        return total_loss, loss_dict

    @torch.no_grad
    def generate(self, image_history, instruction, proprio_history, prev_action):
        B, T, V, _, _, _ = image_history.shape

        # idx = torch.arange(V, device=image_history.device).unsqueeze(0).expand(B * T, V).reshape(-1)  # [(B*T*V)]
        imgs_flat = rearrange(image_history, 'b t v c h w -> (b t v) c h w')  # [(B*T*V), C, H, W]
        z = self.vlm.encode_image(imgs_flat)
        img_latent_history = rearrange(z, '(b t v) d -> b t v d', v=V, t=T)

        lang = self.vlm.encode_text(instruction)

        # --------------- Latent Dynamics ---------------
        p_subgoal, v_subgoal = self.latent_dynamics(
            lang=lang,
            p_history=proprio_history,
            v_history=img_latent_history,
            prev_action=prev_action,
            p_next=None,
            v_next=None,
        )
        info_dict = dict(lang_emb=lang)
        return p_subgoal, v_subgoal, info_dict


def planner(**kwargs):
    return Imaginator(action_size=kwargs['action_size'],
                      proprio_dim=kwargs['proprio_dim'],
                      loss_func=nn.MSELoss,
                      loss_func_conig=dict(reduction='mean'),
                      vlm=kwargs['vlm'],
                      num_views=kwargs['num_views'],
                      # latent_info_file='assets/libero.pkl',
                      )
