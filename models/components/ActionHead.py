import math
import itertools
from timm.layers import Mlp
import torch.nn.functional as F
import torch
import torch.nn as nn
from .MlpResNet import MlpResNet

class LearnedPosEmb(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.output_size = output_size
        self.kernel = nn.Parameter(torch.randn(output_size // 2, input_size) * 0.2)

    def forward(self, x):
        x = x.float()
        f = 2 * torch.pi * x @ self.kernel.T
        f = torch.cat([f.cos(), f.sin()], axis=-1)
        return f


def cosine_beta_schedule(timesteps, s=0.008):
    """
        cosine schedule
        as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps) / timesteps
    alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


class DDPMHead(nn.Module):
    def __init__(
            self,
            action_size: int = 7 * 6,  # action size * chunk length
            num_blocks: int = 5,
            hidden_dim: int = 512,
            time_dim: int = 32,
            num_timesteps: int = 30,
            time_hidden_dim: int = 256,
            guidance_mode: str = "cg",
            p_goal_dim: int = None,
            vl_latent_dim: int = None,
            diffusion_input_key: str = None,
            **kwargs
    ):
        super().__init__()
        self.mode = guidance_mode
        self.use_xattn = False

        self.time_dim = time_dim
        self.num_timesteps = num_timesteps
        self.time_hidden_dim = time_hidden_dim
        self.action_size = action_size
        self.time_process = LearnedPosEmb(1, time_dim)
        self.time_encoder = Mlp(time_dim, time_hidden_dim, time_hidden_dim, norm_layer=nn.LayerNorm)
        self.diffusion_input_key = diffusion_input_key
        # Base modality dims (aliases allowed: e/z -> p_goal_dim, v/l -> vl_latent_dim)
        base_dims = {
            'q': p_goal_dim,
            'w': vl_latent_dim,
        }
        available_dims = {k: v for k, v in base_dims.items() if v is not None}
        dim_combination = {}
        keys = sorted(available_dims.keys())
        for r in range(1, len(keys) + 1):
            for comb in itertools.combinations(keys, r):
                key = ''.join(comb)  # comb is already sorted because keys is sorted
                dim_combination[key] = sum(available_dims[k] for k in comb)
        self.diffusion_input_key = ''.join(sorted(self.diffusion_input_key))
        self.diffusion_input_dim = dim_combination[self.diffusion_input_key]
        # modality type embeddings
        self.type_embed = nn.ParameterDict({k: nn.Parameter(torch.zeros(1, available_dims[k])) for k in self.diffusion_input_key})
        # ordered slot position embeddings
        self.pos_embed = nn.ParameterList([nn.Parameter(torch.zeros(1, available_dims[k])) for k in self.diffusion_input_key])
        self.model = MlpResNet(num_blocks=num_blocks,
                               input_dim=self.diffusion_input_dim + action_size + time_hidden_dim,
                               hidden_dim=hidden_dim, output_size=action_size)
        self.init_ddpm()
        self.last_attn_info = None  # populated in forward_features when use_xattn

    def init_ddpm(self, device='cuda'):
        betas = cosine_beta_schedule(self.num_timesteps).float()
        alphas = (1 - betas).float()
        alphas_cumprod = torch.cumprod(alphas, dim=0).float()
        self.register_buffer('betas', betas.to(device))
        self.register_buffer('alphas', alphas.to(device))
        self.register_buffer('alphas_cumprod', alphas_cumprod.to(device))
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod).to(device)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - self.alphas_cumprod).to(device)

    def forward_features(self, all_obs, t_tensor, noise_action):
        v_subgoal, p_subgoal= all_obs
        modality_dict = {'q': p_subgoal, 'w': v_subgoal}
        obs_lst = []
        for key in self.diffusion_input_key:
            obs_k = modality_dict[key]
            if obs_k.size() == 3:
                obs_k = obs_k.squeeze(1)
            # Type & Pos Embedding for obs
            idx = list(self.diffusion_input_key).index(key)
            obs_k = obs_k + self.type_embed[key] + self.pos_embed[idx]

            obs_lst.append(obs_k)  # [B,1,D]
        obs = torch.cat(obs_lst, dim=-1)

        t_emb = self.time_process(t_tensor.view(-1, 1))
        t_emb = self.time_encoder(t_emb)
        input_feature = torch.cat([obs, t_emb, noise_action], dim=-1)
        noise_pred = self.model(input_feature)
        return noise_pred

    def forward(self, all_obs, cur_action):
        # Sample t & noisy action at t
        noise, t_tensor, noisy_action = self.add_noise(cur_action)
        noise_pred = self.forward_features(all_obs, t_tensor, noisy_action)
        diffusion_loss = F.mse_loss(noise_pred, noise)
        return diffusion_loss

    @torch.amp.autocast(device_type='cuda', enabled=False)
    def add_noise(self, x0: torch.Tensor):
        """
        sample noisy xt from x0, q(xt|x0), forward process

        Input:
            x0: ground truth action / t: timestep / noise: noise

        Return:
            noise, timestep t, noisy action at t
        """
        x0 = x0.float()
        B = x0.shape[0]
        noise = torch.randn_like(x0, device=x0.device)
        t = torch.randint(0, self.num_timesteps, (B,), device=x0.device)
        alphas_cumprod_t = self.alphas_cumprod[t]
        xt = x0 * extract(torch.sqrt(alphas_cumprod_t), x0.shape) + noise * extract(torch.sqrt(1 - alphas_cumprod_t), x0.shape)
        return noise, t, xt

    @torch.no_grad()
    def generate(self, all_obs):
        B, device = all_obs[0].shape[0], all_obs[0].device
        shape = (B, self.action_size)
        action_t = torch.randn(shape, device=device)
        for step in reversed(range(self.num_timesteps)):
            t_tensor = torch.full((B, 1), step, device=device)
            noise_pred = self.forward_features(all_obs, t_tensor, action_t)
            if self.mode == 'cfg':
                noise_null = self.forward_features(all_obs, t_tensor, action_t, null_emb=True)
                noise_pred = noise_null + self.w_cfg * (noise_pred - noise_null)
            action_t = self.denoise(action_t, t_tensor, noise_pred)
        action_t = action_t.clamp(-1., 1.)
        return action_t

    def denoise(self, xt, t, noise_pred, clip_sample=True, ddpm_temperature=1.):
        """
            reverse process; sample xt-1 from xt, p(xt-1|xt)
        """
        xt = xt.float()
        t = t.view(-1, 1)
        # x = self.p_sample(x, t_tensor, noise_pred, clip_sample)
        alpha1 = 1 / torch.sqrt(self.alphas[t])
        alpha2 = (1 - self.alphas[t]) / (torch.sqrt(1 - self.alphas_cumprod[t]))
        xtm1 = alpha1 * (xt - alpha2 * noise_pred)
        noise = torch.randn_like(xtm1, device=xt.device) * ddpm_temperature
        xtm1 = xtm1 + (t > 0) * (torch.sqrt(self.betas[t]) * noise)
        if clip_sample:
            xtm1 = torch.clip(xtm1, -1., 1.)
        return xtm1

    def predict_x0_from_noise(self, xt, t, noise):
        """
        Predicts the original sample x_0 from a noisy sample x_t and predicted noise.
        """
        term = torch.sqrt(1. - self.alphas_cumprod[t]).unsqueeze(-1)
        x0 = (xt - term * noise) / torch.sqrt(self.alphas_cumprod[t]).unsqueeze(-1)
        return torch.clamp(x0, -1., 1.)

def extract(a, x_shape):
    '''
    align the dimention of alphas_cumprod_t to x_shape

    a: alphas_cumprod_t, B
    x_shape: B x F x F x F
    output: alphas_cumprod_t B x 1 x 1 x 1]
    '''
    b, *_ = a.shape
    return a.reshape(b, *((1,) * (len(x_shape) - 1)))


class BaseHead(nn.Module):
    def __init__(
            self,
            action_size: int = 7,
            num_blocks: int = 3,
            input_dim: int = 544,
            hidden_dim: int = 256,
    ):
        super().__init__()
        self.action_size = action_size
        self.model = MlpResNet(num_blocks=num_blocks, input_dim=input_dim,
                               hidden_dim=hidden_dim, output_size=action_size)

    def forward(self, all_obs):
        action = self.model(all_obs)
        return action

    def generate(self, all_obs):
        action = self.model(all_obs)
        return action
