import os
import os.path as osp
import time
from pathlib import Path
import numpy as np
import json
import h5py
# from PIL import Image
import cv2
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader, DistributedSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm


def build_base_transform(n_px, aug=True, to_tensor=True, apply_norm=True,
                        crop_scale=(0.75,1.0), crop_ratio=(0.75, 1.33), crop_prob=1.0,
                        norm_mean = (0.485, 0.456, 0.406), norm_std=(0.229, 0.224, 0.225)):
    base_transform = []
    # augmentation and resize
    if aug:
        base_transform.append(A.RandomResizedCrop(height=n_px, width=n_px, p=crop_prob,
                                                  scale=crop_scale, ratio=crop_ratio))
        # base_transform.append(A.VerticalFlip(p=flip_prob))
        # base_transform.append(A.HorizontalFlip(p=flip_prob))
        # base_transform.append(A.ColorJitter(brightness=jitter_bright, contrast=jitter_contrast,
        #                                     saturation=jitter_saturation, hue=jitter_hue, p=jitter_prob))
    else :
        base_transform.append(A.Resize(height=n_px, width=n_px))
    # normalization
    if apply_norm:
        base_transform.append(A.Normalize(mean=norm_mean, std=norm_std, max_pixel_value=255.0, p=1.0))
    # convert to tensor
    if to_tensor:
        base_transform.append(ToTensorV2())
    # build transform
    base_transform = A.ReplayCompose(base_transform)
    return base_transform

def build_dataset_statistics(dataset_path, cache_json_name='cache.json'):
    cache_json = osp.join(dataset_path, cache_json_name)
    if osp.isfile(cache_json):
        print('dataset statistics exits')
        dataset_statistics = json.load(open(cache_json, 'r'))
    else :
        print('Beginning to build dataset statistics...')
        hdf5_files = [str(file.resolve()) for file in Path(dataset_path).rglob('*.hdf5')]
        views = ['images0']
        traj_lens = []
        proprios = []
        actions = []
        # check all data
        for file in tqdm(hdf5_files):
            with h5py.File(file, 'r') as f:
                views = list(f['observation'].keys())
                traj_actions = f['action'][()].astype('float32')
                traj_proprios = f['proprio'][()].astype('float32')
                actions.append(traj_actions)
                proprios.append(traj_proprios)
                traj_lens.append(traj_actions.shape[0])
        # calculate statistics
        actions = np.concatenate(actions, axis=0)
        proprios = np.concatenate(proprios, axis=0)
        action_max = actions.max(axis=0).tolist()
        action_min = actions.min(axis=0).tolist()
        proprio_max = proprios.max(axis=0).tolist()
        proprio_min = proprios.min(axis=0).tolist()
        dataset_statistics = dict(views=views, action_max=action_max, action_min=action_min,
                                  proprio_max = proprio_max, proprio_min = proprio_min,
                                  traj_paths=hdf5_files, traj_lens=traj_lens)
        with open(cache_json, 'w') as f:
            json.dump(dataset_statistics, f, indent=4)
    return dataset_statistics

class LiberoProcessor(object):
    def __init__(self, stat, img_size=224, training=True):
        self.img_transform = build_base_transform(n_px=img_size, aug=training)
        self.action_max = np.array(stat['action_max'])
        self.action_min = np.array(stat['action_min'])
        self.proprio_max = np.array(stat['proprio_max'])
        self.proprio_min = np.array(stat['proprio_min'])
        # fix parameters
        self.action_length = 7
        self.proprio_length = 9

    def preprocess_image(self, img, replay_params=None):
        if replay_params == None:
            transformed = self.img_transform(image=img)
            transformed_image = transformed['image']
            replay_params = transformed['replay']
        else :
            transformed = A.ReplayCompose.replay(replay_params, image=img)
            transformed_image = transformed['image']
        return transformed_image, replay_params

    def preprocess_action(self, action):
        action = (action - self.action_min) / (self.action_max - self.action_min) * 2 - 1
        action = torch.flatten(torch.from_numpy(action))
        return action

    def preprocess_proprio(self, proprio):
        proprio = (proprio - self.proprio_min) / (self.proprio_max - self.proprio_min) * 2 - 1
        proprio = torch.flatten(torch.from_numpy(proprio))
        return proprio

    def postprocess_action(self, tensor_flatten_action):
        # action B 42 -> B 6 7
        B, _ = tensor_flatten_action.shape
        action = tensor_flatten_action.reshape(B, -1, self.action_length)
        action[..., -1] = torch.sign(action[..., -1])
        action = (action + 1) / 2 * (self.action_max - self.action_min) + self.action_min
        return action.numpy()


class LiberoDataset(Dataset):
    def __init__(self, dataset_path, processor, chunk_length=6, history_length=3):
        self.processor = processor
        self.dataset_path = dataset_path
        self.chunk_length = chunk_length
        self.history_length = history_length  # Number of historical frames to use
        self.traj_files = {}
        self._load_metas()

    def __del__(self):
        for traj_path in self.traj_files:
            self.traj_files[traj_path].close()

    def _load_metas(self):
        dataset_statistics = build_dataset_statistics(self.dataset_path)
        traj_paths = dataset_statistics['traj_paths']
        traj_lens = dataset_statistics['traj_lens']
        self.views = dataset_statistics['views']
        self.main_view = self.views[0]  # third_image
        self.metas = []
        for i in range(len(traj_paths)):
            traj_path = traj_paths[i]
            if traj_path not in self.traj_files:
                self.traj_files[traj_path] = h5py.File(traj_path, 'r')
            self.metas.extend([(traj_paths[i], j, traj_lens[i]-1) for j in range(traj_lens[i])])

    def _load_from_raw_traj(self, f, cur_idx):
        assert self.main_view == self.views[0] and self.main_view == 'third_image'

        # Prepare history indices with padding for initial frames
        history_indices = [max(0, cur_idx - i * self.chunk_length) for i in range(self.history_length - 1, -1, -1)]

        # Load images with history from all views
        raw_image_history = []
        observations = f['observation']
        for hist_idx in history_indices:
            view_images = []
            for view in self.views:
                raw_img = cv2.imdecode(observations[view][hist_idx], cv2.IMREAD_COLOR)
                view_images.append(raw_img)
            raw_image_history.append(view_images)

        # load actions with chunking
        np_action_history = []
        for idx in history_indices:
            np_action = f['action'][()][idx: idx + self.chunk_length]
            if len(np_action) < self.chunk_length:  # at the end of the trajectory
                cnt = self.chunk_length - len(np_action)
                padding = np.array([[0., 0., 0., 0., 0., 0., np_action[-1][-1]]]).repeat(cnt, axis=0)  # keep ee of the last action
                np_action = np.concatenate([np_action, padding], axis=0)
            np_action_history.append(np_action)
        cur_action = np_action_history[-1]
        if cur_idx < self.chunk_length:
            prev_action = np.tile(np.array([0., 0., 0., 0., 0., 0., -1.], dtype=np.float32),  (self.chunk_length, 1))
        else:
            prev_action = np_action_history[-2]

        # Load proprioceptive history
        raw_proprio_history = [f['proprio'][()][hist_idx] for hist_idx in history_indices]

        # Next proprio/image index
        T_total = f['proprio'].shape[0]
        next_idx = min(cur_idx + self.chunk_length, T_total - 1)
        raw_next_proprio = f['proprio'][next_idx]
        raw_next_image = [cv2.imdecode(observations[view][next_idx], cv2.IMREAD_COLOR) for view in self.views]

        # Load instruction (same for all timesteps)
        instruction = f['language_instruction'][()].decode('utf-8')

        return (raw_image_history, raw_next_image, raw_proprio_history, raw_next_proprio,
                None, cur_action, prev_action, instruction)

    def __len__(self):
        return len(self.metas)

    def __getitem__(self, index):
        meta = self.metas[index]
        traj_path, cur_idx = meta[0], meta[1]
        f = self.traj_files[traj_path]
        (raw_image_history, raw_next_image, raw_proprio_history, raw_next_proprio,
         subgoals, cur_action, prev_action, instruction) = self._load_from_raw_traj(f, cur_idx)

        # First, determine the augmentation parameters from the main view of the current frame
        _, replay_params = self.processor.preprocess_image(raw_image_history[-1][0])

        # Apply consistent augmentation to all historical frames and views
        processed_images_history = []
        for raw_images in raw_image_history:
            # Apply the same replay_params to all views in a single timestep
            final_images = [self.processor.preprocess_image(img, replay_params)[0] for img in raw_images]
            processed_images_history.append(torch.stack(final_images))

        # Stack history: [history_length, num_views, C, H, W]
        final_images_history = torch.stack(processed_images_history)

        # Process actions
        cur_action = self.processor.preprocess_action(cur_action)
        prev_action = self.processor.preprocess_action(prev_action)

        # Process proprioceptive history
        final_proprio_history = torch.stack([self.processor.preprocess_proprio(prop) for prop in raw_proprio_history])

        # Process next images/proprio with same params
        final_next_images = torch.stack([self.processor.preprocess_image(img, replay_params)[0] for img in raw_next_image])
        final_next_proprio = self.processor.preprocess_proprio(raw_next_proprio)

        item = {
            'cur_images': final_images_history[-1],          # Current images [V, C, H, W]
            'cur_proprios': final_proprio_history[-1],       # Current proprio [P]
            'cur_actions': cur_action,                       # [chunk_length * action_size]
            'prev_action': prev_action,                      # [history_length, action_size]
            'instruction': instruction,                      # str
            'images_history': final_images_history,          # [history_length, V, C, H, W]
            'proprios_history': final_proprio_history,       # [history_length, P]
            'next_image': final_next_images,                # [V, C, H, W]
            'next_proprio': final_next_proprio,              # [P]
            'traj_path': traj_path,
            'cur_idx': cur_idx,
        }
        return item

class LiberoAgent(object):
    def __init__(self, processor, use_ac = True, history_length=2, action_size=7, chunk_length=6):
        super().__init__()
        self.use_ac = use_ac
        self.constant = 10000
        self.processor = processor
        self.policy = None
        self.history_length = history_length
        self.action_size = action_size
        self.chunk_length = chunk_length
        # Initialize history buffers
        self.agent_view_history = []
        self.wrist_view_history = []
        self.proprio_history = []
        self.action_history = []

    def set_policy(self, policy):
        assert hasattr(policy, 'generate') and callable(getattr(policy, 'generate')), \
        "The policy must have a callable 'generate' method."
        self.policy = policy
        self.policy.eval()

    def _init_action_chunking(self, eval_horizon: int=600, num_samples: int=1):
        self.all_time_actions = np.ones([num_samples, eval_horizon, eval_horizon+50, 7]) * self.constant
        # Reset history buffers for new episode
        self.agent_view_history = []
        self.wrist_view_history = []
        self.proprio_history = []
        self.action_history = []
        init_prev = torch.tensor([0., 0., 0., 0., 0., 0., -1.], dtype=torch.float32).repeat(self.chunk_length).unsqueeze(0)
        self.prev_action = init_prev.repeat(num_samples, 1)

    @torch.no_grad()
    def get_ac_action(self, actions, t: int, k: float=0.25):
        B, N, D = actions.shape
        self.all_time_actions[:, [t], t:t+N] = np.expand_dims(actions, axis=1)   # B, horizon, horizon+ac_num, 7
        actions_for_curr_step = self.all_time_actions[:, :, t]  # B, horizon, 7
        actions_populated = np.all(actions_for_curr_step != self.constant, axis=-1)  # B, horizon
        actions_for_curr_step = actions_for_curr_step[actions_populated].reshape(B, -1, D)  # B, N, 7
        exp_weights = np.exp(-k * np.arange(actions_for_curr_step.shape[1]))  # N, 1
        exp_weights = (exp_weights / exp_weights.sum()).reshape(1, -1, 1)
        actions = (actions_for_curr_step * exp_weights).sum(axis=1)
        actions[..., -1] = np.sign(actions[..., -1])
        return actions

    def get_action(self, agent_view_images, wrist_view_images, raw_proprio, instruction, t):
        # agent_view_images B H W 3
        # wrist_view_images B H W 3
        # raw_proprio B 9
        # instruction ['xxx', ..., 'xxx']

        # Process current frame (last in history)
        cur_agent = torch.stack([self.processor.preprocess_image(image)[0] for image in agent_view_images])
        cur_wrist = torch.stack([self.processor.preprocess_image(image)[0] for image in wrist_view_images])
        final_proprio = torch.stack([self.processor.preprocess_proprio(proprio) for proprio in raw_proprio])

        # Process history
        if (t <= 0) or (not hasattr(self, 'images_history_buffer')) or (self.images_history_buffer is None):
            cur_pair = torch.stack([cur_agent, cur_wrist], dim=1)  # [B, 2, C, H, W]
            self.images_history_buffer = cur_pair.unsqueeze(1).repeat(1, self.history_length, 1, 1, 1, 1)  # [B, T, 2, C, H, W]
            self.proprios_history_buffer = final_proprio.unsqueeze(1).repeat(1, self.history_length, 1)  # [B, T, P]
        else:
            self.images_history_buffer[:, :-1] = self.images_history_buffer[:, 1:]
            self.images_history_buffer[:, -1, 0] = cur_agent
            self.images_history_buffer[:, -1, 1] = cur_wrist
            self.proprios_history_buffer[:, :-1] = self.proprios_history_buffer[:, 1:]
            self.proprios_history_buffer[:, -1] = final_proprio

        # Stack history: [B, history_length, num_views, C, H, W] for images
        # [B, history_length, proprio_dim] for proprioception
        final_images = self.images_history_buffer[:, -1]  # [B, 2, C, H, W]
        images_history = self.images_history_buffer  # [B, T, 2, C, H, W]
        proprios_history = self.proprios_history_buffer  # [B, T, P]

        B = final_proprio.shape[0]
        if self.prev_action.dim() == 1:
            self.prev_action = self.prev_action.unsqueeze(0)
        if self.prev_action.shape[0] != B:
            self.prev_action = self.prev_action[:1].repeat(B, 1)

        batch = {
            'cur_images': final_images,
            'cur_proprios': final_proprio,
            'images_history': images_history,
            'proprios_history': proprios_history,
            'instruction': instruction,
            'prev_action': self.prev_action
        }
        with torch.no_grad():
            actions, _ = self.policy.generate(**batch)
        self.prev_action = actions  # use raw generated actions as training

        # Retrieve raw actions (policy generates normalized actions as it learned that way)
        actions = self.processor.postprocess_action(actions)
        if self.use_ac:
            assert t >= 0, f"Invalid value for t: {t}. In action chunking, t must be equal to current rollout step."
            smoothed_actions = self.get_ac_action(actions, t)
            actions = smoothed_actions
        else:
            actions = actions[:, 0, :]
        return actions

def build_libero_processor(stat, img_size=224, training=True):
    processor = LiberoProcessor(stat=stat, img_size=img_size, training=training)
    return processor

def build_libero_dataloader(dataset_path, processor, chunk_length=6, batch_size=2, num_workers=2, shuffle=True, pin_mem=True, drop_last=True, world_size=1, global_rank=0, history_length=3):
    train_dataset = LiberoDataset(dataset_path=dataset_path, processor=processor, chunk_length=chunk_length, history_length=history_length)
    sampler = DistributedSampler(train_dataset, shuffle=shuffle, num_replicas=world_size, rank=global_rank)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, num_workers=num_workers,
                                 sampler=sampler, pin_memory=pin_mem, drop_last=drop_last, persistent_workers=True)
    return train_dataloader

# def build_libero_agent(processor, use_ac=True, history_length=3, action_size=7, chunk_length=6):
#     agent = LiberoAgent(processor, use_ac, history_length=history_length, action_size=action_size, chunk_length=chunk_length)
#     return agent

def build_libero_engine(dataset_path, img_size=224, # processor
                        history_length=2, # dataloader
                        chunk_length=6, batch_size=2, num_workers=2, # dataloader
                        shuffle=True, pin_mem=True, drop_last=True, # dataloader
                        world_size=1, global_rank=0, # dataloader
                        use_ac=True, # agent
                        **kwargs):
    dataset_statistics = build_dataset_statistics(dataset_path)
    processor = build_libero_processor(dataset_statistics, img_size=img_size, training=True)
    train_dataloader = build_libero_dataloader(dataset_path, processor=processor,
                                               chunk_length=chunk_length, history_length=history_length,
                                               batch_size=batch_size, num_workers=num_workers,
                                               shuffle=shuffle, pin_mem=pin_mem, drop_last=drop_last,
                                               world_size=world_size, global_rank=global_rank)
    processor = build_libero_processor(dataset_statistics, img_size=img_size, training=False)
    agent = LiberoAgent(processor=processor, use_ac=use_ac, history_length=history_length, chunk_length=chunk_length)

    return train_dataloader, agent

# simulation env
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv, SubprocVectorEnv
import imageio

EPS = 1e-5
LIBERO_DATASETS = {
    "libero_goal": ["libero_goal"],
    "libero_object": ["libero_object"],
    "libero_spatial": ["libero_spatial"],
    "libero_10": ["libero_10"],
    "libero_90": ["libero_90"],
    # "libero30": ["libero_goal", "libero_object", "libero_spatial"],
    # "libero130": ["libero_goal", "libero_object", "libero_spatial", "libero_10", "libero_90"]
}
LIBERO_DATASETS_HORIZON = {
    "libero_goal": 300,
    "libero_object": 300,
    "libero_spatial": 300,
    "libero_10": 600,
    "libero_90": 150,
    "libero30": 300,
    "libero130": 150,
}

benchmark_dict = benchmark.get_benchmark_dict()

class LIBEROEval():
    def __init__(self, task_suite_name: str, use_ac = True,
                obs_key: list=['agentview_image', 'robot0_eye_in_hand_image', 'robot0_gripper_qpos', 'robot0_eef_pos', 'robot0_eef_quat'],
                data_statistics: dict=None, logger = None, eval_horizon: int=600, camera_heights=256, camera_widths=256,
                num_episodes: int=10, eval_freq: int=10, seed: int=42, rank: int=0, history_length: int=3,):
        self.task_suite_name = task_suite_name
        self.task_list = LIBERO_DATASETS[self.task_suite_name]
        self.task_suite_list = [benchmark_dict[task]() for task in self.task_list]
        self.obs_key = obs_key
        self.data_statistics = data_statistics
        self.eval_horizon = eval_horizon
        self.num_episodes = num_episodes
        self.eval_freq = eval_freq
        self.logger = logger
        self.seed = seed
        self.rank = rank
        self.use_ac = use_ac
        self.camera_heights = camera_heights
        self.camera_widths = camera_widths
        self.history_length = history_length

    def _make_dir(self, save_path):
        if self.rank == 0:
            task_suite_name = self.task_suite_name
            path = os.path.join(save_path, task_suite_name)
            if not os.path.exists(path):
                os.makedirs(path)
            self.base_dir = path

    def _init_env(self, task_suite, task_id: int=0):
        # get task information and env args
        task = task_suite.get_task(task_id)
        # task_name = task.name
        task_description = task.language
        task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

        # step over the environment
        device_id = int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0"))
        env_args = {
            "bddl_file_name": task_bddl_file,
            "camera_heights": self.camera_heights,
            "camera_widths": self.camera_widths,
            "render_gpu_device_id": device_id,
        }
        # init the subprocess vector environment
        env_num = self.num_episodes
        env = SubprocVectorEnv([lambda: OffScreenRenderEnv(**env_args) for _ in range(env_num)])

        # environment reset
        env.seed(self.seed)
        env.reset()
        init_states = task_suite.get_task_init_states(task_id) # for benchmarking purpose, we fix the a set of initial states
        init_state_id = np.arange(self.num_episodes) % init_states.shape[0]
        obs = env.set_init_state(init_states[init_state_id])

        # return the environment
        env_dict = {}
        env_dict['env'] = env
        env_dict['language_instruction'] = task_description
        env_dict['obs'] = obs

        return env_dict

    def _log_results(self, metrics: dict, steps: int):
        if self.logger is None:
            # just print out and save the results and pass
            print(metrics)
            save_name = os.path.join(self.base_dir, 'results.json')
            for log in metrics.keys():
                with open(save_name, 'a+') as f:
                    line = json.dumps(metrics)
                    if log.startswith('summary'):
                        line = line +'\n'
                    f.write(line+'\n')
        else:
            # log the results to the logger
            self.logger.log_metrics(metrics, steps)
            self.logger.save_metrics(metrics, steps, self.base_dir)

    def raw_obs_to_stacked_obs(self, obs, lang):
        env_num = len(obs)
        data = {
            "obs": {},
            "lang": lang,
        }
        for key in self.obs_key:
            data["obs"][key] = []
        for i in range(env_num):
            for key in self.obs_key:
                data['obs'][key].append(obs[i][key])
        for key in data['obs']:
            data['obs'][key] = np.stack(data['obs'][key])
        return data


    def _rollout(self, task_suite, policy, task_id: int=0):
        """
        rollout N episodes in parallel, where N = self.num_episodes
        """

        if self.use_ac:
            policy._init_action_chunking(eval_horizon=self.eval_horizon, num_samples=self.num_episodes)

        env = self._init_env(task_suite, task_id)
        lang = env['language_instruction']
        obs = env['obs']

        for t in range(5):
            init_action = np.array([[0.,0.,0.,0.,0.,0.,-1.]]).repeat(self.num_episodes, axis=0)
            obs, reward, done, info = env['env'].step(init_action)

        images = []
        succeed = np.zeros(self.num_episodes, dtype=bool)
        # for t in tqdm(range(self.eval_horizon), desc=f'{lang}'):
        env_inst = env['env']
        lang_instruction = [lang] * self.num_episodes
        infer_t = 0
        for t in range(self.eval_horizon):
            start = time.perf_counter()
            # get current state (stack only needed keys; avoid extra dict allocations)
            agent_view = np.stack([o['agentview_image'] for o in obs], axis=0)[:, ::-1, ::-1, :]
            wrist_view = np.stack([o['robot0_eye_in_hand_image'] for o in obs], axis=0)
            proprios = np.array([
                np.concatenate((o['robot0_gripper_qpos'], o['robot0_eef_pos'], o['robot0_eef_quat']), axis=0)
                for o in obs
            ], dtype=np.float32)
            # get action
            action = policy.get_action(agent_view, wrist_view, proprios, lang_instruction, t)
            # record the video
            B, H, W, C = agent_view.shape
            # step
            obs, reward, done, info = env_inst.step(action)
            infer_t += time.perf_counter() - start
            images.append(agent_view.reshape(B * H, W, C))

            # Track true success independent of termination flags
            succ_flags = np.array(env['env'].check_success(), dtype=bool)
            succeed |= succ_flags
            if done.all():
                print('Mean inference time',infer_t / (t + 1))
                break

        grid_size = int(np.ceil(np.sqrt(self.num_episodes)))
        grid_images = []

        statuses = ["O" if s else "X" for s in succeed]
        for frame_idx in range(len(images)):
            frame = images[frame_idx]  # Shape: (B*H, W, C)
            B, H, W, C = self.num_episodes, frame.shape[0] // self.num_episodes, frame.shape[1], frame.shape[2]
            episode_frames = frame.reshape(B, H, W, C)
            num_rows = int(np.ceil(B / grid_size))
            grid_frame = np.zeros((num_rows * H, grid_size * W, C), dtype=episode_frames.dtype)
            for i in range(B):
                row = i // grid_size
                col = i % grid_size
                episode_frame = episode_frames[i].copy()
                status = succeed[i]
                color = (0, 255, 0) if status else (255, 0, 0)  # Green for success, Red for fail
                cv2.putText(episode_frame, statuses[i], (10, 30), cv2.FONT_HERSHEY_TRIPLEX, 1, color, 2, cv2.LINE_AA)
                grid_frame[row * H:(row + 1) * H, col * W:(col + 1) * W] = episode_frame
            grid_images.append(grid_frame)
        save_path = f'{self.base_dir}/{lang}.mp4'
        self._save_video(save_path, grid_images, done, fps=10)

        num_success = 0
        for k in range(self.num_episodes):
            num_success += int(succeed[k])
        avg_succ_rate = num_success / self.num_episodes
        metrics = {f'{self.task_suite_name}/{lang}': avg_succ_rate}
        self._log_results(metrics, self.step)
        env['env'].close()
        return avg_succ_rate

    def _save_video(self, save_path: str, images: list, done: list, fps=30):
        imageio.mimsave(save_path, images, fps=fps)

    def eval_episodes(self, policy, steps: int, save_path: str, task_lst: list):
        """
        rollout several episodes and log the mean episode return
        """
        self._make_dir(save_path)
        self.step = steps

        rews = []
        for task_suite in self.task_suite_list:
            for task_id in tqdm(range(len(task_suite.tasks)), desc="Evaluating..."):
                # if task_id not in task_lst:
                #     continue
                rews.append(self._rollout(task_suite, policy, task_id))
        eval_rewards = round(sum(rews) / len(rews), 2)
        metrics = {f'summary/{self.task_suite_name}/all': eval_rewards}
        self._log_results(metrics, self.step)
        return eval_rewards

    def close_env(self):
        for env in self.env:
            env['env'].close()

def eval_libero(policy, result_path, num_episodes=10, seed=42, task_lst=(0, 4, 6),
                task_suites="libero_10"):
    result_dict = {}
    for suite_name in task_suites:
        horizon = LIBERO_DATASETS_HORIZON[suite_name]
        evaluator = LIBEROEval(task_suite_name=suite_name,
                               eval_horizon=horizon,
                               num_episodes=num_episodes,
                               seed=seed,)
        eval_rewards = evaluator.eval_episodes(policy, 0, save_path=result_path, task_lst=task_lst)
        result_dict[suite_name] = eval_rewards
    results_file = f"{result_path}/results.json"
    results_existing = {}
    if os.path.exists(results_file):
        try:
            with open(results_file, "r") as f:
                results_existing = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            results_existing = {}

    results_existing.update(result_dict)

    with open(results_file, "w") as f:
        json.dump(results_existing, f, indent=4)
