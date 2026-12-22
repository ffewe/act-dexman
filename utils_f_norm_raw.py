import numpy as np
import torch
import os
import h5py
from torch.utils.data import TensorDataset, DataLoader

import IPython
e = IPython.embed

class EpisodicDataset(torch.utils.data.Dataset):
    def __init__(self, episode_ids, dataset_dir, camera_names, norm_stats,chunk_size):
        super(EpisodicDataset).__init__()
        self.episode_ids = episode_ids
        self.dataset_dir = dataset_dir
        self.camera_names = camera_names
        self.norm_stats = norm_stats
        self.chunk_size = chunk_size
        self.is_sim = None
        self.__getitem__(0) # initialize self.is_sim

    def __len__(self):
        return len(self.episode_ids)

    def __getitem__(self, index):
        sample_full_episode = False # hardcode

        episode_id = self.episode_ids[index]
        dataset_path = os.path.join(self.dataset_dir, f'episode_{episode_id + 1:04d}.hdf5')
        with h5py.File(dataset_path, 'r') as root:
            is_sim = root.attrs['sim']
            original_action_shape = root['/action'].shape
            episode_len = original_action_shape[0]
            #action_dim = original_action_shape[1]
            action_dim = 7

            if sample_full_episode:
                start_ts = 0
            else:
                start_ts = np.random.choice(episode_len)

            # observation at current timestep
            qpos = root['/observations/qpos'][start_ts][0:7]
            qvel = root['/observations/qvel'][start_ts][0:7]
            # force = root['/observations/force'][start_ts][0:6]
            force = root['/observations/contact_force'][start_ts][0:6]

            image_dict = dict()
            for cam_name in self.camera_names:
                image_dict[cam_name] = \
                    root[f'/observations/images/{cam_name}'][start_ts]

            # only take the future action chunk required by ACT
            end_ts = min(
                start_ts + self.chunk_size,
                episode_len
            )

            action = root['/action'][start_ts:end_ts,0:7]

            action_len = action.shape[0]

            self.is_sim = is_sim

            # always return fixed chunk_size
            padded_action = np.zeros(
                (self.chunk_size, action_dim),
                dtype=np.float32
            )

            padded_action[:action_len] = action

            is_pad = np.ones(
                self.chunk_size,
                dtype=np.bool_
            )

            is_pad[:action_len] = False
        # new axis for different cameras
        all_cam_images = []
        for cam_name in self.camera_names:
            all_cam_images.append(image_dict[cam_name])
        all_cam_images = np.stack(all_cam_images, axis=0)

        # construct observations
        image_data = torch.from_numpy(all_cam_images)
        qpos_data = torch.from_numpy(qpos).float()
        # Raw right wrist, without per-episode taring.
        force_data = torch.from_numpy(
            (force.astype(np.float32) - self.norm_stats["force_mean"]) / self.norm_stats["force_std"]
        )
        action_data = torch.from_numpy(padded_action).float()
        is_pad = torch.from_numpy(is_pad).bool()

        # channel last
        image_data = torch.einsum('k h w c -> k c h w', image_data)

        # normalize image and change dtype to float
        image_data = image_data / 255.0
        action_data = (action_data - self.norm_stats["action_mean"]) / self.norm_stats["action_std"]
        qpos_data = (qpos_data - self.norm_stats["qpos_mean"]) / self.norm_stats["qpos_std"]


        return image_data, qpos_data, force_data, action_data, is_pad

"""
def get_norm_stats(dataset_dir, num_episodes):
    all_qpos_data = []
    all_action_data = []
    for episode_idx in range(num_episodes):
        dataset_path = os.path.join(dataset_dir, f'episode_new{episode_idx}.hdf5')
        with h5py.File(dataset_path, 'r') as root:
            qpos = root['/observations/qpos'][()]
            qvel = root['/observations/qvel'][()]
            action = root['/action'][()]
        all_qpos_data.append(torch.from_numpy(qpos))
        all_action_data.append(torch.from_numpy(action))
    #all_qpos_data = torch.stack(all_qpos_data)
    #all_action_data = torch.stack(all_action_data)
    all_qpos_data = torch.cat(all_qpos_data)
    all_action_data = torch.cat(all_action_data)
    all_action_data = all_action_data

    # normalize action data
    action_mean = all_action_data.mean(dim=[0, 1], keepdim=True)
    action_std = all_action_data.std(dim=[0, 1], keepdim=True)
    action_std = torch.clip(action_std, 1e-2, np.inf) # clipping

    # normalize qpos data
    qpos_mean = all_qpos_data.mean(dim=[0, 1], keepdim=True)
    qpos_std = all_qpos_data.std(dim=[0, 1], keepdim=True)
    qpos_std = torch.clip(qpos_std, 1e-2, np.inf) # clipping

    stats = {"action_mean": action_mean.numpy().squeeze(), "action_std": action_std.numpy().squeeze(),
             "qpos_mean": qpos_mean.numpy().squeeze(), "qpos_std": qpos_std.numpy().squeeze(),
             "example_qpos": qpos}

    return stats

"""
def get_norm_stats(dataset_dir, num_episodes, episode_ids=None):

    all_qpos_data = []
    all_action_data = []

    all_force_data = []
    if episode_ids is None:
        episode_ids = range(num_episodes)
    for episode_idx in episode_ids:

        dataset_path = os.path.join(
            dataset_dir,
            f'episode_{episode_idx + 1:04d}.hdf5'
        )

        with h5py.File(dataset_path, 'r') as root:

            force = root['/observations/force'][:, :6]
            if force.shape[1] != 6 or not np.isfinite(force).all():
                raise ValueError(f"Invalid right wrist force in {dataset_path}")
            all_force_data.append(torch.from_numpy(force).float())

            qpos = root[
                '/observations/qpos'
            ][()][:,0:7]

            action = root[
                '/action'
            ][()][:,0:7]

        all_qpos_data.append(
            torch.from_numpy(qpos).float()
        )

        all_action_data.append(
            torch.from_numpy(action).float()
        )

    # variable-length episodes:
    # concatenate all timesteps
    all_qpos_data = torch.cat(
        all_qpos_data,
        dim=0
    )

    all_action_data = torch.cat(
        all_action_data,
        dim=0
    )

    # [total_timesteps, dim]
    action_mean = all_action_data.mean(
        dim=0,
        keepdim=True
    )

    action_std = all_action_data.std(
        dim=0,
        keepdim=True
    )

    action_std = torch.clip(
        action_std,
        1e-2,
        np.inf
    )

    qpos_mean = all_qpos_data.mean(
        dim=0,
        keepdim=True
    )

    qpos_std = all_qpos_data.std(
        dim=0,
        keepdim=True
    )

    qpos_std = torch.clip(
        qpos_std,
        1e-2,
        np.inf
    )

    raw_force = torch.cat(all_force_data, dim=0)
    force_mean = raw_force.mean(dim=0)
    force_std = raw_force.std(dim=0, unbiased=len(raw_force) > 1).clamp_min(1e-2)

    stats = {
        "force_mean": force_mean.numpy(),
        "force_std": force_std.numpy(),
        "action_mean":
            action_mean.numpy().squeeze(),

        "action_std":
            action_std.numpy().squeeze(),

        "qpos_mean":
            qpos_mean.numpy().squeeze(),

        "qpos_std":
            qpos_std.numpy().squeeze(),

        "example_qpos":
            qpos
    }

    return stats

def load_data(dataset_dir, num_episodes, camera_names, batch_size_train, batch_size_val,chunk_size):
    print(f'\nData from: {dataset_dir}\n')
    # obtain train test split
    train_ratio = 0.8
    shuffled_indices = np.random.permutation(num_episodes)
    train_indices = shuffled_indices[:int(train_ratio * num_episodes)]
    val_indices = shuffled_indices[int(train_ratio * num_episodes):]

    # Fit all statistics on training episodes only and reuse them for validation.
    norm_stats = get_norm_stats(dataset_dir, num_episodes, train_indices)

    # construct dataset and dataloader
    train_dataset = EpisodicDataset(train_indices, dataset_dir, camera_names, norm_stats,chunk_size)
    val_dataset = EpisodicDataset(val_indices, dataset_dir, camera_names, norm_stats,chunk_size)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size_train, shuffle=True, pin_memory=True, num_workers=1, prefetch_factor=1)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size_val, shuffle=True, pin_memory=True, num_workers=1, prefetch_factor=1)

    return train_dataloader, val_dataloader, norm_stats, train_dataset.is_sim


### env utils

def sample_box_pose():
    x_range = [0.0, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    cube_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    cube_quat = np.array([1, 0, 0, 0])
    return np.concatenate([cube_position, cube_quat])

def sample_insertion_pose():
    # Peg
    x_range = [0.1, 0.2]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    peg_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    peg_quat = np.array([1, 0, 0, 0])
    peg_pose = np.concatenate([peg_position, peg_quat])

    # Socket
    x_range = [-0.2, -0.1]
    y_range = [0.4, 0.6]
    z_range = [0.05, 0.05]

    ranges = np.vstack([x_range, y_range, z_range])
    socket_position = np.random.uniform(ranges[:, 0], ranges[:, 1])

    socket_quat = np.array([1, 0, 0, 0])
    socket_pose = np.concatenate([socket_position, socket_quat])

    return peg_pose, socket_pose

### helper functions

def compute_dict_mean(epoch_dicts):
    result = {k: None for k in epoch_dicts[0]}
    num_items = len(epoch_dicts)
    for k in result:
        value_sum = 0
        for epoch_dict in epoch_dicts:
            value_sum += epoch_dict[k]
        result[k] = value_sum / num_items
    return result

def detach_dict(d):
    new_d = dict()
    for k, v in d.items():
        new_d[k] = v.detach()
    return new_d

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
