"""
Generate a large batch of samples from a super resolution model, given a batch
of samples from a regular model from image_sample.py.
"""

import argparse
import os
import inspect

import blobfile as bf
import numpy as np
import torch as th
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from guided_diffusion import dist_util, logger
from guided_diffusion.script_util import (
    # sr_model_and_diffusion_defaults,
    sr_create_model_and_diffusion,
    args_to_dict,
    add_dict_to_argparser,
)

class DiffusionFeatureMapper(nn.Module):
    def __init__(self, in_channels=512, hidden_channels=64, out_channels=3, dim=512):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        
        self.conv2 = nn.Conv2d(hidden_channels, 2* hidden_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(2 * hidden_channels)
        
        self.conv3 = nn.Conv2d(2 * hidden_channels, hidden_channels, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(hidden_channels)
        
        self.conv_1x1 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1, padding=0)
        
        self.fc = nn.Linear(hidden_channels, dim)
        
    def forward(self, x):

        # input x with comprise of features extracted from the middle layers of the pretrained U-Net model

        x = F.relu(self.bn1(self.conv1(x))) # map input channels using convolution layers to B x 64 x H x W
        x = F.relu(self.bn2(self.conv2(x))) # double the features channels to B x 128 x H x W (padding=1)
        x = F.relu(self.bn3(self.conv3(x))) # squeeze the channels again to B x 64 x H x W
        out = F.relu(self.conv_1x1(x)) # a 1x1 convolution for channel mixing: B × 64 × H × W
        
        out = F.adaptive_avg_pool2d(out, (1, 1)) # aggregate spatial information by averaging each channel: B × 64 × 1 × 1
        out = out.view(out.size(0), -1) # flattening: B × 64
        
        out = self.fc(out) # increase dimensions to B x 512 to match the recognition model embedding dimensions

        return out

# class FuseMultiTimeStepEmbeddings(nn.Module):
#     def __init__(self, T: int):
#         super().__init__()
#         self.logits = nn.Parameter(th.zeros(T))  # learnable

#     def forward(self, E):  # E: [B,T,D]
#         w = th.softmax(self.logits, dim=0)       # [T]
#         return (E * w[None, :, None]).sum(dim=1) # [B,D]


# def main():
#     args = create_argparser().parse_args()

#     dist_util.setup_dist()
#     logger.configure()

#     logger.log("creating model...")
#     model, diffusion = sr_create_model_and_diffusion(
#         **args_to_dict(args, palm_model_and_diffusion_defaults().keys())
#     )
#     model.load_state_dict(
#         dist_util.load_state_dict(args.model_path, map_location="cpu")
#     )
#     model.to(dist_util.dev())
#     if args.use_fp16:
#         model.convert_to_fp16()
#     model.eval()

#     logger.log("loading data...")
#     data = load_data_for_worker(args.base_samples, args.batch_size, args.class_cond)

#     logger.log("creating samples...")
#     all_images = []
#     while len(all_images) * args.batch_size < args.num_samples:
#         model_kwargs = next(data)
#         model_kwargs = {k: v.to(dist_util.dev()) for k, v in model_kwargs.items()}
        
#         t_list = list(range(1, 1000, 100))
#         features_t = []
#         for i in t_list:
#             model_output, middle_ft = model(x, t, **model_kwargs)
#             features_t.append(middle_ft)
            
#         mapper = DiffusionFeatureMapper(in_channels=middle_ft.shape(1))
#         embedding_t = [mapper(ft) for ft in features_t]
#         embeddding_stack = th.stack(embedding_t, dim=1)
#         embedding_fuse = embeddding_stack.mean(dim=1)
        

    #     sample_fn = (
    #         diffusion.p_sample_loop if not args.use_ddim else diffusion.ddim_sample_loop
    #     )
    #     sample = sample_fn(
    #         model,
    #         (args.batch_size, 3, args.large_size, args.large_size),
    #         clip_denoised=args.clip_denoised,
    #         model_kwargs=model_kwargs,
    #         progress=True
    #     )
    #     sample = ((sample + 1) * 127.5).clamp(0, 255).to(th.uint8)
    #     sample = sample.permute(0, 2, 3, 1)
    #     sample = sample.contiguous()

    #     all_samples = [th.zeros_like(sample) for _ in range(dist.get_world_size())]
    #     dist.all_gather(all_samples, sample)  # gather not supported with NCCL
    #     for sample in all_samples:
    #         all_images.append(sample.cpu().numpy())
    #     logger.log(f"created {len(all_images) * args.batch_size} samples")

    # arr = np.concatenate(all_images, axis=0)
    # arr = arr[: args.num_samples]
    # if dist.get_rank() == 0:
    #     shape_str = "x".join([str(x) for x in arr.shape])
    #     out_path = os.path.join(logger.get_dir(), f"samples_{shape_str}.npz")
    #     logger.log(f"saving to {out_path}")
    #     np.savez(out_path, arr)

    # dist.barrier()
    # logger.log("sampling complete")


def load_data_for_worker(base_samples, batch_size, class_cond):
    with bf.BlobFile(base_samples, "rb") as f:
        obj = np.load(f)
        image_arr = obj["arr_0"]
        if class_cond:
            label_arr = obj["arr_1"]
    rank = dist.get_rank()
    num_ranks = dist.get_world_size()
    buffer = []
    label_buffer = []
    while True:
        for i in range(rank, len(image_arr), num_ranks):
            buffer.append(image_arr[i])
            if class_cond:
                label_buffer.append(label_arr[i])
            if len(buffer) == batch_size:
                batch = th.from_numpy(np.stack(buffer)).float()
                batch = batch / 127.5 - 1.0
                # batch = batch / 256.0
                batch = batch.permute(0, 3, 1, 2)
                res = dict(low_res=batch)
                if class_cond:
                    res["y"] = th.from_numpy(np.stack(label_buffer))
                yield res
                buffer, label_buffer = [], []


def diffusion_defaults():
    """
    Defaults for image and classifier training.
    """
    return dict(
        learn_sigma=False,
        diffusion_steps=1000,
        noise_schedule="linear",
        timestep_respacing="",
        use_kl=False,
        predict_xstart=False,
        rescale_timesteps=False,
        rescale_learned_sigmas=False,
    )


def model_and_diffusion_defaults():
    """
    Defaults for image training.
    """
    res = dict(
        image_size=128,
        num_channels=128,
        num_res_blocks=2,
        num_heads=4,
        num_heads_upsample=-1,
        num_head_channels=-1,
        attention_resolutions="16,8",
        channel_mult="",
        dropout=0.0,
        class_cond=False,
        use_checkpoint=False,
        use_scale_shift_norm=True,
        resblock_updown=False,
        use_fp16=False,
        use_new_attention_order=False,
        return_features=False
    )
    res.update(diffusion_defaults())
    return res


def palm_model_and_diffusion_defaults():
    res = model_and_diffusion_defaults()
    res["large_size"] = 128
    res["small_size"] = 128
    res["in_channels"] = 6
    res["out_channels"] = 3
    res["use_image_recon_loss"] = False
    arg_names = inspect.getfullargspec(sr_create_model_and_diffusion)[0]
    for k in res.copy().keys():
        if k not in arg_names:
            del res[k]
    return res

def create_argparser():
    defaults = dict(
        clip_denoised=True,
        num_samples=10000,
        batch_size=16,
        use_ddim=False,
        base_samples="",
        model_path="",
    )
    defaults.update(palm_model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser
    

# if __name__ == "__main__":
#     main()
