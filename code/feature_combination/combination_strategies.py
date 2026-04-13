import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, List, Tuple


class FusionEmbeddings(nn.Module):
    """
    Fuse two embedding sets by first projecting them to a shared hidden dimension.

    Supported fusion methods:
    1. concat: concatenate projected embeddings
    2. add: weighted sum of projected embeddings
    """

    def __init__(self, dim_model1: int, dim_model2: int, hidden_dim: int):
        super().__init__()

        self.dim_model1 = dim_model1
        self.dim_model2 = dim_model2
        self.hidden_dim = hidden_dim

        self.proj1 = nn.Linear(dim_model1, hidden_dim)
        self.proj2 = nn.Linear(dim_model2, hidden_dim)

    def concat(self, emb1: torch.Tensor, emb2: torch.Tensor) -> torch.Tensor:
        """
        emb1: [batch_size, dim_model1]
        emb2: [batch_size, dim_model2]

        returns:
            fused: [batch_size, 2 * hidden_dim]
        """
        h1 = self.proj1(emb1)
        h2 = self.proj2(emb2)

        fused = torch.cat([h1, h2], dim=-1)
        return fused

    def add(self, emb1: torch.Tensor, emb2: torch.Tensor, alpha: float = 0.5, tol: float = 1e-9) -> torch.Tensor:
        """
        emb1: [batch_size, dim_model1]
        emb2: [batch_size, dim_model2]
        alpha: weight for embedding 1

        returns:
            fused: [batch_size, hidden_dim]
        """
        assert -tol <= alpha <= 1.0 + tol, f"alpha must be in [0, 1], got {alpha}"

        h1 = self.proj1(emb1)
        h2 = self.proj2(emb2)

        fused = alpha * h1 + (1 - alpha) * h2
        return fused


def load_embedding_dict(file_path: str) -> Dict[str, torch.Tensor]:
    """
    Load saved embeddings dictionary from .pt file.
    Expected format:
        {
            "image1.bmp": tensor([D]),
            "image2.bmp": tensor([D]),
            ...
        }
    """
    data = torch.load(file_path, map_location="cpu")

    if not isinstance(data, dict):
        raise ValueError(f"Expected a dictionary in {file_path}, got {type(data)}")

    return data


def align_embeddings(
    dino_dict: Dict[str, torch.Tensor],
    clip_dict: Dict[str, torch.Tensor]
) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
    """
    Keep only common image names and return aligned tensors.

    returns:
        common_keys: list[str]
        dino_tensor: [N, dino_dim]
        clip_tensor: [N, clip_dim]
    """
    common_keys = sorted(set(dino_dict.keys()) & set(clip_dict.keys()))

    if not common_keys:
        raise ValueError("No common image keys found between DINO and CLIP embeddings.")

    dino_list = []
    clip_list = []

    for key in common_keys:
        dino_emb = dino_dict[key]
        clip_emb = clip_dict[key]

        if dino_emb.ndim != 1:
            dino_emb = dino_emb.squeeze()
        if clip_emb.ndim != 1:
            clip_emb = clip_emb.squeeze()

        dino_list.append(dino_emb.float())
        clip_list.append(clip_emb.float())

    dino_tensor = torch.stack(dino_list)   # [N, dino_dim]
    clip_tensor = torch.stack(clip_list)   # [N, clip_dim]

    return common_keys, dino_tensor, clip_tensor


def l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / (x.norm(p=2, dim=-1, keepdim=True) + eps)


def build_labels(num_samples: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Label 1:
        left and right palms are separate classes
        person1-left = 0, person1-right = 1, person2-left = 2, person2-right = 3, ...

    Label 2:
        same person is one class
        person1 = 0, person2 = 1, ...

    Assumes:
        every 20 samples belong to one person
        first 10 = left
        next 10 = right
    """
    idx = torch.arange(num_samples)

    label2 = idx // 20
    label1 = 2 * (idx // 20) + ((idx % 20) >= 10).long()

    return label1, label2


if __name__ == "__main__":
    # ------------------------------------------------------------------
    # 1. Update these filenames to match your saved embedding files
    # ------------------------------------------------------------------
    dino_file = "../dinoV2_bmp_embeddings.pt"
    clip_file = "../hf-hub_timm_PE-Core-bigG-14-448_bmp_embeddings_2380.pt"

    # ------------------------------------------------------------------
    # 2. Load saved embedding dictionaries
    # ------------------------------------------------------------------
    dino_dict = load_embedding_dict(dino_file)
    clip_dict = load_embedding_dict(clip_file)
    
    common_keys = list(set(dino_dict.keys()) & set(clip_dict.keys()))

    # sort like "00001" -> 1
    # common_keys = sorted(common_keys, key=lambda x: int(x))[:2000]
    common_keys = sorted(common_keys, key=lambda x: int(x.split('.')[0]))[:2000]

    print(f"Using {len(common_keys)} samples")

    # ---------------------------------------------------
    # 3. Build tensors
    # ---------------------------------------------------
    dino_tensor = torch.stack([dino_dict[k].squeeze().float() for k in common_keys])
    clip_tensor = torch.stack([clip_dict[k].squeeze().float() for k in common_keys])

    print("DINO shape:", dino_tensor.shape)
    print("CLIP shape:", clip_tensor.shape)

    # ------------------------------------------------------------------
    # 3. Align by image filename
    # ------------------------------------------------------------------
    # image_names, dino_tensor, clip_tensor = align_embeddings(dino_dict, clip_dict)

    # print(f"Number of common images: {len(image_names)}")
    # print(f"DINO tensor shape: {dino_tensor.shape}")
    # print(f"CLIP tensor shape: {clip_tensor.shape}")

    # Optional: normalize raw embeddings before projection
    dino_tensor = l2_normalize(dino_tensor)
    clip_tensor = l2_normalize(clip_tensor)

    # ------------------------------------------------------------------
    # 4. Create fusion model
    # ------------------------------------------------------------------
    dino_dim = dino_tensor.shape[1]
    clip_dim = clip_tensor.shape[1]
    hidden_dim = 512

    fusion_model = FusionEmbeddings(
        dim_model1=dino_dim,
        dim_model2=clip_dim,
        hidden_dim=hidden_dim
    )

    fusion_model.eval()

    # ------------------------------------------------------------------
    # 5. Generate fused embeddings
    # ------------------------------------------------------------------
    with torch.no_grad():
        fused_concat = fusion_model.concat(dino_tensor, clip_tensor)         # [N, 1024]
        fused_add = fusion_model.add(dino_tensor, clip_tensor, alpha=0.5)    # [N, 512]

    print(f"Concat fused shape: {fused_concat.shape}")
    print(f"Add fused shape: {fused_add.shape}")

    # Optional: normalize fused outputs too
    fused_concat = l2_normalize(fused_concat)
    fused_add = l2_normalize(fused_add)

    # ------------------------------------------------------------------
    # 6. Build labels
    # ------------------------------------------------------------------
    label1, label2 = build_labels(len(common_keys))

    print(f"Label1 shape: {label1.shape}")
    print(f"Label2 shape: {label2.shape}")
    print("First 40 Label1:", label1[:40].tolist())
    print("First 40 Label2:", label2[:40].tolist())

    # ------------------------------------------------------------------
    # 7. Save fused features
    # ------------------------------------------------------------------
    torch.save(
        {
            # "image_names": image_names,
            "fused_embeddings": fused_concat,
            "label1": label1,
            "label2": label2,
            "fusion_type": "concat",
            "hidden_dim": hidden_dim,
        },
        "fused_concat_embeddings.pt"
    )

    torch.save(
        {
            # "image_names": image_names,
            "fused_embeddings": fused_add,
            "label1": label1,
            "label2": label2,
            "fusion_type": "add",
            "hidden_dim": hidden_dim,
            "alpha": 0.5,
        },
        "fused_add_embeddings.pt"
    )

    print("\nSaved:")
    print("- fused_concat_embeddings.pt")
    print("- fused_add_embeddings.pt")