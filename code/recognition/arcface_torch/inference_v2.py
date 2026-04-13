import argparse
import os
import random
from itertools import combinations, product

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from backbones import get_model
from eval.verification import calculate_val, calculate_roc


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def is_image(p: str) -> bool:
    return os.path.splitext(p)[1].lower() in IMG_EXTS


def scan_identities(dataset_root: str):
    # dataset_root/<id>/*.jpg
    identities = {}
    for id_name in sorted(os.listdir(dataset_root)):
        # print(id_name)
        id_dir = os.path.join(dataset_root, id_name)
        if not os.path.isdir(id_dir):
            continue
        imgs = [
            os.path.join(id_dir, f)
            for f in sorted(os.listdir(id_dir))
            if is_image(os.path.join(id_dir, f))
        ]
        if len(imgs) >= 2:
            identities[id_name] = imgs
    return identities


@torch.no_grad()
def embed_image(net, path: str, image_size=(112, 112), device="cuda"):
    img = cv2.imread(path)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")

    img = cv2.resize(img, (image_size[1], image_size[0]))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.transpose(img, (2, 0, 1))  
    img = torch.from_numpy(img).unsqueeze(0).float().to(device) 

    img.div_(255).sub_(0.5).div_(0.5)

    feat = net(img)       
    feat = F.normalize(feat, dim=1)
    return feat.squeeze(0).cpu().numpy() 


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", required=True, default='/home/ajitvr/zahir.khan/abhishek/datasets/palmprint_eval/casia-v1', help="")
    ap.add_argument("--weight", required=True, help="e.g. output/model.pt")
    ap.add_argument("--network", default="r50")
    ap.add_argument("--embedding-size", type=int, default=512)
    ap.add_argument("--image-size", type=int, nargs=2, default=[112, 112], metavar=("H", "W"))
    ap.add_argument("--genuine-per-id", type=int, default=0, help="0 = all genuine pairs per id")
    ap.add_argument("--impostor-pairs", type=int, default=100000)
    ap.add_argument("--far-target", type=float, default=1e-1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    rng = random.Random(args.seed)

    # load model
    net = get_model(args.network, fp16=False, dropout=0.0, num_features=args.embedding_size)
    net.load_state_dict(torch.load(args.weight, map_location="cpu"), strict=True)
    net.eval().to(args.device)

    # scan dataset
    identities = scan_identities(args.dataset_root)
    if len(identities) < 2:
        raise SystemExit("Need >=2 identities, each with >=2 images.")

    # build pairs (genuine and impostor)
    pairs = []  # (img1_path, img2_path, issame_bool)

    for id_name, imgs in identities.items():
        all_genuine = list(combinations(imgs, 2))
        if args.genuine_per_id == 0 or args.genuine_per_id >= len(all_genuine):
            chosen = all_genuine
        else:
            chosen = rng.sample(all_genuine, k=args.genuine_per_id)
        for p1, p2 in chosen:
            pairs.append((p1, p2, True))

    id_list = list(identities.keys())
    # # sample impostor pairs
    for _ in range(args.impostor_pairs):
        id1, id2 = rng.sample(id_list, 2)
        p1 = rng.choice(identities[id1])
        p2 = rng.choice(identities[id2])
        pairs.append((p1, p2, False))

    # all pairs 
    # for id1, id2 in combinations(id_list, 2):
    #     for p1, p2 in product(identities[id1], identities[id2]):
    #         pairs.append((p1, p2, False))

    rng.shuffle(pairs)

    # compute embeddings
    emb_cache = {}
    def get_emb(p):
        if p not in emb_cache:
            emb_cache[p] = embed_image(net, p, tuple(args.image_size), args.device)
        return emb_cache[p]

    emb1 = np.stack([get_emb(p1) for (p1, _, _) in pairs], axis=0)
    emb2 = np.stack([get_emb(p2) for (_, p2, _) in pairs], axis=0)
    issame = np.asarray([s for (_, _, s) in pairs], dtype=bool)

    # compute TMR@FMR
    thresholds = np.arange(0, 4, 0.01) 
    tmr, tmr_std, fmr = calculate_val(
        thresholds, emb1, emb2, issame, far_target=args.far_target, nrof_folds=1
    )

    thresholds_roc = np.arange(0, 4, 0.01)
    tpr, fpr, acc = calculate_roc(
    thresholds_roc, emb1, emb2, issame, nrof_folds=1, pca=0
    )

    acc_mean = float(np.mean(acc))
    acc_std = float(np.std(acc))

    dataset_name = args.dataset_root
    print("Dataset: ", dataset_name.split('/')[-1])
    print(f"Pairs: {len(pairs)} (genuine={issame.sum()}, impostor={(~issame).sum()})")
    print(f"TAR @ FAR={args.far_target:.2e}: {tmr*100:.5f}%  (std={tmr_std:.5f})")
    print(f"Accuracy: {acc_mean*100:.5f}% (std={acc_std*100:.5f}%)")
    print()
    # print(f"Observed FAR: {fmr:.5e}")

if __name__ == "__main__":
    main()