import os
import json
import torch
import albumentations as A
from torch.utils.data import DataLoader, Subset
from datasets_custom.tcd_dataset import OAMTCDDataset


def _raw_to_tensor(config):
    """Transform minimal pour convertir l'image HWC en tenseur CHW sans normaliser."""
    return A.Compose([
        A.ToTensorV2(),
    ])


def compute_mean_std(dataloader):
    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_squared_sum = torch.zeros(3, dtype=torch.float64)
    num_pixels = 0

    for batch in dataloader:
        images = batch[0] if isinstance(batch, (tuple, list)) else batch

        if isinstance(images, dict):
            images = images["image"]

        if images.ndim == 3:
            images = images.unsqueeze(0)

        if images.size(1) != 3:
            continue

        images = images.to(torch.float64)
        if images.max() > 1.0:
            images = images / 255.0

        batch_samples = images.size(0)
        images = images.view(batch_samples, 3, -1)

        channel_sum += images.sum(dim=[0, 2])
        channel_squared_sum += (images ** 2).sum(dim=[0, 2])
        num_pixels += batch_samples * images.size(2)

    mean = channel_sum / num_pixels
    variance = (channel_squared_sum / num_pixels) - (mean ** 2)
    std = torch.clamp(variance, min=0.0).sqrt()

    return mean.to(torch.float32).tolist(), std.to(torch.float32).tolist()


def get_or_compute_stats(
    config,
    split="train",
    num_samples=None,
    cache_path="configs/dataset_stats.json",
    batch_size=1,
    num_workers=2,
):
    # 1. Récupération du nom depuis config et création de la clé (ex: "restor_tcd_train_30")
    dataset_name = config["data"]["dataset"]["dataset_name"]
    clean_name = dataset_name.replace("/", "_").replace("-", "_").lower()
    sample_tag = str(num_samples) if num_samples is not None else "full"
    cache_key = f"{clean_name}_{split}_{sample_tag}"

    # 2. Lecture du cache JSON s'il existe et n'est pas vide
    stats_cache = {}
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 0:
        with open(cache_path, "r", encoding="utf-8") as f:
            try:
                stats_cache = json.load(f)
            except json.JSONDecodeError:
                stats_cache = {}

        if cache_key in stats_cache:
            print(f"[Cache] Statistiques chargées depuis '{cache_path}' (clé : '{cache_key}')")
            return stats_cache[cache_key]["mean"], stats_cache[cache_key]["std"]

    # 3. Calcul uniquement si la clé est absente du cache
    print(f"[Calcul] Clé '{cache_key}' absente du cache. Calcul de mean et std en cours...")
    raw_dataset = OAMTCDDataset(
        config=config,
        split=split,
        transformGeometric=None,
        transformGraphic=_raw_to_tensor,
        transformMask=None,
    )

    if num_samples is not None:
        indices = range(min(num_samples, len(raw_dataset)))
        raw_dataset = Subset(raw_dataset, indices)

    raw_loader = DataLoader(
        raw_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    mean, std = compute_mean_std(raw_loader)

    # 4. Sauvegarde dans le fichier JSON
    if os.path.dirname(cache_path):
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    stats_cache[cache_key] = {"mean": mean, "std": std}

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(stats_cache, f, indent=4)

    print(f"[Cache] Statistiques sauvegardées dans '{cache_path}' sous la clé '{cache_key}'.")
    return mean, std