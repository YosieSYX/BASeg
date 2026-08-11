import os

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.optim as optim
import torch.optim.lr_scheduler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from model import BASeg, load_pretrained_ckpt
from utils import *

print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
print("torch.cuda.is_available():", torch.cuda.is_available())
print("torch.cuda.device_count():", torch.cuda.device_count())

for i in range(torch.cuda.device_count()):
    print(f"GPU {i}: {torch.cuda.get_device_name(i)}")


def custom_collate(batch):
    raw_imgs = [item[0] for item in batch]
    data = torch.stack([item[1] for item in batch], dim=0)
    target = torch.stack([item[2] for item in batch], dim=0)
    return raw_imgs, data, target


def is_dist_avail_and_initialized():
    return dist.is_available() and dist.is_initialized()


def setup_distributed(rank, world_size):
    torch.cuda.set_device(rank)

    if world_size > 1:
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "12355"
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=world_size,
        )
        print(f"[Rank {rank}] Distributed initialized.")


def cleanup_distributed():
    if is_dist_avail_and_initialized():
        dist.destroy_process_group()


def create_model_and_optimizer(rank, world_size):
    device = torch.device(f"cuda:{rank}")

    net = BASeg(num_classes=N_CLASSES).to(device)
    net = load_pretrained_ckpt(net)

    if world_size > 1:
        net = DDP(net, device_ids=[rank], output_device=rank, find_unused_parameters=False)

    optimizer = optim.SGD(
        net.parameters(),
        lr=0.001,
        momentum=0.9,
        weight_decay=0.0005,
    )
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=[25, 35, 45], gamma=0.1)

    return net, optimizer, scheduler


def create_data_loaders(rank, world_size):
    train_set = dataset(train_ids, cache=CACHE)
    test_set = dataset(test_ids, cache=CACHE)

    if world_size > 1:
        train_sampler = DistributedSampler(
            train_set,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=False,
        )
    else:
        train_sampler = None

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        collate_fn=custom_collate,
        num_workers=4,
        pin_memory=True,
        drop_last=False,
    )

    # Validation/test loader should be non-distributed if only rank 0 evaluates
    test_loader = DataLoader(
        test_set,
        batch_size=1,
        shuffle=False,
        collate_fn=custom_collate,
        num_workers=4,
        pin_memory=True,
    )

    return train_loader, test_loader, train_sampler


def load_dino(rank):
    device = torch.device(f"cuda:{rank}")

    print(f"[Rank {rank}] Loading DINO processor...")
    processor = AutoImageProcessor.from_pretrained(
        "facebook/dinov3-vitl16-pretrain-sat493m"
    )

    print(f"[Rank {rank}] Loading DINO model...")
    dino_model = AutoModel.from_pretrained(
        "facebook/dinov3-vitl16-pretrain-sat493m"
    ).to(device)

    dino_model.eval()
    for p in dino_model.parameters():
        p.requires_grad = False

    print(f"[Rank {rank}] DINO loaded.")
    return processor, dino_model


@torch.no_grad()
def test(net, test_loader, processor, dino_model, rank=0):
    device = torch.device(f"cuda:{rank}")
    net.eval()
    dino_model.eval()

    all_preds = []
    all_gts = []

    for raw_imgs, data, target in tqdm(test_loader, leave=False, disable=(rank != 0)):
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        inputs = processor(images=list(raw_imgs), return_tensors="pt").to(device)
        outputs1 = dino_model(**inputs)
        features = outputs1.last_hidden_state

        output = net(data, features)
        pred = torch.argmax(output, dim=1)

        all_preds.append(pred[0].cpu().numpy())
        all_gts.append(target[0].cpu().numpy())

    all_preds_flat = np.concatenate([p.ravel() for p in all_preds])
    all_gts_flat = np.concatenate([g.ravel() for g in all_gts])

    score = metrics(all_preds_flat, all_gts_flat)
    return score, all_preds, all_gts


def train(
    net,
    optimizer,
    epochs,
    scheduler,
    train_loader,
    test_loader,
    processor,
    dino_model,
    rank=0,
    world_size=1,
    train_sampler=None,
    weights=WEIGHTS,
):
    device = torch.device(f"cuda:{rank}")
    weights = weights.to(device)

    iter_ = 0
    best_score = -1.0

    os.makedirs("./results", exist_ok=True)

    for e in range(1, epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(e)

        net.train()

        if rank == 0:
            print(f"\nEpoch {e}/{epochs}")

        for batch_idx, (raw_imgs, data, target) in enumerate(train_loader):
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                inputs = processor(images=list(raw_imgs), return_tensors="pt").to(device)
                outputs1 = dino_model(**inputs)
                features = outputs1.last_hidden_state

            output = net(data, features)
            loss = loss_calc(output, target, weights)

            loss.backward()
            optimizer.step()

            if iter_ % 100 == 0 and rank == 0:
                pred = np.argmax(output.detach().cpu().numpy()[0], axis=0)
                gt = target.detach().cpu().numpy()[0]
                print(
                    "Train (epoch {}/{}) [{}/{} ({:.0f}%)]\tLr: {:.6f}\tLoss: {:.6f}\tAccuracy: {:.2f}".format(
                        e,
                        epochs,
                        batch_idx,
                        len(train_loader),
                        100.0 * batch_idx / len(train_loader),
                        optimizer.param_groups[0]["lr"],
                        loss.item(),
                        accuracy(pred, gt),
                    )
                )

            iter_ += 1

            if iter_ % 500 == 0:
                if world_size > 1:
                    dist.barrier()

                if rank == 0:
                    model_for_eval = net.module if hasattr(net, "module") else net
                    val_score, _, _ = test(
                        model_for_eval,
                        test_loader,
                        processor,
                        dino_model,
                        rank=rank,
                    )
                    print(f"Validation Score: {val_score:.4f}")

                    if val_score > best_score:
                        save_path = f"./results/{MODEL}_epoch{e}_{val_score:.4f}.pt"
                        torch.save(model_for_eval.state_dict(), save_path)
                        print(f"Model saved to {save_path}")
                        best_score = val_score

                if world_size > 1:
                    dist.barrier()

        if scheduler is not None:
            scheduler.step()

        if world_size > 1:
            dist.barrier()

    if rank == 0:
        print("Training finished.")


def main_train(rank, world_size):
    setup_distributed(rank, world_size)

    try:
        net, optimizer, scheduler = create_model_and_optimizer(rank, world_size)
        train_loader, test_loader, train_sampler = create_data_loaders(rank, world_size)
        processor, dino_model = load_dino(rank)

        train(
            net=net,
            optimizer=optimizer,
            epochs=50,
            scheduler=scheduler,
            train_loader=train_loader,
            test_loader=test_loader,
            processor=processor,
            dino_model=dino_model,
            rank=rank,
            world_size=world_size,
            train_sampler=train_sampler,
            weights=WEIGHTS,
        )

    except Exception as e:
        print(f"[Rank {rank}] Error: {e}")
        raise

    finally:
        cleanup_distributed()


def main_test(rank, world_size, checkpoint_path):
    setup_distributed(rank, world_size)

    try:
        device = torch.device(f"cuda:{rank}")
        net, _, _ = create_model_and_optimizer(rank, world_size)

        if rank == 0:
            print(f"Loading checkpoint from {checkpoint_path}")

        state_dict = torch.load(checkpoint_path, map_location=device)
        net.load_state_dict(state_dict, strict=False)

        _, test_loader, _ = create_data_loaders(rank, world_size)
        processor, dino_model = load_dino(rank)

        model_for_eval = net.module if hasattr(net, "module") else net
        score, all_preds, all_gts = test(
            model_for_eval, test_loader, processor, dino_model, rank
        )

        if rank == 0:
            print(f"Test Score: {score:.4f}")

    except Exception as e:
        print(f"[Rank {rank}] Error during test: {e}")
        raise

    finally:
        cleanup_distributed()


def run_single_gpu():
    print("Running on single GPU")
    main_train(rank=0, world_size=1)


def run_multi_gpu(world_size):
    print(f"Running on {world_size} GPUs")
    mp.spawn(main_train, args=(world_size,), nprocs=world_size, join=True)


if __name__ == "__main__":
    num_gpus = torch.cuda.device_count()

    if num_gpus > 1:
        print(f"Found {num_gpus} GPUs. Starting multi-GPU training...")
        run_multi_gpu(num_gpus)
    elif num_gpus == 1:
        print("Found 1 GPU. Running single-GPU training...")
        run_single_gpu()
    else:
        raise RuntimeError("No GPU found. This script requires at least one CUDA device.")
