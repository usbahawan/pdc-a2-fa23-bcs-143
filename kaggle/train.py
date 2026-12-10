#!/usr/bin/env python3
"""PDC Assignment-2 (FA23-BCS-143) - Food-101 training / retraining on Kaggle (GPU T4 x2).

Two cases (decided by whether the checkpoint dataset already holds a model.pt):
  * First run  : ImageNet-pretrained ResNet-50, trained on ALL of train.txt for 15-20 epochs with
                 DistributedDataParallel on every GPU (one process per GPU, NCCL all-reduce).
                 Before that, one epoch is timed on a single GPU so the 1-GPU vs 2-GPU speedup
                 can be reported.
  * Later runs : load model.pt from the checkpoint dataset and train 5 more epochs on the new
                 batch rows (class taken from the `label` column) + 30,000 random train.txt images.
Accuracy is always top-1 accuracy on test.txt (never trained on).
Writes /kaggle/working/model.pt and /kaggle/working/metrics.json (read by the web app).
"""
import os
os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")  # never initialise CUDA in the parent before fork

import csv, json, math, random, socket, subprocess, sys, time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
import torchvision
import torchvision.transforms as T
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

# ------------------------------------------------------------------ student config
STUDENT_ID = "FA23-BCS-143"
ROLL = "fa23-bcs-143"
SPLIT_SEED = 351661570          # config/FA23-BCS-143.json -> seed
TRAIN_FRAC, TEST_FRAC = 0.70, 0.20

# ------------------------------------------------------------------ set by Jenkins before each push
MODEL_VERSION = "build-0"
EXPECTED_BATCH = "none"

# ------------------------------------------------------------------ hyper-parameters
FIRST_TARGET_MIN = 55            # aim for ~1 h of 2-GPU training in the first run
FIRST_EPOCHS = (15, 20)          # allowed epoch range for the first run
FIRST_LR = 0.05                  # SGD lr for a global batch of 256
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA = 30000
RETRAIN_LR = 0.005
PER_GPU_BATCH = 128
WEIGHT_DECAY = 5e-5
TRAIN_SIZE, TEST_RESIZE, TEST_SIZE = 176, 256, 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

INPUT, OUT, TMP = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/pdc")
T0 = time.time()


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *a, flush=True)


# ------------------------------------------------------------------ locating the inputs
def find_dir(pred, max_depth=5):
    """Breadth-first search under /kaggle/input (never descends into image folders)."""
    frontier = [INPUT]
    for _ in range(max_depth + 1):
        nxt = []
        for d in frontier:
            if pred(d):
                return d
            if d.name == "images":
                continue
            try:
                nxt += sorted(c for c in d.iterdir() if c.is_dir())
            except OSError:
                pass
        frontier = nxt
    return None


def make_split(food):
    """Same algorithm as split.py (Appendix A) -> identical train.txt / test.txt."""
    meta = food / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip():
                per[l.strip().split("/")[0]].append(l.strip())
    train, test = [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(SPLIT_SEED * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * TRAIN_FRAC), round(len(ids) * (TRAIN_FRAC + TEST_FRAC))
        train += ids[:a]
        test += ids[a:b]
    return sorted(classes), train, test


def count_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
        return sum(1 for l in out.splitlines() if l.startswith("GPU "))
    except FileNotFoundError:
        return 0


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


# ------------------------------------------------------------------ data
class FoodDS(Dataset):
    """Returns uint8 CHW tensors; normalisation happens on the GPU."""

    def __init__(self, root, items, train):
        self.root, self.items, self.train = Path(root), items, train
        if train:
            self.tf = T.Compose([T.RandomResizedCrop(TRAIN_SIZE, scale=(0.25, 1.0)), T.RandomHorizontalFlip()])
        else:
            self.tf = T.Compose([T.Resize(TEST_RESIZE), T.CenterCrop(TEST_SIZE)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rel, y = self.items[i]
        im = Image.open(self.root / "images" / f"{rel}.jpg")
        if self.train:
            im.draft("RGB", (TRAIN_SIZE, TRAIN_SIZE))   # JPEG DCT down-scaling: ~3x faster decode
        im = self.tf(im.convert("RGB"))
        return torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1), y


def gpu_norm(x, dev):
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    x = x.to(dev, non_blocking=True).float().div_(255).sub_(mean).div_(std)
    return x.contiguous(memory_format=torch.channels_last)


def build_model(n_classes, init):
    if init == "imagenet":
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    else:
        m = torchvision.models.resnet50(num_classes=n_classes)
        m.load_state_dict(torch.load(init, map_location="cpu", weights_only=False)["state_dict"])
    return m


# ------------------------------------------------------------------ one training process per GPU
def train_worker(rank, world, cfg):
    torch.manual_seed(1234 + rank)
    torch.backends.cudnn.benchmark = True
    if world > 1:
        os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(cfg["port"])
        dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")

    model = build_model(cfg["n_classes"], cfg["init"]).to(dev).to(memory_format=torch.channels_last)
    if world > 1:
        model = DDP(model, device_ids=[rank])

    ds = FoodDS(cfg["root"], cfg["items"], train=True)
    sampler = DistributedSampler(ds, world, rank, shuffle=True, seed=1234, drop_last=True) if world > 1 else None
    loader = DataLoader(ds, batch_size=PER_GPU_BATCH, shuffle=sampler is None, sampler=sampler,
                        num_workers=cfg["workers"], pin_memory=True, drop_last=True,
                        persistent_workers=True, prefetch_factor=4)

    epochs, steps = cfg["epochs"], cfg["epochs"] * len(loader)
    warm = min(cfg["warmup"], max(1, steps // 10))
    lr = cfg["lr"] * PER_GPU_BATCH * world / 256           # linear scaling rule
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.SGD([{"params": decay, "weight_decay": WEIGHT_DECAY},
                           {"params": no_decay, "weight_decay": 0.0}], lr=lr, momentum=0.9, nesterov=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda")
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    if rank == 0:
        log(f"[{cfg['tag']}] world_size={world} epochs={epochs} images={len(ds)} "
            f"steps/epoch={len(loader)} global_batch={PER_GPU_BATCH * world} lr={lr:.4f}")
    times = []
    for ep in range(epochs):
        if sampler is not None:
            sampler.set_epoch(ep)
        model.train()
        loss_sum = torch.zeros((), device=dev)
        correct = torch.zeros((), device=dev)
        seen = 0
        torch.cuda.synchronize()
        t = time.time()
        for x, y in loader:
            x, y = gpu_norm(x, dev), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
                loss = crit(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.detach() * y.size(0)
            correct += (out.argmax(1) == y).sum()
            seen += y.size(0)
        torch.cuda.synchronize()
        times.append(time.time() - t)
        if rank == 0:
            log(f"[{cfg['tag']}] epoch {ep + 1:2d}/{epochs}  loss={loss_sum.item() / seen:.4f}  "
                f"train_acc={correct.item() / seen:.4f}  time={times[-1]:.1f}s  "
                f"throughput={seen * world / times[-1]:.0f} img/s")

    if rank == 0:
        if cfg.get("save"):
            torch.save({"state_dict": (model.module if world > 1 else model).state_dict()}, cfg["save"])
        json.dump({"epoch_times": times}, open(cfg["result"], "w"))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def run_training(world, cfg):
    cfg = dict(cfg, port=free_port())
    # fork: children inherit the image lists; the parent has not touched CUDA
    mp.start_processes(train_worker, args=(world, cfg), nprocs=world, join=True, start_method="fork")
    return json.load(open(cfg["result"]))["epoch_times"]


def evaluate(model_path, root, items, n_classes):
    dev = torch.device("cuda:0")
    model = build_model(n_classes, model_path).to(dev).to(memory_format=torch.channels_last).eval()
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    loader = DataLoader(FoodDS(root, items, train=False), batch_size=256,
                        num_workers=os.cpu_count() or 4, pin_memory=True)
    correct = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, y in loader:
            correct += (model(gpu_norm(x, dev)).argmax(1).cpu() == y).sum().item()
    return correct / len(items)


# ------------------------------------------------------------------ main
def main():
    TMP.mkdir(parents=True, exist_ok=True)
    log(f"student={STUDENT_ID} model_version={MODEL_VERSION} expected_batch={EXPECTED_BATCH}")
    log(f"torch={torch.__version__} torchvision={torchvision.__version__} cpus={os.cpu_count()}")
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout, flush=True)
    n_gpu = count_gpus()
    log(f"GPU count: {n_gpu}")
    if n_gpu == 0:
        raise SystemExit("No GPU attached - enable GPU T4 x2 for this kernel")

    food = find_dir(lambda d: (d / "meta" / "classes.txt").is_file() and (d / "images").is_dir())
    if food is None:
        raise SystemExit("Food-101 (meta/ + images/) not found under /kaggle/input")
    batch_dir = find_dir(lambda d: (d / "batch_name.txt").is_file())
    ckpt_dir = find_dir(lambda d: (d / "ckpt.txt").is_file())
    log(f"food-101: {food} | batch dataset: {batch_dir} | checkpoint dataset: {ckpt_dir}")

    classes, train, test = make_split(food)
    cidx = {c: i for i, c in enumerate(classes)}
    log(f"split: classes={len(classes)} train={len(train)} test={len(test)}")
    train_items = [(r, cidx[r.split("/")[0]]) for r in train]
    test_items = [(r, cidx[r.split("/")[0]]) for r in test]
    cpus = os.cpu_count() or 4

    # download the ImageNet weights once in the parent (cached for the child processes)
    torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)

    prev_model = ckpt_dir / "model.pt" if ckpt_dir and (ckpt_dir / "model.pt").is_file() else None
    tmp_model = TMP / "model_state.pt"
    base = dict(root=str(food), n_classes=len(classes), result=str(TMP / "result.json"))
    extra = {}

    if prev_model is None:
        # ---------------- FIRST RUN (Part-I) ----------------
        log("=== FIRST RUN: no saved model -> ImageNet ResNet-50 on all of train.txt ===")
        if n_gpu < 2:
            raise SystemExit(f"First run needs GPU T4 x2, but only {n_gpu} GPU(s) are attached")
        t1 = run_training(1, dict(base, tag="1-GPU timing", items=train_items, epochs=1, init="imagenet",
                                  lr=FIRST_LR, warmup=200, workers=cpus, save=None))[0]
        log(f"1-GPU epoch time: {t1:.1f}s")
        est = t1 / 1.8
        epochs = int(min(FIRST_EPOCHS[1], max(FIRST_EPOCHS[0], round(FIRST_TARGET_MIN * 60 / est))))
        log(f"estimated {n_gpu}-GPU epoch {est:.0f}s -> training {epochs} epochs")
        t_start = time.time()
        times = run_training(n_gpu, dict(base, tag=f"{n_gpu}-GPU DDP", items=train_items, epochs=epochs,
                                         init="imagenet", lr=FIRST_LR, warmup=500,
                                         workers=max(2, cpus // n_gpu), save=str(tmp_model)))
        trained_on_batch, gpus = "none", n_gpu
        extra = dict(run_type="first", epochs=epochs, train_images=len(train_items),
                     epoch_time_1gpu_s=round(t1, 1), epoch_time_2gpu_s=round(times[0], 1),
                     epoch_time_2gpu_mean_s=round(sum(times) / len(times), 1),
                     speedup_2gpu=round(t1 / times[0], 2), ddp_train_minutes=round((time.time() - t_start) / 60, 1))
    else:
        # ---------------- RETRAIN (Part-II) ----------------
        log(f"=== RETRAIN: loading {prev_model} ===")
        prev = json.load(open(ckpt_dir / "metrics.json"))
        if batch_dir is None:
            raise SystemExit("batch dataset not mounted")
        batch_name = (batch_dir / "batch_name.txt").read_text().strip()
        if EXPECTED_BATCH != "none" and batch_name != EXPECTED_BATCH:
            raise SystemExit(f"batch dataset holds '{batch_name}' but Jenkins pushed '{EXPECTED_BATCH}'")
        batch_items, skipped = [], 0
        with open(batch_dir / "batch.csv", newline="") as f:
            for row in csv.DictReader(f):
                rel, lab = row["image_id"].strip(), row["label"].strip()
                if lab in cidx and (food / "images" / f"{rel}.jpg").is_file():
                    batch_items.append((rel, cidx[lab]))      # class always taken from `label`
                else:
                    skipped += 1
        log(f"batch {batch_name}: {len(batch_items)} rows used, {skipped} skipped")
        rehearsal = random.Random(f"{SPLIT_SEED}-{MODEL_VERSION}").sample(train_items, RETRAIN_EXTRA)
        items = batch_items + rehearsal
        t_start = time.time()
        times = run_training(n_gpu, dict(base, tag=f"retrain {n_gpu}-GPU DDP", items=items, epochs=RETRAIN_EPOCHS,
                                         init=str(prev_model), lr=RETRAIN_LR, warmup=100,
                                         workers=max(2, cpus // n_gpu), save=str(tmp_model)))
        trained_on_batch = batch_name
        gpus = prev["gpus"]                      # describe the FIRST full training run -> keep unchanged
        extra = dict(run_type="retrain", epochs=RETRAIN_EPOCHS, train_images=len(items),
                     batch_rows=len(batch_items), previous_accuracy=prev.get("accuracy"),
                     previous_model_version=prev.get("model_version"),
                     epoch_time_retrain_s=round(sum(times) / len(times), 1),
                     retrain_train_minutes=round((time.time() - t_start) / 60, 1),
                     first_run=prev.get("first_run", {}))

    log("evaluating top-1 accuracy on test.txt ...")
    acc = evaluate(str(tmp_model), food, test_items, len(classes))
    log(f"TEST ACCURACY = {acc:.4f}")

    kernel_minutes = round((time.time() - T0) / 60, 1)
    if extra["run_type"] == "first":
        train_minutes = kernel_minutes
        extra["first_run"] = dict(train_minutes=train_minutes, gpus=gpus, epochs=extra["epochs"],
                                  epoch_time_1gpu_s=extra["epoch_time_1gpu_s"],
                                  epoch_time_2gpu_s=extra["epoch_time_2gpu_s"], speedup_2gpu=extra["speedup_2gpu"])
    else:
        train_minutes = prev["train_minutes"]
        extra["retrain_kernel_minutes"] = kernel_minutes

    state = torch.load(tmp_model, map_location="cpu", weights_only=False)["state_dict"]
    torch.save({"state_dict": state, "classes": classes, "arch": "resnet50", "resize": TEST_RESIZE,
                "crop": TEST_SIZE, "mean": MEAN, "std": STD, "model_version": MODEL_VERSION}, OUT / "model.pt")
    metrics = {"accuracy": round(acc, 4), "model_version": MODEL_VERSION, "trained_on_batch": trained_on_batch,
               "gpus": gpus, "train_minutes": train_minutes, "student_id": STUDENT_ID,
               "test_images": len(test_items), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra}
    json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2)
    print(json.dumps(metrics, indent=2), flush=True)
    log("done")


if __name__ == "__main__":
    main()
