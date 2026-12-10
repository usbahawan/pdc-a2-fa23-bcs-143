# PDC Assignment-2 — FA23-BCS-143 (Usbah Saleem)

Food-101 classifier trained on **Kaggle GPU T4 x2** (PyTorch DistributedDataParallel), served by a
**FastAPI** app in **Docker** on **AWS EC2**, and retrained/redeployed automatically by **Jenkins**
whenever a new data batch is pushed to `data/`.

| Item | Value |
|---|---|
| Roll number | FA23-BCS-143 |
| Dataset | Kaggle `dansbecker/food-101` (images stay on Kaggle) |
| Split | `python split.py config/FA23-BCS-143.json <food-101> .` → train=70,700, test=20,200 |
| Model | ImageNet-pretrained ResNet-50 (torchvision `IMAGENET1K_V2`), fine-tuned |
| Kaggle kernel | `usbahawan/fa23-bcs-143-food101-train` (script `kaggle/train.py`) |
| Kaggle datasets | `usbahawan/fa23-bcs-143-batch` (latest batch), `usbahawan/fa23-bcs-143-ckpt` (deployed model) |
| Docker Hub | `usbahawan/fa23-bcs-143-food101` (`:latest`, `:build-N`) |
| Jenkins job | `fa23-bcs-143-pipeline` (Freestyle, GitHub hook trigger) |

## Layout
```
config/FA23-BCS-143.json   personal config (seed + fractions)
split.py                   Appendix A split script (unchanged)
train.txt / test.txt       output of split.py
data/                      data batches (batch_XX.csv: image_id,label) – a push here triggers Jenkins
kaggle/train.py            training / retraining script run on Kaggle
kaggle/kernel-metadata.json
app/                       FastAPI web app (GET /accuracy, POST /predict)
Dockerfile
jenkins/build.sh           the Jenkins "Execute shell" build step
jenkins/initial_deploy.sh  one-time Part-I deployment of the first model
infra/ec2-setup.sh         EC2 user-data: Docker, Jenkins, Kaggle CLI
scripts/                   helpers (Jenkins job XML renderer, test-batch generator)
```

## Training (`kaggle/train.py`)
* **First run** (checkpoint dataset has no `model.pt`): one epoch is timed on **1 GPU**, then the
  model is trained on all of `train.txt` for 15–20 epochs with **DDP on 2 GPUs** (one process per
  GPU, NCCL gradient all-reduce, AMP fp16, channels-last). Train crops 176 px, test 256→224 center crop.
* **Retrain**: loads `model.pt` from the checkpoint dataset and trains 5 epochs on the batch rows
  (class from the `label` column) + 30,000 random `train.txt` images. `gpus` and `train_minutes`
  are copied from the first run.
* Accuracy = top-1 on `test.txt`. Output: `model.pt`, `metrics.json`.

## Web app
```
GET  /accuracy -> {"accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"}
POST /predict  -> multipart field "image" -> {"label", "confidence"}
```
Values come from `metrics.json` baked into the image next to `model.pt`.

## Pipeline (Jenkins `fa23-bcs-143-pipeline`)
1. `git diff --name-only HEAD~1 HEAD -- data/` → batch CSV (none → stop) → `kaggle datasets version` of the batch dataset, wait for `kaggle datasets status` = ready.
2. `kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4`.
3. Poll `kaggle kernels status` (waits while queued/running, up to 12 h; fails only on a Kaggle error).
4. `kaggle kernels output` → `model.pt`, `metrics.json`.
5. Gate: new accuracy vs `curl $APP_URL/accuracy` (0 if down). Better → docker build, push `:latest` + `:build-$BUILD_NUMBER`,
   `docker rm -f` + `docker run -d --restart always -p 8000:8000`, new checkpoint dataset version, **"model deployed"**;
   otherwise **"model rejected"**.
