# JustGRPO: setup notes, issues found, and fixes

Everything needed to get this repo running on a new GPU server. It lists every problem hit while setting it up on the first server and how each one was fixed, so a fresh clone takes minutes, not a day.

- **Upstream commit tested:** `1a2fddb` (2026-07-06, "Update README.md & Add LoRA support")
- **Reference server:** 4× RTX A6000 48 GB (PCIe only, no NVLink), AMD EPYC 7713, NVIDIA driver 535.309.01 (CUDA 12.2), Linux 6.8
- **Result:** evaluation works for all 4 tasks. Full fine-tuning (FSDP), LoRA (DDP, including checkpoint save and resume) and code training all run, **after two code bugs were fixed** (patch in [§1.2](#12-apply-the-two-code-fixes)).

**If you read nothing else:**

1. Install torch from the PyTorch CUDA index **before** `requirements.txt` ([§1.1](#11-clone-and-create-the-environment)).
2. Apply the patch in [§1.2](#12-apply-the-two-code-fixes), otherwise LoRA training and code training crash.
3. If multi-GPU runs hang with no error, set `NCCL_P2P_DISABLE=1` ([§1.3](#13-multi-gpu-check-nccl)).
4. On 48 GB GPUs, train with LoRA. Full fine-tuning needs 80 GB GPUs.
5. Every LoRA checkpoint save writes 17 GB, every 10 steps by default.

## Contents

1. [Quick setup on a new server](#1-quick-setup-on-a-new-server)
2. [Issues found and fixes](#2-issues-found-and-fixes)
3. [Sizing: memory, speed, disk](#3-sizing-memory-speed-disk)
4. [What was verified](#4-what-was-verified)
5. [Smoke-test scripts](#5-smoke-test-scripts)
6. [Exact package versions](#6-exact-package-versions)

---

## 1. Quick setup on a new server

### 1.0 Check the machine

```bash
nvidia-smi            # "CUDA Version" = newest CUDA the driver supports; GPU memory (full fine-tuning needs 80 GB GPUs, §3)
nvidia-smi topo -m    # "SYS" between GPUs (especially on AMD EPYC) => expect the NCCL hang, issue 2
df -h ~               # env 5.7 GB + model 16 GB + adapters 2 GB, then 17 GB per LoRA checkpoint save (§3)
```

### 1.1 Clone and create the environment

```bash
git clone https://github.com/LeapLabTHU/JustGRPO.git && cd JustGRPO
conda create -n justgrpo python=3.11 -y
conda activate justgrpo

# torch is NOT in requirements.txt (issue 1): install it first, from a CUDA build the driver supports.
# cu124 is verified on driver 535 ("CUDA Version: 12.2"); for a CUDA-11-only driver use .../whl/cu118 instead.
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# accelerate is unpinned upstream; 1.16.0 is the tested version
pip install "accelerate==1.16.0" -r requirements.txt
```

### 1.2 Apply the two code fixes

Skip this if your clone already has them, for example because you committed them to your fork. From the repo root:

````bash
git apply <<'PATCH'
diff --git a/data/local_sandbox.py b/data/local_sandbox.py
index 88cd985..cf85236 100644
--- a/data/local_sandbox.py
+++ b/data/local_sandbox.py
@@ -1,8 +1,11 @@
 # https://github.com/TIGER-AI-Lab/AceCoder/blob/main/data/inference/EvaluateInferencedCode.py
 
+import builtins
+import faulthandler
 import os
 import shutil
 import subprocess
+import sys
 import multiprocessing
 from multiprocessing import Pool, TimeoutError
 from typing import List, Optional
@@ -12,18 +15,20 @@ import numpy as np
 cwd = os.getcwd()
 cache_wd = cwd + "/cache"
 
-tmp_chmod = os.chmod
-tmp_fchmod = os.fchmod
-tmp_chdir = os.chdir
-tmp_rmdir = os.rmdir
-tmp_print = print
-tmp_rm_tree = shutil.rmtree
-tmp_unlink = os.unlink
-tmp_replace = os.replace
-tmp_getcwd = os.getcwd
-tmp_move = shutil.move
-tmp_popen = subprocess.Popen
-tmp_rename = os.rename
+# Everything reliability_guard() overrides. The guard runs inside the *training* process, so all of it
+# must be put back afterwards: e.g. a leftover `os.putenv = None` breaks every later `os.environ[...] = ...`
+# (accelerate's save_state does one), and a None entry in sys.modules breaks later imports.
+_MISSING = object()
+_GUARDED_ATTRS = {
+    builtins: ["exit", "quit", "print"],
+    os: ["system", "putenv", "remove", "removedirs", "rmdir", "fchdir", "setuid", "forkpty", "killpg",
+         "rename", "renames", "truncate", "replace", "unlink", "fchmod", "fchown", "chmod", "chown",
+         "chroot", "lchflags", "lchmod", "lchown", "getcwd", "chdir"],
+    shutil: ["rmtree", "move", "chown"],
+    subprocess: ["Popen"],
+}
+_GUARDED_MODULES = ["ipdb", "joblib", "resource", "psutil", "tkinter"]
+_originals = {(mod, name): getattr(mod, name, _MISSING) for mod, names in _GUARDED_ATTRS.items() for name in names}
 
 
 def run_single_test(func: str, test: str) -> int:
@@ -76,18 +81,21 @@ def get_successful_tests(
     if not should_execute(program=program, tests=tests):
         return [0] * test_length
 
+    saved_modules = {name: sys.modules.get(name, _MISSING) for name in _GUARDED_MODULES}
+    faulthandler_was_enabled = faulthandler.is_enabled()
     reliability_guard()
     results = []
 
-    with Pool(processes=num_workers) as pool:
-        async_results = [pool.apply_async(run_single_test, (program, test)) for test in tests]
-        for ar in async_results:
-            try:
-                results.append(ar.get(timeout=max_execution_time))
-            except TimeoutError:
-                results.append(0)
-
-    partial_undo_reliability_guard()
+    try:
+        with Pool(processes=num_workers) as pool:
+            async_results = [pool.apply_async(run_single_test, (program, test)) for test in tests]
+            for ar in async_results:
+                try:
+                    results.append(ar.get(timeout=max_execution_time))
+                except TimeoutError:
+                    results.append(0)
+    finally:
+        partial_undo_reliability_guard(saved_modules, faulthandler_was_enabled)
     return results
 
 
@@ -111,24 +119,22 @@ def should_execute(program: str, tests: List[str]) -> bool:
     return True
 
 
-def partial_undo_reliability_guard():
-    """Restore functions disabled by reliability_guard."""
-    import builtins
-
-    os.chmod = tmp_chmod
-    os.fchmod = tmp_fchmod
-    os.chdir = tmp_chdir
-    os.unlink = tmp_unlink
-    os.rmdir = tmp_rmdir
-    builtins.print = tmp_print
-
+def partial_undo_reliability_guard(saved_modules=None, faulthandler_was_enabled=False):
+    """Restore everything disabled by reliability_guard (it runs inside the training process)."""
+    for (mod, name), original in _originals.items():
+        if original is _MISSING:
+            if hasattr(mod, name):
+                delattr(mod, name)  # attribute the guard created, e.g. os.lchmod on Linux
+        else:
+            setattr(mod, name, original)
+    for name, module in (saved_modules or {}).items():
+        if module is _MISSING:
+            sys.modules.pop(name, None)
+        else:
+            sys.modules[name] = module
+    if faulthandler_was_enabled:
+        faulthandler.enable()
     os.chdir(cwd)
-    shutil.rmtree = tmp_rm_tree
-    shutil.move = tmp_move
-    subprocess.Popen = tmp_popen
-    os.replace = tmp_replace
-    os.getcwd = tmp_getcwd
-    os.rename = tmp_rename
 
 
 def reliability_guard(maximum_memory_bytes: Optional[int] = None):
diff --git a/train.py b/train.py
index c443b36..2b4ef87 100644
--- a/train.py
+++ b/train.py
@@ -207,6 +207,11 @@ def train(config: TrainConfig):
                     # --- Compute Loss ---
                     print(f"[Step {step+1}/{config.total_steps}] [Accum {accum_idx+1}/{config.grad_accumulation}] Computing loss...")
                     model.train()
+                    # The rollout above ran under no_grad inside this same autocast region, and autocast
+                    # caches bf16 copies of fp32 weights (e.g. PEFT's fp32 LoRA weights) without grad
+                    # history. Clear that cache, otherwise the loss below gets no gradient (LoRA crashes
+                    # with "element 0 of tensors does not require grad").
+                    torch.clear_autocast_cache()
                     for inputs in inputs_chunks:
                         logprob_loss(
                             model=model,
PATCH
git diff --stat    # expect: data/local_sandbox.py and train.py changed
````

If `git apply` refuses the patch, for example because upstream changed these files after commit `1a2fddb`, make the two changes by hand. Issues 3 and 4 below describe them; the `train.py` one is a single line.

### 1.3 Multi-GPU check (NCCL)

Create the scripts from [§5](#5-smoke-test-scripts) in `~/justgrpo_smoke/` first.

```bash
timeout 120 torchrun --nproc-per-node=4 ~/justgrpo_smoke/nccl_test.py   # prints "NCCL OK" when healthy
# Only if it hung (exit code 124), disable NCCL peer-to-peer for this env (issue 2) and re-run the test:
conda env config vars set NCCL_P2P_DISABLE=1 -n justgrpo
conda deactivate && conda activate justgrpo && echo $NCCL_P2P_DISABLE  # -> 1
```

### 1.4 Download the model, adapters and data

```bash
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("GSAI-ML/LLaDA-8B-Instruct")              # 16 GB (tested revision 08b83a6f)
snapshot_download("ankner/math-500", repo_type="dataset")   # MATH train/test splits
for t in ["GSM8K", "Math500", "Code"]:                       # released LoRA adapters, 0.67 GB each
    print(t, snapshot_download(f"nzl-thu/LLaDA-Instruct-JustGRPO-{t}-LoRA"))  # eval.py needs these local paths (issue 9)
EOF

# AceCode-Hard (code training data, the README's Google Drive file). Plain curl works, no gdown needed:
curl -L -o datasets/acecode_hard.jsonl \
  "https://drive.usercontent.google.com/download?id=1eyxdcLRiEI0Km9ohaGxah0hj53iUWuMA&export=download&confirm=t"
echo "1d40b4d092bedc990689148c464646a919964396b5f60593bf5ac1822a361721  datasets/acecode_hard.jsonl" | sha256sum -c
```

GSM8K downloads automatically the first time it's used. Hugging Face files go to `~/.cache/huggingface`; if the home disk is small, `export HF_HOME=/path/on/a/big/disk` (and add it to `~/.bashrc`) before downloading.

### 1.5 Smoke tests (about 15 minutes)

Run from the repo root. Times are from the reference server. The commands assume 4 GPUs: change every `4` to your GPU count. The checkpoint tests need about 55 GB of free disk until the final `rm`.

```bash
S=~/justgrpo_smoke
CUDA_VISIBLE_DEVICES="" python $S/test_cpu_pipeline.py   # data, graders, rewards, code harness: expect "15/15 passed"
CUDA_VISIBLE_DEVICES=0 python utils/generate.py           # expect "... 48 + 24 = 72 kilometers ..."
EVAL_LIMIT=16 torchrun --nproc-per-node=4 $S/eval_limited.py --task gsm8k \
  --ckpt_path GSAI-ML/LLaDA-8B-Instruct --output smoke_out/eval     # ~1.5 min, prints "gsm8k Accuracy: x/16"

# Full fine-tuning (FSDP): 2 steps, 8-token generations, random rewards, no checkpoint (~7 min)
RANDOM_REWARD=1 TRAIN_OVERRIDES='{"gen_length": 8, "gen_steps": 8, "repeat_times": 1, "grad_accumulation": 2, "total_steps": 2, "save_every": 1000, "output_dir": "smoke_out/fsdp"}' \
  accelerate launch --num_processes 4 --config_file configs/fsdp.yaml $S/train_smoke.py
# LoRA (plain DDP): 2 steps with a checkpoint after each (~2 min, writes 2 x 17 GB)
RANDOM_REWARD=1 TRAIN_OVERRIDES='{"lora": true, "learning_rate": 5e-5, "gen_length": 8, "gen_steps": 8, "repeat_times": 1, "grad_accumulation": 2, "total_steps": 2, "save_every": 1, "output_dir": "smoke_out/lora"}' \
  accelerate launch --num_processes 4 $S/train_smoke.py
# Resume from step 1: the "[Step 2/2] reward=..., grad=..." line must match the previous run exactly
RANDOM_REWARD=1 TRAIN_OVERRIDES='{"lora": true, "learning_rate": 5e-5, "gen_length": 8, "gen_steps": 8, "repeat_times": 1, "grad_accumulation": 2, "total_steps": 2, "save_every": 1, "output_dir": "smoke_out/lora", "resume_ckpt": "smoke_out/lora/training-state-000001"}' \
  accelerate launch --num_processes 4 $S/train_smoke.py
# Code training with the real sandbox reward, then a checkpoint save (~4 min)
TRAIN_OVERRIDES='{"lora": true, "learning_rate": 5e-5, "gen_length": 96, "gen_steps": 96, "repeat_times": 1, "grad_accumulation": 1, "total_steps": 1, "save_every": 1, "output_dir": "smoke_out/code", "dataset": "code", "code_data_path": "datasets/acecode_hard.jsonl"}' \
  accelerate launch --num_processes 4 $S/train_smoke.py
# The adapter that training wrote must load in eval.py
EVAL_LIMIT=4 torchrun --nproc-per-node=4 $S/eval_limited.py --task gsm8k --ckpt_path smoke_out/lora/ckpt-000002 --output smoke_out/eval

rm -rf smoke_out cache   # ~52 GB of test checkpoints; cache/ is the code sandbox's working directory
```

The training lines print `[smoke] ...` lines with the time and GPU memory of each rollout and loss phase, plus `max|dparam|` per optimizer step. That's a quick way to size a new server.

### 1.6 Real runs

```bash
# Evaluation. Base or full checkpoints: HF id or local dir. LoRA adapters: local dir only (issue 9).
torchrun --nproc-per-node=4 eval.py --task gsm8k --ckpt_path <ckpt> --gen_length 256 --steps 256 --block_length 32

# Training. Keep the global batch at 64 = num_gpus x grad_accum (the README assumes 8 GPUs x 8).
accelerate launch --num_processes 4 train.py --dataset gsm8k --grad_accum 16 --lora --total_steps 200        # LoRA, plain DDP
accelerate launch --num_processes 8 --config_file configs/fsdp.yaml train.py --dataset gsm8k --grad_accum 8  # full FT: 80 GB GPUs (issue 5)
```

Before a long run, check [§3](#3-sizing-memory-speed-disk): checkpoint size and `save_every` (issue 7), and hours per step (issue 6).

---

## 2. Issues found and fixes

| # | Issue | Type | Fix |
|---|---|---|---|
| 1 | `requirements.txt` has no torch, so pip pulls the newest torch, which may need a newer driver | setup | install torch from a matching CUDA index first |
| 2 | Multi-GPU runs hang forever (NCCL peer-to-peer with IOMMU on AMD EPYC) | server | `NCCL_P2P_DISABLE=1` |
| 3 | `train.py --lora` crashes: `element 0 of tensors does not require grad` | **bug** | `torch.clear_autocast_cache()` in `train.py` |
| 4 | Code training crashes at its first checkpoint save | **bug** | full state restore in `data/local_sandbox.py` |
| 5 | Full fine-tuning doesn't fit on 48 GB GPUs at the paper's settings | hardware | 80 GB GPUs, or LoRA |
| 6 | Training takes hours per optimizer step | inherent | plan for it (§3) |
| 7 | Checkpoints are huge (17 GB per LoRA save) and `save_every` has no flag | disk | edit `save_every`, prune `training-state-*` |
| 8 | AceCode-Hard is a manual Google Drive download | setup | `curl` command in §1.4 |
| 9 | `eval.py` can't take an HF repo id for a LoRA adapter | usage | pass the downloaded local directory |
| 10 | The README's global batch assumes 8 GPUs | usage | `--grad_accum = 64 / num_gpus` |

### Issue 1: torch is missing from `requirements.txt`

- **Symptom:** `pip install -r requirements.txt` installs torch only as a dependency of accelerate and peft, so you get PyPI's newest default build. That build may target a newer CUDA than the driver supports. Driver 535 tops out at CUDA 12.2.
- **Fix:** install torch first from the PyTorch index for a supported CUDA version, as in §1.1. These builds were verified on driver 535: cu121 (torch 2.5.1), cu124 (torch 2.6.0, used here) and cu126 (torch 2.7.1).

### Issue 2: multi-GPU runs hang (NCCL)

- **Symptom:** every multi-GPU job (`torchrun` or `accelerate launch`) hangs at its first collective with no error. Single-GPU runs work.
- **Cause:** on the reference server the IOMMU is on, the CPU is an AMD EPYC, and each GPU sits on its own PCIe root complex (`nvidia-smi topo -m` shows `SYS`). NCCL's direct GPU-to-GPU (P2P) transport hangs there.
- **Fix:** `NCCL_P2P_DISABLE=1`, set as a conda env variable so `conda activate justgrpo` applies it (§1.3). NCCL then goes through host memory: `nccl_test.py` measured ~3.1 GB/s for all-reduce and ~1.5 GB/s for all-gather, which makes FSDP communication-bound (issue 6).
- **Admin alternative (untested):** NCCL's troubleshooting guide suggests IOMMU passthrough (the `iommu=pt` kernel parameter) or turning off PCIe ACS. That re-enables P2P and gives faster transfers.
- Other conda envs on the same server need the same variable for multi-GPU work.

### Issue 3: LoRA training crashes on the first backward pass (bug, fixed in `train.py`)

- **Symptom:** `accelerate launch ... train.py --lora` fails at the first `Computing loss...` with `RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn`. Full fine-tuning is unaffected.
- **Cause:** in `train.py` the rollout and the loss run inside **one** `torch.autocast(bf16)` block. The rollout is `sample()`, decorated with `@torch.no_grad()`. Autocast caches the bf16 copy of every fp32 weight it casts until the outermost autocast block exits. PEFT keeps LoRA weights in fp32, so they are first cast during the no-grad rollout, and that copy is cached **without grad history**. The loss then reuses it, so no trainable parameter is in the graph and backward fails. Full fine-tuning is fine because its weights are already bf16, so nothing is cast or cached. This behavior is the same in torch 2.0.1, 2.5.1, 2.6.0 and 2.7.1.
- **Fix (+5 lines):** call `torch.clear_autocast_cache()` right after `model.train()`, before the loss loop.
- **Verified:** LoRA trains (grad norm 0.74, then 0.62), the largest LoRA weight change per step is exactly the 5e-5 learning rate (as expected from Adam), and save and resume work.

Minimal reproduction:

```python
import torch
lin = torch.nn.Linear(16, 16).cuda()              # fp32 leaf weight, like PEFT LoRA weights
x = torch.randn(2, 16, device="cuda")
with torch.autocast("cuda", dtype=torch.bfloat16):
    with torch.no_grad():
        lin(x)                                     # rollout (no grad) caches a grad-less bf16 copy
    print(lin(x).requires_grad)                    # False: the loss would get no gradient
    torch.clear_autocast_cache()
    print(lin(x).requires_grad)                    # True
```

### Issue 4: code training crashes at its first checkpoint save (bug, fixed in `data/local_sandbox.py`)

- **Symptom:** `train.py --dataset code` trains, then crashes at its first save with `TypeError: 'NoneType' object is not callable`. The error comes from `os.environ[key] = ...` inside `accelerator.save_state()`: accelerate 1.16's `is_cuda_available()` sets an environment variable.
- **Cause:** the code reward runs AceCoder's sandbox **inside the training process**. Before forking the test workers, `reliability_guard()` overrides 31 attributes: `print` becomes a no-op and the other 30, including `os.putenv`, `os.remove`, `os.system` and `builtins.exit`, become `None`. It also poisons `sys.modules` entries such as `psutil` and `resource`. `partial_undo_reliability_guard()` restored only 12 of them. With `os.putenv` left as `None`, every later write to `os.environ` raises.
- **Fix:** snapshot everything the guard touches at import time, then restore all of it after each sandbox run, in a `finally` block: the attributes, the `sys.modules` entries, faulthandler and the working directory.
- **Verified:** sandbox rewards are unchanged on the test cases, the process state is fully restored, and code training runs through the checkpoint save.

### Issue 5: full fine-tuning doesn't fit on 48 GB GPUs at the paper's settings

- With `mixed_precision: bf16`, accelerate **upcasts the FSDP parameters to fp32**: the log shows fp32 flat params, and the released full checkpoint is 32 GB. On 4 GPUs that means 7.5 GiB of params, 7.5 GiB of grads and 14.9 GiB of Adam state per GPU.
- During gradient accumulation, FSDP's `no_sync()` keeps **unsharded** bf16 gradients, another 14.9 GiB per GPU no matter how many GPUs you have.
- The rollout's `generate()` builds float64 Gumbel noise over the full logits (8 × ~400 tokens × 126,464 vocabulary), a transient of ~13–16 GiB at `gen_length` 256.
- **Measured** on 4× A6000: 37.3 GiB allocated during accumulation before any rollout memory, and an nvidia-smi peak of 47.5 of 48.0 GiB **even with 8-token generations**. **Projected** at the paper's settings: about 50 GiB or more, which is out of memory.
- **What to do:** use 80 GB GPUs for full fine-tuning. On 48 GB GPUs use LoRA: its rollout at the paper's settings used 34–36.5 GiB per GPU (nvidia-smi).

### Issue 6: training is slow (inherent to the method)

- JustGRPO runs the dLLM in left-to-right order with no KV cache, because attention is bidirectional. For each group of 8 rollouts, sampling takes 256 forward passes and the loss takes 256 forward+backward passes. Each accumulation step does this twice (`repeat_times=2`).
- See §3 for measured numbers. LoRA takes ~22 min per accumulation step, so ~6 h per optimizer step at global batch 64 on 4 GPUs, and ~7 weeks for 200 steps. Full fine-tuning over PCIe is limited by communication and is about 4× slower or worse.
- **Levers:** a smaller global batch, a shorter `gen_length` (cost grows roughly with `gen_length × sequence length`), fewer steps, or faster GPUs connected by NVLink.

### Issue 7: checkpoints are huge

- `accelerator.save_state()` saves the whole model, even for LoRA, because the frozen 16 GB bf16 base is included. Each `training-state-*` folder is **17 GB**. Each `ckpt-*` folder is the 0.64 GB adapter, which is all evaluation needs. `training-state-*` is only for resuming.
- For full fine-tuning, each `ckpt-*` is ~32 GB (fp32) and `training-state-*` also holds fp32 Adam state: an estimated ~96 GB, not measured.
- `save_every = 10` is a `TrainConfig` default with no command-line flag, so a 200-step LoRA run writes about 350 GB. Change `save_every` in `train.py`, or delete old `training-state-*` folders as you go.

### Issue 8: AceCode-Hard has to be downloaded by hand

Use the `curl` command and checksum in §1.4. The file has 20,822 problems with fields `id`, `source`, `question`, `test_cases` and `context_messages`, and 5–58 assert-style tests per problem. It goes in `datasets/acecode_hard.jsonl`.

### Issue 9: `eval.py` needs a local directory for LoRA adapters

`eval.py` detects an adapter by checking `os.path.exists(<ckpt_path>/adapter_config.json)`. For an HF repo id that check is false, so it tries to load the adapter repo as a full model and fails. Download the adapter first with `snapshot_download` (§1.4) and pass the printed local path. Base and full checkpoints can be given as HF ids.

### Issue 10: the global batch assumes 8 GPUs

The README keeps `num_gpus × grad_accum = 64`. On 4 GPUs, use `--grad_accum 16`.

### Minor notes (no action needed)

- The pinned `datasets==3.1.0` works with numpy 2.4, pandas 3.1 and pyarrow 26, so there's no need to pin those.
- `configs/fsdp.yaml` writes its keys without the `fsdp_` prefix. accelerate 1.16 maps them correctly: FULL_SHARD, 260 wrapped units, `use_orig_params`.
- The LoRA `target_modules` list includes `o_proj`, `down_proj` and `gate_proj`, which don't exist in LLaDA (its names are `attn_out`, `ff_proj` and `ff_out`). Adapters therefore attach to q/k/v/up only. The released adapters are the same: their configs list all 7 names, but their weights cover q/k/v/up only.
- One MBPP reference solution fails its own tests: the references score 0.998, so the MBPP ceiling is 99.8%.
- `eval.py` ends with a harmless `destroy_process_group() was not called` warning.
- Code training creates an empty `cache/` folder in the launch directory; it's the sandbox's working directory.
- LLaDA's activation checkpointing is non-reentrant and its attention uses PyTorch SDPA, so flash-attn isn't needed.

---

## 3. Sizing: memory, speed, disk

All numbers are measured on 4× RTX A6000 48 GB (PCIe, `NCCL_P2P_DISABLE=1`) unless marked projected or estimated. The LoRA per-call times were measured on one GPU at the real shape (8 sequences × 406 tokens); with DDP, gradients are all-reduced only on the last accumulation step.

| | LoRA + DDP | Full fine-tuning + FSDP |
|---|---|---|
| GPU memory held by PyTorch | 16.5 GiB after loading (bf16 model + fp32 LoRA weights), 18.2 GiB once Adam state exists | 22.4 GiB (fp32 params + Adam), 37.3 GiB during grad accumulation |
| nvidia-smi peak | 34–36.5 GiB during the rollout at paper settings (gen_length 256); 41.6 GiB in the 8-token smoke run with two saves, because PyTorch's cache grows across steps. **Fits** in 48 GiB | 47.5 GiB with 8-token generations; ~50+ GiB **projected** at paper settings, **does not fit** |
| Rollout forward pass (8 seq × ~400 tokens) | 0.64 s | 2.75 s (at 8-token generations; communication-bound) |
| Loss, one position (forward + backward) | 1.94 s | 7.5–10 s (at 8-token generations) |
| One accumulation step at paper settings | ~22 min (from the per-call times) | ~1.5–1.8 h (projected) |
| One optimizer step (global batch 64, 4 GPUs = accumulation 16) | ~6 h | ~23–29 h (projected) |
| Full run | 200 steps ≈ 7 weeks | 125 steps ≈ 4–5 months (projected) |
| Disk per checkpoint save | 17 GB `training-state` + 0.64 GB adapter | ~32 GB `ckpt` + ~96 GB `training-state` (estimated) |

- **Evaluation** (`gen_length` 256, `block_length` 32, batch 1) uses 16.2 GiB per GPU (nvidia-smi). Full runs on 4 GPUs, estimated from 16-problem samples: GSM8K ~1.5–2 h, MATH-500 ~1 h, MBPP ~1 h, HumanEval ~20 min.
- **Disk:** conda env 5.7 GB, LLaDA-8B-Instruct 16 GB, 3 adapters 2 GB, AceCode-Hard 49 MB, plus checkpoints.
- **CPU RAM:** every rank loads the 16 GB model on the CPU first, so 4 ranks need about 64 GB of RAM briefly.

---

## 4. What was verified

On the reference server, 2026-12-02, with the fixes applied:

| Check | Result |
|---|---|
| Datasets load (GSM8K 7,473 train / 1,319 test; MATH 7,461 train / 500 test) | ✅ |
| GSM8K and MATH rewards and graders on ground-truth answers | ✅ 1319/1319 and 500/500 accepted; wrong answers rejected |
| HumanEval harness on canonical solutions, MBPP on reference solutions | ✅ pass@1 1.0 and 0.998 |
| Code reward on hand-written cases (correct, partial, syntax error, no code block, blocked import, infinite loop) | ✅ 2.0 / 1.33 / 0.5 / 0 / 1.0 / 1.0 |
| NCCL, 4 GPUs | ✅ with `NCCL_P2P_DISABLE=1` (hangs without it) |
| `utils/generate.py` demo | ✅ correct answer (72) |
| `eval.py` on 16-problem samples: base model | GSM8K 9/16 |
| `eval.py` on 16-problem samples: released LoRA adapters | GSM8K 11/16, MATH-500 7/16, HumanEval 0.375, MBPP 0.5625 |
| Full fine-tuning with FSDP: 2 steps × 2 accumulation | ✅ grad norm 17–19, largest weight change = the 5e-6 learning rate |
| LoRA with DDP: 2 steps × 2 accumulation, save every step | ✅ after fix 3 |
| Resume LoRA from step 1 | ✅ step 2 reproduces the same reward and grad norm exactly |
| Code-dataset LoRA with the real sandbox reward, then save | ✅ after fix 4 |
| Adapter written by `train.py` loads in `eval.py` | ✅ |

**Not verified:** reproducing the paper's numbers on the full benchmarks. The 16-problem samples above are too small for that. A full-length training run was not done either.

---

## 5. Smoke-test scripts

Each block creates one file in `~/justgrpo_smoke/`. Run them from the repo root, as shown in §1.5. These are the exact scripts used for the verification above. The eval and train wrappers import the repo's own `eval.py` and `train.py` and change only the problem count or the `TrainConfig` values. They never modify repo code.

<details>
<summary><b>5.1 <code>nccl_test.py</code>: multi-GPU all-reduce and bandwidth check</b></summary>

````bash
mkdir -p ~/justgrpo_smoke && cat > ~/justgrpo_smoke/nccl_test.py <<'EOF'
import os, time, torch, torch.distributed as dist
dist.init_process_group("nccl")
r = dist.get_rank(); torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
x = torch.ones(256 * 1024 * 1024 // 2, dtype=torch.bfloat16, device="cuda") * (r + 1)  # 256 MB
dist.all_reduce(x); torch.cuda.synchronize()
assert x[0].item() == sum(range(1, dist.get_world_size() + 1)), x[0].item()
for name, fn in [("all_reduce", lambda: dist.all_reduce(x)),
                 ("all_gather", lambda: dist.all_gather_into_tensor(torch.empty(x.numel() * 4, dtype=x.dtype, device="cuda"), x))]:
    torch.cuda.synchronize(); t = time.time()
    for _ in range(5): fn()
    torch.cuda.synchronize(); dt = (time.time() - t) / 5
    if r == 0: print(f"{name}: 256MB/rank in {dt*1000:.0f} ms  (~{0.25/dt:.1f} GB/s algbw)")
dist.barrier()
if r == 0: print("NCCL OK")
dist.destroy_process_group()
EOF
````

</details>

<details>
<summary><b>5.2 <code>test_cpu_pipeline.py</code>: datasets, graders, rewards, code harnesses (CPU only)</b></summary>

````bash
mkdir -p ~/justgrpo_smoke && cat > ~/justgrpo_smoke/test_cpu_pipeline.py <<'EOF'
"""CPU-side checks for JustGRPO: dataset loading, math graders/rewards, code harnesses.

Run from the repo root:  python test_cpu_pipeline.py
"""
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.getcwd())

import torch
from datasets import load_dataset

import utils.distributed as udist
from data.math import (collate_fn_gsm8k, collate_fn_math, extract_answer_gsm8k,
                       load_gsm8k_dataset_and_reward, load_math_dataset_and_reward,
                       reward_gsm8k, reward_MATH)
from utils.grader import math_equal
from utils.parser import extract_answer

results = {}


def check(name, ok, detail=""):
    results[name] = ok
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


udist.init()

# ---------------------------------------------------------------- datasets
t = time.time()
dl, rfn = load_gsm8k_dataset_and_reward(local_path="gsm8k", batch_size=2, num_workers=0)
b = next(iter(dl))
check("gsm8k train loader", len(b["problems"]) == 2 and "####" in b["answers"][0],
      f"({len(dl.dataset)} rows, {time.time()-t:.1f}s)")

t = time.time()
dl, rfn = load_math_dataset_and_reward(local_path="ankner/math-500", batch_size=2, num_workers=0)
b = next(iter(dl))
check("math train loader", len(b["problems"]) == 2 and "boxed" in b["problems"][0],
      f"({len(dl.dataset)} rows, {time.time()-t:.1f}s)")

gsm_test = load_dataset("gsm8k", "main", split="test").with_format("torch")
math_test = load_dataset("ankner/math-500", split="test").with_format("torch")
check("eval datasets", len(gsm_test) == 1319 and len(math_test) == 500,
      f"(gsm8k test={len(gsm_test)}, math500 test={len(math_test)})")

# ---------------------------------------------------------------- GSM8K reward
batch = collate_fn_gsm8k([gsm_test[i] for i in range(len(gsm_test))])
gts = [extract_answer_gsm8k(a) for a in batch["answers"]]
right = [f"Let me think step by step... So the answer is {g}." for g in gts]
wrong = [f"... The answer is {g}1." for g in gts]
boxed = [f"Thus we get $\\boxed{{{g}}}$." for g in gts]
r_right = reward_gsm8k(batch, right, 1, "cpu")
r_wrong = reward_gsm8k(batch, wrong, 1, "cpu")
r_boxed = reward_gsm8k(batch, boxed, 1, "cpu")
check("gsm8k reward: correct answers -> +1", bool((r_right == 1).all()), f"({int((r_right == 1).sum())}/{len(gts)})")
check("gsm8k reward: wrong answers -> -1", bool((r_wrong == -1).all()), f"({int((r_wrong == -1).sum())}/{len(gts)})")
check("gsm8k reward: boxed answers -> +1", bool((r_boxed == 1).all()), f"({int((r_boxed == 1).sum())}/{len(gts)})")

# num_generations > 1 layout (answers are tiled, matching prompt.repeat(n, 1))
small = collate_fn_gsm8k([gsm_test[i] for i in range(2)])
g2 = [extract_answer_gsm8k(a) for a in small["answers"]]
resp = [f"The answer is {g2[0]}", f"The answer is {g2[1]}", "The answer is -999", f"The answer is {g2[1]}"]
r = reward_gsm8k(small, resp, 2, "cpu")
check("gsm8k reward: tiling for num_generations=2", r.tolist() == [1, 1, -1, 1], f"({r.tolist()})")

# ---------------------------------------------------------------- MATH reward + eval grader
t = time.time()
mb = collate_fn_math([math_test[i] for i in range(len(math_test))])
r_math = reward_MATH(mb, mb["answers"], 1, "cpu")  # feed the reference solution as the "response"
n_ok = int((r_math == 1).sum())
check("MATH train reward: reference solutions -> +1", n_ok >= 495, f"({n_ok}/500, {time.time()-t:.1f}s)")
if n_ok < 500:
    bad = [i for i in range(500) if r_math[i] != 1][:3]
    for i in bad:
        print("    mismatch example:", repr(extract_answer(mb["answers"][i]))[:80])

t = time.time()
n_eval = sum(bool(math_equal(extract_answer(a), extract_answer(a), timeout=True)) for a in mb["answers"])
check("MATH eval grader: reference vs itself", n_eval == 500, f"({n_eval}/500, {time.time()-t:.1f}s)")
equivs = [("\\frac{1}{2}", "0.5"), ("\\dfrac{3}{4}", "3/4"), ("2\\sqrt{2}", "\\sqrt{8}"), ("(1,2)", "(1, 2)"), ("10\\%", "10")]
check("math_equal equivalences", all(math_equal(a, b, timeout=True) for a, b in equivs), str(equivs))
check("math_equal rejects", not any(math_equal(a, b, timeout=True) for a, b in [("1/2", "0.6"), ("\\sqrt{2}", "2")]))

# ---------------------------------------------------------------- code eval harness (HumanEval / MBPP)
from utils.code_exec import evaluate_functional_correctness, read_problems, stream_jsonl, write_jsonl

tmp = tempfile.mkdtemp()
he = read_problems("datasets/HumanEval.jsonl.gz")
p = os.path.join(tmp, "he.jsonl")
write_jsonl(p, [{"task_id": k, "completion": v["canonical_solution"]} for k, v in he.items()])
t = time.time()
res = evaluate_functional_correctness(p, "datasets/HumanEval.jsonl.gz", n_workers=16, timeout=3.0)
check("HumanEval harness: canonical solutions", res.get("pass@1") == 1.0, f"({res}, {len(he)} tasks, {time.time()-t:.1f}s)")
write_jsonl(p, [{"task_id": k, "completion": "```python\ndef f():\n    pass\n```"} for k in he])
res = evaluate_functional_correctness(p, "datasets/HumanEval.jsonl.gz", n_workers=16, timeout=3.0)
check("HumanEval harness: wrong solutions fail", res.get("pass@1") == 0.0, f"({res})")

mbpp = list(stream_jsonl("datasets/mbpp.jsonl"))[10:510]  # the slice eval.py uses
p = os.path.join(tmp, "mbpp.jsonl")
write_jsonl(p, [{"task_id": ex["task_id"], "completion": "```python\n" + ex["code"] + "\n```"} for ex in mbpp])
t = time.time()
res = evaluate_functional_correctness(p, "datasets/mbpp_test.jsonl", is_mbpp=True, n_workers=16, timeout=3.0)
check("MBPP harness: reference solutions", res.get("pass@1", 0) >= 0.99, f"({res}, {len(mbpp)} tasks, {time.time()-t:.1f}s)")

# ---------------------------------------------------------------- code training reward (local sandbox)
from data.code import reward_code

cb = {"problems": ["Write add(a, b)."], "test_cases": [["assert add(1, 2) == 3", "assert add(-1, 1) == 0", "assert add(2, 2) == 4"]]}
responses = [
    "Here you go:\n```python\ndef add(a, b):\n    return a + b\n```",           # correct            -> 1 + 1.0
    "```python\ndef add(a, b):\n    return a * b\n```",                        # passes 1 of 3      -> 1 + 1/3
    "```python\ndef add(a, b):\n    return a +\n```",                          # syntax error       -> 0.5
    "def add(a, b): return a + b",                                             # no code block      -> 0
    "```python\nimport os\ndef add(a, b):\n    return a + b\n```",              # blocked by filter  -> 1 + 0
    "```python\ndef add(a, b):\n    while True: pass\n```",                    # timeout            -> 1 + 0
]
t = time.time()
rc = reward_code(cb, responses, len(responses), "cpu").tolist()
expected = [2.0, 1 + 1 / 3, 0.5, 0.0, 1.0, 1.0]
check("code training reward", all(abs(a - b) < 1e-4 for a, b in zip(rc, expected)),
      f"({[round(x, 3) for x in rc]} vs {[round(x, 3) for x in expected]}, {time.time()-t:.1f}s)")

# Side effects that data/local_sandbox.py leaves on the *training* process
leftover = {k: getattr(os, k) is None for k in ["putenv", "remove", "system", "truncate", "chown"]}
try:
    os.environ["JUSTGRPO_TEST"] = "1"
    env_ok = True
except TypeError:
    env_ok = False
print(f"    note: after reward_code, os.<fn> is None for: {[k for k, v in leftover.items() if v]}; "
      f"os.environ assignment works: {env_ok}; cwd={os.getcwd()}")

print("\nSUMMARY:", f"{sum(results.values())}/{len(results)} passed")
sys.exit(0 if all(results.values()) else 1)
EOF
````

</details>

<details>
<summary><b>5.3 <code>eval_limited.py</code>: run <code>eval.py</code> on the first N problems</b></summary>

````bash
mkdir -p ~/justgrpo_smoke && cat > ~/justgrpo_smoke/eval_limited.py <<'EOF'
"""Run the repo's eval.py unchanged, restricted to the first EVAL_LIMIT problems of each task.

Usage (from the repo root):
  EVAL_LIMIT=16 torchrun --nproc-per-node=4 /path/to/eval_limited.py --task gsm8k --ckpt_path ...
"""
import os
import sys

sys.path.insert(0, os.getcwd())

import eval as E  # the repo's eval.py
import utils.code_exec as CE

N = int(os.environ.get("EVAL_LIMIT", "16"))

_load_dataset = E.load_dataset
E.load_dataset = lambda *a, **k: _load_dataset(*a, **k).select(range(N))

_load_code_tasks = E._load_code_tasks
_read_problems = CE.read_problems
_kept_ids = None


def _limited_code_tasks(task):
    global _kept_ids
    problems = _load_code_tasks(task)
    keep = sorted(problems)[:N]
    _kept_ids = set(keep)
    return {k: problems[k] for k in keep}


def _limited_read_problems(path):
    # Score pass@k over the evaluated subset only (otherwise unevaluated tasks count as missing).
    probs = _read_problems(path)
    return probs if _kept_ids is None else {k: v for k, v in probs.items() if k in _kept_ids}


E._load_code_tasks = _limited_code_tasks
CE.read_problems = _limited_read_problems

if __name__ == "__main__":
    E.main()
EOF
````

</details>

<details>
<summary><b>5.4 <code>train_smoke.py</code>: run <code>train.py</code> with config overrides, timing and memory logs</b></summary>

````bash
mkdir -p ~/justgrpo_smoke && cat > ~/justgrpo_smoke/train_smoke.py <<'EOF'
"""Run the repo's train.train() unchanged, with TrainConfig overrides and instrumentation.

Env vars:
  TRAIN_OVERRIDES='{"gen_length": 8, ...}'   TrainConfig fields to override
  RANDOM_REWARD=1   replace the math reward by random +/-1 so advantages (and gradients) are non-zero
                    even when short generations make every real answer wrong
Logs (rank 0): wall time + GPU memory for each rollout / loss phase, FSDP setup, parameter change per step.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())

import accelerate
import torch

import data.math as DM
import train as T

cfg = T.TrainConfig(**json.loads(os.environ.get("TRAIN_OVERRIDES", "{}")))
GB = 2 ** 30


def mem():
    return f"alloc={torch.cuda.memory_allocated() / GB:.1f}G peak={torch.cuda.max_memory_allocated() / GB:.1f}G"


def timed(fn, label):
    def wrapper(*a, **k):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        extra = f" rewards={[int(x) if float(x).is_integer() else round(float(x), 2) for x in out['rewards'].tolist()]}" if label == "rollout" else ""
        print(f"  [smoke] {label}: {time.time() - t:.1f}s {mem()}{extra}", flush=True)
        return out
    return wrapper


T.sample = timed(T.sample, "rollout")
T.logprob_loss = timed(T.logprob_loss, "loss")

if os.environ.get("RANDOM_REWARD") == "1":
    _orig_loader = DM.load_gsm8k_dataset_and_reward

    def _patched_loader(*a, **k):
        dl, _ = _orig_loader(*a, **k)
        return dl, lambda batch, responses, n, device: (torch.randint(0, 2, (len(responses),), device=device) * 2 - 1).float()

    DM.load_gsm8k_dataset_and_reward = _patched_loader


class LoggedAdamW(torch.optim.AdamW):
    """Report how much a few (local) parameters moved in each optimizer step."""

    def step(self, *a, **k):
        probe = [p for g in self.param_groups for p in g["params"] if p.numel() > 0][:3]
        before = [p.detach().float().clone() for p in probe]
        out = super().step(*a, **k)
        delta = max((p.detach().float() - b).abs().max().item() for p, b in zip(probe, before))
        n_params = sum(p.numel() for g in self.param_groups for p in g["params"])
        dtypes = sorted({str(p.dtype) for g in self.param_groups for p in g["params"]})
        print(f"  [smoke] optimizer.step: local params={n_params / 1e6:.1f}M dtype={dtypes} max|dparam|={delta:.3e} {mem()}", flush=True)
        return out


torch.optim.AdamW = LoggedAdamW

_prepare = accelerate.Accelerator.prepare


def _logged_prepare(self, *args, **kwargs):
    out = _prepare(self, *args, **kwargs)
    model = out[0]
    print(f"  [smoke] distributed_type={self.distributed_type} mixed_precision={self.mixed_precision} "
          f"num_processes={self.num_processes} wrapper={type(model).__name__}", flush=True)
    plugin = getattr(self.state, "fsdp_plugin", None)
    if plugin is not None:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        units = FSDP.fsdp_modules(model)
        flat_dtypes = sorted({str(u._flat_param.dtype) for u in units if getattr(u, "_flat_param", None) is not None})
        print(f"  [smoke] FSDP: units={len(units)} sharding={plugin.sharding_strategy} "
              f"state_dict_type={plugin.state_dict_type} use_orig_params={plugin.use_orig_params} "
              f"flat_param dtypes={flat_dtypes} {mem()}", flush=True)
    return out


accelerate.Accelerator.prepare = _logged_prepare

if __name__ == "__main__":
    print(f"  [smoke] config: {cfg}", flush=True)
    t0 = time.time()
    T.train(cfg)
    print(f"  [smoke] total wall time {time.time() - t0:.0f}s", flush=True)
EOF
````

</details>

---

## 6. Exact package versions

The tested environment: Python 3.11.18, torch 2.6.0+cu124, transformers 4.51.3, accelerate 1.16.0, peft 0.17.1, datasets 3.1.0, numpy 2.4.6, pandas 3.1.2, pyarrow 26.0.1, sympy 1.13.1, latex2sympy2 1.9.1, antlr4-python3-runtime 4.7.2.

If a future dependency release breaks something, pin to these versions.

<details>
<summary><b>Full <code>pip freeze</code></b></summary>

```text
accelerate==1.16.0
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiosignal==1.4.0
antlr4-python3-runtime==4.7.2
attrs==26.1.0
certifi==2026.11.20
charset-normalizer==3.5.3
datasets==3.1.0
dill==0.3.8
filelock==4.2.4
frozenlist==1.8.0
fsspec==2024.9.0
hf-xet==1.8.0
huggingface_hub==0.36.2
idna==3.20
Jinja2==3.1.6
latex2sympy2==1.9.1
MarkupSafe==3.0.3
mpmath==1.3.0
multidict==7.2.1
multiprocess==0.70.16
networkx==3.6.1
numpy==2.4.6
nvidia-cublas-cu12==12.4.5.8
nvidia-cuda-cupti-cu12==12.4.127
nvidia-cuda-nvrtc-cu12==12.4.127
nvidia-cuda-runtime-cu12==12.4.127
nvidia-cudnn-cu12==9.1.0.70
nvidia-cufft-cu12==11.2.1.3
nvidia-curand-cu12==10.3.5.147
nvidia-cusolver-cu12==11.6.1.9
nvidia-cusparse-cu12==12.3.1.170
nvidia-cusparselt-cu12==0.6.2
nvidia-nccl-cu12==2.21.5
nvidia-nvjitlink-cu12==12.4.127
nvidia-nvtx-cu12==12.4.127
packaging==26.3
pandas==3.1.2
peft==0.17.1
propcache==0.5.4
psutil==7.2.2
pyarrow==26.0.1
python-dateutil==4.0.0
PyYAML==6.0.4
regex==2026.11.30
requests==2.34.2
safetensors==0.8.0
sympy==1.13.1
tokenizers==0.21.4
torch==2.6.0+cu124
tqdm==4.70.1
transformers==4.51.3
triton==3.2.0
typing_extensions==4.16.0
tzdata==2026.6
urllib3==2.8.0
word2number==1.1
xxhash==4.1.0
yarl==1.25.1
```

</details>
