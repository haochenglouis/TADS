import fcntl
import hashlib
import json
import os
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT.parent.parent
DATA = SCRIPT.parent / "data"
MODEL = "meta-llama/Meta-Llama-3.1-8B"
REVISION = "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
GPU_INDICES = "4,5,6,7"
EPOCHS = (3, 5)
CONTROLS = (
    "random_dataset", "bm25", "knn_dataset", "less_dataset",
    "tsds_dataset", "completion_dataset", "rds_10k_notag", "rds_10k_tags_before",
)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def put_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def nvidia(*args):
    return subprocess.check_output(["nvidia-smi", *args, "--format=csv,noheader"], text=True)


def train(dataset, folder, gpu_uuids, seed):
    if sha256(Path(dataset["file"])) != dataset["sha256"]:
        raise ValueError(f"Dataset changed: {dataset['file']}")
    occupied = {line.partition(",")[0].strip() for line in nvidia("--query-compute-apps=gpu_uuid,pid").splitlines()}
    if occupied.intersection(gpu_uuids):
        raise RuntimeError("GPU 4–7 have an active compute process")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        sys.executable, "-m", "accelerate.commands.launch",
        "--multi_gpu", "--mixed_precision", "bf16", "--num_machines", "1",
        "--num_processes", "4", "--num_cpu_threads_per_process", "4",
        "--main_process_port", str(port), "--dynamo_backend", "no", str(ROOT / "finetune.py"),
        "--model_name_or_path", MODEL, "--model_revision", REVISION,
        "--tokenizer_name", MODEL, "--use_slow_tokenizer",
        "--use_lora", "--lora_rank", "64", "--lora_alpha", "16", "--lora_dropout", "0.1",
        "--seed", str(seed), "--torch_dtype", "bfloat16", "--low_cpu_mem_usage",
        "--gradient_checkpointing", "--use_flash_attn", "--train_file", dataset["file"],
        "--max_seq_length", "2048", "--preprocessing_num_workers", "16",
        "--per_device_train_batch_size", "1", "--gradient_accumulation_steps", "32",
        "--learning_rate", "1e-4", "--lr_scheduler_type", "linear", "--warmup_ratio", "0.03",
        "--weight_decay", "0", "--num_train_epochs", str(EPOCHS[-1]), "--output_dir", str(folder),
        "--checkpoint_epochs", ",".join(map(str, EPOCHS)),
        "--with_tracking", "--report_to", "tensorboard", "--logging_steps", "1",
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpu_uuids))
    with (folder / "train.log").open("a") as log:
        print("COMMAND", json.dumps(command), file=log, flush=True)
        subprocess.run(command, cwd=SCRIPT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def verify(folder):
    from safetensors import safe_open
    from transformers import AutoTokenizer

    checkpoints = {}
    for epoch in EPOCHS:
        checkpoint = folder / f"epoch_{epoch}"
        metadata = json.loads((checkpoint / "adapter_config.json").read_text())
        if metadata["r"] != 64 or metadata["base_model_name_or_path"] != MODEL:
            raise ValueError(f"Unexpected adapter metadata in {checkpoint}")
        weights = checkpoint / "adapter_model.safetensors"
        with safe_open(weights, framework="pt", device="cpu") as data:
            keys = data.keys()
            if not any("lora_A" in key for key in keys) or not any("lora_B" in key for key in keys):
                raise ValueError(f"Missing LoRA weights in {checkpoint}")
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        if tokenizer.eos_token_id is None:
            raise ValueError(f"Missing EOS token in {checkpoint}")
        checkpoints[str(epoch)] = {"path": str(checkpoint), "tensors": len(keys), "weights_bytes": weights.stat().st_size}
    return checkpoints


def run():
    spec = json.loads((ROOT / "spec.json").read_text())
    if sha256(ROOT / "finetune.py") != spec["run_trainer_sha256"]:
        raise ValueError("Trainer changed after preparation")
    gpu_uuids = nvidia("-i", GPU_INDICES, "--query-gpu=uuid").split()
    if len(gpu_uuids) != 4:
        raise RuntimeError("Expected GPU 4–7")
    with (ROOT.parent / "modelscope_train_gpu4567.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {
            "status": "running", "pid": os.getpid(), "started_at": now(),
            "gpu_indices": GPU_INDICES, "gpu_uuids": gpu_uuids,
            "active": None, "completed": [], "failed": {}, "total": len(spec["seeds"]) * len(spec["datasets"]),
        }
        status = ROOT / "status.json"
        for seed in spec["seeds"]:
            for dataset in spec["datasets"]:
                name = f"seed_{seed}/{dataset['name']}"
                folder = ROOT / name
                folder.mkdir(parents=True, exist_ok=True)
                state["active"] = name
                put_json(status, state)
                print(now(), "TRAIN", name, flush=True)
                try:
                    complete = folder / "complete.json"
                    if not complete.exists():
                        train(dataset, folder, gpu_uuids, seed)
                        put_json(complete, {"verified_at": now(), "checkpoints": verify(folder)})
                    elif not all((folder / f"epoch_{epoch}" / "adapter_model.safetensors").is_file() for epoch in EPOCHS):
                        raise ValueError(f"Missing verified checkpoint in {folder}")
                    state["completed"].append(name)
                    print(now(), "COMPLETE", name, flush=True)
                except Exception as error:
                    state["failed"][name] = str(error)
                    print(now(), "FAILED", name, error, flush=True)
                put_json(status, state)
        state["active"] = None
        state["status"] = "completed_with_errors" if state["failed"] else "completed"
        state["finished_at"] = now()
        put_json(status, state)
        return int(bool(state["failed"]))


if __name__ == "__main__":
    sys.exit(run())
