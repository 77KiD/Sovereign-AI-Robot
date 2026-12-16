"""INTACT-JEPA 張量維度與參數量實測（隨機輸入，不需資料集）。

以官方 `config/train/model/intact.yaml` 建立模型（編碼器 `pretrained: false`，即從零初始化），
用隨機張量走一次官方訓練步驟 `train.intact_forward` 的損失計算與反向傳播，
記錄各階段張量形狀、各模組參數量與梯度是否有限。
只驗證程式路徑與維度，**不代表任何準確率**。

用法：
    python 08_Evaluation/JEPA/intact_shape_check.py <INTACT-JEPA 路徑> [--out 結果.json]
        [--batch 2] [--action-dim 2] [--device cpu]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("intact_root", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--action-dim", type=int, default=2, help="單步原始動作維度（PushT 為 2）")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    root = args.intact_root.resolve()
    sys.path.insert(0, str(root))

    import hydra
    import torch
    from omegaconf import OmegaConf

    import train as intact_train  # 官方訓練程式
    from module import SIGReg

    cfg = OmegaConf.load(root / "config/train/intact_goal.yaml")
    cfg.model = OmegaConf.load(root / "config/train/model/intact.yaml")
    frameskip = OmegaConf.load(root / "config/train/data/pusht.yaml").dataset.frameskip
    block_dim = int(frameskip) * args.action_dim  # 官方：frameskip × 原始動作維度
    cfg.model.action_encoder.input_dim = block_dim
    cfg.model.intent_actor.action_dim = block_dim

    torch.manual_seed(0)
    dev = torch.device(args.device)
    model = hydra.utils.instantiate(cfg.model).to(dev)
    sigreg = SIGReg(**cfg.loss.sigreg.kwargs).to(dev)

    def n_params(m):
        return sum(p.numel() for p in m.parameters())

    params = {
        name: n_params(getattr(model, name))
        for name in ("encoder", "projector", "predictor", "pred_proj", "action_encoder", "intent_actor")
    }
    params["total"] = n_params(model)

    B, T, H = args.batch, int(cfg.num_frames), int(cfg.img_size)
    batch = {
        "pixels": torch.randn(B, T, 3, H, H, device=dev),
        "action": torch.randn(B, T, block_dim, device=dev),
        "previous_action": torch.randn(B, T, block_dim, device=dev),
    }
    shapes = {k: list(v.shape) for k, v in batch.items()}

    model.train()
    logged = {}
    harness = SimpleNamespace(
        model=model, sigreg=sigreg, log_dict=lambda d, **kw: logged.update(d)
    )
    t0 = time.perf_counter()
    out = model.encode(dict(batch))
    emb, act_emb = out["emb"], out["act_emb"]
    pred = intact_train.predict_adjacent_latents(model, emb, act_emb, cfg.history_size)
    local, goal = intact_train.construct_intents(emb, model.intent_mode)
    mean, log_std = model.action_parameters(
        emb[:, :-1].reshape(-1, 1, emb.size(-1)),
        local.reshape(-1, 1, emb.size(-1)),
        batch["previous_action"][:, :-1].reshape(-1, 1, block_dim),
    )
    shapes.update(
        emb=list(emb.shape), act_emb=list(act_emb.shape), forward_pred=list(pred.shape),
        forward_target=list(emb[:, 1:].shape), local_intent=list(local.shape),
        goal_intent=list(goal.shape), actor_mean=list(mean.shape), actor_log_std=list(log_std.shape),
        actor_input_features=3 * emb.size(-1) + act_emb.size(-1),
    )

    metrics = intact_train.intact_forward(harness, dict(batch), "train", cfg)
    metrics["loss"].backward()
    step_s = time.perf_counter() - t0
    grads_finite = all(
        torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None
    )
    no_grad = [n for n, p in model.named_parameters() if p.grad is None]

    model.eval()
    with torch.inference_mode():
        info = {
            "pixels": torch.randn(B, int(cfg.history_size), 3, H, H, device=dev),
            "action": torch.randn(B, int(cfg.history_size), block_dim, device=dev),
            "goal": torch.randn(B, 1, 3, H, H, device=dev),
        }
        plan = model.get_action(info, horizon=5)
    shapes["direct_plan"] = list(plan.shape)

    try:
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    result = {
        "note": "隨機輸入、隨機初始化；只驗證維度與程式路徑，不代表準確率",
        "intact_commit": commit,
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "device": str(dev),
        "config": {
            "img_size": H, "num_frames": T, "history_size": int(cfg.history_size),
            "embed_dim": int(cfg.embed_dim), "frameskip": int(frameskip),
            "raw_action_dim": args.action_dim, "action_block_dim": block_dim, "batch": B,
            "encoder_pretrained": bool(cfg.model.encoder.pretrained),
        },
        "params": params,
        "shapes": shapes,
        "loss_terms": {k: float(v) for k, v in metrics.items()},
        "loss_weights": OmegaConf.to_container(cfg.loss, resolve=True),
        "grads_finite": grads_finite,
        "params_without_grad": no_grad,
        "one_step_seconds_incl_backward": round(step_s, 3),
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
