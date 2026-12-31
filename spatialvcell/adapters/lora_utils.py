"""Two-Step Physically Decoupled LoRA (Step A: LoRA_domain | Step B: LoRA_perturb).

Guarantees AC-ZOO-03 (zero multi-task interference):
  - Base pretrained backbone weights remain 100% frozen (requires_grad=False).
  - Step A trains ONLY `lora_domain` (A_dom, B_dom) on unperturbed subtype atlas,
    then freezes it permanently and records its MD5 fingerprint.
  - Step B attaches a physically separate additive slot `lora_perturb` (A_pert, B_pert)
    while keeping `lora_domain` frozen (requires_grad=False).
  - Unloading / disabling `lora_perturb` reproduces Step A outputs with 0.0 exact diff.
"""
import hashlib
import io
import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecoupledLoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with two physically isolated LoRA slots:
      y = base(x) + scale_dom * (x @ A_dom^T @ B_dom^T) + [active_pert] * scale_pert * (x @ A_pert^T @ B_pert^T)
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False

        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        self.drop = nn.Dropout(p=float(dropout))

        # Step A slot: LoRA_domain
        self.lora_dom_A = nn.Parameter(torch.empty(self.rank, in_f, dtype=torch.float32))
        self.lora_dom_B = nn.Parameter(torch.zeros(out_f, self.rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_dom_A, a=math.sqrt(5))

        # Step B slot: LoRA_perturb (physically separate parameters, initially disabled)
        self.lora_pert_A = nn.Parameter(torch.empty(self.rank, in_f, dtype=torch.float32), requires_grad=False)
        self.lora_pert_B = nn.Parameter(torch.zeros(out_f, self.rank, dtype=torch.float32), requires_grad=False)
        nn.init.kaiming_uniform_(self.lora_pert_A, a=math.sqrt(5))

        self.use_domain = True
        self.use_perturb = False

    def freeze_domain(self):
        self.lora_dom_A.requires_grad = False
        self.lora_dom_B.requires_grad = False

    def reset_and_enable_perturb(self, seed: Optional[int] = None):
        if seed is not None:
            g = torch.Generator(device=self.lora_pert_A.device)
            g.manual_seed(int(seed))
            nn.init.kaiming_uniform_(self.lora_pert_A, a=math.sqrt(5), generator=g)
        else:
            nn.init.kaiming_uniform_(self.lora_pert_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_pert_B)
        self.lora_pert_A.requires_grad = True
        self.lora_pert_B.requires_grad = True
        self.use_perturb = True

    def disable_perturb(self):
        self.use_perturb = False
        self.lora_pert_A.requires_grad = False
        self.lora_pert_B.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.use_domain:
            xd = self.drop(x) if self.training and self.lora_dom_A.requires_grad else x
            dom = F.linear(F.linear(xd.to(self.lora_dom_A.dtype), self.lora_dom_A), self.lora_dom_B)
            out = out + (self.scaling * dom).to(out.dtype)
        if self.use_perturb:
            xp = self.drop(x) if self.training and self.lora_pert_A.requires_grad else x
            pert = F.linear(F.linear(xp.to(self.lora_pert_A.dtype), self.lora_pert_A), self.lora_pert_B)
            out = out + (self.scaling * pert).to(out.dtype)
        return out


def inject_decoupled_lora(
    model: nn.Module,
    target_substrings: Tuple[str, ...] = (
        "q_proj", "k_proj", "v_proj", "out_proj",
        "query", "key", "value", "dense", "to_q", "to_k", "to_v", "to_out", "qkv",
    ),
    exclude_substrings: Tuple[str, ...] = ("pooler", "classifier", "cls", "lm_head", "decoder", "emb"),
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
) -> List[str]:
    """Freeze all base parameters and replace matching attention Linear layers with DecoupledLoRALinear."""
    for p in model.parameters():
        p.requires_grad = False

    replaced: List[str] = []
    # Collect target (parent, child_name, full_name, module) first to avoid mutating while iterating
    targets = []
    for full_name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        low = full_name.lower()
        if any(ex in low for ex in exclude_substrings):
            continue
        if any(ts in low for ts in target_substrings):
            parts = full_name.rsplit(".", 1)
            if len(parts) == 2:
                parent_name, child_name = parts
                parent = model.get_submodule(parent_name)
            else:
                parent, child_name = model, full_name
            targets.append((parent, child_name, full_name, mod))

    for parent, child_name, full_name, mod in targets:
        wrapped = DecoupledLoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout)
        setattr(parent, child_name, wrapped)
        replaced.append(full_name)
    return replaced


def get_domain_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    sd = {}
    for name, mod in model.named_modules():
        if isinstance(mod, DecoupledLoRALinear):
            sd[f"{name}.lora_dom_A"] = mod.lora_dom_A.detach().cpu().clone()
            sd[f"{name}.lora_dom_B"] = mod.lora_dom_B.detach().cpu().clone()
    return sd


def load_domain_lora_state_dict(model: nn.Module, sd: Dict[str, torch.Tensor], freeze: bool = True):
    for name, mod in model.named_modules():
        if isinstance(mod, DecoupledLoRALinear):
            mod.lora_dom_A.data.copy_(sd[f"{name}.lora_dom_A"].to(mod.lora_dom_A.device))
            mod.lora_dom_B.data.copy_(sd[f"{name}.lora_dom_B"].to(mod.lora_dom_B.device))
            if freeze:
                mod.freeze_domain()


def get_perturb_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    sd = {}
    for name, mod in model.named_modules():
        if isinstance(mod, DecoupledLoRALinear):
            sd[f"{name}.lora_pert_A"] = mod.lora_pert_A.detach().cpu().clone()
            sd[f"{name}.lora_pert_B"] = mod.lora_pert_B.detach().cpu().clone()
    return sd


def load_perturb_lora_state_dict(model: nn.Module, sd: Dict[str, torch.Tensor], enable: bool = True):
    for name, mod in model.named_modules():
        if isinstance(mod, DecoupledLoRALinear):
            mod.lora_pert_A.data.copy_(sd[f"{name}.lora_pert_A"].to(mod.lora_pert_A.device))
            mod.lora_pert_B.data.copy_(sd[f"{name}.lora_pert_B"].to(mod.lora_pert_B.device))
            mod.use_perturb = bool(enable)


def set_stage_mode(model: nn.Module, mode: str, seed: int = 42):
    """Switch model cleanly between 'frozen_l0', 'step_a_domain', 'step_b_perturb', 'domain_only_eval'."""
    for p in model.parameters():
        p.requires_grad = False
    for idx, (_, mod) in enumerate(model.named_modules()):
        if not isinstance(mod, DecoupledLoRALinear):
            continue
        if mode == "frozen_l0":
            mod.use_domain = False
            mod.use_perturb = False
        elif mode == "step_a_domain":
            mod.use_domain = True
            mod.use_perturb = False
            mod.lora_dom_A.requires_grad = True
            mod.lora_dom_B.requires_grad = True
        elif mode == "domain_only_eval":
            mod.use_domain = True
            mod.use_perturb = False
            mod.freeze_domain()
        elif mode == "step_b_perturb":
            mod.use_domain = True
            mod.freeze_domain()
            mod.reset_and_enable_perturb(seed=seed + idx)
        else:
            raise ValueError(f"Unknown mode: {mode}")


def state_dict_md5(sd: Dict[str, torch.Tensor]) -> str:
    """Deterministic bit-exact MD5 hash over sorted tensor contents."""
    h = hashlib.md5()
    for k in sorted(sd.keys()):
        h.update(k.encode("utf-8"))
        arr = sd[k].detach().cpu().contiguous().numpy()
        h.update(arr.tobytes())
    return h.hexdigest()


def file_md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
