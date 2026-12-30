"""SAM 3 / SAM 3.1 as a text-prompted detector: words in, boxes and masks out.

Loads a ComfyUI-format checkpoint (Comfy-Org/sam3.1,
sam3.1_multiplex_fp16.safetensors, or a SAM 3 one) with the vendored model
code in this package, so it runs the same on Forge, reForge and Forge Neo.
The CLIP text encoder inside the checkpoint runs through `transformers`,
which every one of those WebUIs ships.

One vision-backbone pass per image, then one cheap decoder pass per term.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SIZE = 1008  # the model's input side
MAX_TOKENS = 32
TOKEN_START, TOKEN_END, TOKEN_PAD = 49406, 49407, 0

CLIP_CONFIG = dict(
    hidden_act="gelu",
    hidden_size=1024,
    intermediate_size=4096,
    num_attention_heads=16,
    num_hidden_layers=24,
    max_position_embeddings=MAX_TOKENS,
    projection_dim=512,
    vocab_size=49408,
    layer_norm_eps=1e-5,
    bos_token_id=TOKEN_START,
    eos_token_id=TOKEN_END,
    pad_token_id=TOKEN_PAD,
)

_LOCK = threading.Lock()
_LOADED: dict[str, "Sam3"] = {}


@dataclass
class Found:
    term: str
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in image pixels
    score: float
    mask: np.ndarray  # HxW float32 0..1


def is_sam3_file(path: Path) -> bool:
    name = path.name.lower()
    return path.suffix.lower() == ".safetensors" and "sam3" in name.replace(".", "").replace("_", "")


# ------------------------------------------------------------ state dict


def _transformers_convert(sd: dict, prefix_from: str, prefix_to: str, number: int) -> dict:
    """open_clip text-tower names -> transformers CLIPTextModel names
    (comfy.utils.transformers_convert)."""
    keys_to_replace = {
        "{}positional_embedding": "{}embeddings.position_embedding.weight",
        "{}token_embedding.weight": "{}embeddings.token_embedding.weight",
        "{}ln_final.weight": "{}final_layer_norm.weight",
        "{}ln_final.bias": "{}final_layer_norm.bias",
    }
    for k, v in keys_to_replace.items():
        a, b = k.format(prefix_from), v.format(prefix_to)
        if a in sd:
            sd[b] = sd.pop(a)
    resblock_to_replace = {
        "ln_1": "layer_norm1",
        "ln_2": "layer_norm2",
        "mlp.c_fc": "mlp.fc1",
        "mlp.c_proj": "mlp.fc2",
        "attn.out_proj": "self_attn.out_proj",
    }
    for resblock in range(number):
        for x, y in resblock_to_replace.items():
            for suffix in ("weight", "bias"):
                k = "{}transformer.resblocks.{}.{}.{}".format(prefix_from, resblock, x, suffix)
                if k in sd:
                    sd["{}encoder.layers.{}.{}.{}".format(prefix_to, resblock, y, suffix)] = sd.pop(k)
        for suffix in ("weight", "bias"):
            k_from = "{}transformer.resblocks.{}.attn.in_proj_{}".format(prefix_from, resblock, suffix)
            if k_from in sd:
                weights = sd.pop(k_from)
                d = weights.shape[0] // 3
                for i, part in enumerate(("q_proj", "k_proj", "v_proj")):
                    sd["{}encoder.layers.{}.self_attn.{}.{}".format(prefix_to, resblock, part, suffix)] = weights[d * i : d * (i + 1)]
    return sd


def split_state_dict(sd: dict) -> tuple[dict, dict, str]:
    """(model weights, CLIP text weights in transformers names, image_model),
    the way ComfyUI's SAM3 model config prepares them."""
    keys = sd.keys()
    if "detector.backbone.vision_backbone.trunk.blocks.0.attn.qkv.weight" not in keys:
        raise ValueError("not a SAM 3 checkpoint (no detector.backbone.vision_backbone)")
    image_model = "SAM31" if "detector.backbone.vision_backbone.propagation_convs.0.conv_1x1.weight" in keys else "SAM3"

    clip = {k: sd.pop(k) for k in list(sd.keys()) if "language_backbone" in k and "resizer" not in k}
    for k in list(sd.keys()):
        if k.startswith("tracker.model."):
            sd["tracker." + k[len("tracker.model."):]] = sd.pop(k)
    for k in [k for k in list(sd.keys()) if ".attn.freqs_cis" in k]:
        sd.pop(k)
    for k in [k for k in list(sd.keys()) if k.endswith((".in_proj_weight", ".in_proj_bias"))]:
        t = sd.pop(k)
        base, suffix = k.rsplit(".in_proj_", 1)
        s = ".weight" if suffix == "weight" else ".bias"
        d = t.shape[0] // 3
        sd[base + ".q_proj" + s] = t[:d]
        sd[base + ".k_proj" + s] = t[d : 2 * d]
        sd[base + ".v_proj" + s] = t[2 * d :]
    for k in list(sd.keys()):
        if "sam_mask_decoder.transformer." not in k:
            continue
        new_k = k.replace(".mlp.lin1.", ".mlp.0.").replace(".mlp.lin2.", ".mlp.2.").replace(".norm_final_attn.", ".norm_final.")
        if new_k != k:
            sd[new_k] = sd.pop(k)

    text = {}
    for k, v in clip.items():
        for pre in ("detector.backbone.language_backbone.", "backbone.language_backbone."):
            if k.startswith(pre):
                text[k[len(pre):]] = v
                break
    text = _transformers_convert(text, "encoder.", "text_model.", 32)
    tp = "encoder.text_projection"
    if tp in text:
        text["text_projection.weight"] = text.pop(tp).transpose(0, 1).contiguous()
    text = {k: v for k, v in text.items() if k.startswith("text_model.")}
    return sd, text, image_model


# --------------------------------------------------------------- tokenizer


def _tokenizer_dirs() -> list[Path]:
    """Folders that hold CLIP's vocab.json + merges.txt in the three WebUIs."""
    out: list[Path] = []
    try:
        from ..paths import _webui_root

        root = _webui_root()
        out += [
            # Forge, Forge Neo
            root / "backend" / "huggingface" / "stabilityai" / "stable-diffusion-xl-base-1.0" / "tokenizer",
            root / "backend" / "huggingface" / "runwayml" / "stable-diffusion-v1-5" / "tokenizer",
            root / "comfy" / "sd1_tokenizer",  # reForge
            root / "ldm_patched" / "modules" / "sd1_tokenizer",  # older reForge
            root / "modules" / "models" / "sd1_tokenizer",
        ]
    except Exception:
        pass
    return out


def load_tokenizer(extra_dirs=()):
    from transformers import CLIPTokenizer

    for d in [*map(Path, extra_dirs), *_tokenizer_dirs()]:
        if (d / "vocab.json").is_file() and (d / "merges.txt").is_file():
            return CLIPTokenizer.from_pretrained(str(d))
    # Hugging Face cache (any SD1 model has put it there), offline first.
    for local_only in (True, False):
        try:
            return CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14", local_files_only=local_only)
        except Exception:
            continue
    raise RuntimeError("CLIP tokenizer files (vocab.json, merges.txt) not found")


def tokenize(tokenizer, text: str):
    """ComfyUI's SAM3 tokenizer: lower case, no brackets, [start] words [end],
    zero padded to 32, with the attention mask."""
    import torch

    text = text.lower().replace("(", "").replace(")", "").strip()
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][: MAX_TOKENS - 2]
    ids = [TOKEN_START, *ids, TOKEN_END]
    mask = [1] * len(ids) + [0] * (MAX_TOKENS - len(ids))
    ids = ids + [TOKEN_PAD] * (MAX_TOKENS - len(ids))
    return torch.tensor([ids]), torch.tensor([mask])


# ------------------------------------------------------------------ model


class Sam3:
    def __init__(self, path: Path, device=None, dtype=None, tokenizer_dirs=()):
        import torch
        from safetensors.torch import load_file
        from transformers import CLIPTextConfig, CLIPTextModel

        from . import _comfy
        from .detector import SAM3Model

        self.path = Path(path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if dtype is None:
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.dtype = dtype

        sd = load_file(str(self.path), device="cpu")
        model_sd, text_sd, self.image_model = split_state_dict(sd)

        # Built on the CPU in the target dtype with weight init skipped (the
        # layers in _comfy.operations do that), then filled from the file.
        model = SAM3Model(dtype=dtype, operations=_comfy.operations, image_model=self.image_model)
        missing, unexpected = model.load_state_dict(model_sd, strict=False)
        if missing:
            raise RuntimeError(f"SAM 3 weights missing {len(missing)} tensors, e.g. {missing[:3]}")
        del model_sd, sd
        self.model = model.to(device=self.device, dtype=dtype).eval()
        self.unexpected = unexpected

        text = CLIPTextModel(CLIPTextConfig(**CLIP_CONFIG))
        # transformers 4 nests the tower under .text_model, 5 does not always.
        if not any(k.startswith("text_model.") for k in text.state_dict()):
            text_sd = {k[len("text_model."):]: v for k, v in text_sd.items()}
        missing, _ = text.load_state_dict(text_sd, strict=False)
        missing = [k for k in missing if not k.endswith("position_ids")]
        if missing:
            raise RuntimeError(f"SAM 3 text encoder missing {len(missing)} tensors, e.g. {missing[:3]}")
        self.text = text.to(device=self.device, dtype=dtype).eval()
        self.tokenizer = load_tokenizer(tokenizer_dirs)

    def encode(self, term: str):
        import torch

        ids, mask = tokenize(self.tokenizer, term)
        with torch.no_grad():
            out = self.text(input_ids=ids.to(self.device), attention_mask=mask.to(self.device))
        return out.last_hidden_state.to(self.dtype), mask.to(self.device)

    def to(self, device):
        import torch

        device = torch.device(device)
        if device != self.device:
            self.model.to(device)
            self.text.to(device)
            self.device = device
        return self

    def detect(self, image, terms, threshold: float = 0.4, max_per_term: int = 10) -> list[Found]:
        """Every term's instances above `threshold`, best first per term."""
        import torch
        import torch.nn.functional as F

        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        t = torch.from_numpy(np.array(rgb)).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        frame = F.interpolate(t, size=(SIZE, SIZE), mode="bilinear").to(self.dtype)
        det = self.model.detector
        out: list[Found] = []
        with torch.no_grad():
            features, positions, _, _ = det._get_backbone_features(frame)
            for term in terms:
                emb, mask = self.encode(term)
                emb = det.backbone["language_backbone"]["resizer"](emb)
                boxes, scores, masks, _ = det._detect(features, positions, emb, mask.bool(), None, None)
                probs = scores[0].float().sigmoid()
                keep = torch.nonzero(probs > float(threshold)).flatten()
                keep = keep[probs[keep].argsort(descending=True)][: max(1, int(max_per_term))]
                if keep.numel() == 0:
                    continue
                kb = (boxes[0][keep].float() * torch.tensor([w, h, w, h], device=boxes.device)).cpu().numpy()
                km = F.interpolate(masks[0][keep][:, None].float(), size=(h, w), mode="bilinear")[:, 0]
                km = (km > 0).float().cpu().numpy()
                for b, s, m in zip(kb, probs[keep].cpu().numpy(), km):
                    out.append(Found(term=term, box=tuple(float(v) for v in b), score=float(s), mask=m.astype(np.float32)))
        return out


def get(path: Path, device=None) -> Sam3:
    """The loaded model for `path`, loading it the first time."""
    key = str(Path(path).resolve())
    with _LOCK:
        model = _LOADED.get(key)
        if model is None:
            _LOADED.clear()
            model = Sam3(Path(path), device=device)
            _LOADED[key] = model
        elif device is not None:
            model.to(device)
        return model


def free() -> None:
    with _LOCK:
        had = bool(_LOADED)
        _LOADED.clear()
    if had:
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
