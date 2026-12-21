"""Visual-only REVIS adapted from antgroup/Revis (Apache-2.0).
Changes: deterministic PCA, adaptive gain and Qwen binary scoring.
"""

import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import PCA

from reference.llm_layers import MADRSteeringHook_visual_only, get_llm_layers_module


def component(x):
    if len(x) < 2 or not torch.isfinite(x).all():
        raise ValueError("PCA requires >=2 finite samples")
    if x.std(0).max() <= 1e-6:
        return torch.zeros_like(x[0])
    axis = torch.from_numpy(
        PCA(1, svd_solver="full").fit(x.float().cpu().numpy()).components_[0]
    )
    return axis * x.norm(dim=-1).mean()


def directions(raw, prior):
    u = F.normalize(component(prior), dim=0)
    cleaned = raw - (raw @ u)[:, None] * u
    return {"visual": component(cleaned), "raw": component(raw)}


class Gate(MADRSteeringHook_visual_only):
    def __init__(self, v, layer, tau, mode, alpha=2.5):
        super().__init__({"visual": v}, layer, alpha, tau, 1.0)
        self.mode = mode
        self.counts = []

    def hook_fn(self, module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        v = self.v_vis.to(h.device).float()
        risk = -F.cosine_similarity(h.float(), v, dim=-1)
        active = risk > self.tau_low
        gain = active.float()
        if self.mode == "adaptive":
            gain *= torch.sigmoid((risk - self.tau_low) / 0.05) * 2
        elif self.mode == "always":
            gain = torch.ones_like(gain)
        elif self.mode != "fixed":
            raise ValueError(self.mode)
        self.counts.append((gain.count_nonzero().item(), gain.numel()))
        new = h + (self.alpha_vis * gain[..., None] * v).to(h.dtype)
        return (new, *output[1:]) if isinstance(output, tuple) else new


class Qwen:
    def __init__(self, name, nf4=False):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = (
            torch.float32
            if device == "cpu"
            else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        )
        options = {"torch_dtype": dtype}
        if nf4:
            if device != "cuda":
                raise RuntimeError("NF4 requires CUDA in this runner")
            from transformers import BitsAndBytesConfig

            options.update(
                device_map={"": 0},
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                    llm_int8_skip_modules=["visual", "lm_head"],
                ),
            )
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            name, **options
        ).eval()
        if not nf4:
            self.model.to(device)
        elif not getattr(self.model, "is_loaded_in_4bit", False):
            raise RuntimeError("4-bit loading failed")
        print("Model ready", device, dtype, "NF4", nf4, flush=True)
        self.processor = AutoProcessor.from_pretrained(name, max_pixels=512 * 28 * 28)
        self.layers = get_llm_layers_module(self.model)
        ids = [
            self.processor.tokenizer.encode(s, add_special_tokens=False)
            for s in ("Yes", "No")
        ]
        if any(len(i) != 1 for i in ids) or ids[0] == ids[1]:
            raise ValueError("Expected distinct single-token answers")
        self.ids = [i[0] for i in ids]

    def encode(self, image, q, a=None):
        content = []
        images = None
        if image:
            with Image.open(image) as im:
                images = [im.convert("RGB")]
            content.append({"type": "image"})
        content.append({"type": "text", "text": q})
        messages = [{"role": "user", "content": content}]
        if a is not None:
            messages.append(
                {"role": "assistant", "content": [{"type": "text", "text": a}]}
            )
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=a is None
        )
        return self.processor(text=[prompt], images=images, return_tensors="pt").to(
            self.model.device
        )

    @torch.inference_mode()
    def states(self, image, q, a):
        out = self.model(
            **self.encode(image, q, a), output_hidden_states=True, use_cache=False
        )
        return torch.stack([h[0, -1].float().cpu() for h in out.hidden_states[1:]])

    @torch.inference_mode()
    def predict(self, image, q, gate):
        if gate:
            gate.attach(self.layers[gate.layer_idx])
        try:
            out = self.model(
                **self.encode(image, q + " Answer Yes or No."), use_cache=False
            )
            scores = out.logits[0, -1, self.ids].float()
            if not torch.isfinite(scores).all():
                raise ValueError("Invalid logits")
            return ("yes", "no")[scores.argmax().item()], float(scores[0] - scores[1])
        finally:
            if gate:
                gate.detach()


def extract(model, rows, root, layers):
    raw, prior = [], []
    for row in rows:
        q = row.get("question", "Describe the image in detail.")
        a = row["caption"]

        def states(path, answer, q=q):
            return model.states(path, q, answer)[layers]

        raw.append(states(root / (row["image_id"] + ".jpg"), a) - states(None, a))
        prior.append(
            states(None, row["h_caption"])
            - states(None, "Without an image, I cannot describe the scene.")
        )
    return {
        i: directions(x, y)
        for i, x, y in zip(
            layers, torch.stack(raw).transpose(0, 1), torch.stack(prior).transpose(0, 1)
        )
    }
