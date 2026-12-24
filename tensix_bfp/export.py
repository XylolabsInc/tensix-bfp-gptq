# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Export a Hugging Face checkpoint whose linear projections lie on TT-NN's block floating point
grids (bfloat8_b, bfloat4_b), rounded to nearest or by GPTQ, as bf16 safetensors.

  python -m tensix_bfp.export --config CONFIG.toml --model BASE_DIR --out OUT_DIR \\
      [--variant SPEC] [--device cuda:0] [--data DIR] [--method exp|gptq] [--bfp8 rtn|exp|gptq]

The model runs one decoder layer at a time. For a GPTQ variant each layer first runs on the
calibration sequences with every projection as a bf16 matmul with float32 accumulation (the
residual stream in float32), recording the Hessian of every projection input: the plain-normed
residual before the token mixer ("in") and before the MLP ("mlp"), multiplied by the norm weight
on both sides, and the inputs of the output and down projections as they are. The layer's
projections are then rounded with those Hessians and written out, and the calibration stream
moves on through the original layer.

A VARIANT is a comma list: GROUP=FMT for the family's groups (attn_qkv, attn_o, mlp_gate_up,
mlp_down, lm_head; Qwen3.5 adds gdn_in, gdn_out and ab; its MoE has shared_gate_up, shared_down,
moe_gate_up and moe_down for the MLP), all=FMT (every group), mix=FMT (the
token mixers), mlp=FMT (the MLP), GROUP@LAYERS=FMT (those layers only, LAYERS as 36-39+50), gptq,
and damp=X. Formats: bf16, bfp8, bfp4. Unnamed groups stay bf16, Qwen3.5's ab group bfp8.

The output directory holds:
  layers-NN.safetensors          decoder layer NN: every rounded matrix as a bf16 tensor whose
                                 values lie exactly on its grid, the other tensors as stored
  head.safetensors               the LM head (rounded the same way) and the final norm
  rest.safetensors               every other tensor of the original (embedding, MTP, vision ...)
  model.safetensors.index.json   the weight map
  quant4.json                    the variant and every projection's format per layer
  config.json, tokenizer files   model metadata and the original tokenizer
"""

import argparse
import json
import re
import shutil
import time
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch
from packaging.version import Version

from . import data as datamod
from . import gptq as gptq_module
from .bfp import EXP_OFFSETS, bfp_search_weight, bfp_weight, parse_fmt, quantize, rel
from .chronos3 import ATTENTION as CHRONOS3_ATTENTION
from .chronos3 import MLP as CHRONOS3_MLP
from .chronos3 import export_chronos3
from .gptq import Hessian, bound_growth, gptq_prep, round_proj

DEFAULTS = {
    "calib": {"texts": ["calib_en", "calib_ko"], "tokens": 24576, "seq": 1024},
    "eval": {
        "texts": ["eval_en", "eval_ko"],
        "tokens": 2048,
        "chunks": 1,
        "formats": ["raw"],
        "chat_user": "Write an encyclopedia article.",
    },
    "quant": {"damp": 0.1, "variants": [], "prep_cache": False},
}
MANIFEST = "quant4.json"
FORMATS = ("bf16", "bfp8", "bfp4")


def load_config(path):
    """A TOML config with the defaults filled in. [quant] prep_cache is accepted and ignored."""
    cfg = tomllib.loads(Path(path).read_text())
    for k, v in DEFAULTS.items():
        cfg[k] = {**v, **cfg.get(k, {})}
    return cfg


# --- model families -----------------------------------------------------------------------------


@dataclass
class Proj:
    group: str  # the variant's key
    site: str  # the input whose Hessian GPTQ reads


@dataclass
class Family:
    name: str
    prefix: str  # of the text model's tensors in the checkpoint
    norm_offset: float  # the RMSNorms multiply by norm_offset + w
    linears: dict  # module name in a decoder layer -> Proj
    groups: tuple = ()
    mlp_norm: str = "post_attention_layernorm"  # the norm before the MLP
    in_norm: str = "input_layernorm"  # the norm before the token mixer
    final_norm: str = "norm"
    embed_scale: bool = False  # the embedding times sqrt(hidden), in the weight's dtype
    rope_per_type: bool = False  # one rotary embedding per layer type
    bos_first: bool = False  # every real input starts with the begin-of-sequence token
    embed: str = "embed_tokens"
    experts: dict = field(default_factory=dict)  # stacked [experts, out, in] tensor name -> Proj

    def site_norm(self, site):
        return {"in": self.in_norm, "mlp": self.mlp_norm}.get(site)

    # --- transformers classes -------------------------------------------------------------

    def config(self, hf_dir):
        if self.name == "qwen3_5":
            from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig as C
        elif self.name == "gemma4_unified":
            from transformers.models.gemma4_unified.configuration_gemma4_unified import (
                Gemma4UnifiedTextConfig as C,
            )
        elif self.name == "gemma4":
            from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig as C
        elif self.name == "qwen3":
            from transformers.models.qwen3.configuration_qwen3 import Qwen3Config as C
        elif self.name == "qwen2":
            from transformers.models.qwen2.configuration_qwen2 import Qwen2Config as C
        elif self.name == "glm4v_text":
            from transformers.models.glm4v.configuration_glm4v import Glm4vTextConfig as C
        elif self.name == "ministral3":  # the text-only copy (tensix_bfp.ministral3)
            from transformers.models.ministral3.configuration_ministral3 import Ministral3Config

            c = json.loads((Path(hf_dir) / "config.json").read_text())
            cfg = Ministral3Config(**c.get("text_config", c))
            cfg._attn_implementation = "sdpa"
            assert cfg.sliding_window is None, "ministral3: a sliding window is not modeled"
            return cfg
        else:
            from transformers import LlamaConfig as C
        cfg = C.from_pretrained(hf_dir)
        cfg._attn_implementation = "sdpa"
        if self.name.startswith("gemma4"):  # the text config of a multimodal checkpoint
            t = json.loads((Path(hf_dir) / "config.json").read_text()).get("text_config", {})
            for k in ("num_hidden_layers", "hidden_size", "intermediate_size", "vocab_size"):
                assert getattr(cfg, k) == t[k], (
                    f"{self.name} config: {k} {getattr(cfg, k)} != {t[k]}"
                )
        return cfg

    def layer(self, cfg, i):
        """Decoder layer i on the meta device (load_state_dict(assign=True) fills it)."""
        with torch.device("meta"):
            if self.name == "qwen3_5":
                from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

                return hf.Qwen3_5DecoderLayer(cfg, i)
            if self.name == "gemma4_unified":
                from transformers.models.gemma4_unified import modeling_gemma4_unified as hf

                return hf.Gemma4UnifiedTextDecoderLayer(cfg, i)
            if self.name == "gemma4":
                from transformers.models.gemma4 import modeling_gemma4 as hf

                assert not getattr(cfg, "enable_moe_block", False), "gemma4: MoE is not supported"
                return hf.Gemma4TextDecoderLayer(cfg, i)
            if self.name == "ministral3":
                # Mistral's layer: Ministral 3's attention differs only by a query scale that is
                # 1 below original_max_position_embeddings, far beyond every sequence here
                from transformers.models.mistral import modeling_mistral as hf

                return hf.MistralDecoderLayer(cfg, i)
            if self.name == "qwen3":
                from transformers.models.qwen3 import modeling_qwen3 as hf

                return hf.Qwen3DecoderLayer(cfg, i)
            if self.name == "qwen2":
                from transformers.models.qwen2 import modeling_qwen2 as hf

                assert not cfg.use_sliding_window, "qwen2: a sliding window is not modeled"
                return hf.Qwen2DecoderLayer(cfg, i)
            if self.name == "glm4v_text":
                from transformers.models.glm4v import modeling_glm4v as hf

                return hf.Glm4vTextDecoderLayer(cfg, i)
            from transformers.models.llama import modeling_llama as hf

            return hf.LlamaDecoderLayer(cfg, i)

    def rotary(self, cfg):
        if self.name == "qwen3_5":
            from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

            return hf.Qwen3_5TextRotaryEmbedding(cfg)
        if self.name == "gemma4_unified":
            from transformers.models.gemma4_unified import modeling_gemma4_unified as hf

            return hf.Gemma4UnifiedTextRotaryEmbedding(cfg)
        if self.name == "gemma4":
            from transformers.models.gemma4 import modeling_gemma4 as hf

            return hf.Gemma4TextRotaryEmbedding(cfg)
        if self.name == "qwen3":
            from transformers.models.qwen3 import modeling_qwen3 as hf

            return hf.Qwen3RotaryEmbedding(config=cfg)
        if self.name == "qwen2":
            from transformers.models.qwen2 import modeling_qwen2 as hf

            return hf.Qwen2RotaryEmbedding(config=cfg)
        if self.name == "glm4v_text":
            from transformers.models.glm4v import modeling_glm4v as hf

            return hf.Glm4vTextRotaryEmbedding(cfg)
        if self.name == "ministral3":
            from transformers.models.ministral3 import modeling_ministral3 as hf

            return hf.Ministral3RotaryEmbedding(config=cfg)
        from transformers.models.llama import modeling_llama as hf

        return hf.LlamaRotaryEmbedding(config=cfg)

    def rope_kind(self, cfg, i):
        """Layer i's rotary embedding: its layer type where the family has one per type, None for
        one shared by every layer, False for a layer without one."""
        if not self.rope_per_type:
            return None
        kind = cfg.layer_types[i]
        return kind if kind in cfg.rope_parameters else False

    @staticmethod
    def mixer(m, a_in, rope):
        """The layer's token mixer on its normed input, causal, without a cache."""
        if getattr(m, "block_type", "full_attention") == "linear_attention":
            return m.linear_attn(hidden_states=a_in, cache_params=None)
        return m.self_attn(
            hidden_states=a_in, position_embeddings=rope, attention_mask=None, past_key_values=None
        )[0]

    def unused(self, cfg, i):
        """Prefixes of layer i's tensors its module does not take: Gemma 4 E2B/E4B's KV-sharing
        layers keep k/v weights they never use."""
        if self.name.startswith("gemma4"):
            shared = getattr(cfg, "num_kv_shared_layers", 0) or 0
            if shared and i >= cfg.num_hidden_layers - shared:
                return ("self_attn.k_", "self_attn.v_")
        return ()

    def per_layer_inputs(self, md, seqs, embeds):
        """Gemma 4 E2B/E4B's per-layer inputs, one [1, T, layers, d] float32 tensor per sequence:
        the token's rows of embed_tokens_per_layer times sqrt(d), plus the scaled embedding
        projected per layer, times hidden^-0.5 and RMS-normed with per_layer_projection_norm; the
        sum times 2^-0.5. None for every other model."""
        d = (
            getattr(md.hf, "hidden_size_per_layer_input", 0)
            if self.name.startswith("gemma4")
            else 0
        )
        if not d:
            return [None] * len(seqs)
        cfg, p, n = md.hf, self.prefix, md.hf.num_hidden_layers
        table = p + "embed_tokens_per_layer.weight"
        w = md.ckpt.get(p + "per_layer_model_projection.weight").float()  # [n * d, hidden]
        nw = md.ckpt.get(p + "per_layer_projection_norm.weight").float()
        tok_scale = float(torch.tensor(d**0.5).bfloat16())  # in the table's dtype
        out = []
        for ids, x in zip(seqs, embeds, strict=True):
            t = len(ids)
            tok = md.gather(table, ids).float().reshape(1, t, n, d) * tok_scale
            proj = ((x.float() @ w.T) * cfg.hidden_size**-0.5).reshape(1, t, n, d)
            proj = proj * torch.pow(proj.pow(2).mean(-1, keepdim=True) + cfg.rms_norm_eps, -0.5)
            out.append((proj * nw + tok) * 2**-0.5)
        return out

    def run_layer(self, m, h, rope, parts=False, ctx=None):
        """h [B, T, dim] through layer m: the output, or (a_in, a_out, mid, f_in, f_out, out),
        mid being the residual the MLP's norm reads. ctx: what a sequence's layers share beyond
        the residual (Gemma 4: the KV-sharing layers' keys and values, the per-layer input)."""
        if self.name.startswith("gemma4"):
            return self._run_gemma4(m, h, rope, parts, ctx or {"kv": {}, "ple": None})
        a_in = m.input_layernorm(h)
        a_out = self.mixer(m, a_in, rope)
        if self.name == "glm4v_text":
            a_out = m.post_self_attn_layernorm(a_out)
        mid = h + a_out
        f_in = m.post_attention_layernorm(mid)
        f_out = m.mlp(f_in)
        if self.name == "glm4v_text":
            f_out = m.post_mlp_layernorm(f_out)
        out = mid + f_out
        return (a_in, a_out, mid, f_in, f_out, out) if parts else out

    @staticmethod
    def _run_gemma4(m, h, rope, parts, ctx):
        """Gemma 4's decoder layer without a cache: causal, the sliding window as an explicit
        mask where the sequence is longer than it, the per-layer input after the MLP (E2B/E4B),
        the KV-sharing layers reading what the last earlier layer of their type stored."""
        att = m.self_attn
        t = h.shape[1]
        mask = (
            window_mask(t, att.sliding_window, h.device)
            if att.is_sliding and t > att.sliding_window
            else None
        )
        a_in = m.input_layernorm(h)
        a = m.self_attn(
            hidden_states=a_in,
            position_embeddings=rope,
            attention_mask=mask,
            shared_kv_states=ctx["kv"],
            past_key_values=None,
        )[0]
        a_out = m.post_attention_layernorm(a)
        mid = h + a_out
        f_in = m.pre_feedforward_layernorm(mid)
        f = m.mlp(f_in)
        f_out = m.post_feedforward_layernorm(f)
        out = mid + f_out
        if getattr(m, "hidden_size_per_layer_input", 0):
            g = m.act_fn(m.per_layer_input_gate(out)) * ctx["ple"]
            out = out + m.post_per_layer_input_norm(m.per_layer_projection(g))
        out = out * m.layer_scalar
        return (a_in, a_out, mid, f_in, f_out, out) if parts else out


def window_mask(t, window, device=None):
    """[1, 1, t, t] additive mask: causal, each query seeing at most `window` keys, itself
    included."""
    dev = device or torch.get_default_device()
    q, k = torch.arange(t, device=dev)[:, None], torch.arange(t, device=dev)[None, :]
    return torch.where((k <= q) & (q - k < window), 0.0, float("-inf"))[None, None]


def lfm3_native_config(raw):
    try:
        import transformers
    except ImportError as e:
        raise ImportError("LFM3 export and evaluation require transformers>=5.25.0") from e

    if Version(transformers.__version__) < Version("5.25.0"):
        raise ImportError("LFM3 export and evaluation require transformers>=5.25.0")

    text = dict(raw.get("text_config", raw))
    if text.get("model_type") != "lfm3":
        raise ValueError("LFM3 requires an lfm3 text config")
    text["rope_parameters"] = {kind: dict(rope) for kind, rope in text["rope_parameters"].items()}
    for rope in text["rope_parameters"].values():
        # Liquid's partial default uses the full-head frequencies and a zero tail.
        if rope["rope_type"] == "default" and rope.get("partial_rotary_factor", 1.0) != 1:
            rope["rope_type"] = "proportional"
    cfg = transformers.Lfm3Config.from_dict(text)
    cfg._attn_implementation = "sdpa"
    return cfg


def lfm3_native_name(name):
    return name.replace("self_attn.gate_proj.weight", "self_attn.g_proj.weight")


def load_lfm3_weights(module, weights):
    """Apply the checkpoint gate alias and require every decoder weight."""
    state = {}
    for name, value in weights.items():
        key = lfm3_native_name(name)
        if key in state:
            raise ValueError(f"duplicate LFM3 weight aliases for {key}")
        state[key] = value
    module.load_state_dict(state, assign=True, strict=True)
    for name, value in module.state_dict().items():
        if name.endswith("self_attn.g_proj.weight") and not torch.equal(value, state[name]):
            raise ValueError(f"LFM3 loaded a different attention gate for {name}")


def load_lfm3_text(model_dir, raw, device):
    """Load a complete native BF16 text decoder from either checkpoint layout."""
    cfg = lfm3_native_config(raw)
    from transformers import GenerationConfig, Lfm3ForCausalLM
    from transformers.models.lfm3.modeling_lfm3 import Lfm3RotaryEmbedding

    omni = raw["model_type"] == "lfm3_omni"
    checkpoint = Checkpoint(model_dir, "model.language_model." if omni else "model.")
    with torch.device("meta"):
        model = Lfm3ForCausalLM(cfg)
    model.model.rotary_emb = Lfm3RotaryEmbedding(cfg).to(device)
    names = [
        name
        for name in checkpoint.index
        if not omni or name.startswith(checkpoint.prefix) or name == "lm_head.weight"
    ]
    state = {
        "model." + name[len(checkpoint.prefix) :]
        if name.startswith(checkpoint.prefix)
        else name: value.to(device=device, dtype=torch.bfloat16)
        for name, value in checkpoint._read(names).items()
    }
    if cfg.tie_word_embeddings and "model.embed_tokens.weight" in state:
        embed = state["model.embed_tokens.weight"]
        head = state.setdefault("lm_head.weight", embed)
        if head is not embed and not torch.equal(head, embed):
            raise ValueError("LFM3 has different values for the tied embedding and LM head")
    load_lfm3_weights(model, state)
    generation = checkpoint.dir / "generation_config.json"
    if generation.is_file():
        model.generation_config = GenerationConfig.from_dict(json.loads(generation.read_text()))
        model.generation_config.stop_strings = None
    return model.eval()


class Lfm3Family(Family):
    def config(self, hf_dir):
        return lfm3_native_config(json.loads((Path(hf_dir) / "config.json").read_text()))

    def layer(self, cfg, i):
        from transformers.models.lfm3.modeling_lfm3 import Lfm3DecoderLayer

        with torch.device("meta"):
            return Lfm3DecoderLayer(cfg, i)

    def rotary(self, cfg):
        from transformers.models.lfm3.modeling_lfm3 import Lfm3RotaryEmbedding

        return Lfm3RotaryEmbedding(cfg)

    def unused(self, cfg, i):
        return ("self_attn.",) if cfg.layer_types[i] == "conv" else ("conv.",)

    def run_layer(self, m, h, rope, parts=False, ctx=None):
        a_in = m.operator_norm(h)
        if m.is_attention_layer:
            window = m.self_attn.sliding_window
            t = h.shape[1]
            mask = window_mask(t, window, h.device) if window and t > window else None
            a = m.self_attn(a_in, position_embeddings=rope, attention_mask=mask)[0]
        else:
            a = m.conv(a_in)
        a_out = m.post_operator_norm(a)
        mid = h + a_out
        f_in = m.ffn_norm(mid)
        f_out = m.post_ffn_norm(m.feed_forward(f_in))
        out = mid + f_out
        return (a_in, a_out, mid, f_in, f_out, out) if parts else out


class Raon1Family(Family):
    def config(self, hf_dir):
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(
            str(Path(hf_dir).resolve()), trust_remote_code=True, local_files_only=True
        )

    def rotary(self, cfg):
        return None  # Raon's MLA uses NoPE.


class Qwen35MoeFamily(Family):
    """Qwen3.5 / Qwen3.6 MoE: the dense family's token mixers, routed experts stored as one 3-D tensor
    per projection, and one shared expert. The router stays bf16."""

    def config(self, hf_dir):
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

        cfg = Qwen3_5MoeTextConfig.from_pretrained(hf_dir)
        cfg._attn_implementation = "sdpa"
        return cfg

    def layer(self, cfg, i):
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as hf

        with torch.device("meta"):
            return hf.Qwen3_5MoeDecoderLayer(cfg, i)

    def rotary(self, cfg):
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as hf

        return hf.Qwen3_5MoeTextRotaryEmbedding(cfg)

    def native(self, raw):
        """A layer's tensors with numbered experts stacked as transformers stacks them."""
        pattern = re.compile(r"(.*\.mlp\.experts\.)(\d+)\.(gate|up|down)_proj\.weight")
        parts, out = {}, {}
        for k, w in raw.items():
            if m := pattern.fullmatch(k):
                parts.setdefault(m[1], {}).setdefault(int(m[2]), {})[m[3]] = w
            else:
                out[k] = w
        for prefix, experts in parts.items():
            if sorted(experts) != list(range(len(experts))) or any(
                len(e) != 3 for e in experts.values()
            ):
                raise ValueError(f"{prefix}: expert numbers or projections are missing")
            es = [experts[e] for e in range(len(experts))]
            out[prefix + "gate_up_proj"] = torch.stack(
                [torch.cat((e["gate"], e["up"])) for e in es]
            )
            out[prefix + "down_proj"] = torch.stack([e["down"] for e in es])
        return out

    @staticmethod
    def patch_experts(m, hessians):
        """The routed experts as bf16 matmuls with float32 accumulation; hessians[e] gets the inputs
        of expert e's down projection, from the tokens routed to it."""
        x = m.mlp.experts
        gate_up, down = x.gate_up_proj.data.bfloat16(), x.down_proj.data.bfloat16()

        def forward(h, index, weights):
            out = torch.zeros_like(h, dtype=torch.float32)
            for e in index.unique().tolist():
                token, slot = torch.where(index == e)
                g, u = (h[token].bfloat16() @ gate_up[e].T).float().chunk(2, dim=-1)
                a = x.act_fn(g) * u
                hessians[e].add(a)
                y = (a.bfloat16() @ down[e].T).float()
                out.index_add_(0, token, y * weights[token, slot, None].float())
            return out

        x.forward = forward
        x.gate_up_proj = x.down_proj = None


ATTENTION = {
    "self_attn.q_proj": Proj("attn_qkv", "in"),
    "self_attn.k_proj": Proj("attn_qkv", "in"),
    "self_attn.v_proj": Proj("attn_qkv", "in"),
    "self_attn.o_proj": Proj("attn_o", "o"),
}
DENSE_MLP = {
    "mlp.gate_proj": Proj("mlp_gate_up", "mlp"),
    "mlp.up_proj": Proj("mlp_gate_up", "mlp"),
    "mlp.down_proj": Proj("mlp_down", "down"),
}
RAON1_LINEARS = {
    **{
        f"self_attn.{name}": Proj("attn_qkv", "self_attn")
        for name in (
            "q_proj",
            "k_proj",
            "v_proj",
            "q_a_proj",
            "kv_a_proj_with_mqa",
            "g_proj",
            "b_proj",
            "rda_w_proj",
            "f_a_proj",
        )
    },
    **{
        f"self_attn.{name}": Proj("attn_qkv", f"self_attn.{name}")
        for name in ("q_b_proj", "kv_b_proj", "f_b_proj")
    },
    "self_attn.o_proj": Proj("attn_o", "self_attn.o_proj"),
    **{
        f"{prefix}.{name}": Proj(group, f"{prefix}.{site}")
        for prefix in ("mlp", "moe.shared_experts")
        for name, group, site in (
            ("gate_proj", "mlp_gate_up", "gate_proj"),
            ("up_proj", "mlp_gate_up", "gate_proj"),
            ("down_proj", "mlp_down", "down_proj"),
        )
    },
}
ZIMAGE_LINEARS = {
    "attention.to_q": Proj("attn_qkv", "in"),
    "attention.to_k": Proj("attn_qkv", "in"),
    "attention.to_v": Proj("attn_qkv", "in"),
    "attention.to_out.0": Proj("attn_o", "o"),
    "feed_forward.w1": Proj("mlp_gate_up", "mlp"),
    "feed_forward.w3": Proj("mlp_gate_up", "mlp"),
    "feed_forward.w2": Proj("mlp_down", "down"),
}
LLAMA_GROUPS = ("attn_qkv", "attn_o", "mlp_gate_up", "mlp_down", "lm_head")

WHISPER_LINEARS = {
    f"{stack}.{site}.{proj}_proj": Proj("attn_o" if proj == "out" else "attn_qkv", "")
    for stack, site in (
        ("encoder", "self_attn"),
        ("decoder", "self_attn"),
        ("decoder", "encoder_attn"),
    )
    for proj in ("q", "k", "v", "out")
}
WHISPER_LINEARS.update(
    {
        f"{stack}.{fc}": Proj(f"{stack[:3]}_{fc}", fc)
        for stack in ("encoder", "decoder")
        for fc in ("fc1", "fc2")
    }
)

QWEN35_MIXERS = {
    "linear_attn.in_proj_qkv": Proj("gdn_in", "in"),
    "linear_attn.in_proj_z": Proj("gdn_in", "in"),
    "linear_attn.in_proj_a": Proj("ab", "in"),
    "linear_attn.in_proj_b": Proj("ab", "in"),
    "linear_attn.out_proj": Proj("gdn_out", "out"),
    **ATTENTION,
}

FAMILIES = {
    "chronos3": Family(
        "chronos3",
        "encoder.block.",
        0.0,
        {
            **dict.fromkeys(CHRONOS3_ATTENTION, Proj("attention", "")),
            **{
                name: Proj("mlp", site)
                for name, site in zip(CHRONOS3_MLP, ("wi", "wo"), strict=True)
            },
        },
        groups=("attention", "mlp"),
    ),
    "whisper": Family(
        "whisper",
        "model.decoder.",
        0.0,
        WHISPER_LINEARS,
        ("attn_qkv", "attn_o", "enc_fc1", "enc_fc2", "dec_fc1", "dec_fc2", "lm_head"),
    ),
    # Qwen3.5 / Qwen3.8 dense: Gated DeltaNet and gated attention layers, (1 + w) RMSNorms
    "qwen3_5": Family(
        "qwen3_5",
        "model.language_model.",
        1.0,
        {**QWEN35_MIXERS, **DENSE_MLP},
        groups=("gdn_in", "gdn_out", "attn_qkv", "attn_o", "mlp_gate_up", "mlp_down", "lm_head"),
    ),
    # Qwen3.5 / Qwen3.6 MoE: the same mixers, routed experts and a shared expert
    "qwen3_5_moe": Qwen35MoeFamily(
        "qwen3_5_moe",
        "model.language_model.",
        1.0,
        {
            **QWEN35_MIXERS,
            "mlp.shared_expert.gate_proj": Proj("shared_gate_up", "mlp"),
            "mlp.shared_expert.up_proj": Proj("shared_gate_up", "mlp"),
            "mlp.shared_expert.down_proj": Proj("shared_down", "down"),
            "mlp.shared_expert_gate": Proj("router", "mlp"),
        },
        groups=(
            "gdn_in",
            "gdn_out",
            "attn_qkv",
            "attn_o",
            "shared_gate_up",
            "shared_down",
            "moe_gate_up",
            "moe_down",
            "lm_head",
        ),
        experts={
            "mlp.experts.gate_up_proj": Proj("moe_gate_up", "mlp"),
            "mlp.experts.down_proj": Proj("moe_down", "experts"),
        },
    ),
    "lfm3": Lfm3Family(
        "lfm3",
        "model.",
        0.0,
        {
            **ATTENTION,
            "self_attn.gate_proj": Proj("attn_gate", "in"),
            "conv.in_proj": Proj("conv_in", "in"),
            "conv.out_proj": Proj("conv_out", "conv_out"),
            "feed_forward.w1": Proj("mlp_gate_up", "mlp"),
            "feed_forward.w3": Proj("mlp_gate_up", "mlp"),
            "feed_forward.w2": Proj("mlp_down", "down"),
        },
        (*LLAMA_GROUPS, "attn_gate", "conv_in", "conv_out"),
        in_norm="operator_norm",
        mlp_norm="ffn_norm",
        final_norm="embedding_norm",
        rope_per_type=True,
        bos_first=True,
    ),
    # Llama 3.x: the tokenizer starts every input with the begin-of-sequence token
    "llama": Family(
        "llama", "model.", 0.0, {**ATTENTION, **DENSE_MLP}, LLAMA_GROUPS, bos_first=True
    ),
    # Ministral 3 (text-only copy): Llama's tensors, YaRN rotary, an untied head
    "ministral3": Family(
        "ministral3", "model.", 0.0, {**ATTENTION, **DENSE_MLP}, LLAMA_GROUPS, bos_first=True
    ),
    "raon1_mini": Raon1Family(
        "raon1_mini",
        "model.",
        0.0,
        RAON1_LINEARS,
        (*LLAMA_GROUPS, "experts_gate_up", "experts_down"),
    ),
    # Qwen3 dense: Llama's projections, a per-head q_norm and k_norm inside the attention
    "qwen3": Family("qwen3", "model.", 0.0, {**ATTENTION, **DENSE_MLP}, LLAMA_GROUPS),
    "qwen3_tts": Family(
        "qwen3_tts", "talker.model.", 0.0, {**ATTENTION, **DENSE_MLP}, LLAMA_GROUPS
    ),
    # Qwen2 / Qwen2.5: Llama's projections with a bias on q, k and v (kept as stored)
    "qwen2": Family("qwen2", "model.", 0.0, {**ATTENTION, **DENSE_MLP}, LLAMA_GROUPS),
    "glm4v_text": Family(
        "glm4v_text",
        "model.language_model.",
        0.0,
        {
            **ATTENTION,
            "mlp.gate_up_proj": Proj("mlp_gate_up", "mlp"),
            "mlp.down_proj": DENSE_MLP["mlp.down_proj"],
        },
        LLAMA_GROUPS,
    ),
    # Gemma 4 dense text decoder: sliding and full attention, norms before and after each block
    "gemma4": Family(
        "gemma4",
        "model.language_model.",
        0.0,
        {**ATTENTION, **DENSE_MLP},
        LLAMA_GROUPS,
        mlp_norm="pre_feedforward_layernorm",
        embed_scale=True,
        rope_per_type=True,
        bos_first=True,
    ),
}
# Gemma 4 12B: the same layer under transformers' gemma4_unified classes
FAMILIES["gemma4_unified"] = replace(FAMILIES["gemma4"], name="gemma4_unified")
# variant shorthands: name -> the groups it sets
SHORTHANDS = {
    "mix": ("gdn_in", "gdn_out", "conv_in", "conv_out", "attn_qkv", "attn_o", "attn_gate"),
    "mlp": ("mlp_gate_up", "mlp_down", "shared_gate_up", "shared_down", "moe_gate_up", "moe_down"),
}


# --- the checkpoint -----------------------------------------------------------------------------


class Checkpoint:
    """Lazy access to a checkpoint's safetensors shards: one tensor, or one decoder layer, read
    on the CPU and moved to `device`."""

    def __init__(self, hf_dir, prefix, embed="embed_tokens", device="cpu"):
        self.dir = Path(hf_dir)
        self.prefix = prefix
        self.embed_name = embed
        self.device = device
        index = self.dir / "model.safetensors.index.json"
        if index.exists():
            self.index = json.loads(index.read_text())["weight_map"]
        else:  # a single-file checkpoint
            from safetensors import safe_open

            with safe_open(str(self.dir / "model.safetensors"), framework="pt") as f:
                self.index = dict.fromkeys(f.keys(), "model.safetensors")

    def _read(self, names):
        from safetensors import safe_open

        out = {}
        with torch.device("cpu"):
            for shard in sorted({self.index[n] for n in names}):
                with safe_open(str(self.dir / shard), framework="pt", device="cpu") as f:
                    for n in names:
                        if self.index[n] == shard:
                            out[n] = f.get_tensor(n)
        return {n: t.to(self.device) for n, t in out.items()}

    def get(self, name):
        return self._read([name])[name]

    def raw_layer(self, i):
        """Text layer i's tensors, keys as in the text model ('layers.i....')."""
        p = f"{self.prefix}layers.{i}."
        return {
            k[len(self.prefix) :]: v
            for k, v in self._read([k for k in self.index if k.startswith(p)]).items()
        }

    def embed(self, tokens):
        """The embedding rows [1, T, dim] of a list of token ids, in the checkpoint's dtype."""
        from safetensors import safe_open

        name = f"{self.prefix}{self.embed_name}.weight"
        with torch.device("cpu"):
            with safe_open(str(self.dir / self.index[name]), framework="pt", device="cpu") as f:
                table = f.get_slice(name)
                e = torch.cat([table[t : t + 1] for t in tokens]).unsqueeze(0)
        return e.to(self.device)


# --- variants -----------------------------------------------------------------------------------


@dataclass
class Variant:
    fam: object
    fmt: dict = field(default_factory=dict)
    gptq: bool = False
    damp: float = 0.1
    layers: list = field(default_factory=list)  # (groups, layer set, format, item) overrides
    max_growth: float | None = None  # the bound on GPTQ's input channels, [quant] max_growth

    def of(self, group, layer=None):
        """group's format, in layer `layer` if given (GROUP@LAYERS=FMT items, the last wins)."""
        fmt = self.fmt.get(group, "bf16")
        for groups, ls, f, _ in self.layers:
            if layer is not None and group in groups and layer in ls:
                fmt = f
        return fmt

    def tag(self):
        f = ",".join(f"{g}={self.fmt[g]}" for g in sorted(self.fmt))
        t = ["gptq" if self.gptq else "rtn"]
        if self.gptq:
            t.append(f"damp{self.damp:g}")
        t += [spec for *_, spec in self.layers]
        return f"{f} {'+'.join(t)}"


def layer_set(text):
    """'36-39+50' -> {36, 37, 38, 39, 50}."""
    out = set()
    for part in text.split("+"):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return frozenset(out)


def groups_of(k, fam):
    if k == "all":
        if fam.name == "whisper":
            return [g for g in fam.groups if g != "lm_head"]
        return [g for g in fam.groups if g != "router"]
    if k in SHORTHANDS:
        return [g for g in SHORTHANDS[k] if g in fam.groups]
    if k in fam.groups or (fam.name != "whisper" and k in ("ab", "router")):
        return [k]
    return None


def check_fmt(item, fmt):
    if fmt not in FORMATS:
        raise ValueError(f"variant item {item!r}: format {fmt!r} is not one of {FORMATS}")


def parse(spec, fam, damp):
    """A Variant from its spec (see the module's help)."""
    v = Variant(fam, damp=damp)
    v.fmt = dict.fromkeys(fam.groups, "bf16")
    if fam.name != "whisper":
        v.fmt.update(ab="bfp8", router="bf16")
    for item in [x for x in spec.split(",") if x]:
        k, _, val = item.partition("=")
        g, at, where = k.partition("@")
        if at:
            gs = groups_of(g, fam)
            if gs is None or g == "lm_head":
                raise ValueError(f"variant item {item!r}: no layer group {g!r}")
            check_fmt(item, val)
            v.layers.append((frozenset(gs) - {"lm_head"}, layer_set(where), val, item))
        elif groups_of(k, fam) is not None:
            check_fmt(item, val)
            v.fmt.update(dict.fromkeys(groups_of(k, fam), val))
        elif k == "gptq":
            v.gptq = True
        elif k == "damp":
            v.damp = float(val)
        else:
            raise ValueError(f"variant item {item!r} ({fam.name}: groups {fam.groups})")
    routed = [f for groups, _, f, _ in v.layers if "router" in groups] + [
        v.fmt.get("router", "bf16")
    ]
    if fam.experts and any(f != "bf16" for f in routed):
        raise ValueError(f"{fam.name}: the router stays bf16")
    return v


# --- the model ----------------------------------------------------------------------------------


class Model:
    def __init__(self, cfg, hf_dir, device="cpu", data_dir=None):
        self.cfg = cfg
        if cfg["model"]["family"] not in FAMILIES:
            raise SystemExit(f"family {cfg['model']['family']!r}: one of {sorted(FAMILIES)}")
        self.fam = FAMILIES[cfg["model"]["family"]]
        omni = (
            self.fam.name == "lfm3"
            and json.loads((Path(hf_dir) / "config.json").read_text()).get("model_type")
            == "lfm3_omni"
        )
        if omni:
            self.fam = replace(self.fam, prefix="model.language_model.")
        self.ckpt = Checkpoint(hf_dir, self.fam.prefix, self.fam.embed, device)
        if omni:
            self.ckpt.index = {
                k: shard
                for k, shard in self.ckpt.index.items()
                if k.startswith(self.fam.prefix) or k == "lm_head.weight"
            }
        self.hf = self.fam.config(self.ckpt.dir)
        self.rotary = self.fam.rotary(self.hf)
        self.n_layers = cfg["model"].get("layers", self.hf.num_hidden_layers)  # fewer: a test
        self.dim = self.hf.hidden_size
        self.data_dir = Path(data_dir) if data_dir else datamod.default_dir()
        self._rope = {}
        self.stacked = set()  # the checkpoint's numbered expert tensors, written as stacks instead

    def rope(self, t, i=0):
        """cos/sin for T = t positions, for layer i's type where the family has one per type."""
        kind = self.fam.rope_kind(self.hf, i)
        if kind is False:
            return None
        if (t, kind) not in self._rope:
            positions = torch.arange(t).unsqueeze(0)
            if self.fam.name == "glm4v_text":
                positions = positions.unsqueeze(0).expand(3, -1, -1)
            args = (torch.zeros(1, t, 1), positions)
            r = self.rotary(*args, kind) if kind else self.rotary(*args)
            dev = torch.get_default_device()
            self._rope[t, kind] = tuple(x.to(dev) if torch.is_tensor(x) else x for x in r)
        return self._rope[t, kind]

    def _text_ids(self):
        """(text name, prefix tokens) -> the prefix and the text's token ids, cached."""
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(self.ckpt.dir / "tokenizer.json"))
        texts = {}

        def ids_of(t, prefix):
            if (t, len(prefix)) not in texts:
                text = (self.data_dir / f"{t}.txt").read_text(encoding="utf-8")
                texts[t, len(prefix)] = [*prefix, *tok.encode(text, add_special_tokens=False).ids]
            return texts[t, len(prefix)]

        return ids_of

    def bos_ids(self):
        return [self.hf.bos_token_id] if self.fam.bos_first else []

    def calib_tokens(self):
        """The calibration sequences: [calib] tokens split evenly over [calib] texts (a short
        text's remainder going to the next), cut into sequences of [calib] seq tokens. Texts are
        encoded without special tokens; for a family whose input starts with the
        begin-of-sequence token, a text is that token + its tokens, and each sequence starts with
        it in place of its first token, as llama.cpp's perplexity tool cuts its chunks."""
        c = self.cfg["calib"]
        bos_ids = self.bos_ids()
        ids_of = self._text_ids()
        calib, left = [], c["tokens"]
        for j, t in enumerate(c["texts"]):
            ids = ids_of(t, bos_ids)
            take = min(left // (len(c["texts"]) - j), len(ids)) // c["seq"] * c["seq"]
            calib += [
                [*bos_ids, *ids[a + len(bos_ids) : a + c["seq"]]] for a in range(0, take, c["seq"])
            ]
            left -= take
        return calib

    def eval_tokens(self):
        """(names, sequences, first scored position of each) of the evaluation: per [eval] text,
        format and chunk, [eval] tokens tokens from where the chunk before ended. "raw" is the
        text as it is (with the begin-of-sequence token first where the family takes it, as for
        calibration); "chat" is the text as the model's reply to [eval] chat_user in its chat
        template, scored on the text's tokens only."""
        e = self.cfg["eval"]
        bos_ids = self.bos_ids()
        ids_of = self._text_ids()

        def piece(t, n, off, prefix):
            ids = ids_of(t, prefix)
            assert len(ids) >= off + n, f"{t}: {len(ids)} tokens, need {off + n}"
            return ids[off : off + n]

        n, names, ev, first = e["tokens"], [], [], []
        pre = self.chat_prefix() if "chat" in e["formats"] else []
        if "chat" in e["formats"] and n <= len(pre):
            raise ValueError("[eval] tokens must exceed the chat prefix length")
        for t in e["texts"]:
            for fmt in e["formats"]:
                for k in range(e["chunks"]):
                    if fmt == "chat":
                        ev.append([*pre, *piece(t, n - len(pre), k * (n - len(pre)), [])])
                        first.append(len(pre))
                    elif fmt == "raw":
                        ev.append([*bos_ids, *piece(t, n, k * n, bos_ids)[len(bos_ids) :]])
                        first.append(max(1, len(bos_ids)))
                    else:
                        raise ValueError(f"[eval] formats: {fmt!r} is neither 'raw' nor 'chat'")
                    names.append((t if fmt == "raw" else f"{t}_{fmt}", k))
        return names, ev, first

    def chat_prefix(self):
        """The chat template's tokens up to the model's reply to [eval] chat_user, thinking off
        where the template has the switch. A template that prints the date needs [eval]
        chat_date, so that every run has the same prefix."""
        from transformers import AutoTokenizer

        at = AutoTokenizer.from_pretrained(self.ckpt.dir)
        e = self.cfg["eval"]
        extra = {"current_date": e["chat_date"]} if e.get("chat_date") else {}
        template = at.chat_template if isinstance(at.chat_template, str) else ""
        if "strftime_now" in template and not extra:
            raise SystemExit(
                f"{self.ckpt.dir}: the chat template prints today's date; set [eval] chat_date"
            )
        msg = [{"role": "user", "content": e["chat_user"]}]
        ids = at.apply_chat_template(
            msg, add_generation_prompt=True, tokenize=True, enable_thinking=False, **extra
        )
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)

    def embed(self, toks):
        e = self.ckpt.embed(toks)
        if self.fam.embed_scale:  # in the weight's dtype, as transformers scales it
            e = e * torch.tensor(self.dim**0.5).to(e.dtype)
        return e.float()

    def head(self):
        """(final norm weight, LM head [vocab, dim] float32). The head is the checkpoint's own
        lm_head tensor (also under a wrapper's prefix), or the embedding when the head is tied.
        A config that says the head is untied without a head tensor is refused. self.head_name
        records the tensor used."""
        nw = self.ckpt.get(f"{self.fam.prefix}{self.fam.final_norm}.weight").float()
        heads = sorted(k for k in self.ckpt.index if k.split(".")[-2:] == ["lm_head", "weight"])
        if "lm_head.weight" in heads:
            name = "lm_head.weight"
        elif len(heads) == 1:
            name = heads[0]
        elif heads:
            raise SystemExit(f"{self.ckpt.dir}: several LM head tensors {heads}")
        else:
            name = None
            if self.untied():
                raise SystemExit(
                    f"{self.ckpt.dir}: the config says the LM head is untied "
                    "(tie_word_embeddings false), but the checkpoint holds no lm_head tensor"
                )
        self.head_name = name or f"{self.fam.prefix}{self.fam.embed}.weight"
        return nw, self.ckpt.get(self.head_name).float()

    def untied(self):
        """Whether config.json, its text_config or the loaded config says tie_word_embeddings
        false."""
        try:
            c = json.loads((self.ckpt.dir / "config.json").read_text())
        except (OSError, ValueError):
            c = {}
        says = (
            c.get("tie_word_embeddings"),
            (c.get("text_config") or {}).get("tie_word_embeddings"),
            getattr(self.hf, "tie_word_embeddings", None),
        )
        return any(s is False for s in says)

    def raw_layer(self, i):
        """Layer i's checkpoint tensors ('layers.i....') without those its module does not take."""
        drop = tuple(f"layers.{i}.{u}" for u in self.fam.unused(self.hf, i))
        raw = {k: v for k, v in self.ckpt.raw_layer(i).items() if not k.startswith(drop)}
        if not self.fam.experts:
            return raw
        out = self.fam.native(raw)
        for n in self.fam.experts:
            count = len(out[f"layers.{i}.{n}"])
            if count != self.hf.num_experts:
                raise ValueError(
                    f"layer {i}: {count} experts, the config says {self.hf.num_experts}"
                )
        self.stacked.update(self.fam.prefix + k for k in raw.keys() - out.keys())
        return out

    def gather(self, name, ids):
        """Rows `ids` of a checkpoint table, [len(ids), width] (each distinct row read once)."""
        from safetensors import safe_open

        uniq = sorted(set(ids))
        where = {t: j for j, t in enumerate(uniq)}
        with torch.device("cpu"):
            with safe_open(str(self.ckpt.dir / self.ckpt.index[name]), framework="pt") as f:
                table = f.get_slice(name)
                rows = torch.cat([table[t : t + 1] for t in uniq])
            rows = rows[torch.tensor([where[t] for t in ids])]
        return rows.to(torch.get_default_device())

    def contexts(self, seqs, embeds):
        """Per sequence, what its layers share beyond the residual stream: the KV-sharing layers'
        keys and values (filled as the layers run) and the per-layer inputs (Gemma 4 E2B/E4B)."""
        return [{"kv": {}, "ple": p} for p in self.fam.per_layer_inputs(self, seqs, embeds)]

    @staticmethod
    def at(c, i):
        """A sequence's context for layer i."""
        return {"kv": c["kv"], "ple": None if c["ple"] is None else c["ple"][:, :, i]}

    def build(self, i, sd):
        """Decoder layer i (float32) from a state dict in text-model names ('layers.i....')."""
        m = self.fam.layer(self.hf, i)
        p = f"layers.{i}."
        state = {k[len(p) :]: v for k, v in sd.items()}
        if self.fam.name == "lfm3":
            load_lfm3_weights(m, state)
        else:
            m.load_state_dict(state, assign=True, strict=True)
        return m.eval()


# --- calibration --------------------------------------------------------------------------------


def pack(store):
    """Each square float matrix of a Hessian store as its upper triangle, row by row."""
    out = {}
    for k, v in store.items():
        if (
            torch.is_tensor(v)
            and v.is_floating_point()
            and v.dim() >= 2
            and v.shape[-1] == v.shape[-2] > 1
        ):
            n = v.shape[-1]
            r, c = torch.triu_indices(n, n, device=v.device)
            rows = v.reshape(-1, n, n)[:, r, c].reshape(-1)
            out[k] = {"triu": n, "shape": tuple(v.shape), "rows": rows}
        else:
            out[k] = v
    return out


def unpack(store):
    """pack()'s inverse: every packed matrix made symmetric from its upper triangle."""
    out = {}
    for k, v in store.items():
        if isinstance(v, dict) and "triu" in v:
            n, rows, per = v["triu"], v["rows"], v["triu"] * (v["triu"] + 1) // 2
            r, c = torch.triu_indices(n, n, device=rows.device)
            m = torch.zeros(rows.numel() // per, n, n, dtype=rows.dtype, device=rows.device)
            m[:, r, c] = rows.reshape(-1, per)
            m += m.triu(1).transpose(1, 2)
            out[k] = m.reshape(v["shape"])
        else:
            out[k] = v
    return out


def symmetric(store):
    """The Hessian store as GPTQ reads it: every matrix taken from its upper triangle."""
    return unpack(pack(store))


def plain_norm(x, eps=1e-6):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def patch(m, record=None):
    """Every projection of layer m a bf16 matmul with float32 accumulation (a bias added in
    float32 after it); record(name, x) gets every projection's input."""
    for n, lin in list(m.named_modules()):
        if isinstance(lin, torch.nn.Linear):
            wb = lin.weight.data.bfloat16()
            bias = None if lin.bias is None else lin.bias.data.float()

            def fwd(x, wb=wb, n=n, bias=bias):
                if record is not None:
                    record(n, x)
                y = torch.nn.functional.linear(x.bfloat16(), wb).float()
                return y if bias is None else y + bias

            lin.forward = fwd
            lin.weight = None
    return m


class Recorder:
    """The Hessians of one layer's projection inputs that are not a normed residual."""

    def __init__(self, fam):
        self.h = {}
        self.site_of = {n: p.site for n, p in fam.linears.items() if not fam.site_norm(p.site)}

    def __call__(self, name, x):
        site = self.site_of.get(name)
        if site is not None:
            if site not in self.h:
                self.h[site] = Hessian(x.shape[-1])
            self.h[site].add(x)

    def store(self):
        return {k: v.get() for k, v in self.h.items()}


# --- conversion ---------------------------------------------------------------------------------


def uses_gptq(fmt, bfp8):
    """Whether a matrix of format fmt is rounded by GPTQ when GPTQ is on: bfloat4_b always,
    bfloat8_b with `--bfp8 gptq`."""
    return fmt == "bfp4" or (fmt == "bfp8" and bfp8 == "gptq")


def round_matrix(w, fmt, prep, method, bfp8, max_growth=None):
    """w rounded to fmt as the options say, for a layer projection and for the LM head alike.
    prep: the gptq_prep() of the matrix's input Hessian, or None to round without GPTQ. With prep,
    bfloat4_b takes round_proj() (`method` exp: GPTQ with the exponent search; gptq: plain GPTQ)
    and bfloat8_b, under `--bfp8 gptq`, plain GPTQ; `--bfp8 exp` is the exponent search at 7
    mantissa bits; everything else is round to nearest."""
    if prep is not None and uses_gptq(fmt, bfp8):
        return round_proj(w, fmt, prep, method, max_growth)
    if fmt == "bfp8" and bfp8 == "exp":
        return bfp_search_weight(w, 7)
    return quantize(w, fmt)


def convert_layer(md, v, i, raw, store, log, method="exp", bfp8="rtn"):
    """Layer i converted: {name: float32 tensor}. store: the layer's Hessians (GPTQ only)."""
    fam, p = md.fam, f"layers.{i}."
    sd = {k: x.float() for k, x in raw.items()}
    preps, hs = {}, {}

    def site_h(site):
        if site not in hs:
            h = store[site].float()
            norm = fam.site_norm(site)
            if norm:
                d = fam.norm_offset + raw[p + norm + ".weight"].float()
                h = d[:, None] * h * d[None, :]
            hs[site] = h
        return hs[site]

    def prep_of(site):
        if site not in preps:
            preps[site] = gptq_prep(site_h(site), True, v.damp)
        return preps[site]

    def rounded(name, w, fmt, site):
        gptq_on = v.gptq and store is not None and uses_gptq(fmt, bfp8)
        q = round_matrix(w, fmt, prep_of(site) if gptq_on else None, method, bfp8, v.max_growth)
        log[name] = (fmt, rel(w, q))
        return q

    for n, pr in fam.linears.items():
        k = p + n + ".weight"
        if k not in sd:
            if n.startswith(fam.unused(md.hf, i)):
                continue
            if fam.name in ("qwen3_5", "qwen3_5_moe"):
                inactive = (
                    "self_attn." if md.hf.layer_types[i] == "linear_attention" else "linear_attn."
                )
                if n.startswith(inactive):
                    continue
            raise ValueError(f"missing projection {fam.prefix}{k}")
        sd[k] = rounded(n, sd[k], v.of(pr.group, i), pr.site)
    for n, pr in fam.experts.items():
        w, fmt = sd[p + n], v.of(pr.group, i)
        gptq_on = v.gptq and store is not None and uses_gptq(fmt, bfp8)
        if pr.site != "experts":  # one Hessian, and rows are independent: 32 experts are one matrix
            prep = prep_of(pr.site) if gptq_on else None
            parts = [
                round_matrix(c.flatten(0, 1), fmt, prep, method, bfp8, torch.inf)
                for c in w.split(32)
            ]
            q = torch.cat(parts).view_as(w)
            if gptq_on:  # the bound looks at each expert's own channels
                q = torch.stack(
                    [bound_growth(a, b, fmt, v.max_growth) for a, b in zip(w, q, strict=True)]
                )
        else:  # each expert's own Hessian; an expert no token reached is rounded to nearest
            q = torch.empty_like(w)
            for e, h in enumerate(store["experts"] if gptq_on else [None] * len(w)):
                prep = None if h is None else gptq_prep(h, True, v.damp)
                q[e] = round_matrix(w[e], fmt, prep, method, bfp8, v.max_growth)
        log[n] = (fmt, rel(w, q))
        sd[p + n] = q
    return sd


def rounding_record(v, method, bfp8):
    """How the export's projections were rounded, for the manifest: `exponent_search` (GPTQ
    searched each bfloat4_b block's exponent), `rounding.method` (rtn, or under GPTQ `gptq` or
    `exp`), `rounding.damp`, `rounding.formats` (what the method changes), the exponent offsets
    tried, and `rounding.bfp8` when bfloat8_b projections were not rounded to nearest."""
    method = method if v.gptq else "rtn"
    four = "bfp4" in v.fmt.values() or any(f == "bfp4" for _, _, f, _ in v.layers)
    search = v.gptq and four and method.startswith("exp")
    rec = {"method": method}
    if v.gptq:
        rec["damp"] = v.damp
        if v.max_growth is not None:
            rec["max_growth"] = v.max_growth
    if method not in ("rtn", "gptq"):
        rec["formats"] = ["bfp4"]
    if search:
        rec["exponent_offsets"] = list(EXP_OFFSETS)
    eight = "bfp8" in v.fmt.values() or any(f == "bfp8" for _, _, f, _ in v.layers)
    if eight:
        b8 = bfp8 if (bfp8 != "gptq" or v.gptq) else "rtn"
        if b8 != "rtn":
            rec["bfp8"] = b8
    return {"exponent_search": search, "rounding": rec}


# --- writing ------------------------------------------------------------------------------------


def write_tensors(path, tensors):
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))


def matrix(name, w, fmt):
    """{tensor name: bf16 tensor} of one rounded matrix, checked to lie on its grid."""
    kind, bits, _ = parse_fmt(fmt)
    b = w.to(torch.bfloat16)
    if kind == "bfp":
        assert torch.equal(bfp_weight(b.float(), bits), b.float()), f"{name}: not on the grid"
    return {name + ".weight": b}


def save_layer(md, v, d, i, sd, raw, manifest):
    """layers-NN.safetensors: the rounded matrices and the layer's other tensors as stored."""
    p, pre, t, fmts = f"layers.{i}.", md.fam.prefix, {}, {}
    for n, pr in md.fam.linears.items():
        k = p + n + ".weight"
        if k not in sd:
            continue
        fmt = v.of(pr.group, i)
        fmts[n] = {"format": fmt, "online": False}
        t.update(matrix(pre + p + n, sd[k], fmt))
    for n, pr in md.fam.experts.items():
        w, fmt = sd[p + n], v.of(pr.group, i)
        fmts[n] = {"format": fmt, "online": False}
        t[pre + p + n] = torch.stack(
            [matrix(pre + p + n, e, fmt)[pre + p + n + ".weight"] for e in w]
        )
    for k in sd:
        if pre + k in t or any(pre + k == pre + p + n + ".weight" for n in md.fam.linears):
            continue
        t[pre + k] = raw[k]
    write_tensors(d / f"layers-{i:02d}.safetensors", t)
    manifest["layers"][str(i)] = fmts


def save_head(md, v, d, nw, w, manifest, manifest_format, *, text_only=False):
    """Write the head, remaining tensors, index, model config and tokenizer files."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    head_name = md.head_name
    t = {head_name: matrix(head_name.removesuffix(".weight"), w, v.of("lm_head"))[head_name]}
    if not md.untied():
        embed_name = f"{md.fam.prefix}{md.fam.embed}.weight"
        if v.of("lm_head") != "bf16":
            t[embed_name] = t[head_name].clone()
        if head_name == embed_name and (md.fam.name != "lfm3" or manifest_format == 1):
            t["lm_head.weight"] = t[head_name].clone()
    if manifest_format == 1 and "lm_head.weight" not in t:
        t["lm_head.weight"] = t[head_name].clone()
    t[f"{md.fam.prefix}{md.fam.final_norm}.weight"] = nw.to(torch.bfloat16)
    write_tensors(d / "head.safetensors", t)
    index = {}
    own = sorted(x for x in d.glob("*.safetensors") if not x.is_symlink())
    for f in own:
        with safe_open(str(f), framework="pt") as g:
            for k in g.keys():  # noqa: SIM118 (a safe_open handle, not a dict)
                index[k] = f.name
    # Copy the remaining tensors into rest.safetensors.
    names = {f.name for f in own}
    for k, shard in md.ckpt.index.items():
        if k in index or k in md.stacked or (text_only and not k.startswith(md.fam.prefix)):
            continue
        assert shard not in names, f"{shard}: the original has a shard of an export's name"
        index[k] = shard
    linked = sorted({s for s in index.values() if s not in names})
    if linked:
        rest = {}
        for s in linked:
            with safe_open(str(md.ckpt.dir / s), framework="pt") as h:
                for k in [k for k, x in index.items() if x == s]:
                    rest[k] = h.get_tensor(k)
        save_file(rest, str(d / "rest.safetensors.tmp"), metadata={"format": "pt"})
        (d / "rest.safetensors.tmp").rename(d / "rest.safetensors")
        for k in rest:
            index[k] = "rest.safetensors"
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"quant4": v.tag()}, "weight_map": index}, indent=1)
    )
    for f in (
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "chat_template.jinja",
    ):
        if (md.ckpt.dir / f).exists():
            shutil.copy(md.ckpt.dir / f, d / f)
    config_path = md.ckpt.dir / "config.json"
    if text_only:
        source = json.loads(config_path.read_text())
        config = {
            **source.get("text_config", source),
            "model_type": "glm4v_text",
            "architectures": ["Glm4vTextModel"],
            "tie_word_embeddings": not md.untied(),
        }
        (d / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    elif config_path.exists():
        shutil.copy(config_path, d / "config.json")
    manifest["lm_head"] = v.of("lm_head")
    if manifest_format >= 2:
        manifest["lm_head_tensor"] = md.head_name


# --- the export ---------------------------------------------------------------------------------


def set_tf32(device, on):
    """TF32 for float32 matmuls on a CUDA device (the published exports were made with it on)."""
    if not str(device).startswith("cuda"):
        return
    m = torch.backends.cuda.matmul
    if hasattr(m, "fp32_precision"):
        m.fp32_precision = "tf32" if on else "ieee"
    else:
        m.allow_tf32 = bool(on)


# families that export() rounds in its own layer loop, where [quant] max_growth applies
LAYER_LOOP = (
    "qwen3_5",
    "qwen3_5_moe",
    "lfm3",
    "llama",
    "ministral3",
    "qwen3",
    "qwen2",
    "glm4v_text",
    "gemma4",
    "gemma4_unified",
)


def check_max_growth(cfg):
    """Refuse a [quant] max_growth that would not take effect."""
    bound, family = cfg.get("quant", {}).get("max_growth"), cfg["model"]["family"]
    if bound is None:
        return
    if family not in LAYER_LOOP:
        raise ValueError(f"[quant] max_growth is not supported for {family}")
    # plain rounding alone can raise a channel's largest value by a ninth on the bfloat4_b grid
    if isinstance(bound, bool) or not isinstance(bound, (int, float)) or not 1.125 <= bound < 1e6:
        raise ValueError(f"[quant] max_growth {bound!r}: a number from 1.125 to 1e6")


def export(
    cfg,
    model_dir,
    out_dir,
    spec,
    device="cpu",
    data_dir=None,
    method="exp",
    bfp8=None,
    manifest_format=2,
    tf32=True,
    *family_args,
    source_revision=None,
    processor=None,
    calibrated_decoder=None,
    ple_format=None,
    hessians=None,
):
    """Write the export of variant `spec` of the checkpoint in model_dir to out_dir."""
    check_max_growth(cfg)
    if bfp8 is None:
        bfp8 = cfg["quant"].get("bfp8", "rtn") if cfg["model"]["family"] == "raon1_mini" else "rtn"
    if hessians is not None and cfg["model"]["family"] != "z_image_turbo":
        raise ValueError("--hessians is only used for Z-Image-Turbo")
    if family_args:
        if cfg["model"]["family"] == "rldx":
            if len(family_args) > 2 or processor is not None:
                raise TypeError(
                    "RLDX accepts positional processor and calibrated decoder arguments"
                )
            processor = family_args[0]
            if len(family_args) == 2:
                if calibrated_decoder is not None:
                    raise TypeError("calibrated_decoder was given twice")
                calibrated_decoder = family_args[1]
        else:
            if len(family_args) > 1 or source_revision is not None:
                raise TypeError("only source_revision can follow tf32 for this model")
            source_revision = family_args[0]
    if cfg["model"]["family"] == "rldx":
        from .rldx import export_policy

        if bfp8 != "rtn" or manifest_format != 2 or method != "exp":
            raise ValueError("RLDX-1.1 uses its configured policy formats and manifest format 2")
        recipe = cfg["quant"].get("gptq_decoder") if spec == "bfp4" else None
        if recipe and calibrated_decoder is None:
            raise ValueError("this GR-1 bfp4 recipe requires --calibrated-decoder")
        set_tf32(device, tf32)
        return export_policy(
            model_dir,
            out_dir,
            spec,
            device,
            FAMILIES["qwen3"].linears,
            processor,
            cfg["quant"].get("bf16", {}).get(spec, ()),
            calibrated_decoder,
            recipe,
        )
    if calibrated_decoder is not None:
        raise ValueError("--calibrated-decoder is only used for RLDX-1.1")
    if processor is not None:
        raise ValueError("--processor is only used for RLDX-1.1")
    assert method in ("exp", "gptq"), f"method {method!r}: exp or gptq"
    assert bfp8 in ("rtn", "exp", "gptq"), f"bfp8 {bfp8!r}: rtn, exp or gptq"
    if cfg["model"]["family"] == "chronos3":
        if method != "exp" or bfp8 != "rtn" or manifest_format != 2 or data_dir is not None:
            raise ValueError(
                "Chronos-3 uses fixed rounding, a forecast manifest and synthetic calibration"
            )
        set_tf32(device, False)
        return export_chronos3(
            cfg, Checkpoint(model_dir, "encoder.block."), out_dir, spec, device, source_revision
        )
    if cfg["model"]["family"] == "whisper":
        from .whisper import export_whisper

        variant = parse(spec, FAMILIES["whisper"], cfg["quant"]["damp"])
        return export_whisper(
            cfg, model_dir, out_dir, variant, device, data_dir, method, bfp8, manifest_format
        )
    if cfg["model"]["family"] == "qwen3_tts":
        from .qwen3_tts import export_speech

        return export_speech(cfg, model_dir, out_dir, spec, device, data_dir, method, bfp8)
    if cfg["model"]["family"] == "qwen4_moe":
        from .qwen4 import export_qwen4

        set_tf32(device, tf32)
        return export_qwen4(
            cfg,
            model_dir,
            out_dir,
            spec,
            device,
            data_dir,
            method,
            bfp8,
            manifest_format,
            ple_format=ple_format,
        )
    if ple_format is not None:
        raise ValueError("--ple-format is only used for qwen4_moe")
    if cfg["model"]["family"] == "z_image_turbo":
        from .zimage import export_zimage

        if method != "exp" or bfp8 != "rtn" or manifest_format != 2 or data_dir is not None:
            raise ValueError("Z-Image-Turbo uses fixed rounding options and bundle schema v1")
        set_tf32(device, False)
        return export_zimage(
            model_dir,
            out_dir,
            spec,
            device,
            FAMILIES["qwen3"].linears,
            ZIMAGE_LINEARS,
            source_revision=source_revision,
            hessians=hessians,
            quant=cfg["quant"],
        )
    if cfg["model"]["family"] == "minicpm5_moe":
        from .minicpm5 import export_minicpm5

        set_tf32(device, tf32)
        return export_minicpm5(
            cfg,
            model_dir,
            out_dir,
            spec,
            device,
            data_dir,
            method,
            bfp8,
            manifest_format,
            source_revision,
        )
    if cfg["model"]["family"] == "raon1_mini":
        from .raon1 import export_raon1

        set_tf32(device, tf32)
        return export_raon1(
            cfg,
            model_dir,
            out_dir,
            spec,
            device,
            data_dir,
            method,
            bfp8,
            manifest_format,
            source_revision,
        )
    if cfg["model"]["family"] == "gigachat4":
        from .gigachat4 import export_gigachat4

        set_tf32(device, tf32)
        return export_gigachat4(
            cfg,
            model_dir,
            out_dir,
            spec,
            device,
            data_dir,
            method,
            bfp8,
            manifest_format,
            source_revision,
        )
    if cfg["model"]["family"] == "maxwell_moe":
        from .maxwell import export_maxwell

        return export_maxwell(
            cfg, model_dir, out_dir, spec, device, data_dir, method, bfp8, manifest_format
        )
    if cfg["model"]["family"] == "gr00t":
        from .gr00t import export_gr00t

        return export_gr00t(cfg, model_dir, out_dir, spec, device)
    if cfg["model"]["family"] == "flung":
        from .flung import export_flung

        return export_flung(cfg, model_dir, out_dir, spec, device)
    if cfg["model"]["family"] == "inkling2_loop":
        from .inkling2 import export_inkling2

        return export_inkling2(cfg, model_dir, out_dir, spec, device)
    if cfg["model"]["family"] == "cohere_transcribe_v2":
        from .cohere_transcribe_v2 import export_cohere_transcribe_v2

        return export_cohere_transcribe_v2(cfg, model_dir, out_dir, spec, device)
    if cfg["model"]["family"] == "kandinsky_sr2":
        from .kandinsky_sr2 import export_kandinsky_sr2

        return export_kandinsky_sr2(cfg, model_dir, out_dir, spec, device)
    if cfg["model"]["family"] == "ming_image":
        from .ming_image import export_ming_image

        return export_ming_image(cfg, model_dir, out_dir, spec, device)
    if cfg["model"]["family"] == "lemondecider":
        from .lemondecider import export_lemondecider

        return export_lemondecider(cfg, model_dir, out_dir, spec, device)
    if cfg["model"]["family"] == "granite_vision":
        from .granite_vision import export_granite_vision

        return export_granite_vision(cfg, model_dir, out_dir, spec, device)
    if cfg["model"]["family"] == "nemotron_h":
        from .nemotron_h import export_nemotron_h

        return export_nemotron_h(cfg, model_dir, out_dir, spec, device)
    torch.set_grad_enabled(False)
    set_tf32(device, tf32)
    torch.set_default_device(device)
    md = Model(cfg, model_dir, device, data_dir)
    v = parse(spec, md.fam, cfg["quant"]["damp"])
    v.max_growth = cfg["quant"].get("max_growth")
    d = Path(out_dir)
    if d.exists() and any(d.iterdir()):
        raise SystemExit(f"{d}: the output directory is not empty")
    d.mkdir(parents=True, exist_ok=True)
    name = cfg["model"]["name"]
    man = {"layers": {}, "online_signs": None}
    if md.fam.name == "lfm3" and source_revision is not None:
        man["source_revision"] = source_revision
    t0 = time.time()
    cal = cctx = None
    if v.gptq:
        calib = md.calib_tokens()
        n_tok = sum(len(t) for t in calib)
        print(f"{name}: calibration {len(calib)} x {len(calib[0])} = {n_tok} tokens", flush=True)
        cal = [md.embed(t) for t in calib]
        cctx = md.contexts(calib, cal)
    for i in range(md.n_layers):
        raw = md.raw_layer(i)
        store = None
        if v.gptq:
            rec = Recorder(md.fam)
            m = patch(md.build(i, {k: x.float() for k, x in raw.items()}), record=rec)
            expert_h = []
            if md.fam.experts:
                expert_h = [Hessian(md.hf.moe_intermediate_size) for _ in range(md.hf.num_experts)]
                md.fam.patch_experts(m, expert_h)
            h_in, h_mlp = Hessian(md.dim), Hessian(md.dim)
            new = []
            for x, c in zip(cal, cctx, strict=True):
                p = md.fam.run_layer(m, x, md.rope(x.shape[1], i), parts=True, ctx=md.at(c, i))
                h_in.add(plain_norm(x, md.hf.rms_norm_eps))
                h_mlp.add(plain_norm(p[2], md.hf.rms_norm_eps))
                new.append(p[5])
            cal = new
            store = symmetric({"in": h_in.get(), "mlp": h_mlp.get(), **rec.store(), "n": n_tok})
            if expert_h:
                store["experts"] = [h.get() if h.n else None for h in expert_h]
                idle = sum(h.n == 0 for h in expert_h)
                if idle:
                    print(f"layer {i}: {idle} experts saw no calibration token", flush=True)
            del m, rec, h_in, h_mlp, expert_h
        log = {}
        sd = convert_layer(md, v, i, raw, store, log, method, bfp8)
        del store
        save_layer(md, v, d, i, sd, raw, man)
        man["variant"], man["model"] = v.tag(), name
        man["online_block"] = 0
        man.update(rounding_record(v, method, bfp8))
        del sd, raw
        worst = max((e for _, e in log.values()), default=0.0)
        print(f"layer {i}: worst relative error {worst:.4f}, {time.time() - t0:.0f} s", flush=True)
    nw, w = md.head()
    fmt = v.of("lm_head")
    prep = None
    if v.gptq and uses_gptq(fmt, bfp8):
        hh = Hessian(md.dim)
        for x in cal:
            hh.add(plain_norm(x, md.hf.rms_norm_eps))
        hh = symmetric({"head": hh.get()})["head"]
        dn = md.fam.norm_offset + nw
        prep = gptq_prep(dn[:, None] * hh * dn[None, :], True, v.damp)
    w = round_matrix(w, fmt, prep, method, bfp8, v.max_growth)
    del cal, cctx
    save_head(md, v, d, nw, w, man, manifest_format, text_only=md.fam.name == "glm4v_text")
    (d / MANIFEST).write_text(json.dumps(man))
    print(f"{d}: {v.tag()}, {time.time() - t0:.0f} s", flush=True)
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True, help="the model's TOML config")
    ap.add_argument("--model", required=True, help="the original checkpoint's directory")
    ap.add_argument("--processor", help="local GR-1 backbone config and tokenizer to include")
    ap.add_argument(
        "--calibrated-decoder", help="GR-1 decoder tiles calibrated by rldx_calibrate.py"
    )
    ap.add_argument("--out", required=True, help="the export's directory")
    ap.add_argument(
        "--variant", help="the variant spec (default: the config's only [quant] variant)"
    )
    ap.add_argument("--device", help="the export device (auto-detected when omitted)")
    ap.add_argument("--data", help="directory of calibration texts or Whisper's pinned WAVs")
    ap.add_argument("--hessians", help="completed Z-Image-Turbo calibration capture directory")
    ap.add_argument(
        "--source-revision",
        help="Hugging Face source commit for Chronos-3, LFM3, Z-Image-Turbo, MiniCPM5 MoE, "
        "Raon-1-mini, or GigaChat4",
    )
    ap.add_argument(
        "--method",
        default="exp",
        choices=["exp", "gptq"],
        help="bfloat4_b GPTQ with the exponent search (exp, default) or plain GPTQ",
    )
    ap.add_argument(
        "--bfp8",
        choices=["rtn", "exp", "gptq"],
        help="bfloat8_b projections: to nearest, to nearest with the exponent search, or GPTQ "
        "(with a gptq variant). Defaults to rtn unless the Raon-1-mini config sets [quant] bfp8.",
    )
    ap.add_argument(
        "--manifest-format",
        type=int,
        default=2,
        choices=[1, 2],
        help="2 (default) records the LM head's source tensor in quant4.json; 1 leaves that key "
        "out, as in the earlier published exports",
    )
    ap.add_argument(
        "--no-tf32",
        action="store_true",
        help="do not enable TF32 float32 matmuls on CUDA (the published exports had them on)",
    )
    ap.add_argument(
        "--ple-format",
        choices=["bfp4", "int2_b32_sym", "bf16"],
        help="Qwen4 MoE PLE n-gram table format (default from config or variant)",
    )
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    zimage = cfg.get("model", {}).get("family") == "z_image_turbo"
    spec = a.variant
    if spec is None and zimage:
        spec = cfg["quant"].get("default_variant")
    if spec is None:
        vs = cfg["quant"]["variants"]
        if len(vs) != 1:
            raise SystemExit(
                f"{a.config} lists {len(vs)} variants; choose one with --variant: {vs}"
            )
        spec = vs[0]
    device = a.device
    if device is None:
        use_cuda = not (zimage and spec == "bfp8") and torch.cuda.is_available()
        device = "cuda:0" if use_cuda else "cpu"
    export(
        cfg,
        a.model,
        a.out,
        spec,
        device,
        a.data,
        a.method,
        a.bfp8,
        a.manifest_format,
        not a.no_tf32,
        source_revision=a.source_revision,
        processor=a.processor,
        calibrated_decoder=a.calibrated_decoder,
        ple_format=a.ple_format,
        hessians=a.hessians,
    )
    if gptq_module.checked:
        print(f"GPTQ: {gptq_module.checked} matrices, no input channel lost", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
