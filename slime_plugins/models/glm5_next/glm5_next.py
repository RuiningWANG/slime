"""GLM-5.3 Flash spec for upstream Megatron, following the GLM5 plugin API."""

from glm53_zero_mismatch import enabled as zero_mismatch_enabled

import copy
import os

import torch
from megatron.core.extensions.transformer_engine_spec_provider import TESpecProvider
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec, get_mlp_module_spec_for_backend
from megatron.core.transformer.enums import LayerType
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_layer import TransformerLayer, get_transformer_layer_offset

from slime.utils import accelerator
from slime.utils.model_config import load_hf_config

from .attention import KimiDeltaAttention, NopeDSAttention
from .ops import ClampedSwiGLU, mhc_post, mhc_pre


class Glm5NextSpecProvider(TESpecProvider):
    def activation_func(self):
        return ClampedSwiGLU


class Glm5NextLayer(TransformerLayer):
    @property
    def accepts_checkpoint_values(self):
        # Each eligible sublayer receives independent, step-local storage.
        return self.training and (
            getattr(self.mlp, "accepts_checkpoint_values", False)
            or getattr(self.self_attention, "accepts_kda_checkpoint", False)
            or getattr(self.self_attention, "accepts_sfa_checkpoint", False)
        )

    def __init__(self, *args, hf_config, **kwargs):
        super().__init__(*args, **kwargs)
        self.hf_config = hf_config
        if hasattr(self.mlp, "experts") and not zero_mismatch_enabled():
            if accelerator.device_type() == "npu" and not getattr(hf_config, "router_fp32", False):
                from .router import install_inference_aligned_router

                install_inference_aligned_router(self.mlp.router)
            if accelerator.device_type() == "npu":
                from .moe_weighting import install_inference_aligned_weighting

                install_inference_aligned_weighting(self.mlp, hf_config.routed_scaling_factor)
            from .moe_chunking import install_moe_chunking

            install_moe_chunking(
                self.mlp,
                dispatch_chunk=int(os.environ.get("GLM53_MOE_DISPATCH_CHUNK_SIZE", "0")),
                expert_chunk=int(os.environ.get("GLM53_EXPERT_TOKEN_CHUNK_SIZE", "0")),
            )
        n = hf_config.hc_mult
        for kind in ("attn", "ffn"):
            self.register_parameter(
                f"hc_{kind}_fn", torch.nn.Parameter(torch.zeros(n * (n + 2), n * self.config.hidden_size))
            )
            self.register_parameter(
                f"hc_{kind}_scale", torch.nn.Parameter(torch.full((3,), 0.01, dtype=torch.float32))
            )
            self.register_parameter(
                f"hc_{kind}_base", torch.nn.Parameter(torch.zeros(n * (n + 2), dtype=torch.float32))
            )

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        for kind in ("attn", "ffn"):
            for suffix in ("scale", "base"):
                parameter = getattr(self, f"hc_{kind}_{suffix}")
                parameter.data = parameter.data.float()
        return self

    def forward(
        self, hidden_states, attention_mask=None, context=None, packed_seq_params=None, padding_mask=None, **kwargs
    ):
        config = self.hf_config
        if self.layer_number == 1:
            hidden_states = (
                hidden_states.unsqueeze(-2)
                .expand(*hidden_states.shape[:-1], config.hc_mult, hidden_states.shape[-1])
                .flatten(-2)
                .contiguous()
            )
        for kind, norm, module in (
            ("attn", self.input_layernorm, self.self_attention),
            ("ffn", self.pre_mlp_layernorm, self.mlp),
        ):
            x, post, residual = mhc_pre(
                hidden_states,
                getattr(self, f"hc_{kind}_fn"),
                getattr(self, f"hc_{kind}_scale"),
                getattr(self, f"hc_{kind}_base"),
                config.hc_mult,
                config.rms_norm_eps,
                config.hc_eps,
                config.hc_sinkhorn_iters,
            )
            x = norm(x)
            saved = kwargs.get("checkpoint_values")
            if kind == "attn":
                if (saved is not None and getattr(module, "accepts_kda_checkpoint", False)
                        and not self.config.hidden_dropout and not self.config.attention_dropout):
                    output, bias = module(
                        x, packed_seq_params=packed_seq_params,
                        kda_checkpoint=saved.setdefault("kda", {}),
                    )
                elif (saved is not None and getattr(module, "accepts_sfa_checkpoint", False)
                        and not self.config.hidden_dropout and not self.config.attention_dropout
                        and zero_mismatch_enabled()):
                    output, bias = module(
                        x, packed_seq_params=packed_seq_params,
                        sfa_checkpoint=saved.setdefault("sfa", {}),
                    )
                else:
                    output, bias = module(x, packed_seq_params=packed_seq_params)
            elif saved is not None and getattr(module, "accepts_checkpoint_values", False):
                output, bias = module(x, padding_mask=padding_mask, checkpoint_values=saved.setdefault("moe", {}))
            else:
                output, bias = module(x, padding_mask=padding_mask)
            if bias is not None:
                output = output + bias
            hidden_states = mhc_post(output, hidden_states, post, residual)
        if self.layer_number == self.config.num_layers:
            if zero_mismatch_enabled():
                from .zero_mismatch.final_mean import final_stream_mean

                hidden_states = final_stream_mean(hidden_states, config.hc_mult)
            else:
                hidden_states = hidden_states.unflatten(-1, (config.hc_mult, -1)).float().mean(-2).to(hidden_states.dtype)
        return hidden_states, context


def get_glm5_next_spec(args, config, vp_stage):
    hf_config = load_hf_config(args.hf_checkpoint, trust_remote_code=True).text_config
    if (
        accelerator.device_type() == "npu"
        and (config.virtual_pipeline_model_parallel_size or 1) > 1
        and (not config.overlap_p2p_comm or config.batch_p2p_comm)
    ):
        raise ValueError(
            "GLM5-next VPP on NPU requires overlap_p2p_comm=True and batch_p2p_comm=False: "
            "blocking bidirectional shape exchange can deadlock with variable-length mHC payloads. "
            "Keep Megatron's default VPP P2P overlap enabled."
        )
    if config.tensor_model_parallel_size != 1:
        raise ValueError("GLM5-next native attention requires TP=1; use CP, PP and EP to shard the 300B model")
    if config.context_parallel_size > 1 and not args.allgather_cp:
        raise ValueError("GLM5-next CP>1 requires --allgather-cp for contiguous KDA sequence partitions")
    if zero_mismatch_enabled() and (
        config.context_parallel_size != 1
        or config.expert_model_parallel_size != 16
        or config.num_moe_experts != 288
    ):
        raise ValueError("The aligned full-model recipe requires CP1, EP16 and 288 experts")
    config.activation_func_clamp_value = hf_config.swiglu_limit
    config.bias_activation_fusion = False
    config.use_te_activation_func = True
    config.variable_seq_lengths = True  # Pipeline payloads carry all mHC streams.
    config.glm53_pipeline_hidden_size = config.hidden_size * hf_config.hc_mult
    spec = get_gpt_decoder_block_spec(config, use_transformer_engine=True, vp_stage=vp_stage)
    if config.pipeline_model_parallel_layout is not None:
        layer_ids = config.pipeline_model_parallel_layout.get_layer_id_list(
            layer_type=LayerType.decoder, vp_stage=vp_stage
        )
    else:
        offset = get_transformer_layer_offset(config, vp_stage=vp_stage)
        layer_ids = range(offset, offset + len(spec.layer_specs))
    kda_layers = set(hf_config.linear_attn_config["kda_layers"])
    backend = Glm5NextSpecProvider()
    for index, (layer_id, layer) in enumerate(zip(layer_ids, spec.layer_specs, strict=True)):
        layer = copy.deepcopy(layer)
        layer.module = Glm5NextLayer
        layer.params = {**(layer.params or {}), "hf_config": hf_config}
        layer.submodules.input_layernorm = backend.layer_norm()
        layer.submodules.self_attention = ModuleSpec(
            module=KimiDeltaAttention if layer_id in kda_layers else NopeDSAttention,
            params={"hf_config": hf_config},
        )
        layer.submodules.mlp = get_mlp_module_spec_for_backend(
            backend,
            num_experts=None if layer_id < hf_config.first_k_dense_replace else config.num_moe_experts,
            moe_grouped_gemm=config.moe_grouped_gemm,
            use_te_activation_func=True,
        )
        if zero_mismatch_enabled() and layer_id >= hf_config.first_k_dense_replace:
            from .moe_chunking import aligned_moe_builder

            layer.submodules.mlp = aligned_moe_builder(layer.submodules.mlp)
        spec.layer_specs[index] = layer
    return spec
