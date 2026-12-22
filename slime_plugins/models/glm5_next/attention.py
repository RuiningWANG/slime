"""GLM-5.3 Flash KDA and no-RoPE MLA with pooled DSA indexing."""

from glm53_zero_mismatch import enabled as zero_mismatch_enabled

import torch
import torch.nn as nn
import torch.nn.functional as F

from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from slime.utils import accelerator

if accelerator.device_type() == "npu":
    from .npu_backend import (
        FusedRMSNormGated,
        ShortConvolution,
        build_cp_context,
        causal_conv1d,
        chunk_kda,
    )
else:
    from fla.modules import FusedRMSNormGated, ShortConvolution
    from fla.modules.conv import causal_conv1d
    from fla.ops.cp import build_cp_context
    from fla.ops.kda import chunk_kda

    from slime_plugins.models.glm5.ops.sparse_mla import SparseMLA

from .ops import pooled_indexer_topk


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        if x.device.type == "npu":
            import torch_npu

            return torch_npu.npu_rms_norm(x, self.weight, epsilon=self.eps)[0]
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


class KimiDeltaAttention(nn.Module):
    accepts_kda_checkpoint = True

    def __init__(self, config, hf_config, pg_collection=None, **kwargs):
        super().__init__()
        self.cp_group = pg_collection.cp if pg_collection is not None else None
        linear = hf_config.linear_attn_config
        self.heads = linear["num_heads"]
        self.head_dim = linear["head_dim"]
        self.lower_bound = linear.get("gate_lower_bound", -5.0 if linear.get("safe_gate") else None)
        width = self.heads * self.head_dim
        hidden = config.hidden_size
        for name in ("q", "k", "v"):
            setattr(self, f"{name}_proj", nn.Linear(hidden, width, bias=False))
            setattr(
                self,
                f"{name}_conv1d",
                ShortConvolution(width, linear["short_conv_kernel_size"], bias=False, activation="silu"),
            )
        self.f_a_proj = nn.Linear(hidden, self.head_dim, bias=False)
        self.f_b_proj = nn.Linear(self.head_dim, width, bias=False)
        self.g_a_proj = nn.Linear(hidden, self.head_dim, bias=False)
        self.g_b_proj = nn.Linear(self.head_dim, width, bias=False)
        self.b_proj = nn.Linear(hidden, self.heads, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.zeros(width, dtype=torch.float32))
        norm_class = FusedRMSNormGated
        if accelerator.device_type() == "npu" and zero_mismatch_enabled():
            from .zero_mismatch.kda import SharedGatedNorm

            norm_class = SharedGatedNorm
        self.o_norm = norm_class(self.head_dim, eps=hf_config.rms_norm_eps, activation="sigmoid")
        self.o_proj = nn.Linear(width, hidden, bias=False)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self.A_log.data = self.A_log.data.float()
        self.dt_bias.data = self.dt_bias.data.float()
        return self

    def forward(self, hidden_states, packed_seq_params=None, **kwargs):
        x = hidden_states.transpose(0, 1)
        cu = packed_seq_params.cu_seqlens_q
        cp_context = None
        if self.cp_group is not None and self.cp_group.size() > 1:
            # --allgather-cp partitions the packed stream into contiguous intervals.
            cp_context = build_cp_context(cu, self.cp_group, conv1d_kernel_size=self.q_conv1d.kernel_size[0])
        aligned_kda = x.device.type == "npu" and zero_mismatch_enabled()
        if aligned_kda:
            from .zero_mismatch.kda import shared_kda
            from .zero_mismatch.kda_inputs import project_and_convolve

            qkv, gate, beta_logits, norm_gate = project_and_convolve(
                self, x, cu, getattr(packed_seq_params, "cu_seqlens_q_cpu", None), cp_context,
                checkpoint=kwargs.get("kda_checkpoint"),
            )
            run_kda = shared_kda
        else:
            qkv = []
            for name in ("q", "k", "v"):
                projected = getattr(self, f"{name}_proj")(x)
                conv = getattr(self, f"{name}_conv1d")
                if cp_context is None:
                    convolved, _ = conv(projected, cu_seqlens=cu)
                else:
                    convolved, _ = causal_conv1d(
                        projected, conv.weight.squeeze(1), activation=conv.activation, cp_context=cp_context
                    )
                qkv.append(convolved.unflatten(-1, (self.heads, self.head_dim)))
            gate = self.f_b_proj(self.f_a_proj(x)).unflatten(-1, (self.heads, self.head_dim))
            beta_logits = self.b_proj(x)
            norm_gate = self.g_b_proj(self.g_a_proj(x))
            run_kda = chunk_kda
        # Ascend inference computes beta sigmoid in FP32 in prefill and decode.
        beta = (
            beta_logits.float().sigmoid()
            if x.device.type == "npu"
            else beta_logits.sigmoid()
        )
        output, _ = run_kda(
            *qkv,
            g=gate,
            beta=beta,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            safe_gate=self.lower_bound is not None,
            lower_bound=self.lower_bound,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            cu_seqlens=cu,
            cp_context=cp_context,
            **({"cu_seqlens_cpu": getattr(packed_seq_params, "cu_seqlens_q_cpu", None)}
               if accelerator.device_type() == "npu" else {}),
            **({"raw_beta": beta_logits, "kda_checkpoint": kwargs.get("kda_checkpoint")}
               if aligned_kda else {}),
        )
        output_gate = norm_gate.reshape(-1, self.head_dim)
        output = self.o_norm(output.reshape(-1, self.head_dim), output_gate).reshape(
            *x.shape[:-1], self.heads * self.head_dim
        )
        return self.o_proj(output).transpose(0, 1).contiguous(), None


class PooledIndexer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.index_n_heads
        self.dim = config.index_head_dim
        self.topk = config.index_topk
        self.pool_size = config.index_kpool
        self.wq_b = nn.Linear(config.q_lora_rank, self.heads * self.dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.dim, bias=False)
        self.k_norm = nn.LayerNorm(self.dim, eps=1e-6)
        self.weights_proj = nn.Linear(config.hidden_size, self.heads, bias=False)
        self.index_kpool_compress_gate = nn.Parameter(torch.zeros(self.dim, config.hidden_size))
        self.index_kpool_compress_ape = nn.Parameter(torch.zeros(self.pool_size, self.dim))
        self.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x, q, packed_seq_params, cp_group):
        # MLA-noPE also disables indexer RoPE. The checkpoint already uses
        # SGLang/HF's channel order, so no half-channel permutation is needed.
        if x.device.type == "npu" and x.dtype == torch.bfloat16 and zero_mismatch_enabled():
            from sglang.srt.zero_mismatch.indexer import project_rows, project_head_weights
            from .sglang_kpool import pooled_indexer_topk as select_indices

            index_q = project_rows(q, self.wq_b.weight).view(-1, self.heads, self.dim)
            projected_key = project_rows(x, self.wk.weight)
            index_k = F.layer_norm(
                projected_key.float(), (self.dim,), self.k_norm.weight.float(),
                self.k_norm.bias.float(), self.k_norm.eps,
            ).to(projected_key.dtype)
            gates = project_rows(x, self.index_kpool_compress_gate)
            weights = project_head_weights(x, self.weights_proj.weight, self.heads)
        else:
            index_q = self.wq_b(q).view(-1, self.heads, self.dim)
            projected_key = self.wk(x)
            weights = F.linear(x.float(), self.weights_proj.weight.float())
            if x.device.type == "npu":
                from .sglang_kpool import pooled_indexer_topk as select_indices

                index_k = F.layer_norm(
                    projected_key.float(), (self.dim,), self.k_norm.weight.float(),
                    self.k_norm.bias.float(), self.k_norm.eps,
                ).to(projected_key.dtype)
                # SGLang rounds head-scaled weights before the kernel applies the dimension scale.
                weights = (weights * self.heads ** -0.5).to(torch.bfloat16)
            else:
                select_indices = pooled_indexer_topk
                index_k = self.k_norm(projected_key)
                weights = weights * (self.heads * self.dim) ** -0.5
            gates = F.linear(x, self.index_kpool_compress_gate)
        cp_size = cp_group.size() if cp_group is not None else 1
        cp_rank = cp_group.rank() if cp_group is not None else 0
        if cp_size > 1:
            pooled_inputs = gather_from_sequence_parallel_region(torch.cat([index_k, gates], dim=-1), group=cp_group)
            index_k, gates = pooled_inputs.chunk(2, dim=-1)
        return select_indices(
            index_q,
            index_k.reshape(-1, self.dim),
            weights.reshape(-1, self.heads),
            gates.reshape(-1, self.dim),
            self.index_kpool_compress_ape,
            packed_seq_params.cu_seqlens_q,
            self.topk,
            self.pool_size,
            query_start=cp_rank * x.shape[0],
        )


class NopeDSAttention(nn.Module):
    accepts_sfa_checkpoint = True

    def __init__(self, config, hf_config, pg_collection=None, **kwargs):
        super().__init__()
        self.cp_group = pg_collection.cp if pg_collection is not None else None
        self.heads = hf_config.num_attention_heads
        self.qk_dim = hf_config.qk_nope_head_dim
        self.v_dim = hf_config.v_head_dim
        self.kv_rank = hf_config.kv_lora_rank
        self.q_a_proj = nn.Linear(config.hidden_size, hf_config.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNorm(hf_config.q_lora_rank, hf_config.rms_norm_eps)
        self.q_b_proj = nn.Linear(hf_config.q_lora_rank, self.heads * self.qk_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(config.hidden_size, self.kv_rank, bias=False)
        self.kv_a_layernorm = RMSNorm(self.kv_rank, hf_config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(self.kv_rank, self.heads * (self.qk_dim + self.v_dim), bias=False)
        self.o_proj = nn.Linear(self.heads * self.v_dim, config.hidden_size, bias=False)
        self.indexer = PooledIndexer(hf_config)

    def _project_qkv(self, x):
        # Keep separate Parameters/checkpoint keys while matching inference's
        # Q-then-KV row order and single GEMM. Rebuild from current weights so
        # optimizer updates and autograd remain valid; do not cache a detached copy.
        weight = torch.cat((self.q_a_proj.weight, self.kv_a_proj_with_mqa.weight), dim=0)
        return F.linear(x, weight).split((self.q_a_proj.out_features, self.kv_rank), dim=-1)

    def forward(self, hidden_states, packed_seq_params=None, **kwargs):
        x = hidden_states.squeeze(1)
        q_a, kv_a = self._project_qkv(x)
        q_latent = self.q_a_layernorm(q_a)
        q = self.q_b_proj(q_latent).view(-1, self.heads, self.qk_dim)
        kv = self.kv_a_layernorm(kv_a)
        wk, wv = self.kv_b_proj.weight.view(self.heads, self.qk_dim + self.v_dim, self.kv_rank).split(
            (self.qk_dim, self.v_dim), dim=1
        )
        q = torch.bmm(q.transpose(0, 1), wk).transpose(0, 1)
        cp_size = self.cp_group.size() if self.cp_group is not None else 1
        if cp_size > 1:
            # Queries stay local; every rank needs all compressed keys/values.
            # The gather's backward reduce-scatters contributions to each KV owner.
            kv = gather_from_sequence_parallel_region(kv, group=self.cp_group)
        # Reuse only inside this layer's own full checkpoint. The indexer is frozen
        # and runs under no_grad. Keep the native differentiable attention below.
        record = kwargs.get("sfa_checkpoint")
        if not (record is not None and self.training and cp_size == 1
                and q.device.type == "npu" and q.dtype == torch.bfloat16
                and 0 < q.shape[0] <= 4096 and zero_mismatch_enabled()):
            record = None
        if record is not None:
            signature = (id(self), id(packed_seq_params), tuple(q.shape), tuple(kv.shape), q.device, q.dtype)
        if record is not None and torch.is_grad_enabled() and "indices" in record:
            if signature != record["signature"]:
                raise RuntimeError("SFA activation replay does not match the saved microbatch")
            indices = record.pop("indices")
        else:
            indices = self.indexer(x, q_latent, packed_seq_params, self.cp_group)
            if record is not None and not torch.is_grad_enabled():
                if record or indices.requires_grad:
                    raise RuntimeError("Invalid SFA index record")
                record.update(signature=signature, indices=indices.detach())
        if q.device.type == "npu":
            from .ascendc_sparse_attention import sparse_attention

            if zero_mismatch_enabled():
                from .zero_mismatch.sparse_attention import training_sparse_attention

                def native_attention(q, kv, indices, scale):
                    return sparse_attention(q, kv, indices, scale), None

                out, _ = training_sparse_attention(
                    q, kv[:, None], indices, self.qk_dim**-0.5, packed_seq_params,
                    self.cp_group, self.indexer.topk + self.indexer.pool_size - 1,
                    native=native_attention, checkpoint=record,
                )
            else:
                out = sparse_attention(q, kv[:, None], indices, self.qk_dim**-0.5)
        else:
            # Preserve the original GPU SparseMLA 512+64 layout.
            out, _ = SparseMLA.apply(F.pad(q, (0, 64)), F.pad(kv[:, None], (0, 64)), indices, self.qk_dim**-0.5)
        out = torch.bmm(out.transpose(0, 1), wv.transpose(1, 2)).transpose(0, 1)
        return self.o_proj(out.flatten(1)).unsqueeze(1), None
