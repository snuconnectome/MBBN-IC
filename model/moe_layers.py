"""
MoE Layers for MBBN (Mixture of Experts - Multi-Band Brain Net)
================================================================
2026 SOTA 아키텍처 벤치마킹:
- Llama 4: Shared Expert (항상 활성화) + Top-1 routed expert
- DeepSeek V3.2: Fine-grained experts + Load Balancing Loss
- Mixtral: Top-2 routing with softmax gating
- MoRE-Brain (NeurIPS 2025): Brain-region-specific expert routing

This module implements:
  1. Router — Learned gating network for expert selection
  2. ExpertFFN — Individual expert feed-forward network
  3. SharedExpert — Always-active expert for common patterns
  4. MoEFFNLayer — Complete MoE layer replacing standard FFN
  5. LoadBalancingLoss — Prevents expert utilization imbalance
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class Router(nn.Module):
    """
    Learned gating network for expert selection (à la Mixtral/DeepSeek).
    
    Given hidden states, produces routing weights via softmax and selects 
    top-k experts per token.
    """
    def __init__(self, hidden_dim: int, num_experts: int, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)
        
        # Track routing statistics for load balancing loss
        self.routing_probs = None  # (batch*seq, num_experts)
        self.expert_mask = None    # (batch*seq, num_experts)
    
    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: (batch, seq_len, hidden_dim)
        
        Returns:
            routing_weights: (batch*seq, top_k) — normalized weights for selected experts
            selected_experts: (batch*seq, top_k) — indices of selected experts
            router_logits: (batch*seq, num_experts) — raw logits for load balancing loss
        """
        batch_size, seq_len, hidden_dim = hidden_states.shape
        hidden_flat = hidden_states.view(-1, hidden_dim)  # (B*S, H)
        
        # Compute routing logits and probabilities
        router_logits = self.gate(hidden_flat)  # (B*S, num_experts)
        routing_probs = F.softmax(router_logits, dim=-1)
        
        # Select top-k experts
        routing_weights, selected_experts = torch.topk(routing_probs, self.top_k, dim=-1)
        
        # Normalize weights to sum to 1
        routing_weights = routing_weights / (routing_weights.sum(dim=-1, keepdim=True) + 1e-8)
        
        # Store for load balancing loss computation
        self.routing_probs = routing_probs.detach()
        
        # Create expert assignment mask (one-hot for selected experts)
        expert_mask = F.one_hot(selected_experts, self.num_experts).float()  # (B*S, top_k, E)
        self.expert_mask = expert_mask.sum(dim=1)  # (B*S, E) — 1 if expert selected, 0 otherwise
        
        return routing_weights, selected_experts, router_logits


class ExpertFFN(nn.Module):
    """
    Individual expert FFN module (matches BERT intermediate → output pattern).
    
    Architecture: hidden → 4*hidden → GELU → hidden
    Follows the standard Transformer FFN design.
    """
    def __init__(self, hidden_dim: int, intermediate_dim: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        intermediate_dim = intermediate_dim or hidden_dim * 4
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim)
        self.act = nn.GELU()
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(self.act(self.up_proj(x))))


class MoEFFNLayer(nn.Module):
    """
    Complete Mixture-of-Experts FFN layer.
    
    Combines:
    - 1 Shared Expert (always active, à la Llama 4)
    - N Routed Experts (top-k selected per token)
    
    Output = SharedExpert(x) + Σ(w_i * RoutedExpert_i(x))
    """
    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: Optional[int] = None,
        num_experts: int = 4,
        top_k: int = 2,
        dropout: float = 0.1,
        use_shared_expert: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.use_shared_expert = use_shared_expert
        intermediate_dim = intermediate_dim or hidden_dim * 4
        
        # Router
        self.router = Router(hidden_dim, num_experts, top_k)
        
        # Routed experts
        self.experts = nn.ModuleList([
            ExpertFFN(hidden_dim, intermediate_dim, dropout)
            for _ in range(num_experts)
        ])
        
        # Shared expert (à la Llama 4 / DeepSeek)
        if use_shared_expert:
            self.shared_expert = ExpertFFN(hidden_dim, intermediate_dim, dropout)
            # Gate for balancing shared vs routed output
            self.shared_gate = nn.Linear(hidden_dim, 1, bias=False)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: (batch, seq_len, hidden_dim)
        
        Returns:
            output: (batch, seq_len, hidden_dim)
        """
        batch_size, seq_len, hidden_dim = hidden_states.shape
        
        # Route tokens to experts
        routing_weights, selected_experts, router_logits = self.router(hidden_states)
        # routing_weights: (B*S, top_k)
        # selected_experts: (B*S, top_k) — indices
        
        hidden_flat = hidden_states.view(-1, hidden_dim)  # (B*S, H)
        
        # Compute routed expert outputs
        routed_output = torch.zeros_like(hidden_flat)  # (B*S, H)
        
        for expert_idx in range(self.num_experts):
            # Find which tokens route to this expert
            # selected_experts: (B*S, top_k)
            expert_selected = (selected_experts == expert_idx)  # (B*S, top_k)
            
            if not expert_selected.any():
                continue
            
            # Get the tokens and weights for this expert
            # For each position in top_k where this expert is selected
            token_indices = expert_selected.any(dim=-1)  # (B*S,)
            
            if token_indices.sum() == 0:
                continue
            
            # Select tokens that use this expert
            expert_input = hidden_flat[token_indices]  # (num_selected, H)
            expert_output = self.experts[expert_idx](expert_input)  # (num_selected, H)
            
            # Get the routing weight for this expert at each selected position
            # Sum weights across top_k positions where this expert appears
            expert_weights = (routing_weights * expert_selected.float()).sum(dim=-1)  # (B*S,)
            expert_weights_selected = expert_weights[token_indices].unsqueeze(-1)  # (num_selected, 1)
            
            # Accumulate weighted output
            routed_output[token_indices] += expert_output * expert_weights_selected
        
        # Add shared expert output
        if self.use_shared_expert:
            shared_output = self.shared_expert(hidden_flat)  # (B*S, H)
            # Sigmoid gate to balance shared vs routed (à la DeepSeek)
            shared_weight = torch.sigmoid(self.shared_gate(hidden_flat))  # (B*S, 1)
            output = shared_weight * shared_output + (1 - shared_weight) * routed_output
        else:
            output = routed_output
        
        return output.view(batch_size, seq_len, hidden_dim)
    
    def get_router_logits(self) -> Optional[torch.Tensor]:
        """Get the last router logits for load balancing loss."""
        return getattr(self.router, 'routing_probs', None)
    
    def get_expert_mask(self) -> Optional[torch.Tensor]:
        """Get the last expert assignment mask."""
        return getattr(self.router, 'expert_mask', None)


class LoadBalancingLoss(nn.Module):
    """
    Load Balancing Loss (à la DeepSeek / Switch Transformer).
    
    Encourages equal utilization of all experts to prevent
    expert collapse (where router always picks the same experts).
    
    L_balance = N * Σ(f_i * P_i)
    where:
        f_i = fraction of tokens routed to expert i
        P_i = average routing probability for expert i
        N = number of experts
    
    Ideal value when balanced: 1.0 (each expert gets 1/N fraction)
    """
    def __init__(self, num_experts: int, **kwargs):
        super().__init__()
        self.num_experts = num_experts
        self.balance_loss = torch.tensor(0.0, requires_grad=True)
    
    def forward(self, moe_layers: list) -> torch.Tensor:
        """
        Args:
            moe_layers: list of MoEFFNLayer modules from which to collect routing stats
        
        Returns:
            Scalar load balancing loss
        """
        total_loss = 0.0
        num_valid = 0
        device = None
        
        for moe_layer in moe_layers:
            routing_probs = moe_layer.get_router_logits()   # (B*S, E) — detached probs
            expert_mask = moe_layer.get_expert_mask()        # (B*S, E) — assignment mask
            
            if routing_probs is None or expert_mask is None:
                continue
            
            if device is None:
                device = routing_probs.device
            
            num_tokens = routing_probs.shape[0]
            
            # f_i: fraction of tokens assigned to expert i
            f = expert_mask.float().mean(dim=0)  # (E,)
            
            # P_i: mean routing probability for expert i
            P = routing_probs.mean(dim=0)  # (E,)
            
            # Load balancing loss
            total_loss += self.num_experts * torch.sum(f * P)
            num_valid += 1
        
        if num_valid > 0 and device is not None:
            self.balance_loss = total_loss / num_valid
        else:
            if device is None:
                device = torch.device('cpu')
            self.balance_loss = torch.tensor(0.0, device=device, requires_grad=True)
        
        return self.balance_loss


def inject_moe_into_bert(bert_model: nn.Module, num_experts: int = 4, top_k: int = 2,
                         dropout: float = 0.1, use_shared_expert: bool = True) -> list:
    """
    Replace BERT FFN layers (BertIntermediate + BertOutput) with MoE FFN layers.
    
    This is the key integration function that transforms a standard BERT model
    into a MoE-BERT model by replacing the feed-forward sublayers.
    
    Args:
        bert_model: HuggingFace BertModel instance
        num_experts: Number of routed experts per layer
        top_k: Number of experts to activate per token
        dropout: Dropout rate for expert FFNs
        use_shared_expert: Whether to include a shared expert
    
    Returns:
        List of MoEFFNLayer references for routing statistics collection
    """
    moe_layers = []
    
    for layer_idx, layer in enumerate(bert_model.encoder.layer):
        hidden_dim = layer.intermediate.dense.in_features
        intermediate_dim = layer.intermediate.dense.out_features
        
        # Create MoE FFN layer with matching dimensions
        moe_ffn = MoEFFNLayer(
            hidden_dim=hidden_dim,
            intermediate_dim=intermediate_dim,
            num_experts=num_experts,
            top_k=top_k,
            dropout=dropout,
            use_shared_expert=use_shared_expert,
        )
        
        # Replace the FFN computation in this layer
        # We store the MoE as a new attribute and override forward
        layer.moe_ffn = moe_ffn
        moe_layers.append(moe_ffn)
        
        # Store original intermediate and output for reference
        layer._original_intermediate = layer.intermediate
        layer._original_output = layer.output
        
        # Create a wrapper that replaces the standard FFN path
        _create_moe_forward(layer)
    
    return moe_layers


def _create_moe_forward(layer):
    """
    Monkey-patch the BertLayer forward to use MoE FFN instead of 
    standard BertIntermediate + BertOutput.
    """
    original_forward = layer.forward
    
    def moe_forward(
        hidden_states,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        past_key_values=None,
        output_attentions=False,
        **kwargs,
    ):
        # Self-attention (unchanged) — pass only recognized args
        attn_kwargs = {}
        if past_key_value is not None:
            attn_kwargs['past_key_value'] = past_key_value
        
        self_attention_outputs = layer.attention(
            hidden_states,
            attention_mask,
            head_mask,
            output_attentions=output_attentions,
            **attn_kwargs,
        )
        attention_output = self_attention_outputs[0]
        outputs = self_attention_outputs[1:]  # add self attentions if we output attention weights
        
        # MoE FFN (replaces standard intermediate + output)
        moe_output = layer.moe_ffn(attention_output)
        
        # Apply LayerNorm and residual connection (from original BertOutput)
        layer_output = layer.output.LayerNorm(moe_output + attention_output)
        layer_output = layer.output.dropout(layer_output)
        
        outputs = (layer_output,) + outputs
        return outputs
    
    layer.forward = moe_forward
