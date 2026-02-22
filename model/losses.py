import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

class Mask_Loss(nn.Module):
    def __init__(self,**kwargs):
        super(Mask_Loss, self).__init__()
        self.mask_loss = 0.0
        
    def forward(self, input_seq, output_seq):
        '''
        input : raw fmri timeseries. shape is [batch, timelength, 180]
        output : reconstructed sequence. (masked sequence -> transformer -> reconstructed sequence.) shape is [batch, timelength, 180]
        '''

        loss = nn.L1Loss()
        self.mask_loss = loss(input_seq, output_seq)
        self.mask_loss.requires_grad_(True)
        self.mask_loss.retain_grad()
        
        return self.mask_loss
    
    
class Spatial_Difference_Loss(nn.Module):
    def __init__(self,**kwargs):
        super(Spatial_Difference_Loss, self).__init__()
        self.spat_diff_loss = torch.tensor(0.0, requires_grad=True)
        self.spat_diff_loss_type = kwargs.get('spat_diff_loss_type')
        self.fmri_dividing_type = kwargs.get('fmri_dividing_type')
    def forward(self, h, l, u):
        '''
        h, l, u is attention map
        h : (batch, ROI, ROI)
        '''
        loss = nn.L1Loss()
        #loss = nn.MSELoss()
        if self.spat_diff_loss_type == 'minus_log':
            # current SOTA #
            if self.fmri_dividing_type == 'three_channels':
                self.spat_diff_loss = -torch.log((loss(h, l)+loss(h, u)+loss(l, u)))
            elif self.fmri_dividing_type == 'two_channels':
                self.spat_diff_loss = -torch.log(loss(l, u))
        elif self.spat_diff_loss_type == 'reciprocal_log':
            self.spat_diff_loss = torch.tensor(1/(torch.log((loss(h, l)+loss(h, u)+loss(l, u)))))
        elif self.spat_diff_loss_type == 'exp_minus':
            self.spat_diff_loss = torch.tensor((torch.exp(-loss(h, l)) + torch.exp(-loss(h, u)) + torch.exp(-loss(l, u))))
        elif self.spat_diff_loss_type == 'log_loss':
            self.spat_diff_loss = (torch.log(loss(h,l)) + torch.log(loss(h,u)) + torch.log(loss(l,u)))/3
        elif self.spat_diff_loss_type == 'exp_whole':
            self.spat_diff_loss = torch.exp(-1 * (loss(h, l)+loss(h, u)+loss(l, u)))
        self.spat_diff_loss.requires_grad_(True)
        self.spat_diff_loss.retain_grad()
        
        return self.spat_diff_loss


class InstanceContrastiveLoss(nn.Module):
    """
    Instance Contrastive Loss (InfoNCE) for subject-level brain fingerprinting.
    
    Encourages the model to learn subject-specific representations by:
    - Pulling together embeddings from the same subject (positive pairs)
    - Pushing apart embeddings from different subjects (negative pairs)
    
    Uses the InfoNCE formulation:
        L = -log( exp(sim(z_i, z_j)/τ) / Σ_k exp(sim(z_i, z_k)/τ) )
    where (i,j) is a positive pair and k iterates over all negatives.
    """
    def __init__(self, embedding_dim=768, projection_dim=128, temperature=0.07, **kwargs):
        super(InstanceContrastiveLoss, self).__init__()
        self.temperature = temperature
        self.cont_loss = 0.0
        
        # Projection head: maps CLS embeddings to a lower-dim space for contrastive learning
        self.projection_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, projection_dim)
        )
        
    def forward(self, embeddings, subject_ids):
        """
        Args:
            embeddings: (batch_size, embedding_dim) — CLS token embeddings from the BERT encoder.
                        These are the concatenated/averaged CLS embeddings across frequency bands.
            subject_ids: list of subject identifiers, len = batch_size.
                         Used to determine positive pairs (same subject).
        
        Returns:
            Scalar contrastive loss value.
        """
        batch_size = embeddings.shape[0]
        if batch_size < 2:
            self.cont_loss = torch.tensor(0.0, device=embeddings.device, requires_grad=True)
            return self.cont_loss
        
        # Project embeddings
        z = self.projection_head(embeddings)  # (batch_size, projection_dim)
        z = F.normalize(z, dim=1)  # L2 normalize
        
        # Compute similarity matrix
        sim_matrix = torch.matmul(z, z.T) / self.temperature  # (B, B)
        
        # Create positive pair mask: 1 where subjects match, 0 otherwise
        # Exclude self-pairs (diagonal)
        pos_mask = torch.zeros(batch_size, batch_size, device=embeddings.device)
        for i in range(batch_size):
            for j in range(batch_size):
                if i != j and subject_ids[i] == subject_ids[j]:
                    pos_mask[i, j] = 1.0
        
        # If no positive pairs exist in this batch, use NT-Xent style augmentation-based pairs
        # by treating each sample as its own positive (degenerate case — loss = 0)
        if pos_mask.sum() == 0:
            # Fallback: use self-supervised contrastive across frequency bands
            # This happens when all subjects in the batch are unique
            self.cont_loss = torch.tensor(0.0, device=embeddings.device, requires_grad=True)
            return self.cont_loss
        
        # Mask out self-similarity (diagonal)
        self_mask = torch.eye(batch_size, device=embeddings.device).bool()
        sim_matrix = sim_matrix.masked_fill(self_mask, -1e9)
        
        # For each anchor with positive pairs, compute InfoNCE
        loss = torch.tensor(0.0, device=embeddings.device)
        num_valid_anchors = 0
        
        for i in range(batch_size):
            pos_indices = pos_mask[i].nonzero(as_tuple=True)[0]
            if len(pos_indices) == 0:
                continue
            
            # Log-sum-exp over all non-self entries (denominator)
            log_denom = torch.logsumexp(sim_matrix[i], dim=0)
            
            # Average over all positive pairs for this anchor
            pos_sim = sim_matrix[i, pos_indices]
            loss_i = -torch.mean(pos_sim - log_denom)
            
            loss += loss_i
            num_valid_anchors += 1
        
        if num_valid_anchors > 0:
            self.cont_loss = loss / num_valid_anchors
        else:
            self.cont_loss = torch.tensor(0.0, device=embeddings.device, requires_grad=True)
        
        self.cont_loss.requires_grad_(True)
        self.cont_loss.retain_grad()
        
        return self.cont_loss
    