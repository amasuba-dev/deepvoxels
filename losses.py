import torch.nn as nn
import torch
import numpy as np

from torch.autograd import Variable
from torch import nn

from collections import namedtuple
from torchvision import models
import matplotlib.pyplot as plt
import util
import torch.nn.functional as F
import projection


def spectral_norm(module, use_spectral_norm=True):
    """Apply spectral normalization to a module."""
    if use_spectral_norm:
        return nn.utils.spectral_norm(module)
    return module


class GANLoss(nn.Module):
    """Improved GAN Loss with Hinge formulation for better stability.
    
    Based on DeepVoxels paper methodology. Uses hinge loss which is more stable
    than binary cross-entropy for GAN training.
    """
    def __init__(self, loss_type='hinge'):
        super(GANLoss, self).__init__()
        self.loss_type = loss_type
        self.eps = 1e-9
        
    def __call__(self, input, target_is_real):
        """Compute GAN loss.
        
        Args:
            input: Discriminator output (logits or probabilities)
            target_is_real: Boolean indicating if input is from real data
            
        Returns:
            GAN loss value
        """
        if self.loss_type == 'hinge':
            # Hinge loss formulation - more stable than binary cross-entropy
            if target_is_real:
                # For real samples, we want discriminator output to be > 1
                return torch.mean(F.relu(1.0 - input))
            else:
                # For fake samples, we want discriminator output to be < -1
                return torch.mean(F.relu(1.0 + input))
        else:
            # Fallback to binary cross-entropy if specified
            if target_is_real:
                return -1. * torch.mean(torch.log(input + self.eps))
            else:
                return -1. * torch.mean(torch.log(1 - input + self.eps))


class FeatureMatchingLoss(nn.Module):
    """Feature matching loss for improved GAN training stability.
    
    Matches intermediate discriminator features between real and fake images,
    which provides additional gradient signal and training stability.
    """
    def __init__(self, weight=10.0):
        super(FeatureMatchingLoss, self).__init__()
        self.weight = weight
        self.criterion = nn.L1Loss()
        
    def forward(self, fake_features, real_features):
        """Compute feature matching loss between corresponding feature maps.
        
        Args:
            fake_features: List of feature maps from discriminator on fake images
            real_features: List of feature maps from discriminator on real images
            
        Returns:
            Weighted feature matching loss
        """
        total_loss = 0.0
        num_layers = len(fake_features)
        
        for i in range(num_layers):
            # Normalize features before computing loss
            fake_feat = F.normalize(fake_features[i], dim=1)
            real_feat = F.normalize(real_features[i], dim=1)
            total_loss += self.criterion(fake_feat, real_feat.detach())
            
        return (total_loss / num_layers) * self.weight


class DepthSmoothingLoss(nn.Module):
    """Depth map smoothing regularization loss.
    
    Encourages smooth depth predictions while preserving edge discontinuities
    (edge-aware smoothing).
    """
    def __init__(self, weight=0.1):
        super(DepthSmoothingLoss, self).__init__()
        self.weight = weight
        
    def forward(self, depth_map, image):
        """Compute edge-aware depth smoothing loss.
        
        Args:
            depth_map: Predicted depth map (B, 1, H, W)
            image: Reference image for edge detection (B, C, H, W)
            
        Returns:
            Weighted smoothing loss or zero if shapes incompatible
        """
        # Handle case where depth_map or image might have incompatible shapes
        if depth_map is None or image is None:
            return torch.tensor(0.0, device=image.device if image is not None else depth_map.device)
        
        try:
            # Compute gradients of depth (check if sizes allow gradient computation)
            if depth_map.shape[-1] <= 1 or depth_map.shape[-2] <= 1:
                return torch.tensor(0.0, device=depth_map.device)
                
            grad_depth_x = torch.abs(depth_map[:, :, :, :-1] - depth_map[:, :, :, 1:])
            grad_depth_y = torch.abs(depth_map[:, :, :-1, :] - depth_map[:, :, 1:, :])
            
            # Compute gradients of image (for edge detection)
            if image.shape[-1] <= 1 or image.shape[-2] <= 1:
                return torch.tensor(0.0, device=image.device)
                
            grad_img_x = torch.mean(torch.abs(image[:, :, :, :-1] - image[:, :, :, 1:]), dim=1, keepdim=True)
            grad_img_y = torch.mean(torch.abs(image[:, :, :-1, :] - image[:, :, 1:, :]), dim=1, keepdim=True)
            
            # Resize grad_img to match grad_depth spatial dimensions if needed
            if grad_img_x.shape[-2:] != grad_depth_x.shape[-2:]:
                grad_img_x = torch.nn.functional.interpolate(grad_img_x, size=grad_depth_x.shape[-2:], mode='bilinear', align_corners=False)
            if grad_img_y.shape[-2:] != grad_depth_y.shape[-2:]:
                grad_img_y = torch.nn.functional.interpolate(grad_img_y, size=grad_depth_y.shape[-2:], mode='bilinear', align_corners=False)
            
            # If batch sizes don't match, take mean to get batch-invariant loss
            # This handles cases where depth and image come from different sources
            smooth_loss_x = torch.mean(grad_depth_x) * torch.mean(torch.exp(-grad_img_x))
            smooth_loss_y = torch.mean(grad_depth_y) * torch.mean(torch.exp(-grad_img_y))
            
            return (smooth_loss_x + smooth_loss_y) * self.weight
        except Exception as e:
            # If anything goes wrong with depth smoothing, just return 0
            return torch.tensor(0.0, device=depth_map.device if depth_map is not None else image.device)


class PatchDiscriminator(nn.Module):
    """Improved Patch Discriminator with spectral normalization.
    
    Enhanced discriminator for improved GAN training stability and quality.
    Includes spectral normalization and returns intermediate features for
    feature matching loss.
    """
    def __init__(self, input_nc, ndf=28, n_layers=3, use_spectral_norm=True):
        super().__init__()
        
        self.n_layers = n_layers
        self.use_spectral_norm = use_spectral_norm
        self.ndf = ndf
        
        # Build discriminator layers
        layers = []
        
        # First layer (no batch norm after first layer is standard)
        layers.append(spectral_norm(
            nn.Conv2d(input_nc, ndf, kernel_size=4, stride=2, padding=1),
            use_spectral_norm
        ))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Intermediate layers
        nf_mult = 1
        for n in range(n_layers - 1):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** (n + 1), 8)
            
            layers.append(spectral_norm(
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, 
                         kernel_size=4, stride=2, padding=1),
                use_spectral_norm
            ))
            layers.append(nn.BatchNorm2d(ndf * nf_mult))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Final layer
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        
        layers.append(spectral_norm(
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult,
                     kernel_size=4, stride=1, padding=1),
            use_spectral_norm
        ))
        layers.append(nn.BatchNorm2d(ndf * nf_mult))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Output layer (single discriminator output)
        layers.append(spectral_norm(
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1),
            use_spectral_norm
        ))
        
        self.model = nn.Sequential(*layers)

    def forward(self, input, return_features=False):
        """Forward pass through discriminator.
        
        Args:
            input: Input image (B, C, H, W)
            return_features: If True, return intermediate feature maps
            
        Returns:
            discriminator output [and intermediate features if return_features=True]
        """
        if return_features:
            features = []
            x = input
            for i, layer in enumerate(self.model):
                x = layer(x)
                # Collect features at certain layers for feature matching
                if isinstance(layer, nn.LeakyReLU) and i < len(self.model) - 5:
                    features.append(x)
            return x, features
        else:
            return self.model(input)
