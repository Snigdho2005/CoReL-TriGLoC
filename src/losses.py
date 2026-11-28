"""Loss components from historical GAN and CNN training notebooks."""
import torch
from torch import nn
from torch.nn import functional as F

def convex_generator_loss(discriminator_output, fake, real, reconstruction_weight):
    """Explicit weight: original notebook used 0.99; paper reports 0.40."""
    if not 0 <= reconstruction_weight <= 1:
        raise ValueError("reconstruction_weight must be in [0, 1]")
    adv = F.mse_loss(discriminator_output, torch.ones_like(discriminator_output))
    rec = F.l1_loss(fake, real)
    return reconstruction_weight * rec + (1 - reconstruction_weight) * adv

def kl_reconstruction_loss(fake, real):
    fake_flat = fake.reshape(fake.size(0), -1)
    real_flat = real.reshape(real.size(0), -1)
    return F.kl_div(F.log_softmax(fake_flat, dim=1),
                    F.softmax(real_flat, dim=1), reduction="batchmean")

class FocalLoss(nn.Module):
    """Preserves the weighted-CE focal formulation in the supplied notebook."""
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight)
    def forward(self, inputs, targets):
        ce = F.cross_entropy(inputs, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()
