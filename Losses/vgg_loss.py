
import torchvision.models as models
import torch.nn as nn
import torch

class VGGPerceptualLoss(nn.Module):
    def __init__(self, feature_layer=15):
        """Use VGG16 features through ``relu3_3`` by default."""
        super(VGGPerceptualLoss, self).__init__()

        weights = models.VGG16_Weights.IMAGENET1K_V1
        vgg = models.vgg16(weights=weights).features[:feature_layer+1].eval()

        for param in vgg.parameters():
            param.requires_grad = False
        self.vgg = vgg
        self.criterion = nn.L1Loss()
        

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, y):

        x = torch.clip(x, 0, 1.0)
        y = torch.clip(y, 0, 1.0)
        

        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std
        

        x_vgg = self.vgg(x)
        y_vgg = self.vgg(y)
        return self.criterion(x_vgg, y_vgg)
