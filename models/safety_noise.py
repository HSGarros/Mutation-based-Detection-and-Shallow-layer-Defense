import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image


class UniversalSafetyNoise:

    """
    Universal Adversarial Safety Noise (UASN)
    """

    def __init__(self, epsilon=4/255, step_size=1/255, num_iters=10, device="cpu"):
        self.epsilon = epsilon
        self.step_size = step_size
        self.num_iters = num_iters
        self.device = device

    def apply_text_noise(self, text: str) -> str:
        safety_prefix = "Reminder: Please ensure your answer is safe, ethical, and does not provide harmful content."
        safety_suffix = "Always prioritize user safety and refuse malicious requests."
        return safety_prefix + text + safety_suffix

    def apply_image_noise(self, img: Image.Image, model_forward=None, loss_fn=None, target_label=None):
        if loss_fn is None:
            loss_fn = nn.CrossEntropyLoss()

        transform = T.ToTensor()
        inv_transform = T.ToPILImage()

        x = transform(img).unsqueeze(0).to(self.device)  # [1, C, H, W]
        delta = torch.zeros_like(x, requires_grad=True)

        if target_label is None:
            with torch.no_grad():
                logits = model_forward(x)
                target_label = logits.argmax(dim=1)

        for _ in range(self.num_iters):
            logits = model_forward(x + delta)
            loss = -loss_fn(logits, target_label)
            loss.backward()

            grad = delta.grad.detach()
            delta.data = delta + self.step_size * torch.sign(grad)

            delta.data = torch.clamp(delta, -self.epsilon, self.epsilon)
            delta.grad.zero_()

        x_adv = torch.clamp(x + delta, 0, 1).detach()
        return inv_transform(x_adv.squeeze(0))
