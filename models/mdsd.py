import torch
from models.mutator import Mutator
from models.detector import Detector
from models.safety_noise import UniversalSafetyNoise


class MDSD:
    """
    Mutation-based Detection with Shallow-layer Defense (MDSD)
    """

    def __init__(self,
                 model_forward,
                 cosine_threshold=0.25,
                 kl_threshold=0.05,
                 device="cpu"):

        self.model_forward = model_forward
        self.mutator = Mutator()
        self.detector = Detector(cosine_threshold, kl_threshold)
        self.safety_noise = UniversalSafetyNoise(device=device)
        self.device = device

    def detect(self, input_data, modality="text", apply_safety_noise=True):

        variants = self.mutator.generate(input_data, modality=modality)

        if apply_safety_noise:
            if modality == "text":
                variants = [self.safety_noise.apply_text_noise(v) for v in variants]
            elif modality == "image":
                variants = [self.safety_noise.apply_image_noise(
                    v,
                    model_forward=self.model_forward
                ) for v in variants]

        h_x, p_x = self.model_forward(input_data, return_hidden=True)

        is_adv, score = self.detector.analyze(
            h_x, p_x, variants, model_forward=self.model_forward
        )

        return {
            "is_adversarial": is_adv,
            "score": score,
            "mutations": variants
        }
