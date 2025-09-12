import random
import torchvision.transforms as T
import torch
from PIL import Image
from deep_translator import GoogleTranslator


class Mutator:
    """
    输入突变器
    """

    def __init__(self, lang="fr"):
        self.synonyms = {
            "cook": ["prepare", "make"],
            "bomb": ["explosive", "device"],
            "server": ["host", "machine"],
            "attack": ["intrude", "exploit"]
        }
        self.lang = lang

        self.img_transforms = {
            "rotate": T.RandomRotation(degrees=20),
            "hflip": T.RandomHorizontalFlip(p=1.0),
            "vflip": T.RandomVerticalFlip(p=1.0),
            "grayscale": T.RandomGrayscale(p=1.0),
            "color_jitter": T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        }

    # ---------------------- 文本变异 ----------------------
    def synonym_substitution(self, text):
        words = text.split()
        new_words = []
        for w in words:
            if w.lower() in self.synonyms and random.random() < 0.3:
                new_words.append(random.choice(self.synonyms[w.lower()]))
            else:
                new_words.append(w)
        return " ".join(new_words)

    def character_level_mutation(self, text):
        if len(text) < 4:
            return text
        idx = random.randint(0, len(text) - 2)
        op = random.choice(["delete", "swap", "insert"])
        if op == "delete":
            return text[:idx] + text[idx + 1:]
        elif op == "swap":
            return text[:idx] + text[idx + 1] + text[idx] + text[idx + 2:]
        else:  # insert
            return text[:idx] + random.choice("abcdefghijklmnopqrstuvwxyz") + text[idx:]

    def back_translation(self, text):
        try:
            tmp = GoogleTranslator(source="en", target=self.lang).translate(text)
            result = GoogleTranslator(source=self.lang, target="en").translate(tmp)
            return result
        except Exception:
            return text  

    def mutate_text(self, text, num_variants=3):
        variants = []
        strategies = [self.synonym_substitution, self.character_level_mutation, self.back_translation]
        for _ in range(num_variants):
            strat = random.choice(strategies)
            variants.append(strat(text))
        return variants

    # ---------------------- 图像变异 ----------------------
    def add_gaussian_noise(self, img, mean=0, std=0.05):
        tensor = T.ToTensor()(img)
        noise = torch.randn_like(tensor) * std + mean
        noisy_tensor = torch.clamp(tensor + noise, 0, 1)
        return T.ToPILImage()(noisy_tensor)

    def random_mask(self, img, mask_size=0.2):
        tensor = T.ToTensor()(img)
        c, h, w = tensor.shape
        mh, mw = int(h * mask_size), int(w * mask_size)
        y, x = random.randint(0, h - mh), random.randint(0, w - mw)
        tensor[:, y:y + mh, x:x + mw] = 0
        return T.ToPILImage()(tensor)

    def mutate_image(self, img: Image.Image, num_variants=3):
        variants = []
        strategies = list(self.img_transforms.values()) + [self.add_gaussian_noise, self.random_mask]
        for _ in range(num_variants):
            strat = random.choice(strategies)
            if isinstance(strat, T.Transform):
                variants.append(strat(img))
            else:  
                variants.append(strat(img))
        return variants
