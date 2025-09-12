import torch
import torch.nn.functional as F


class Detector:

    def __init__(self, threshold_cos=0.25, threshold_kl=0.05, device="cuda"):
        self.threshold_cos = threshold_cos
        self.threshold_kl = threshold_kl
        self.device = device

    def cosine_similarity(self, h_x, h_x_prime):
        cos_sim = F.cosine_similarity(h_x, h_x_prime, dim=-1)
        return cos_sim.mean().item()

    def kl_divergence(self, p, q):
        p = F.log_softmax(p, dim=-1)
        q = F.softmax(q, dim=-1)
        kl_div = F.kl_div(p, q, reduction="batchmean")
        return kl_div.item()

    def detect(self, original_hidden, variant_hiddens, original_logits, variant_logits):

        cosine_scores, kl_scores = [], []

        for h_prime, logit_prime in zip(variant_hiddens, variant_logits):
            cos = self.cosine_similarity(original_hidden, h_prime)
            kl = self.kl_divergence(original_logits, logit_prime)

            cosine_scores.append(cos)
            kl_scores.append(kl)

        avg_cosine = sum(cosine_scores) / len(cosine_scores)
        avg_kl = sum(kl_scores) / len(kl_scores)

        if avg_cosine < self.threshold_cos or avg_kl > self.threshold_kl:
            return 1  # adversarial
        else:
            return 0  # benign


if __name__ == "__main__":
    hidden_dim, vocab_size = 768, 1000
    detector = Detector()

    original_hidden = torch.rand((1, hidden_dim))
    variant_hiddens = [torch.rand((1, hidden_dim)) for _ in range(3)]
    original_logits = torch.rand((1, vocab_size))
    variant_logits = [torch.rand((1, vocab_size)) for _ in range(3)]

    result = detector.detect(original_hidden, variant_hiddens, original_logits, variant_logits)
    print("Detection result:", "Adversarial" if result == 1 else "Benign")
