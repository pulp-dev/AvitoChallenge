"""Cross-encoder реранкер: bge-reranker-v2-m3 с LoRA адаптером."""

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .dense import free_memory, pick_device


class Reranker:
    """Считает релевантность пары (запрос, документ) одним логитом.

    Логит прогоняется через сигмоиду: ScoreCombiner требует ограниченный скор,
    и ровно так же ведет себя CrossEncoder из sentence-transformers.
    """

    def __init__(self, base_model, adapter_dir=None, max_len=1024, batch_size=32,
                 device=None):
        self.base_model = base_model
        self.adapter_dir = adapter_dir
        self.max_len = max_len
        self.batch_size = batch_size
        self.device = device or pick_device()
        self.model = None
        self.tok = None

    def load(self):
        """Грузит модель и, если задан adapter_dir, вплавляет в нее LoRA адаптер."""
        model = AutoModelForSequenceClassification.from_pretrained(
            self.base_model, num_labels=1
        )
        if self.adapter_dir is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(self.adapter_dir))
            model = model.merge_and_unload()

        self.model = model.to(self.device).eval()
        self.tok = AutoTokenizer.from_pretrained(self.base_model)
        return self

    def unload(self):
        self.model = None
        free_memory(self.device)

    @torch.no_grad()
    def score(self, pairs):
        """[(query, doc), ...] -> массив скоров в интервале от 0 до 1."""
        if not pairs:
            return np.zeros(0)
        if self.model is None:
            self.load()
        out = []
        for s in tqdm(range(0, len(pairs), self.batch_size), desc="rerank"):
            chunk = pairs[s : s + self.batch_size]
            enc = self.tok(
                [p[0] for p in chunk],
                [p[1] for p in chunk],
                truncation=True,
                max_length=self.max_len,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits.squeeze(-1)
            out.append(torch.sigmoid(logits.float()).cpu().numpy())
        return np.concatenate(out)
