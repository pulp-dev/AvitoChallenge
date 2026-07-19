"""Гиперпараметры пайплайна в одном месте."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    """Все константы решения. Значения подобраны на calibration, см. README."""

    # данные
    data_dir: Path = Path("candidate_public/candidate_data")

    # BM25 (подобраны грид-серчем, проверены 5-fold CV)
    bm25_k1: float = 18.0
    bm25_b: float = 0.5
    title_weight: int = 3 # во сколько раз дублируем заголовок в тексте документа

    # чанкинг
    chunk_tokenizer: str = "BAAI/bge-m3"
    chunk_budget: int = 480
    chunk_overlap: int = 50
    add_path: bool = True # префикс breadcrumb в тексте чанка, дает +0.076 MAP@10
    merge_small: bool = True # склейка мелких соседних сегментов

    # dense bi-encoder
    dense_model: str = "ai-forever/ru-en-RoSBERTa"
    query_prefix: str = "search_query: "
    doc_prefix: str = "search_document: "
    dense_max_len: int = 512
    dense_batch: int = 64

    # RRF
    rrf_k: int = 23
    w_dense: float = 1.0 # подбор веса не дал значительного улучшения
    w_bm25: float = 1.0

    # реранкер
    reranker_base: str = "BAAI/bge-reranker-v2-m3"
    adapter_dir: Path | None = Path("bge-rerank-lora")
    rerank_top_n: int = 25 # сколько кандидатов RRF реранким
    k_chunk: int = 2 # top-k чанков статьи в документе кандидата
    rerank_max_len: int = 1024
    rerank_batch: int = 32

    # блендинг CE и RRF (rank fusion)
    blend: bool = True # False = replace, порядок только по CE
    blend_w_ce: float = 1.778
    blend_w_rrf: float = 1.0
    blend_kf: int = 3

    top_k_answer: int = 10
