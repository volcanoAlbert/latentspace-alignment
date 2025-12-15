from typing import Any, Dict, Optional, Tuple, List
import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset
import numpy as np
import os

# Try importing gensim, handle if missing
try:
    import gensim.downloader as api
    from gensim.models import KeyedVectors
    GENSIM_AVAILABLE = True
except ImportError:
    GENSIM_AVAILABLE = False

class EmbeddingDataset(Dataset):
    def __init__(self, words: List[str], emb_a: Dict[str, np.ndarray], emb_b: Dict[str, np.ndarray]):
        self.words = words
        self.emb_a = emb_a
        self.emb_b = emb_b

    def __len__(self):
        return len(self.words)

    def __getitem__(self, idx):
        word = self.words[idx]
        # Return as tensors
        vec_a = torch.from_numpy(self.emb_a[word]).float()
        vec_b = torch.from_numpy(self.emb_b[word]).float()
        return vec_a, vec_b, word

class EmbeddingsDataModule(LightningDataModule):
    """
    DataModule for loading paired embeddings from two different spaces (e.g., FastText and Word2Vec).
    """
    def __init__(
        self,
        path_a: str = "fasttext-wiki-news-subwords-300", # gensim model name or path
        path_b: str = "word2vec-google-news-300", # gensim model name or path
        num_anchors: int = 300,
        num_probes: int = 20000,
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        mock_data: bool = False, # For testing without downloading large files
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
        
        # These will hold the anchor matrices after setup
        self.anchors_a: Optional[torch.Tensor] = None
        self.anchors_b: Optional[torch.Tensor] = None

    def prepare_data(self):
        if self.hparams.mock_data:
            return
        
        if not GENSIM_AVAILABLE:
            raise ImportError("gensim is not installed. Please install it with `pip install gensim`.")
        
        # We could download here if needed, but gensim.downloader handles it in setup usually.
        # However, to be safe with DDP, we should trigger download here.
        if not os.path.exists(self.hparams.path_a) and self.hparams.path_a in list(api.info().keys()):
             api.load(self.hparams.path_a, return_path=True)
        
        if not os.path.exists(self.hparams.path_b) and self.hparams.path_b in list(api.info().keys()):
             api.load(self.hparams.path_b, return_path=True)

    def setup(self, stage: Optional[str] = None):
        # If already setup, skip
        if self.anchors_a is not None:
            return

        if self.hparams.mock_data:
            self._setup_mock()
        else:
            self._setup_real()

    def _setup_mock(self):
        print("Generating MOCK data...")
        # Generate random data
        vocab_size = self.hparams.num_anchors + self.hparams.num_probes
        dim = 300
        words = [f"word_{i}" for i in range(vocab_size)]
        
        # Create random embeddings
        # Normalize them to simulate real embeddings
        emb_a_mat = np.random.randn(vocab_size, dim).astype(np.float32)
        emb_a_mat /= np.linalg.norm(emb_a_mat, axis=1, keepdims=True)
        
        emb_b_mat = np.random.randn(vocab_size, dim).astype(np.float32)
        emb_b_mat /= np.linalg.norm(emb_b_mat, axis=1, keepdims=True)
        
        emb_a_map = {w: emb_a_mat[i] for i, w in enumerate(words)}
        emb_b_map = {w: emb_b_mat[i] for i, w in enumerate(words)}
        
        self._process_split(words, emb_a_map, emb_b_map)

    def _setup_real(self):
        if not GENSIM_AVAILABLE:
             raise ImportError("gensim is not installed.")
             
        print(f"Loading embeddings A: {self.hparams.path_a}")
        kv_a = self._load_keyed_vectors(self.hparams.path_a)
        print(f"Loading embeddings B: {self.hparams.path_b}")
        kv_b = self._load_keyed_vectors(self.hparams.path_b)
        
        # Intersection
        vocab_a = set(kv_a.key_to_index.keys())
        vocab_b = set(kv_b.key_to_index.keys())
        common_vocab = list(vocab_a.intersection(vocab_b))
        
        required_size = self.hparams.num_anchors + self.hparams.num_probes
        if len(common_vocab) < required_size:
            print(f"Warning: Common vocab size ({len(common_vocab)}) is smaller than requested ({required_size}). Using all available.")
            # Adjust num_probes
            self.hparams.num_probes = len(common_vocab) - self.hparams.num_anchors
            if self.hparams.num_probes <= 0:
                 raise ValueError("Not enough common words for anchors.")
        
        # Sort common_vocab to ensure determinism. 
        # Ideally we sort by frequency if available, but intersection loses frequency info unless we look it up.
        # We'll just sort alphabetically or use the order from one of the models if possible.
        # Let's sort by index in model A (proxy for frequency usually)
        common_vocab.sort(key=lambda w: kv_a.key_to_index[w])
        
        # Take the subset
        common_vocab = common_vocab[:self.hparams.num_anchors + self.hparams.num_probes]
        
        # Extract vectors
        emb_a_map = {w: kv_a[w] for w in common_vocab}
        emb_b_map = {w: kv_b[w] for w in common_vocab}
        
        self._process_split(common_vocab, emb_a_map, emb_b_map)

    def _load_keyed_vectors(self, path):
        if os.path.exists(path):
            # Check if it's binary or text
            binary = path.endswith('.bin')
            return KeyedVectors.load_word2vec_format(path, binary=binary)
        else:
            # Try downloading
            print(f"Downloading/Loading from gensim-data: {path}")
            return api.load(path)

    def _process_split(self, words, emb_a_map, emb_b_map):
        # Split into anchors and probes
        anchors_words = words[:self.hparams.num_anchors]
        probes_words = words[self.hparams.num_anchors:]
        
        # Store anchors for the model to use
        self.anchors_a = torch.stack([torch.from_numpy(emb_a_map[w]) for w in anchors_words]).float()
        self.anchors_b = torch.stack([torch.from_numpy(emb_b_map[w]) for w in anchors_words]).float()
        
        # Create datasets
        self.data_train = EmbeddingDataset(probes_words, emb_a_map, emb_b_map)
        self.data_val = EmbeddingDataset(probes_words, emb_a_map, emb_b_map)
        self.data_test = EmbeddingDataset(probes_words, emb_a_map, emb_b_map)

    def train_dataloader(self):
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
        )

    def val_dataloader(self):
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self):
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.hparams.batch_size,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )
