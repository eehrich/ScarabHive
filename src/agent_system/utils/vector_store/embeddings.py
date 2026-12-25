"""The embedding model of this process: all-MiniLM-L6-v2, readied once and shared by every caller.

It runs on chromadb's ONNX export, without torch (`_OnnxMiniLM`). Nothing here knows a store: both backends embed
through `compute_embedding` and `compute_embeddings`, and so may any caller that only compares texts.
"""

import contextlib
import errno
import logging
import math
import threading
from pathlib import Path
from typing import Any, List, Optional

from filelock import FileLock, SoftFileLock, Timeout

from .base import chromadb_imports

logger = logging.getLogger(__name__)

#: The length of a vector of the default model.
EMBEDDING_DIM = 384

# The answer of get_available_onnx_providers
_ONNX_PROVIDERS: Optional[List[str]] = None


def get_available_onnx_providers() -> List[str]:
    """The ONNX Runtime execution providers of this machine, a GPU's before the CPU's (asked once per process)."""
    global _ONNX_PROVIDERS
    if _ONNX_PROVIDERS is not None:
        return _ONNX_PROVIDERS

    try:
        import onnxruntime as ort
        available = ort.get_available_providers()
        logger.debug(f"Available ONNX providers: {available}")
        
        preferred_order = [
            "CUDAExecutionProvider",
            "ROCMExecutionProvider", 
            "DmlExecutionProvider",  # DirectML for Windows
            "CoreMLExecutionProvider",  # Apple Silicon
            "AzureExecutionProvider",
            "CPUExecutionProvider"
        ]
        
        _ONNX_PROVIDERS = [p for p in preferred_order if p in available]
        
        if not _ONNX_PROVIDERS:
            _ONNX_PROVIDERS = available if available else ["CPUExecutionProvider"]
        
        logger.info(f"Selected ONNX providers: {_ONNX_PROVIDERS}")
        return _ONNX_PROVIDERS
        
    except ImportError:
        logger.warning("onnxruntime not installed, using CPU provider only")
        _ONNX_PROVIDERS = ["CPUExecutionProvider"]
        return _ONNX_PROVIDERS
    except Exception as e:
        logger.warning(f"Failed to detect ONNX providers: {e}, using CPU")
        _ONNX_PROVIDERS = ["CPUExecutionProvider"]
        return _ONNX_PROVIDERS


_embedding_models: dict = {}

#: The model chromadb ships as an ONNX export -- the one model that runs without torch.
_ONNX_MODEL_NAMES = {"all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2"}

#: One lock per model: first uses at the same time load one copy, and a model that loads for seconds holds up no other.
_LOADING: dict[str, threading.Lock] = {}

#: The longest one process waits for another to ready the model (an unpack takes seconds, a download a minute); past it
#: the model is readied without the lock.
_MODEL_LOCK_TIMEOUT = 600.0


def _refuses_flock(file: Any) -> None:
    """Raise where the file system refuses flock itself (ENOLCK on NFS without lockd, EOPNOTSUPP).

    filelock takes any refusal but ENOSYS for a lock held elsewhere and waits its whole timeout. A lock that is held
    answers EWOULDBLOCK, or EACCES on CIFS and where flock is emulated. Without fcntl (Windows) there is nothing to ask.
    """
    try:
        import fcntl
    except ImportError:
        return
    try:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if error.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES):
            return  # held elsewhere: waited for below
        raise
    fcntl.flock(file.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def _cache_lock(model_dir: Path):
    """A lock file beside the model's cache folder, held while one process or thread readies the model.

    A cache the process may not write (a systemd unit under ProtectHome=read-only) gets none: nothing can be
    downloaded or unpacked there either.
    """
    lock_path = model_dir.parent / f"{model_dir.name}.lock"
    lock = FileLock(str(lock_path))
    held = False
    try:
        model_dir.parent.mkdir(parents=True, exist_ok=True)
        # Asked first: filelock takes "access denied" on Windows for a lock another process holds and waits its whole
        # timeout. Not for a soft lock (no fcntl): there the file's existence is the lock, and this open would take it.
        if FileLock is not SoftFileLock:
            with open(lock_path, "a", encoding="utf-8") as probe:
                _refuses_flock(probe)
        lock.acquire(timeout=_MODEL_LOCK_TIMEOUT)
        held = True
    except Timeout:  # an OSError too: caught first
        logger.warning("Waited %.0f s for %s; readying the embedding model without it",
                       _MODEL_LOCK_TIMEOUT, lock_path)
    except (OSError, NotImplementedError) as error:  # read-only; a file system refusing flock
        logger.debug("no lock for the embedding model cache %s: %s", model_dir, error)
    # Outside the except: an error of the readying is not "during handling of" the lock's.
    try:
        yield
    finally:
        if held:
            lock.release()


class _OnnxMiniLM:
    """all-MiniLM-L6-v2 through chromadb's ONNX export, with the `encode` of a SentenceTransformer and its vectors.

    It runs the export itself: chromadb's call pads every text to 256 tokens, here a batch is sorted by length and
    padded to its longest text, which takes about half the time. The vectors always have unit length,
    `normalize_embeddings` or not.
    """

    #: sentence-transformers' max_seq_length for this model; chromadb truncates there too.
    MAX_TOKENS = 256

    #: Texts per ONNX run, whatever the caller asks: at 128 onnxruntime takes about 1 GB, never gives it back, and is
    #: slower.
    MAX_BATCH = 32

    def __init__(self) -> None:
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
        # Never DirectML: it takes one run at a time, and this session serves every store and thread of the process.
        providers = [name for name in get_available_onnx_providers() if name != "DmlExecutionProvider"]
        self._function = ONNXMiniLM_L6_V2(preferred_providers=providers or ["CPUExecutionProvider"])
        self._tokenizer = self._ready()
        # Once, here: a tokenizer changed while another thread uses it raises.
        self._tokenizer.enable_truncation(max_length=self.MAX_TOKENS)
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")  # to the batch's longest  # noqa: S106 -- a marker

    def _ready(self) -> Any:
        """Download, unpack and open the model, one process at a time; its tokenizer.

        chromadb does it at the first use without a lock and checks only that the files exist: it opens what another
        process is still unpacking, and fails for good on a file that an interrupted unpack cut short. So a model that
        does not open is unpacked again from the archive, whose hash is verified. Without the archive the folder stays:
        it is all there is.
        """
        import shutil
        function = self._function
        model_dir = Path(function.DOWNLOAD_PATH)
        folder = model_dir / function.EXTRACTED_FOLDER_NAME
        with _cache_lock(model_dir):
            try:
                function(["ready"])
            except Exception as error:
                if not (model_dir / function.ARCHIVE_FILENAME).is_file():
                    raise self._not_ready(model_dir, error) from error
                logger.warning("ONNX embedding model did not open (%s); unpacking it again", error)
                shutil.rmtree(folder, ignore_errors=True)
                try:
                    function(["ready"])
                except Exception as again:
                    raise self._not_ready(model_dir, again) from again
            # Still under the lock: a process unpacking again would take the file away.
            return function.Tokenizer.from_file(str(folder / "tokenizer.json"))

    def _not_ready(self, model_dir: Path, error: Exception) -> RuntimeError:
        # chromadb's own error (a bare ConnectError offline) names neither the model nor where it goes. The remedy comes
        # first: callers cut the message.
        return RuntimeError(
            f"The embedding model all-MiniLM-L6-v2 could not be readied in {model_dir}: ready it once, as this "
            f"user, where it may write and reach {self._function.MODEL_DOWNLOAD_URL}. Cause: {error}")

    def encode(self, texts, batch_size: int = 32, normalize_embeddings: bool = False,
               convert_to_numpy: bool = True, show_progress_bar: bool = False):
        import numpy as np
        # Anything but a list is one text: bytes must not be taken apart.
        single = not isinstance(texts, (list, tuple, np.ndarray))
        texts = [texts] if single else list(texts)
        for text in texts:  # else the sort below fails on len(None)
            if not isinstance(text, str):
                raise TypeError(f"A text to embed must be a str, got {type(text).__name__}")
        vectors = np.empty((len(texts), EMBEDDING_DIM), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        step = min(max(1, batch_size), self.MAX_BATCH)
        for start in range(0, len(order), step):
            batch = order[start:start + step]
            encoded = self._tokenizer.encode_batch([texts[index] for index in batch])
            ids = np.array([one.ids for one in encoded], dtype=np.int64)
            mask = np.array([one.attention_mask for one in encoded], dtype=np.int64)
            hidden = self._function.model.run(
                None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
            weights = mask[..., None].astype(np.float32)
            pooled = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)
            vectors[batch] = pooled / np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
        return vectors[0] if single else vectors


def _sentence_transformer(factory: Any, model_name: str) -> Any:
    """``factory(model_name)`` from the cache when the cache holds the whole model, else fetched.

    A cache with only the transformers files (another loader fetched them) loads offline as well, but as a plain BERT
    with 512 tokens and no normalising: other vectors, without an error.
    """
    from huggingface_hub import try_to_load_from_cache
    repo = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
    try:
        cached = try_to_load_from_cache(repo, "modules.json")
    except ValueError:  # a local folder is no repo id (HFValidationError); the factory reads it
        cached = None
    if isinstance(cached, str):
        try:
            return factory(model_name, device="cpu", local_files_only=True)
        except OSError:
            pass
    try:
        return factory(model_name, device="cpu")
    except OSError:
        logger.warning("%s: its sentence-transformers config is not cached and cannot be fetched; "
                       "loading the cached files without it", model_name)
        return factory(model_name, device="cpu", local_files_only=True)


def _load_embedding_model(model_name: str):
    """The embedding model *model_name*, loaded once for the lifetime of the process.

    all-MiniLM-L6-v2 runs on chromadb's ONNX export when chromadb is there. Any other model needs
    sentence-transformers, and torch with it: a dependency of the plugin that names it.
    """
    # Both names of the model share one copy and one lock.
    key = "all-MiniLM-L6-v2" if model_name in _ONNX_MODEL_NAMES else model_name
    model = _embedding_models.get(key)
    if model is not None:
        return model
    with _LOADING.setdefault(key, threading.Lock()):
        if key in _embedding_models:  # loaded while this caller waited
            return _embedding_models[key]
        if key in _ONNX_MODEL_NAMES and chromadb_imports():
            _embedding_models[key] = _OnnxMiniLM()
            logger.info(f"Embedding model loaded ({model_name}, ONNX)")
            return _embedding_models[key]
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            needs = ("chromadb (its ONNX export) or sentence-transformers" if model_name in _ONNX_MODEL_NAMES
                     else "sentence-transformers (pip install sentence-transformers); "
                          "only all-MiniLM-L6-v2 runs without it")
            raise ImportError(f"Embedding model {model_name!r} needs {needs}") from error
        _embedding_models[key] = _sentence_transformer(SentenceTransformer, model_name)
        logger.info(f"SentenceTransformer loaded ({model_name})")
        return _embedding_models[key]


def get_embedding_model():
    """The default model, all-MiniLM-L6-v2, loaded at the first call."""
    return _load_embedding_model("all-MiniLM-L6-v2")


def compute_embedding(text: str) -> List[float]:
    """The vector of one text."""
    if not isinstance(text, str):  # of a list the model would return one vector per item
        raise TypeError(f"A text to embed must be a str, got {type(text).__name__}")
    model = get_embedding_model()
    return model.encode(text, convert_to_numpy=True).tolist()


def compute_embeddings(texts: List[str], batch_size: int = 128,
                       normalize: bool = True) -> List[List[float]]:
    """Embed many texts in one batched pass, about three times as fast as one by one.

    ``normalize``: to unit length. Documents and queries must agree on it wherever they are compared by another measure
    than cosine.
    """
    if not texts:
        return []
    model = get_embedding_model()
    vectors = model.encode(texts, batch_size=batch_size,
                           normalize_embeddings=normalize,
                           convert_to_numpy=True, show_progress_bar=False)
    return [vector.tolist() for vector in vectors]


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Cosine similarity between two equal-length float vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def texts_are_duplicate(
    text_a: str,
    text_b: str,
    threshold: float = 0.85,
) -> tuple[bool, float]:
    """Whether two texts say nearly the same, and their similarity.

    Typical for prose: below 0.5 unrelated, up to 0.7 the same setting, up to 0.85 a continuation, above that nearly
    identical.
    """
    if not text_a.strip() or not text_b.strip():
        return False, 0.0
    emb_a = compute_embedding(text_a)
    emb_b = compute_embedding(text_b)
    sim = cosine_similarity(emb_a, emb_b)
    return sim >= threshold, sim
