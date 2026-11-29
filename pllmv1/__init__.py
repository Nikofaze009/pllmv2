"""
PLLMv1 Package
"""
from .model      import PLLMv1
from .config     import PLLMv1Config, PLLMv1_Tiny, PLLMv1_Small, PLLMv1_Base, PLLMv1_Large
from .tokenizer  import PLLMTokenizer
from .trainer    import PLLMTrainer
from .curriculum import CurriculumManager, DEFAULT_CURRICULUM, Stage
from .data_stream import StreamingTextDataset, get_streaming_loaders

__version__ = "1.0.0"
__author__  = "PLLMv1 Project"
__all__ = [
    "PLLMv1",
    "PLLMv1Config",
    "PLLMv1_Tiny",
    "PLLMv1_Small",
    "PLLMv1_Base",
    "PLLMv1_Large",
    "PLLMTokenizer",
    "PLLMTrainer",
    "CurriculumManager",
    "DEFAULT_CURRICULUM",
    "Stage",
    "StreamingTextDataset",
    "get_streaming_loaders",
]
