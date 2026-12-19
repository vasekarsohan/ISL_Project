"""Project paths for both Streamlit apps and the training scripts."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
EXPORT_DIR = PROJECT_ROOT / "exports"

AMRITA_CLIPS_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "Amrita SLR- Real Time ISL Dataset"
    / "Amrita SLR- Real Time ISL Dataset"
    / "Amrita SLR Dataset"
    / "sign project"
)
ISL_CORPUS_DIR = PROJECT_ROOT / "dataset" / "kcmpdxky7p-1" / "ISL_CSLRT_Corpus" / "ISL_CSLRT_Corpus"
ISL_SENTENCE_CLIPS_DIR = ISL_CORPUS_DIR / "Videos_Sentence_Level"
ISL_WORD_FRAMES_DIR = ISL_CORPUS_DIR / "Frames_Word_Level"
ISL_MOTION_BANK_PATH = DATA_DIR / "production" / "isl_motion.npz"
WORD_DATA_DIR = DATA_DIR / "words"
SENTENCE_DATA_DIR = DATA_DIR / "sentences"
SENTENCE_SPLIT_DIR = SENTENCE_DATA_DIR / "splits"

WORD_MODEL_DIR = PROJECT_ROOT / "models" / "word"
WORD_MODEL_PATH = WORD_MODEL_DIR / "amrita_gru_improved.keras"
WORD_SCALER_PATH = WORD_MODEL_DIR / "amrita_scaler_improved.pkl"
WORD_CLASSES_PATH = WORD_MODEL_DIR / "amrita_classes_improved.npy"
WORD_V2_MODEL_PATH = WORD_MODEL_DIR / "word_motion_v2.joblib"

SENTENCE_MODEL_DIR = PROJECT_ROOT / "models" / "sentence"
SENTENCE_MODEL_PATH = SENTENCE_MODEL_DIR / "sentence_temporal_segments_rf.joblib"
SENTENCE_CLASSES_PATH = SENTENCE_MODEL_DIR / "sentence_temporal_segments_rf_classes.npy"
SENTENCE_V2_MODEL_PATH = SENTENCE_MODEL_DIR / "sentence_motion_v2.joblib"
FULL_SENTENCE_MODEL_PATH = SENTENCE_MODEL_DIR / "full_corpus_motion_v2.joblib"
