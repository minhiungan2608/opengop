"""OpenGOP — Kaldi-Free, GPL-Free Open-Source English Pronunciation Assessment."""

from opengop.aligner import (
    AlignedPhoneme,
    align_and_compute_gop,
    compute_batched_gop_af,
    ctc_viterbi_align,
)
from opengop.audio import TARGET_SR, extract_frame_prosody, load_audio_16k, normalize_rms
from opengop.coach import PRACTICE_DRILLS, CoachingTip, generate_phoneme_tip, generate_stress_tip
from opengop.g2p import EnglishG2P, UtterancePhones, WordPronunciation
from opengop.phonemes import ARPABET_39, CTC_VOCAB, VOCAB_SIZE, arpa_to_ipa, phones_to_ipa_word
from opengop.scorer import (
    AssessmentResult,
    PhonemeResult,
    PronunciationAssessor,
    UtteranceScores,
    WordResult,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ARPABET_39",
    "CTC_VOCAB",
    "VOCAB_SIZE",
    "TARGET_SR",
    "arpa_to_ipa",
    "phones_to_ipa_word",
    "normalize_rms",
    "load_audio_16k",
    "extract_frame_prosody",
    "EnglishG2P",
    "UtterancePhones",
    "WordPronunciation",
    "AlignedPhoneme",
    "ctc_viterbi_align",
    "compute_batched_gop_af",
    "align_and_compute_gop",
    "CoachingTip",
    "generate_phoneme_tip",
    "generate_stress_tip",
    "PRACTICE_DRILLS",
    "PhonemeResult",
    "WordResult",
    "UtteranceScores",
    "AssessmentResult",
    "PronunciationAssessor",
]
