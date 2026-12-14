"""Bilingual (Vietnamese + English) Articulatory Coach & Original Practice Drills.

Maps specific phoneme deletions, substitutions, minimal-pair confusions, and
word-stress errors to clear, actionable articulatory instructions tailored for
Vietnamese and L2 English learners.
"""

from __future__ import annotations

from dataclasses import dataclass

from opengop.aligner import AlignedPhoneme
from opengop.phonemes import (
    ARPABET_TO_IPA,
    FINAL_DROP_PRONE,
    VOICED_STOPS,
    VOICELESS_STOPS,
    VOWELS,
)


@dataclass(frozen=True)
class CoachingTip:
    """Actionable bilingual pronunciation tip for a mispronounced phoneme or word."""

    word: str
    error_type: str        # "deletion" | "substitution" | "stress" | "weak_articulation"
    target_phone: str      # ARPAbet base, e.g. "TH"
    target_ipa: str        # e.g. "θ"
    heard_as: str          # ARPAbet or "<del>"
    heard_ipa: str         # IPA or "∅ (bị nuốt)"
    message_vi: str
    message_en: str


# Specific (canonical, predicted) substitution coaching rules targeting L2 / Vietnamese pitfalls
_CONFUSION_TIPS: dict[tuple[str, str], tuple[str, str]] = {
    ("TH", "T"): (
        "Bạn đang đọc /θ/ gần giống /t/. Hãy đặt nhẹ đầu lưỡi ra giữa hai hàm răng trên-dưới và thổi luồng hơi liên tục (không bật tắt như /t/).",
        "Your /θ/ sounded close to /t/. Place the tongue tip lightly between the upper and lower teeth and release a steady stream of air.",
    ),
    ("TH", "S"): (
        "Bạn đang đọc /θ/ gần giống /s/. Đưa đầu lưỡi nhích nhẹ ra chạm mép răng trên thay vì thụt lưỡi sau lợi.",
        "Your /θ/ sounded like /s/. Move the tongue tip forward to lightly touch the upper front teeth.",
    ),
    ("DH", "D"): (
        "Âm /ð/ (như 'this', 'the') cần đặt nhẹ đầu lưỡi giữa hai răng và rung cổ họng tạo hơi xát, tránh chặn kín thành /d/.",
        "For /ð/ (as in 'this', 'the'), keep the tongue tip gently between the teeth with vocal-cord vibration instead of stopping into /d/.",
    ),
    ("DH", "Z"): (
        "Âm /ð/ bị xát mạnh giống /z/. Hãy đưa lưỡi ra chạm nhẹ mép răng trên và thả lỏng hơi.",
        "Your /ð/ sounded like /z/. Bring the tongue tip forward to the edge of the upper teeth.",
    ),
    ("P", "B"): (
        "Âm /p/ thiếu độ bật hơi nên nghe giống /b/ (ví dụ 'paddle' nghe như 'battle'). Mím chặt hai môi rồi bật mạnh luồng hơi vô thanh (đặt tờ giấy trước miệng sẽ thấy giấy rung).",
        "Your /p/ lacked aspiration and sounded like /b/ (e.g., 'paddle' vs 'battle'). Press lips firmly and release a strong puff of voiceless air.",
    ),
    ("B", "P"): (
        "Âm /b/ bật hơi hơi mạnh giống /p/. Hãy rung nhẹ dây thanh quản ngay khi mở môi.",
        "Your /b/ sounded too aspirated like /p/. Add vocal-cord voicing as the lips release.",
    ),
    ("T", "D"): (
        "Âm /t/ cần bật hơi vô thanh rõ hơn để không lẫn với /d/.",
        "Aspirate /t/ cleanly without vocal-cord vibration so it stays distinct from /d/.",
    ),
    ("K", "G"): (
        "Âm /k/ cần bật hơi rõ từ gốc lưỡi (vô thanh) để tránh nghe thành /ɡ/.",
        "Release /k/ with a clear voiceless burst from the back of the tongue so it does not sound like /ɡ/.",
    ),
    ("L", "R"): (
        "Âm /l/ bị nhầm sang /r/. Đầu lưỡi phải chạm hẳn vào lợi sau răng cửa trên, để hơi thoát ra hai bên lưỡi.",
        "Your /l/ sounded close to /r/. Touch the alveolar ridge firmly with your tongue tip and let air flow around the sides.",
    ),
    ("R", "L"): (
        "Âm /r/ cần cong nhẹ đầu lưỡi về phía sau mà KHÔNG chạm nóc miệng, đồng thời hơi chu môi.",
        "For /r/, curl or bunch the tongue back without touching the roof of the mouth and round the lips slightly.",
    ),
    ("L", "N"): (
        "Âm /l/ nghe gần /n/. Hãy chặn luồng hơi lên mũi và để hơi thoát qua hai bên mép lưỡi.",
        "Your /l/ sounded nasal like /n/. Keep airflow oral along the sides of the tongue.",
    ),
    ("SH", "S"): (
        "Âm /ʃ/ (như 'she', 'short') cần chu nhẹ môi và kéo lưỡi lùi về sau hơn so với /s/.",
        "For /ʃ/ (as in 'she'), round the lips slightly and pull the tongue further back than for /s/.",
    ),
    ("S", "SH"): (
        "Âm /s/ cần dẹt môi (hơi mỉm cười) và đẩy hơi sắc qua khe hẹp sau răng cửa trên.",
        "Keep lips unrounded for /s/ and direct a sharp stream of air behind the upper teeth.",
    ),
    ("CH", "SH"): (
        "Âm /tʃ/ cần chặn hơi nhanh bằng đầu lưỡi trước khi bật xát (như /t/ + /ʃ/), tránh kéo dài mềm như /ʃ/.",
        "Start /tʃ/ with a crisp tongue-tip stop before releasing into /ʃ/.",
    ),
    ("V", "W"): (
        "Âm /v/ cần răng cửa trên chạm nhẹ môi dưới và rung cổ họng, không chu tròn môi như /w/.",
        "Touch the upper teeth lightly to the lower lip with voicing for /v/, rather than rounding lips like /w/.",
    ),
    ("V", "F"): (
        "Âm /v/ là âm hữu thanh — hãy rung dây thanh quản (đặt tay lên cổ sẽ thấy rung) để phân biệt với /f/.",
        "Add vocal-cord vibration for /v/ to distinguish it clearly from voiceless /f/.",
    ),
    ("Z", "S"): (
        "Âm /z/ cần rung cổ họng liên tục trong khi xì hơi để không lẫn với /s/.",
        "Keep vocal cords vibrating throughout /z/ so it stays distinct from /s/.",
    ),
    ("IH", "IY"): (
        "Nguyên âm ngắn /ɪ/ (như 'ship', 'quit') bị kéo dài thành /iː/ ('sheep'). Thả lỏng môi và phát âm ngắn, gọn hơn.",
        "Short lax /ɪ/ (as in 'ship') sounded too tense/long like /iː/ ('sheep'). Relax your lips and keep it brief.",
    ),
    ("IY", "IH"): (
        "Nguyên âm dài /iː/ (như 'sheep') hơi ngắn giống /ɪ/. Kéo khóe miệng sang hai bên và giữ âm lâu hơn một nhịp.",
        "Tense /iː/ sounded short like /ɪ/. Spread your lips slightly and hold the vowel a bit longer.",
    ),
    ("AE", "EH"): (
        "Âm /æ/ (như 'bad', 'cat') cần hạ hàm dưới mở rộng miệng hơn so với /ɛ/ ('bed').",
        "Drop your jaw lower and open the mouth wider for /æ/ ('bad') than for /ɛ/ ('bed').",
    ),
    ("UH", "UW"): (
        "Âm /ʊ/ (như 'full', 'good') là nguyên âm ngắn, thả lỏng môi thay vì chu tròn chặt như /uː/ ('fool').",
        "Relax lip rounding and keep /ʊ/ ('good') shorter than tense /uː/ ('fool').",
    ),
    ("AY", "IH"): (
        "Nguyên âm đôi /aɪ/ (như 'quite', 'time') cần trượt rõ từ /a/ lên /ɪ/, tránh cắt ngắn thành /ɪ/.",
        "Glide smoothly from open /a/ up to /ɪ/ for diphthong /aɪ/ (as in 'quite', 'time').",
    ),
}


def generate_phoneme_tip(phone: AlignedPhoneme) -> CoachingTip | None:
    """Generate a targeted bilingual articulatory tip for a low-scoring phoneme."""
    target = phone.base_phone
    target_ipa = phone.ipa or ARPABET_TO_IPA.get(target, target.lower())

    # 1. Deletion / Dropped final consonant (highest-impact error for Vietnamese L2 learners!)
    if phone.is_deleted or phone.competing_phone == "<del>":
        if phone.position in ("final", "medial") and target == "L":
            return CoachingTip(
                word=phone.word_text,
                error_type="deletion",
                target_phone=target,
                target_ipa=target_ipa,
                heard_as="<del>",
                heard_ipa="∅ (bị nuốt)",
                message_vi=(
                    f"Bạn bị nuốt âm cuối /l/ (dark L) trong từ '{phone.word_text}' "
                    "(dễ nghe nhầm kiểu 'world' → 'word'). Hãy giữ nguyên âm trước rồi nâng nhẹ đầu lưỡi chạm lợi trên ở cuối từ."
                ),
                message_en=(
                    f"Final dark /l/ in '{phone.word_text}' was dropped (risking confusions like 'world' vs 'word'). "
                    "Lift the tongue tip to the alveolar ridge to finish the word."
                ),
            )
        if phone.position == "final" and target in FINAL_DROP_PRONE:
            extra_vi = (
                "bật nhẹ luồng hơi" if target in VOICELESS_STOPS
                else ("xì nhẹ rõ ràng ở cuối từ" if target in ("S", "Z", "SH", "F", "V", "TH")
                      else "chạm rõ vị trí phát âm trước khi ngắt tiếng")
            )
            return CoachingTip(
                word=phone.word_text,
                error_type="deletion",
                target_phone=target,
                target_ipa=target_ipa,
                heard_as="<del>",
                heard_ipa="∅ (bị nuốt)",
                message_vi=(
                    f"Âm cuối /{target_ipa}/ trong từ '{phone.word_text}' bị nuốt mất. "
                    f"Hãy {extra_vi} để giữ rõ nghĩa (và đuôi -s/-ed nếu có)."
                ),
                message_en=(
                    f"Final consonant /{target_ipa}/ in '{phone.word_text}' was dropped. "
                    "Articulate the ending release clearly so listeners do not confuse the word."
                ),
            )
        return CoachingTip(
            word=phone.word_text,
            error_type="deletion",
            target_phone=target,
            target_ipa=target_ipa,
            heard_as="<del>",
            heard_ipa="∅ (bị nuốt)",
            message_vi=f"Âm /{target_ipa}/ trong từ '{phone.word_text}' bị đọc lướt hoặc nuốt mất. Hãy đọc chậm lại một nhịp để phát đủ âm này.",
            message_en=f"Phoneme /{target_ipa}/ in '{phone.word_text}' appeared omitted. Slow down slightly to articulate it fully.",
        )

    # 2. Known high-frequency confusion pair
    comp = phone.competing_phone
    comp_ipa = ARPABET_TO_IPA.get(comp, comp.lower())
    pair = (target, comp)
    if pair in _CONFUSION_TIPS:
        vi, en = _CONFUSION_TIPS[pair]
        return CoachingTip(
            word=phone.word_text,
            error_type="substitution",
            target_phone=target,
            target_ipa=target_ipa,
            heard_as=comp,
            heard_ipa=comp_ipa,
            message_vi=f"[{phone.word_text}] {vi}",
            message_en=f"[{phone.word_text}] {en}",
        )

    # 3. Generic clear fallback for other low-scoring substitutions
    if target in VOWELS:
        vi = (
            f"Nguyên âm /{target_ipa}/ trong '{phone.word_text}' nghe hơi lệch về /{comp_ipa}/. "
            "Chú ý độ mở miệng và độ dài âm để giữ rõ sắc thái nguyên âm."
        )
        en = (
            f"Vowel /{target_ipa}/ in '{phone.word_text}' drifted toward /{comp_ipa}/. "
            "Adjust jaw openness and vowel duration."
        )
    elif target in VOICELESS_STOPS or target in VOICED_STOPS:
        vi = (
            f"Phụ âm bật /{target_ipa}/ trong '{phone.word_text}' nghe gần /{comp_ipa}/. "
            "Kiểm soát độ bật hơi và độ rung cổ họng rõ ràng hơn."
        )
        en = (
            f"Plosive /{target_ipa}/ in '{phone.word_text}' sounded close to /{comp_ipa}/. "
            "Check your voicing and aspiration burst."
        )
    else:
        vi = (
            f"Âm /{target_ipa}/ trong '{phone.word_text}' nghe gần giống /{comp_ipa}/. "
            "Bấm nghe mẫu và luyện riêng từ này ở tốc độ chậm."
        )
        en = (
            f"Sound /{target_ipa}/ in '{phone.word_text}' sounded closer to /{comp_ipa}/. "
            "Replay the reference audio and isolate this sound slowly."
        )

    return CoachingTip(
        word=phone.word_text,
        error_type="substitution",
        target_phone=target,
        target_ipa=target_ipa,
        heard_as=comp,
        heard_ipa=comp_ipa,
        message_vi=vi,
        message_en=en,
    )


def generate_stress_tip(word: str, ipa: str) -> CoachingTip:
    """Create a bilingual coaching tip when multi-syllable word stress is misplaced."""
    return CoachingTip(
        word=word,
        error_type="stress",
        target_phone="STRESS",
        target_ipa=ipa,
        heard_as="FLAT/WRONG",
        heard_ipa="trọng âm lệch",
        message_vi=(
            f"Trọng âm từ '{word}' (/{ipa}/) chưa rõ hoặc bị lệch âm tiết. "
            "Hãy đọc âm tiết có dấu ˈ cao giọng hơn, to hơn và kéo dài hơn nhẹ so với các âm tiết còn lại."
        ),
        message_en=(
            f"Word stress on '{word}' (/{ipa}/) sounded misplaced or flat. "
            "Make the ˈ stressed syllable slightly louder, higher in pitch, and longer."
        ),
    )


# 100% Original, Freshly Authored Public Practice Drills (Zero private dataset text!)
PRACTICE_DRILLS: dict[str, list[dict[str, str]]] = {
    "vietnamese_pitfalls": [
        {
            "id": "vn_final_stops",
            "title": "Final Consonants /t, k, m, n/",
            "focus": "Keep final /m/, /k/, and /t/ crisp without cutting word endings.",
            "text": "I think it takes time to build a strong habit every night.",
        },
        {
            "id": "vn_ed_endings",
            "title": "Past Tense -ed Endings (/t/, /d/, /ɪd/)",
            "focus": "Contrast voiceless /t/ (worked), voiced /d/ (planned), and extra syllable /ɪd/ (decided).",
            "text": "She worked hard, planned carefully, and finally decided to launch her project.",
        },
        {
            "id": "vn_dark_l_clusters",
            "title": "Dark /l/ & Consonant Clusters",
            "focus": "Articulate coda /l/ clearly in 'world' and avoid adding an extra vowel before 'school' or 'street'.",
            "text": "Students around the world walk down the quiet street to reach their local school.",
        },
        {
            "id": "vn_dental_th",
            "title": "Dental Fricatives /θ/ & /ð/",
            "focus": "Keep tongue tip lightly between teeth for 'think', 'three', 'through', and 'these'.",
            "text": "I think these three thoughtful methods work better than those older paths.",
        },
        {
            "id": "vn_plurals_s_z",
            "title": "Plural & 3rd-Person -s / -z Endings",
            "focus": "Do not drop plural -s/-z in 'shorts', 'books', 'friends', and 'ideas'.",
            "text": "My friends always share useful books, fresh ideas, and comfortable summer shorts.",
        },
        {
            "id": "vn_word_stress",
            "title": "Multi-Syllable Word Stress",
            "focus": "Hit primary stress accurately on 'ideal', 'develop', 'economy', and 'photography'.",
            "text": "An ideal environment helps young people develop practical skills in photography and the modern economy.",
        },
    ],
    "minimal_pairs": [
        {
            "id": "mp_world_word",
            "title": "world vs. word",
            "focus": "Dark /l/ before final /d/.",
            "text": "One clear word can change how people see the entire world.",
        },
        {
            "id": "mp_paddle_battle",
            "title": "paddle vs. battle",
            "focus": "Strong voiceless aspiration on /p/ vs voiced /b/.",
            "text": "Hold the wooden paddle tight as we battle the strong river current.",
        },
        {
            "id": "mp_think_thin",
            "title": "think vs. thin",
            "focus": "Do not drop final /k/ after /ŋ/.",
            "text": "I think this thin notebook fits easily inside my backpack.",
        },
        {
            "id": "mp_quit_quite",
            "title": "quit vs. quite",
            "focus": "Short lax /ɪ/ vs diphthong /aɪ/.",
            "text": "He was quite ready to quit his old routine and start fresh.",
        },
        {
            "id": "mp_ship_sheep",
            "title": "ship vs. sheep",
            "focus": "Short /ɪ/ vs tense long /iː/.",
            "text": "The wooden ship carried wool from thirty healthy sheep across the bay.",
        },
        {
            "id": "mp_time_tie",
            "title": "time vs. tie",
            "focus": "Close lips cleanly for final bilabial /m/.",
            "text": "Take your time to tie your shoelaces before the race begins.",
        },
    ],
    "ielts_style": [
        {
            "id": "ielts_p1_hometown",
            "title": "IELTS Part 1 — Hometown",
            "focus": "Natural rhythm, linking, and clear consonant endings.",
            "text": "I grew up in a lively coastal city that has changed rapidly over the past decade.",
        },
        {
            "id": "ielts_p2_technology",
            "title": "IELTS Part 2 — Daily Technology",
            "focus": "Multi-syllable stress & smooth prosody across clauses.",
            "text": "Although smartphones make communication remarkably convenient, relying on them constantly can reduce our focus.",
        },
        {
            "id": "ielts_p3_education",
            "title": "IELTS Part 3 — Education & Skills",
            "focus": "Balanced intonation, vowel clarity, and academic vocabulary pronunciation.",
            "text": "Universities should encourage independent critical thinking rather than simply testing memorized facts.",
        },
    ],
}
