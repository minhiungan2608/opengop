/**
 * Bilingual (Vietnamese + English) Client-Side Articulatory Coach.
 * TypeScript port of `src/opengop/coach.py` for 100% on-device Browser WASM feedback:
 *   - Final consonant deletions (/t, d, s, z, k, l, p, b, g, .../) and dark /l/
 *   - Vietnamese & L2 English confusion pairs (TH, DH, L, R, V, Z, SH, CH, JH, S, IY/IH, AE/EH, ...)
 *   - Multi-syllable word stress feedback & clean generic articulatory fallbacks
 */

import type { CoachingTip, PhonemeResult } from "../types";
import {
  ARPABET_TO_IPA,
  FINAL_DROP_PRONE,
  VOICED_STOPS,
  VOICELESS_STOPS,
  VOWELS,
} from "./localG2P";

const FINAL_FRICATIVES: ReadonlySet<string> = new Set(["S", "Z", "SH", "F", "V", "TH"]);

const CONFUSION_TIPS: Readonly<Record<string, readonly [string, string]>> = {
  "TH:T": [
    "Bạn đang đọc /θ/ gần giống /t/. Hãy đặt nhẹ đầu lưỡi ra giữa hai hàm răng trên-dưới và thổi luồng hơi liên tục (không bật tắt như /t/).",
    "Your /θ/ sounded close to /t/. Place the tongue tip lightly between the upper and lower teeth and release a steady stream of air.",
  ],
  "TH:S": [
    "Bạn đang đọc /θ/ gần giống /s/. Đưa đầu lưỡi nhích nhẹ ra chạm mép răng trên thay vì thụt lưỡi sau lợi.",
    "Your /θ/ sounded like /s/. Move the tongue tip forward to lightly touch the upper front teeth.",
  ],
  "DH:D": [
    "Âm /ð/ (như 'this', 'the') cần đặt nhẹ đầu lưỡi giữa hai răng và rung cổ họng tạo hơi xát, tránh chặn kín thành /d/.",
    "For /ð/ (as in 'this', 'the'), keep the tongue tip gently between the teeth with vocal-cord vibration instead of stopping into /d/.",
  ],
  "DH:Z": [
    "Âm /ð/ bị xát mạnh giống /z/. Hãy đưa lưỡi ra chạm nhẹ mép răng trên và thả lỏng hơi.",
    "Your /ð/ sounded like /z/. Bring the tongue tip forward to the edge of the upper teeth.",
  ],
  "P:B": [
    "Âm /p/ thiếu độ bật hơi nên nghe giống /b/ (ví dụ 'paddle' nghe như 'battle'). Mím chặt hai môi rồi bật mạnh luồng hơi vô thanh (đặt tờ giấy trước miệng sẽ thấy giấy rung).",
    "Your /p/ lacked aspiration and sounded like /b/ (e.g., 'paddle' vs 'battle'). Press lips firmly and release a strong puff of voiceless air.",
  ],
  "B:P": [
    "Âm /b/ bật hơi hơi mạnh giống /p/. Hãy rung nhẹ dây thanh quản ngay khi mở môi.",
    "Your /b/ sounded too aspirated like /p/. Add vocal-cord voicing as the lips release.",
  ],
  "T:D": [
    "Âm /t/ cần bật hơi vô thanh rõ hơn để không lẫn với /d/.",
    "Aspirate /t/ cleanly without vocal-cord vibration so it stays distinct from /d/.",
  ],
  "K:G": [
    "Âm /k/ cần bật hơi rõ từ gốc lưỡi (vô thanh) để tránh nghe thành /ɡ/.",
    "Release /k/ with a clear voiceless burst from the back of the tongue so it does not sound like /ɡ/.",
  ],
  "L:R": [
    "Âm /l/ bị nhầm sang /r/. Đầu lưỡi phải chạm hẳn vào lợi sau răng cửa trên, để hơi thoát ra hai bên lưỡi.",
    "Your /l/ sounded close to /r/. Touch the alveolar ridge firmly with your tongue tip and let air flow around the sides.",
  ],
  "R:L": [
    "Âm /r/ cần cong nhẹ đầu lưỡi về phía sau mà KHÔNG chạm nóc miệng, đồng thời hơi chu môi.",
    "For /r/, curl or bunch the tongue back without touching the roof of the mouth and round the lips slightly.",
  ],
  "L:N": [
    "Âm /l/ nghe gần /n/. Hãy chặn luồng hơi lên mũi và để hơi thoát qua hai bên mép lưỡi.",
    "Your /l/ sounded nasal like /n/. Keep airflow oral along the sides of the tongue.",
  ],
  "SH:S": [
    "Âm /ʃ/ (như 'she', 'short') cần chu nhẹ môi và kéo lưỡi lùi về sau hơn so với /s/.",
    "For /ʃ/ (as in 'she'), round the lips slightly and pull the tongue further back than for /s/.",
  ],
  "S:SH": [
    "Âm /s/ cần dẹt môi (hơi mỉm cười) và đẩy hơi sắc qua khe hẹp sau răng cửa trên.",
    "Keep lips unrounded for /s/ and direct a sharp stream of air behind the upper teeth.",
  ],
  "CH:SH": [
    "Âm /tʃ/ cần chặn hơi nhanh bằng đầu lưỡi trước khi bật xát (như /t/ + /ʃ/), tránh kéo dài mềm như /ʃ/.",
    "Start /tʃ/ with a crisp tongue-tip stop before releasing into /ʃ/.",
  ],
  "CH:T": [
    "Âm /tʃ/ cần nối ngay luồng hơi xát chu môi /ʃ/ sau cú bật đầu lưỡi để không nghe như /t/.",
    "Follow the tongue-tip release with a crisp /ʃ/ fricative burst for /tʃ/ rather than stopping at /t/.",
  ],
  "JH:CH": [
    "Âm /dʒ/ (như 'job', 'change') là âm hữu thanh — hãy rung dây thanh quản ngay khi bật để tránh giống /tʃ/.",
    "Add vocal-cord vibration for /dʒ/ (as in 'job', 'change') so it does not sound like voiceless /tʃ/.",
  ],
  "JH:Z": [
    "Âm /dʒ/ cần chặn hơi nhanh bằng đầu lưỡi rồi mới bật hữu thanh, đồng thời hơi chu môi thay vì xát dẹt như /z/.",
    "Begin /dʒ/ with a brief tongue-tip stop and slightly rounded lips instead of sliding straight into /z/.",
  ],
  "JH:D": [
    "Âm /dʒ/ cần bật xát hữu thanh kéo dài nhẹ sau phần chặn /d/ (chu môi nhẹ như /ʒ/).",
    "Release /dʒ/ into a voiced palatal fricative (/ʒ/) with slightly rounded lips rather than a plain /d/.",
  ],
  "V:W": [
    "Âm /v/ cần răng cửa trên chạm nhẹ môi dưới và rung cổ họng, không chu tròn môi như /w/.",
    "Touch the upper teeth lightly to the lower lip with voicing for /v/, rather than rounding lips like /w/.",
  ],
  "V:F": [
    "Âm /v/ là âm hữu thanh — hãy rung dây thanh quản (đặt tay lên cổ sẽ thấy rung) để phân biệt với /f/.",
    "Add vocal-cord vibration for /v/ to distinguish it clearly from voiceless /f/.",
  ],
  "Z:S": [
    "Âm /z/ cần rung cổ họng liên tục trong khi xì hơi để không lẫn với /s/.",
    "Keep vocal cords vibrating throughout /z/ so it stays distinct from /s/.",
  ],
  "IH:IY": [
    "Nguyên âm ngắn /ɪ/ (như 'ship', 'quit') bị kéo dài thành /iː/ ('sheep'). Thả lỏng môi và phát âm ngắn, gọn hơn.",
    "Short lax /ɪ/ (as in 'ship') sounded too tense/long like /iː/ ('sheep'). Relax your lips and keep it brief.",
  ],
  "IY:IH": [
    "Nguyên âm dài /iː/ (như 'sheep') hơi ngắn giống /ɪ/. Kéo khóe miệng sang hai bên và giữ âm lâu hơn một nhịp.",
    "Tense /iː/ sounded short like /ɪ/. Spread your lips slightly and hold the vowel a bit longer.",
  ],
  "AE:EH": [
    "Âm /æ/ (như 'bad', 'cat') cần hạ hàm dưới mở rộng miệng hơn so với /ɛ/ ('bed').",
    "Drop your jaw lower and open the mouth wider for /æ/ ('bad') than for /ɛ/ ('bed').",
  ],
  "EH:AE": [
    "Âm /ɛ/ (như 'bed') mở hàm hơi rộng giống /æ/ ('bad'). Giữ khẩu hình trung bình và gọn hơn.",
    "Keep your jaw slightly higher and less open for /ɛ/ ('bed') so it stays distinct from /æ/ ('bad').",
  ],
  "UH:UW": [
    "Âm /ʊ/ (như 'full', 'good') là nguyên âm ngắn, thả lỏng môi thay vì chu tròn chặt như /uː/ ('fool').",
    "Relax lip rounding and keep /ʊ/ ('good') shorter than tense /uː/ ('fool').",
  ],
  "AY:IH": [
    "Nguyên âm đôi /aɪ/ (như 'quite', 'time') cần trượt rõ từ /a/ lên /ɪ/, tránh cắt ngắn thành /ɪ/.",
    "Glide smoothly from open /a/ up to /ɪ/ for diphthong /aɪ/ (as in 'quite', 'time').",
  ],
};

export function generateLocalPhonemeTip(wordText: string, phone: PhonemeResult): CoachingTip {
  const target = phone.base_phone;
  const targetIpa = phone.ipa || ARPABET_TO_IPA[target] || target.toLowerCase();

  // 1. Deletion / dropped final consonant (highest-impact error for Vietnamese L2 learners)
  if (phone.is_deleted || phone.competing_phone === "<del>") {
    if ((phone.position === "final" || phone.position === "medial") && target === "L") {
      return {
        word: wordText,
        error_type: "deletion",
        target_phone: target,
        target_ipa: targetIpa,
        heard_as: "<del>",
        heard_ipa: "∅ (bị nuốt)",
        message_vi:
          `Bạn bị nuốt âm cuối /l/ (dark L) trong từ '${wordText}' ` +
          "(dễ nghe nhầm kiểu 'world' → 'word'). Hãy giữ nguyên âm trước rồi nâng nhẹ đầu lưỡi chạm lợi trên ở cuối từ.",
        message_en:
          `Final dark /l/ in '${wordText}' was dropped (risking confusions like 'world' vs 'word'). ` +
          "Lift the tongue tip to the alveolar ridge to finish the word.",
      };
    }

    if (phone.position === "final" && FINAL_DROP_PRONE.has(target)) {
      const extraVi = VOICELESS_STOPS.has(target)
        ? "bật nhẹ luồng hơi"
        : FINAL_FRICATIVES.has(target)
          ? "xì nhẹ rõ ràng ở cuối từ"
          : "chạm rõ vị trí phát âm trước khi ngắt tiếng";
      return {
        word: wordText,
        error_type: "deletion",
        target_phone: target,
        target_ipa: targetIpa,
        heard_as: "<del>",
        heard_ipa: "∅ (bị nuốt)",
        message_vi:
          `Âm cuối /${targetIpa}/ trong từ '${wordText}' bị nuốt mất. ` +
          `Hãy ${extraVi} để giữ rõ nghĩa (và đuôi -s/-ed nếu có).`,
        message_en:
          `Final consonant /${targetIpa}/ in '${wordText}' was dropped. ` +
          "Articulate the ending release clearly so listeners do not confuse the word.",
      };
    }

    return {
      word: wordText,
      error_type: "deletion",
      target_phone: target,
      target_ipa: targetIpa,
      heard_as: "<del>",
      heard_ipa: "∅ (bị nuốt)",
      message_vi:
        `Âm /${targetIpa}/ trong từ '${wordText}' bị đọc lướt hoặc nuốt mất. ` +
        "Hãy đọc chậm lại một nhịp để phát đủ âm này.",
      message_en:
        `Phoneme /${targetIpa}/ in '${wordText}' appeared omitted. ` +
        "Slow down slightly to articulate it fully.",
    };
  }

  // 2. Known high-frequency confusion pair
  const comp = phone.competing_phone;
  const compIpa = ARPABET_TO_IPA[comp] ?? comp.toLowerCase();
  const pairKey = `${target}:${comp}`;
  const known = CONFUSION_TIPS[pairKey];
  if (known) {
    return {
      word: wordText,
      error_type: "substitution",
      target_phone: target,
      target_ipa: targetIpa,
      heard_as: comp,
      heard_ipa: compIpa,
      message_vi: `[${wordText}] ${known[0]}`,
      message_en: `[${wordText}] ${known[1]}`,
    };
  }

  // 3. Generic clear fallback for other low-scoring substitutions
  let vi: string;
  let en: string;
  if (VOWELS.has(target)) {
    vi =
      `Nguyên âm /${targetIpa}/ trong '${wordText}' nghe hơi lệch về /${compIpa}/. ` +
      "Chú ý độ mở miệng và độ dài âm để giữ rõ sắc thái nguyên âm.";
    en =
      `Vowel /${targetIpa}/ in '${wordText}' drifted toward /${compIpa}/. ` +
      "Adjust jaw openness and vowel duration.";
  } else if (VOICELESS_STOPS.has(target) || VOICED_STOPS.has(target)) {
    vi =
      `Phụ âm bật /${targetIpa}/ trong '${wordText}' nghe gần /${compIpa}/. ` +
      "Kiểm soát độ bật hơi và độ rung cổ họng rõ ràng hơn.";
    en =
      `Plosive /${targetIpa}/ in '${wordText}' sounded close to /${compIpa}/. ` +
      "Check your voicing and aspiration burst.";
  } else {
    vi =
      `Âm /${targetIpa}/ trong '${wordText}' nghe gần giống /${compIpa}/. ` +
      "Bấm nghe mẫu và luyện riêng từ này ở tốc độ chậm.";
    en =
      `Sound /${targetIpa}/ in '${wordText}' sounded closer to /${compIpa}/. ` +
      "Replay the reference audio and isolate this sound slowly.";
  }

  return {
    word: wordText,
    error_type: "substitution",
    target_phone: target,
    target_ipa: targetIpa,
    heard_as: comp,
    heard_ipa: compIpa,
    message_vi: vi,
    message_en: en,
  };
}

export function generateLocalStressTip(word: string, ipa: string): CoachingTip {
  return {
    word,
    error_type: "stress",
    target_phone: "STRESS",
    target_ipa: ipa,
    heard_as: "FLAT/WRONG",
    heard_ipa: "trọng âm lệch",
    message_vi:
      `Trọng âm từ '${word}' (/${ipa}/) chưa rõ hoặc bị lệch âm tiết. ` +
      "Hãy đọc âm tiết có dấu ˈ cao giọng hơn, to hơn và kéo dài hơn nhẹ so với các âm tiết còn lại.",
    message_en:
      `Word stress on '${word}' (/${ipa}/) sounded misplaced or flat. ` +
      "Make the ˈ stressed syllable slightly louder, higher in pitch, and longer.",
  };
}
