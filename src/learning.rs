//! Самообучение на исправлениях пользователя.
//!
//! Учиться можно только на том, что человек исправил или подтвердил. Просто
//! накопленный текст — это собственный вывод программы: обучение на нём
//! закрепило бы её же ошибки. На 400 диктовках и 1100 записях буфера обмена
//! угадывание замен по созвучию дало три пары, и все ложные («модель» → «Mode»).

use crate::dictionary::{contains, suggest};
use crate::history::Entry;
use std::collections::HashMap;

/// Столько раз замена должна повториться, чтобы попасть в словарь сама.
const REPEATS: usize = 2;
/// С меньшим числом проверенных текстов порог правки подбирать рано.
pub const MIN_TEXTS: usize = 30;

/// Замены, которые пора запомнить.
///
/// `known` — обычное ли это русское слово. Такие сами не запоминаются: «модели»
/// вместо «модель» верно в одной фразе и ломает десять других.
pub fn replacements(entries: &[Entry], known: impl Fn(&str) -> bool) -> Vec<(String, String)> {
    let mut seen: HashMap<(String, String), usize> = HashMap::new();
    for entry in entries {
        if let Some(truth) = entry.truth() {
            let mut pairs = suggest(&entry.final_text, truth);
            pairs.sort();
            pairs.dedup();
            for pair in pairs {
                *seen.entry(pair).or_default() += 1;
            }
        }
    }
    let mut out: Vec<(String, String)> = seen
        .into_iter()
        .filter(|((heard, _), count)| {
            let said = entries
                .iter()
                .filter(|e| contains(&e.final_text, heard))
                .count();
            // Там, где слово чаще оставляли как есть, замена была случайной.
            *count >= REPEATS && count * 2 > said && !heard.split_whitespace().all(&known)
        })
        .map(|(pair, _)| pair)
        .collect();
    out.sort();
    out
}

/// Проверенные тексты: что услышано и как верно.
pub fn texts(entries: &[Entry]) -> Vec<(String, String)> {
    entries
        .iter()
        .filter(|e| !e.raw_text.trim().is_empty())
        .filter_map(|e| Some((e.raw_text.clone(), e.truth()?.to_owned())))
        .collect()
}

/// Ошибки по словам вместе со знаками и регистром: ради них порог и подбирают.
pub fn mistakes(truth: &str, text: &str) -> usize {
    let words = |t: &str| t.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
    crate::quality::wer(&words(truth), &words(text)).0
}

/// Выбирает порог по числу ошибок. Нынешний меняется только при заметном
/// выигрыше, иначе он прыгал бы от каждой новой записи.
pub fn best_margin(current: f32, scores: &[(f32, usize)]) -> f32 {
    let Some(&(_, now)) = scores.iter().find(|(m, _)| *m == current) else {
        return current;
    };
    scores
        .iter()
        .min_by_key(|(_, errors)| *errors)
        .filter(|(_, errors)| errors + 3 <= now && errors * 20 <= now * 19)
        .map_or(current, |(margin, _)| *margin)
}

/// Что пользователь сделал со вставленным текстом, судя по содержимому поля.
///
/// Вокруг вставленного может быть любой другой текст, поэтому берётся лишь
/// участок между первым и последним уцелевшим словом. `None` — текст не тронут,
/// удалён или переписан так, что это уже не исправление.
pub fn edited(inserted: &str, field: &str) -> Option<String> {
    use crate::text_guard::{opcodes, Op};
    /// В длинном документе сравнение слишком дорого.
    const MAX_FIELD: usize = 20_000;
    if field.len() > MAX_FIELD {
        return None;
    }
    let a: Vec<&str> = inserted.split_whitespace().collect();
    let b: Vec<&str> = field.split_whitespace().collect();
    let owned = |w: &[&str]| w.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    let same: Vec<_> = opcodes(&owned(&a), &owned(&b))
        .into_iter()
        .filter_map(|op| match op {
            Op::Equal(a1, a2, b1, b2) => Some((a1, a2, b1, b2)),
            _ => None,
        })
        .collect();
    let (first, last) = (same.first()?, same.last()?);
    let kept: usize = same.iter().map(|s| s.1 - s.0).sum();
    let mut out = a[..first.0].to_vec();
    out.extend(&b[first.2..last.3]);
    out.extend(&a[last.1..]);
    let changed = out.len().max(a.len()) - kept;
    // Не больше трети слов: дальше это новая мысль, а не исправление.
    (a.len() >= 3 && changed > 0 && changed * 3 <= a.len().max(3)).then(|| out.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(text: &str, truth: Option<&str>) -> Entry {
        let json = serde_json::json!({
            "at": chrono::Local::now(), "duration_secs": 1.0, "raw_text": text,
            "final_text": text, "mode": "", "stt_model": "", "llm_model": null,
            "latency_ms": 0, "clipboard_before": null, "error": null, "corrected": truth,
        });
        serde_json::from_value(json).unwrap()
    }

    #[test]
    fn learns_repeated_fix_of_unknown_word_only() {
        let known = |w: &str| w == "модель";
        let fix = entry("сделай комит", Some("сделай коммит"));
        assert!(replacements(std::slice::from_ref(&fix), known).is_empty());
        let mut history = vec![fix.clone(), fix];
        assert_eq!(
            replacements(&history, known),
            [("комит".to_owned(), "коммит".to_owned())]
        );
        // обычное слово само не заменяется
        let word = entry("открой модель", Some("открой модели"));
        assert!(replacements(&[word.clone(), word], known).is_empty());
        // чаще оставляли как есть
        history.extend([entry("комит", None), entry("комит", Some("комит"))]);
        assert!(replacements(&history, known).is_empty());
    }

    #[test]
    fn plain_history_teaches_nothing() {
        let history = vec![entry("сделай комит", None); 50];
        assert!(replacements(&history, |_| false).is_empty());
        assert!(texts(&history).is_empty());
    }

    #[test]
    fn margin_moves_only_for_clear_gain() {
        assert_eq!(best_margin(2.0, &[(1.0, 38), (2.0, 40), (3.0, 45)]), 2.0);
        assert_eq!(best_margin(2.0, &[(1.0, 30), (2.0, 40), (3.0, 45)]), 1.0);
        assert_eq!(best_margin(5.0, &[(1.0, 0)]), 5.0);
        assert_eq!(mistakes("Да, верно.", "Да верно."), 1);
    }

    #[test]
    fn finds_edit_inside_surrounding_text() {
        let said = "Сделай комит и отправь на сервер.";
        assert_eq!(
            edited(said, "Привет! Сделай коммит и отправь на сервер. Спасибо"),
            Some("Сделай коммит и отправь на сервер.".into())
        );
        assert_eq!(
            edited(said, "Привет! Сделай комит и отправь на сервер."),
            None
        );
        assert_eq!(edited(said, ""), None);
        assert_eq!(
            edited(said, "Сделай совсем другое, а потом позвони мне"),
            None
        );
        assert_eq!(edited("да", "нет"), None);
    }
}
