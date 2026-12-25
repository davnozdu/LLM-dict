//! Замер качества на записях самого пользователя: `llm-dict --quality [папка]`.
//!
//! Показывает, что даёт каждая ступень обработки по отдельности. Без этого
//! спор «помогает ли шумоподавление» решался бы на слух.

use crate::config::Config;
use crate::stt::{self, LocalEngines};
use anyhow::{Context, Result};
use std::path::Path;

/// Слова в нижнем регистре без знаков препинания: иначе разница между
/// движками тонет в запятых.
pub fn normalize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .replace('ё', "е")
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .map(str::to_string)
        .collect()
}

/// Правки, вставки и удаления слов; возвращает (ошибок, слов в эталоне).
pub fn wer(reference: &[String], hypothesis: &[String]) -> (usize, usize) {
    let mut prev: Vec<usize> = (0..=hypothesis.len()).collect();
    let mut cur = vec![0usize; hypothesis.len() + 1];
    for i in 1..=reference.len() {
        cur[0] = i;
        for j in 1..=hypothesis.len() {
            let cost = usize::from(reference[i - 1] != hypothesis[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    (prev[hypothesis.len()], reference.len())
}

#[derive(Default)]
struct Score {
    errors: usize,
    words: usize,
    exact: usize,
    rejected: usize,
}

impl Score {
    fn add(&mut self, reference: &str, text: &str) {
        let (errors, words) = wer(&normalize(reference), &normalize(text));
        self.errors += errors;
        self.words += words;
        self.exact += usize::from(reference.trim() == text.trim());
    }
}

/// Прогоняет подтверждённые записи через ступени обработки и печатает таблицу.
pub fn run(cfg: &Config, dir: &Path) -> Result<()> {
    let cases = crate::samples::confirmed(dir);
    anyhow::ensure!(
        !cases.is_empty(),
        "в {} нет записей с верным текстом: включите сохранение записей и исправьте \
         или подтвердите диктовки в истории",
        dir.display()
    );
    let (engine, _) = stt::selected(&cfg.stt);
    anyhow::ensure!(
        engine.is_local(),
        "замер работает с локальным движком, а выбран облачный"
    );
    let mut plain = cfg.clone();
    plain.stt.dictionary.clear();
    let profile = cfg
        .stt
        .voice_profile
        .clone()
        .filter(|p| p.len() == crate::voice::PROFILE_LEN);

    let mut local = LocalEngines::default();
    let mut denoiser = crate::denoise::Denoiser::load()?;
    let names = [
        "распознавание",
        "+ шумоподавление",
        "+ фильтр голоса",
        "+ словарь в распознавании",
        "+ правка",
        "всё вместе",
    ];
    let mut scores: Vec<Score> = names.iter().map(|_| Score::default()).collect();
    for (id, path, reference) in &cases {
        let samples = crate::audio::read_wav(&path.to_string_lossy())
            .with_context(|| format!("не прочитать {}", path.display()))?;
        let hear = |local: &mut LocalEngines, cfg: &Config, audio: &[f32]| {
            stt::transcribe(local, cfg, "", engine, audio)
        };
        let clean = crate::denoise::soften(&samples, denoiser.enhance(&samples)?);
        denoiser.reset()?;

        let base = hear(&mut local, &plain, &samples)?;
        let fixed = local.format_dictation(&cfg.stt, engine, &base);
        scores[0].add(reference, &base);
        scores[1].add(reference, &hear(&mut local, &plain, &clean)?);
        scores[4].add(reference, &fixed);
        if let Some(profile) = &profile {
            match local.filter_voice(&samples, profile, cfg.stt.speaker_threshold) {
                crate::voice::Verdict::Keep(own) => {
                    scores[2].add(reference, &hear(&mut local, &plain, &own)?);
                }
                crate::voice::Verdict::Foreign => scores[2].rejected += 1,
            }
        }
        scores[3].add(reference, &hear(&mut local, cfg, &samples)?);

        let audio = if cfg.stt.noise_suppression {
            &clean
        } else {
            &samples
        };
        let text = hear(&mut local, cfg, audio)?;
        let text = local.polish(&cfg.stt, engine, &text);
        let text = crate::typography::normalize(&text);
        scores[5].add(reference, &text);
        if reference.trim() != text.trim() {
            println!("{id}\n  верно: {}\n  итог:  {text}", reference.trim());
        }
    }
    println!("\nзаписей {}", cases.len());
    for (name, s) in names.iter().zip(&scores) {
        if s.words == 0 {
            println!("{name:28} не проверялось");
            continue;
        }
        let rejected = match s.rejected {
            0 => String::new(),
            n => format!(", отклонено записей {n}"),
        };
        println!(
            "{name:28} ошибок в словах {:.1}% ({} из {}), дословно верно {}{rejected}",
            100.0 * s.errors as f32 / s.words as f32,
            s.errors,
            s.words,
            s.exact
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_word_errors_without_punctuation() {
        let score = |a: &str, b: &str| wer(&normalize(a), &normalize(b));
        assert_eq!(score("Ещё раз, привет!", "еще раз привет"), (0, 3));
        assert_eq!(score("один два три", "один три четыре"), (2, 3));
        assert_eq!(score("", "лишнее"), (1, 0));
    }
}
