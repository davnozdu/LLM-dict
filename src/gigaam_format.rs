//! Исправление ошибок в русском тексте GigaAM.
//!
//! Модель — дообученная `sage-fredt5-distilled-95m` (T5, 95M параметров),
//! экспортированная в ONNX INT8: `davnozdubv/sage-ru-dictation-onnx`. Она
//! переписывает фразу целиком, поэтому её ответ проходит через
//! [`crate::text_guard::merge`]: принимаются только знаки, регистр, окончания,
//! опечатки и названия латиницей. Без скачанной модели остаются заглавные буквы
//! в начале предложений.

use anyhow::{Context, Result};
use ort::{session::Session, value::TensorRef};
use std::path::Path;
use tokenizers::Tokenizer;

pub const ENCODER: &str = "encoder_model.int8.onnx";
pub const DECODER: &str = "decoder_model.int8.onnx";
pub const LEXICON: &str = "ru_lemmas.fst";

const DECODER_START: i64 = 0;
const EOS: i64 = 2;
/// Модель училась на кусках до 160 токенов: длинная диктовка режется по
/// предложениям, примерно по 30–60 слов.
const CHUNK_MIN_WORDS: usize = 30;
const CHUNK_MAX_WORDS: usize = 60;
const MAX_INPUT_TOKENS: usize = 400;
/// Насколько модель должна быть увереннее в правке, чем в исходном токене
/// (разница логитов). Масштаб выхода у каждого экспорта свой: у stage 5 логиты
/// уменьшены в √512 раз, и это порог 2,0 в обычных единицах: на 300 фразах со
/// стёртыми запятыми верных вставок 96% против 94% при пороге 1,0, а найденных —
/// 90% против 92%. При смене модели порог нужно подобрать заново — в чужом
/// масштабе он отключит все правки.
pub const MIN_EDIT_MARGIN: f32 = 0.088_388_35;

pub fn lexicon(dir: &Path) -> Result<crate::text_guard::Lexicon> {
    crate::text_guard::Lexicon::load(&dir.join(LEXICON)).context("словарь модели правки")
}

pub struct Formatter {
    tokenizer: Tokenizer,
    encoder: Session,
    decoder: Session,
    lexicon: crate::text_guard::Lexicon,
}

#[derive(Clone, Copy, Default)]
struct Prediction {
    case: Option<usize>,
    mark: Option<&'static str>,
}

impl Formatter {
    pub fn load(dir: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("токенизатор модели правки: {e}"))?;
        let session = |name: &str| -> Result<Session> {
            Ok(Session::builder()?
                .with_intra_threads(4)
                .map_err(|e| anyhow::anyhow!("настройка потоков модели правки: {e}"))?
                .commit_from_file(dir.join(name))?)
        };
        Ok(Self {
            tokenizer,
            encoder: session(ENCODER)?,
            decoder: session(DECODER)?,
            lexicon: lexicon(dir)?,
        })
    }

    pub fn format(&mut self, text: &str, margin: f32) -> Result<String> {
        if text.trim().is_empty() {
            return Ok(text.to_owned());
        }
        let mut out = Vec::new();
        for chunk in chunks(text) {
            let fixed = self.correct(&chunk, margin)?;
            out.push(crate::text_guard::merge(
                &chunk,
                &fixed,
                Some(&self.lexicon),
            ));
        }
        Ok(out.join(" "))
    }

    /// Подбирает запас правки по проверенным текстам, см. `crate::learning`.
    pub fn tune(&mut self, texts: &[(String, String)], current: f32) -> Result<f32> {
        let mut margins: Vec<f32> = [0.5, 1.0, 1.5, 2.0].map(|k| k * MIN_EDIT_MARGIN).to_vec();
        if !margins.contains(&current) {
            margins.push(current);
        }
        let mut scores = Vec::new();
        for margin in margins {
            let mut errors = 0;
            for (raw, truth) in texts {
                errors += crate::learning::mistakes(truth, &self.format(raw, margin)?);
            }
            scores.push((margin, errors));
        }
        log::info!("подбор запаса правки: {scores:?}");
        Ok(crate::learning::best_margin(current, &scores))
    }

    /// Декодирование T5 с исходным текстом в роли черновика. Ответ почти всегда
    /// повторяет вход, поэтому декодер за один запуск проверяет весь остаток
    /// фразы, а новый запуск нужен только после каждой правки. Токен черновика
    /// меняется, если модель предпочла другой с запасом больше `margin`.
    fn correct(&mut self, text: &str, margin: f32) -> Result<String> {
        let Some(input) = self.encode(text)? else {
            return Ok(text.to_owned());
        };
        let source = &input.ids;
        let limit = output_limit(source.len());
        let mut decoded = vec![DECODER_START];
        let mut at = 0;
        'decode: while decoded.len() <= limit {
            let start = decoded.len();
            let draft = &source[at..];
            // Последний токен черновика проверяется по предыдущей позиции.
            decoded.extend_from_slice(&draft[..draft.len().saturating_sub(1)]);
            let steps = decoded.len();
            let outputs = self.decoder.run(ort::inputs![
                "decoder_input_ids" => TensorRef::from_array_view(([1, steps], &decoded[..]))?,
                "encoder_hidden_states" => TensorRef::from_array_view((
                    [1, source.len(), input.width],
                    &input.hidden[..],
                ))?,
                "encoder_attention_mask" => TensorRef::from_array_view((
                    [1, source.len()],
                    &input.mask[..],
                ))?
            ])?;
            let (shape, logits) = outputs["logits"].try_extract_tensor::<f32>()?;
            let vocab = *shape.get(2).context("декодер вернул неожиданную форму")? as usize;
            decoded.truncate(start);
            for offset in 0..draft.len().max(1) {
                let row = start - 1 + offset;
                let scores = logits
                    .get(row * vocab..(row + 1) * vocab)
                    .context("декодер вернул неожиданный размер")?;
                let expected = draft.get(offset).copied();
                let best = max_score(scores);
                let kept = expected.filter(|&id| {
                    scores
                        .get(id as usize)
                        .is_some_and(|score| best - score <= margin)
                });
                let token = match kept {
                    Some(id) => id,
                    None => scores.iter().position(|v| *v == best).unwrap_or(0) as i64,
                };
                if token == EOS {
                    break 'decode;
                }
                decoded.push(token);
                if kept.is_none() {
                    at = resume_at(source, at + offset, token);
                    continue 'decode;
                }
            }
            at = source.len();
        }
        self.decode(&decoded[1..])
    }

    fn encode(&mut self, text: &str) -> Result<Option<Encoded>> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(|e| anyhow::anyhow!("токенизация модели правки: {e}"))?;
        let ids: Vec<i64> = encoding.get_ids().iter().map(|&id| i64::from(id)).collect();
        let len = ids.len();
        if len == 0 || len > MAX_INPUT_TOKENS {
            return Ok(None);
        }
        let mask = vec![1_i64; len];
        let outputs = self.encoder.run(ort::inputs![
            "input_ids" => TensorRef::from_array_view(([1, len], &ids[..]))?,
            "attention_mask" => TensorRef::from_array_view(([1, len], &mask[..]))?
        ])?;
        let (shape, hidden) = outputs["last_hidden_state"].try_extract_tensor::<f32>()?;
        let width = *shape.get(2).context("энкодер вернул неожиданную форму")? as usize;
        let hidden = hidden.to_vec();
        Ok(Some(Encoded {
            ids,
            mask,
            hidden,
            width,
        }))
    }

    fn decode(&self, ids: &[i64]) -> Result<String> {
        let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        let text = self
            .tokenizer
            .decode(&ids, true)
            .map_err(|e| anyhow::anyhow!("сборка текста модели правки: {e}"))?;
        Ok(text.trim().to_owned())
    }
}

/// Фраза после энкодера.
struct Encoded {
    ids: Vec<i64>,
    mask: Vec<i64>,
    hidden: Vec<f32>,
    width: usize,
}

fn output_limit(input_tokens: usize) -> usize {
    (2 * input_tokens + 16).min(256)
}

/// Наибольший логит. Считается полосами, чтобы компилятор векторизовал проход:
/// в словаре 50 тысяч токенов, и так проверяется каждая позиция черновика.
fn max_score(scores: &[f32]) -> f32 {
    let mut lanes = [f32::NEG_INFINITY; 16];
    let mut blocks = scores.chunks_exact(16);
    for block in &mut blocks {
        for (lane, &v) in lanes.iter_mut().zip(block) {
            *lane = if v > *lane { v } else { *lane };
        }
    }
    lanes
        .iter()
        .chain(blocks.remainder())
        .copied()
        .fold(f32::NEG_INFINITY, f32::max)
}

/// С какого места исходника продолжать черновик после правки `token`, выданной
/// вместо `source[at]`: сразу за ближайшим таким же токеном (слово выброшено или
/// вставлено), а если рядом его нет — за заменённым. Ошибка здесь не портит
/// ответ, а лишь добавляет запуск декодера.
fn resume_at(source: &[i64], at: usize, token: i64) -> usize {
    let from = at.saturating_sub(2);
    let to = (at + 7).min(source.len());
    (from..to)
        .filter(|&i| source[i] == token)
        .min_by_key(|&i| i.abs_diff(at))
        .map_or((at + 1).min(source.len()), |i| i + 1)
}

/// Режет текст на куски по концам предложений, не короче 30 и не длиннее 60 слов.
fn chunks(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    for word in text.split_whitespace() {
        current.push(word);
        let sentence_end = word
            .trim_end_matches(['"', '»', ')'])
            .ends_with(['.', '?', '!', '…']);
        if (sentence_end && current.len() >= CHUNK_MIN_WORDS) || current.len() >= CHUNK_MAX_WORDS {
            out.push(current.join(" "));
            current.clear();
        }
    }
    if !current.is_empty() {
        out.push(current.join(" "));
    }
    out
}

pub fn is_russian_letter(c: char) -> bool {
    matches!(c, 'а'..='я' | 'А'..='Я' | 'ё' | 'Ё')
}

fn split_mark(word: &str) -> (&str, &str) {
    let core = word.trim_end_matches(['.', ',', '?', '!', ';', ':', '…']);
    (core, &word[core.len()..])
}

fn ends_sentence(word: &str) -> bool {
    let word = word.trim_end_matches(['"', '»', '”', '\'', ')', ']', '}']);
    let (core, mark) = split_mark(word);
    word.ends_with(['.', '?', '!', '…']) && !is_abbreviation(core, mark)
}

fn is_abbreviation(core: &str, mark: &str) -> bool {
    mark == "."
        && (matches!(
            core.to_lowercase().as_str(),
            "г" | "ул" | "им" | "стр" | "руб" | "коп"
        ) || core.contains('.')
            && core
                .split('.')
                .all(|part| part.chars().count() == 1 && part.chars().all(is_russian_letter)))
}

pub fn capitalize_sentences(text: &str) -> String {
    render(text, &[])
}

fn render(text: &str, predictions: &[Prediction]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut remaining = text;
    let mut sentence_start = true;
    let mut after_comma = false;
    let mut joined_sentence = false;
    for (index, word) in text.split_whitespace().enumerate() {
        let offset = remaining.find(word).expect("слово из исходного текста");
        out.push_str(&remaining[..offset]);
        remaining = &remaining[offset + word.len()..];

        let (core, old_mark) = split_mark(word);
        let letters = core.trim_start_matches(['«', '“', '"', '(', '[']);
        let russian = !letters.is_empty() && letters.chars().all(is_russian_letter);
        let prediction = predictions.get(index).copied().unwrap_or_default();
        let mut mark = old_mark;
        let multi_letter = letters.chars().count() > 1;
        if russian
            && multi_letter
            && matches!(old_mark, "" | "," | ".")
            && !is_abbreviation(letters, old_mark)
        {
            if let Some(new) = prediction
                .mark
                .filter(|&new| new != "-" && (!new.is_empty() || old_mark == ","))
            {
                mark = new;
            }
        }

        let mut chars = letters.chars();
        let first = chars.next();
        if let Some(first) = first.filter(|_| russian && chars.clone().all(char::is_lowercase)) {
            out.push_str(&core[..core.len() - letters.len()]);
            if sentence_start || (multi_letter && !after_comma && prediction.case == Some(0)) {
                out.extend(first.to_uppercase());
            } else if (multi_letter && prediction.case == Some(1))
                || (joined_sentence && matches!(letters, "А" | "И"))
            {
                out.extend(first.to_lowercase());
            } else {
                out.push(first);
            }
            out.push_str(chars.as_str());
        } else {
            out.push_str(core);
        }
        out.push_str(mark);
        if core.chars().any(char::is_alphanumeric) || ends_sentence(mark) {
            sentence_start = ends_sentence(if mark == old_mark { word } else { mark });
        }
        after_comma = mark == ",";
        joined_sentence = old_mark == "." && mark == ",";
    }
    out.push_str(remaining);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Прежнее декодирование по одному токену — эталон для сравнения.
    fn greedy(f: &mut Formatter, text: &str) -> String {
        let input = f.encode(text).unwrap().unwrap();
        let len = input.ids.len();
        let mut decoded = vec![DECODER_START];
        for _ in 0..output_limit(len) {
            let steps = decoded.len();
            let outputs = f
                .decoder
                .run(ort::inputs![
                    "decoder_input_ids" => TensorRef::from_array_view(([1, steps], &decoded[..])).unwrap(),
                    "encoder_hidden_states" => TensorRef::from_array_view(([1, len, input.width], &input.hidden[..])).unwrap(),
                    "encoder_attention_mask" => TensorRef::from_array_view(([1, len], &input.mask[..])).unwrap()
                ])
                .unwrap();
            let (_, logits) = outputs["logits"].try_extract_tensor::<f32>().unwrap();
            let last = &logits[logits.len() / steps * (steps - 1)..];
            let best = max_score(last);
            let next = last.iter().position(|v| *v == best).unwrap() as i64;
            if next == EOS {
                break;
            }
            decoded.push(next);
        }
        f.decode(&decoded[1..]).unwrap()
    }

    #[test]
    fn draft_resumes_after_replaced_dropped_and_inserted_tokens() {
        let source = [10, 11, 12, 13, EOS];
        assert_eq!(resume_at(&source, 1, 99), 2); // замена
        assert_eq!(resume_at(&source, 1, 12), 3); // 11 выброшен
        assert_eq!(resume_at(&source, 2, 11), 2); // 11 повторён
        assert_eq!(resume_at(&source, 5, 99), 5); // черновик кончился
    }

    #[test]
    fn max_score_covers_blocks_and_tail() {
        let mut v = vec![-3.0_f32; 37];
        assert_eq!(max_score(&v), -3.0);
        v[36] = 2.0;
        assert_eq!(max_score(&v), 2.0);
        v[17] = 5.0;
        assert_eq!(max_score(&v), 5.0);
    }

    /// CORRECTOR_BENCH — JSONL с полем `source` и необязательным `target`;
    /// CORRECTOR_SHARD=«номер/всего» делит его между процессами.
    #[test]
    #[ignore = "замер: нужны CORRECTOR_DIR и CORRECTOR_BENCH"]
    fn draft_decoding_benchmark() {
        let dir = std::env::var_os("CORRECTOR_DIR").unwrap();
        let rows = std::fs::read_to_string(std::env::var_os("CORRECTOR_BENCH").unwrap()).unwrap();
        let shard = std::env::var("CORRECTOR_SHARD").unwrap_or("0/1".into());
        let (shard, total) = shard.split_once('/').unwrap();
        let (shard, total): (usize, usize) = (shard.parse().unwrap(), total.parse().unwrap());
        let mut f = Formatter::load(Path::new(&dir)).unwrap();
        greedy(&mut f, "Прогрев модели перед замером.");
        let mut times = [Vec::new(), Vec::new(), Vec::new()];
        let mut right = [0; 3];
        let (mut same, mut n, mut clean) = (0, 0, 0);
        let mut harmed = [0; 3];
        for row in rows.lines().skip(shard).step_by(total) {
            let row: serde_json::Value = serde_json::from_str(row).unwrap();
            let raw = row["source"].as_str().unwrap();
            if raw.split_whitespace().count() > CHUNK_MIN_WORDS {
                continue;
            }
            let mut out = Vec::new();
            for (mode, times) in times.iter_mut().enumerate() {
                let started = std::time::Instant::now();
                let fixed = match mode {
                    0 => greedy(&mut f, raw),
                    1 => f.correct(raw, 0.0).unwrap(),
                    _ => f.correct(raw, MIN_EDIT_MARGIN).unwrap(),
                };
                out.push(crate::text_guard::merge(raw, &fixed, Some(&f.lexicon)));
                times.push(started.elapsed().as_secs_f64() * 1e3);
            }
            n += 1;
            same += usize::from(out[0] == out[1]);
            if let Some(target) = row["target"].as_str() {
                clean += usize::from(raw == target);
                for mode in 0..3 {
                    right[mode] += usize::from(out[mode] == target);
                    harmed[mode] += usize::from(raw == target && out[mode] != target);
                }
            }
        }
        println!("фраз {n}, совпало с эталоном {same}, без ошибок {clean}");
        for (mode, name) in ["по токену", "черновик", "черновик+порог"]
            .iter()
            .enumerate()
        {
            let t = &mut times[mode];
            t.sort_by(f64::total_cmp);
            println!(
                "{name}: медиана {:.0} мс, p90 {:.0}, макс {:.0}; верно {}, испорчено {}",
                t[n / 2],
                t[n * 9 / 10],
                t[n - 1],
                right[mode],
                harmed[mode]
            );
        }
    }

    #[test]
    fn preserves_numbers_spacing_and_embedded_product_names() {
        let input = "привет!  записал в GitHub в 15:30 на 2 350,75₽. готово";
        assert_eq!(
            capitalize_sentences(input),
            "Привет!  Записал в GitHub в 15:30 на 2 350,75₽. Готово"
        );
        assert_eq!(
            capitalize_sentences("адрес в г. Брно и т.д. сохранён. проверь"),
            "Адрес в г. Брно и т.д. сохранён. Проверь"
        );
        let predicted = Prediction {
            mark: Some(","),
            case: Some(0),
        };
        assert_eq!(
            render("проверил GitHub в 15:30, ок?", &[predicted; 5]),
            "Проверил, GitHub в 15:30, ок?"
        );
    }

    #[test]
    fn updates_existing_marks_and_case_without_changing_words() {
        let predictions = [
            Prediction {
                mark: Some(","),
                case: Some(1),
            },
            Prediction {
                mark: Some("."),
                case: Some(1),
            },
            Prediction {
                mark: Some(","),
                case: Some(1),
            },
            Prediction {
                mark: Some(""),
                case: Some(1),
            },
        ];
        assert_eq!(
            render("слушай подожди готово МОСКВА?", &predictions),
            "Слушай, подожди. Готово, МОСКВА?"
        );
        assert_eq!(
            render("Проверь. А потом запиши.", &predictions[..1]),
            "Проверь, а потом запиши."
        );
    }

    #[test]
    #[ignore = "нужна скачанная модель правки (CORRECTOR_DIR) и эталон из speechcorrector (CORRECTOR_EXPECTED)"]
    fn matches_python_reference() {
        // CORRECTOR_EXPECTED — autotrain/results/<модель>.history.json: исходник и
        // результат Python-версии с той же защитой.
        let dir = std::env::var_os("CORRECTOR_DIR").unwrap();
        let expected =
            std::fs::read_to_string(std::env::var_os("CORRECTOR_EXPECTED").unwrap()).unwrap();
        let rows: Vec<serde_json::Value> = serde_json::from_str(&expected).unwrap();
        let mut formatter = Formatter::load(Path::new(&dir)).unwrap();
        let mut mismatches = 0;
        for row in &rows {
            let raw = row["raw"].as_str().unwrap();
            if raw.split_whitespace().count() > CHUNK_MIN_WORDS {
                continue; // Python-замер не режет текст на куски
            }
            // Python-замер шёл без порога уверенности.
            let fixed = formatter.correct(raw, 0.0).unwrap();
            let got = crate::text_guard::merge(raw, &fixed, Some(&formatter.lexicon));
            if got != row["guarded"].as_str().unwrap() {
                mismatches += 1;
                eprintln!("IN : {raw}\nRS : {got}\nPY : {}\n", row["guarded"]);
            }
        }
        assert_eq!(mismatches, 0);
    }

    /// Что новая правка меняет в уже сделанных диктовках: печатает расхождения
    /// с тем, что вставила прежняя версия.
    #[test]
    #[ignore = "просмотр: нужны CORRECTOR_DIR и CORRECTOR_HISTORY (history.jsonl)"]
    fn compares_with_past_dictations() {
        let mut f = Formatter::load(Path::new(&std::env::var("CORRECTOR_DIR").unwrap())).unwrap();
        let rows = std::fs::read_to_string(std::env::var("CORRECTOR_HISTORY").unwrap()).unwrap();
        let (mut n, mut edited) = (0, 0);
        for row in rows.lines() {
            let row: crate::history::Entry = serde_json::from_str(row).unwrap();
            if row.raw_text.is_empty() {
                continue;
            }
            let out = f.format(&row.raw_text, MIN_EDIT_MARGIN).unwrap();
            let out = crate::typography::normalize(&out);
            n += 1;
            edited += usize::from(out != row.raw_text);
            if out != row.final_text {
                println!("было  {}\nстало {out}\n", row.final_text);
            }
        }
        println!("диктовок {n}, правлено {edited}");
    }
}
