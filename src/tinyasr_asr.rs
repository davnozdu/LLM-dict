//! Локальное распознавание tinyasr: маленькие многоязычные модели Zipformer2
//! со своим движком, без ONNX Runtime.
//!
//! Движок приходит одной зависимостью из GitHub (`Cargo.toml`): свой формат
//! весов (int4) и свой счёт, поэтому ни onnxruntime, ни чужого препроцессора
//! ему не нужно. Внутри библиотеки уже есть Silero VAD, поиск конца реплики и
//! расстановка знаков препинания — текст получается готовым к вставке, как у
//! GigaAM v4.
//!
//! Модель одна и многоязычная: `en-ru-uk` знает английский, русский и
//! украинский. Язык можно задать явно, тогда декодирование идёт только по
//! нему и стоит один проход; при выборе «Автоопределение» библиотека прогоняет
//! каждую реплику во всех трёх и оставляет ту, в которой увереннее, — это
//! дороже примерно втрое.
//!
//! Лицензия библиотеки и её весов — GPL-3.0-or-later. Наш код остаётся MIT,
//! но собранное приложение с этой зависимостью распространяется под GPLv3.

use anyhow::{bail, Context, Result};
use std::io::Read;
use std::path::Path;

/// Файлы модели в папке, куда её скачал `models::download`. Веса лежат на
/// GitHub пожатыми, поэтому распаковываются при загрузке: на диске экономится
/// около пяти мегабайт, а в памяти модель всё равно держится распакованной.
pub const MODEL_FILE: &str = "en-ru-uk.tzf.gz";
pub const VAD_FILE: &str = "silero_vad.onnx.gz";

/// Языки модели `en-ru-uk` — ровно те коды, которые понимает библиотека.
pub const LANGS: [&str; 3] = ["en", "ru", "uk"];

/// Жадный проход вместо луча.
///
/// Замер на тех же 12 диктовках (147 слов): beam 4 — 4 ошибки, beam 1 — 5,
/// разница в одном слове на файле с жаргоном, то есть шум. Стоит же луч
/// полуторакратного времени: 0.24 с против 0.16 с на 11.6 секундах речи.
/// Библиотечное «beam 4 по умолчанию» рассчитано на длинные записи, а не на
/// фразу диктовки.
const BEAM: usize = 1;

/// Больше восьми потоков диктовке не нужно, а на ноутбуке лишние потоки
/// отбирают ядра у записи звука и интерфейса. Проверено на M2 Pro (6P+4E):
/// восемь потоков — x74, все десять — x56 на той же записи, узкие ядра
/// отстают и держат остальных на барьере.
const MAX_THREADS: usize = 8;

/// Речь короче двух десятых секунды — это щелчок клавиши, а не слова.
const MIN_SAMPLES: usize = 3_200;

pub struct TinyAsr {
    models: tinyasr::Models,
}

impl TinyAsr {
    /// Загружает модель и VAD из папки, куда их скачал каталог.
    pub fn load(dir: &Path) -> Result<Self> {
        let asr = gunzip(&dir.join(MODEL_FILE))
            .with_context(|| format!("не распаковать {}", dir.join(MODEL_FILE).display()))?;
        let vad = gunzip(&dir.join(VAD_FILE))
            .with_context(|| format!("не распаковать {}", dir.join(VAD_FILE).display()))?;
        let mut models = tinyasr::Models::load(tinyasr::Files {
            asr: &asr,
            vad: &vad,
        })
        .map_err(|e| anyhow::anyhow!("модель tinyasr не разобралась: {e}"))?;
        models.set_threads(threads());
        Ok(Self { models })
    }

    /// Распознаёт запись целиком. `language` — код языка из настроек: для
    /// тех, которых модель не знает, лучше перебрать все её языки, чем
    /// навязывать русский и получить текст на чужом языке.
    pub fn transcribe(&self, samples: &[f32], language: &str) -> Result<String> {
        if samples.len() < MIN_SAMPLES {
            return Ok(String::new());
        }
        let langs = langs_for(language);
        let transcription = tinyasr::Transcription::new(&self.models, samples, &langs, BEAM);
        // Библиотека отдаёт слова по частям, по мере декодирования. Знаки
        // препинания и заглавные уже расставлены ею: `join` говорит лишь о
        // том, что слово пишется слитно с предыдущим.
        let mut text = String::new();
        for piece in transcription {
            for word in piece {
                if !text.is_empty() && !word.join {
                    text.push(' ');
                }
                text.push_str(&word.text);
            }
        }
        Ok(text.trim().to_string())
    }
}

/// Языки для прохода: один выбранный или все, если выбор не из этой модели.
fn langs_for(language: &str) -> Vec<&'static str> {
    LANGS
        .iter()
        .find(|code| **code == language)
        .map(|code| vec![*code])
        .unwrap_or_else(|| LANGS.to_vec())
}

fn threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(MAX_THREADS)
}

/// Распаковывает лежащий на диске gzip. Пять мегабайт на диске против
/// распакованных тридцати восьми — но в памяти модель всё равно нужна целиком.
fn gunzip(path: &Path) -> Result<Vec<u8>> {
    let mut packed = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut packed)?;
    // Уже распакованный файл (его мог положить прежний каталог) отдаём как есть:
    // заголовок gzip — первые два байта 1f 8b.
    if packed.len() < 2 || packed[0] != 0x1f || packed[1] != 0x8b {
        if packed.is_empty() {
            bail!("файл модели пуст");
        }
        return Ok(packed);
    }
    let mut out = Vec::new();
    flate2::read::GzDecoder::new(&packed[..]).read_to_end(&mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Язык вне модели не должен превращаться в «распознавай по-русски»:
    /// так чешская диктовка вернулась бы русскими словами.
    #[test]
    fn чужой_язык_становится_перебором_всех() {
        assert_eq!(langs_for("ru"), vec!["ru"]);
        assert_eq!(langs_for("uk"), vec!["uk"]);
        assert_eq!(langs_for("cs"), vec!["en", "ru", "uk"]);
        assert_eq!(langs_for("auto"), vec!["en", "ru", "uk"]);
    }

    /// Уже распакованный файл каталог мог положить рядом сам; повторное
    /// разжатие не должно портить байты.
    #[test]
    fn распакованный_файл_отдаётся_как_есть() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("plain.onnx");
        std::fs::write(&path, b"not a gzip stream").unwrap();
        assert_eq!(gunzip(&path).unwrap(), b"not a gzip stream");
    }

    /// А пожатый — разжимается: на диске веса лежат gzip.
    #[test]
    fn пожатый_файл_разжимается() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.tzf.gz");
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        encoder.write_all(b"weights").unwrap();
        std::fs::write(&path, encoder.finish().unwrap()).unwrap();
        assert_eq!(gunzip(&path).unwrap(), b"weights");
    }
}
