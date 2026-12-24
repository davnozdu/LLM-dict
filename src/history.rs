//! История диктовок. Хранится построчным JSON рядом с конфигом —
//! файл читается глазами и правится руками, без БД.

use anyhow::Result;
use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};
use std::io::{BufReader, Write};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub at: DateTime<Local>,
    pub duration_secs: f32,
    /// Что вернуло распознавание, до пост-обработки.
    pub raw_text: String,
    /// Что реально вставилось. Совпадает с raw_text, если обработка выключена.
    pub final_text: String,
    pub mode: String,
    pub stt_model: String,
    pub llm_model: Option<String>,
    pub latency_ms: u64,
    /// Что лежало в буфере обмена до вставки — чтобы можно было вернуть вручную.
    pub clipboard_before: Option<String>,
    pub error: Option<String>,
    /// Какой движок распознал. Важно, когда сработал откат на запасной.
    #[serde(default)]
    pub engine: Option<String>,
    /// Как текст исправил пользователь.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corrected: Option<String>,
    /// Правка, замеченная в поле ввода сразу после вставки. Слабее явного
    /// исправления: человек мог и передумать.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observed: Option<String>,
    /// Метка сохранённого звука, см. `crate::samples`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample: Option<String>,
}

impl Entry {
    /// Верный текст, если пользователь его исправил или подтвердил.
    pub fn truth(&self) -> Option<&str> {
        self.corrected.as_deref().or(self.observed.as_deref())
    }

    /// Была ли пост-обработка, то есть отличается ли вставленное от распознанного.
    pub fn was_transformed(&self) -> bool {
        self.raw_text != self.final_text && !self.raw_text.is_empty()
    }
}

pub fn history_path() -> PathBuf {
    crate::config::config_dir().join("history.jsonl")
}

pub fn load(limit: usize) -> Vec<Entry> {
    let Ok(file) = std::fs::File::open(history_path()) else {
        return Vec::new();
    };
    crate::persistence::recent_json(BufReader::new(file), limit)
}

pub fn append(entry: &Entry) -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    let dir = crate::config::config_dir();
    std::fs::create_dir_all(&dir)?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(history_path())?;
    writeln!(file, "{}", serde_json::to_string(entry)?)?;
    Ok(())
}

pub fn clear() -> Result<()> {
    let path = history_path();
    if path.exists() {
        std::fs::remove_file(path)?;
    }
    Ok(())
}

/// Убирает записи старше срока. Прежнее содержимое буфера обмена хранится
/// сутки: оно нужно, чтобы вернуть его вручную, а среди скопированного бывают
/// пароли и ключи.
pub fn rotate(days: u32) -> Result<()> {
    let now = Local::now();
    let cutoff = (days != 0).then(|| now - chrono::Duration::days(i64::from(days)));
    let yesterday = now - chrono::Duration::days(1);
    rewrite(&history_path(), |mut entry| {
        if cutoff.is_some_and(|c| entry.at < c) {
            return None;
        }
        if entry.at < yesterday {
            entry.clipboard_before = None;
        }
        Some(entry)
    })
}

/// Заменяет одну запись на диске.
pub fn update(changed: &Entry) -> Result<()> {
    rewrite(&history_path(), |entry| {
        Some(if entry.at == changed.at {
            changed.clone()
        } else {
            entry
        })
    })
}

/// Построчно переписывает файл. Строки, которые не разобрать, остаются как есть.
fn rewrite(path: &std::path::Path, mut f: impl FnMut(Entry) -> Option<Entry>) -> Result<()> {
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.into()),
    };
    crate::persistence::atomic_write_with(path, |out| {
        let mut out = std::io::BufWriter::new(out);
        for line in std::io::BufRead::split(BufReader::new(file), b'\n') {
            let line = line?;
            match serde_json::from_slice::<Entry>(&line) {
                Ok(entry) => {
                    if let Some(entry) = f(entry) {
                        serde_json::to_writer(&mut out, &entry)?;
                        out.write_all(b"\n")?;
                    }
                }
                Err(_) => {
                    out.write_all(&line)?;
                    out.write_all(b"\n")?;
                }
            }
        }
        out.flush()
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrite_updates_drops_and_keeps_foreign_lines() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("history.jsonl");
        let line = |text: &str| {
            serde_json::json!({
                "at": Local::now(), "duration_secs": 1.0, "raw_text": text, "final_text": text,
                "mode": "", "stt_model": "", "llm_model": null, "latency_ms": 0,
                "clipboard_before": "секрет", "error": null,
            })
            .to_string()
        };
        std::fs::write(&path, format!("{}\nбитая\n{}\n", line("раз"), line("два"))).unwrap();
        rewrite(&path, |mut e| {
            e.clipboard_before = None;
            e.corrected = Some("Раз.".into());
            (e.final_text == "раз").then_some(e)
        })
        .unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text.lines().count(), 2);
        assert!(text.contains("битая") && !text.contains("секрет") && !text.contains("два"));
        let entry: Entry = serde_json::from_str(text.lines().next().unwrap()).unwrap();
        assert_eq!(entry.truth(), Some("Раз."));
        rewrite(&dir.path().join("нет"), Some).unwrap();
    }
}
