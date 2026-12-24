//! Записи диктовок для проверки качества: `<метка>.wav` и рядом `<метка>.txt`
//! с верным текстом, когда пользователь его подтвердил.
//!
//! Включается отдельно и хранится только на этом компьютере. Звук пишется до
//! шумоподавления и фильтра голоса, чтобы их же и можно было проверить.

use anyhow::Result;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Сколько записей держать. Минута речи — около двух мегабайт.
const LIMIT: usize = 300;

pub fn dir() -> PathBuf {
    crate::config::config_dir().join("samples")
}

/// Сохраняет звук и возвращает метку записи.
pub fn save(dir: &Path, samples: &[f32], at: chrono::DateTime<chrono::Local>) -> Result<String> {
    use std::os::unix::fs::DirBuilderExt;
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)?;
    let id = at.format("%Y%m%d-%H%M%S-%3f").to_string();
    write_private(
        &dir.join(format!("{id}.wav")),
        &crate::audio::to_wav(samples)?,
    )?;
    prune(dir, LIMIT)?;
    Ok(id)
}

/// Верный текст записи. Без звука (запись уже вытеснена) ничего не делает.
pub fn confirm(dir: &Path, id: &str, text: &str) -> Result<()> {
    if dir.join(format!("{id}.wav")).is_file() {
        write_private(&dir.join(format!("{id}.txt")), text.trim().as_bytes())?;
    }
    Ok(())
}

fn write_private(path: &Path, data: &[u8]) -> Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .mode(0o600)
        .open(path)?;
    file.write_all(data)?;
    Ok(())
}

fn recordings(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "wav"))
        .collect();
    files.sort();
    files
}

/// Вытесняет старые записи; подтверждённые — в последнюю очередь.
fn prune(dir: &Path, limit: usize) -> Result<()> {
    let files = recordings(dir);
    let extra = files.len().saturating_sub(limit);
    let (confirmed, plain): (Vec<_>, Vec<_>) = files
        .into_iter()
        .partition(|p| p.with_extension("txt").is_file());
    for path in plain.into_iter().chain(confirmed).take(extra) {
        std::fs::remove_file(&path)?;
        let _ = std::fs::remove_file(path.with_extension("txt"));
    }
    Ok(())
}

/// Всего записей и сколько из них с верным текстом.
pub fn count(dir: &Path) -> (usize, usize) {
    let files = recordings(dir);
    let confirmed = files
        .iter()
        .filter(|p| p.with_extension("txt").is_file())
        .count();
    (files.len(), confirmed)
}

/// Записи с верным текстом: метка, путь к звуку, текст.
pub fn confirmed(dir: &Path) -> Vec<(String, PathBuf, String)> {
    recordings(dir)
        .into_iter()
        .filter_map(|path| {
            let text = std::fs::read_to_string(path.with_extension("txt")).ok()?;
            let id = path.file_stem()?.to_string_lossy().into_owned();
            (!text.trim().is_empty()).then_some((id, path, text))
        })
        .collect()
}

pub fn clear(dir: &Path) -> Result<()> {
    for path in recordings(dir) {
        std::fs::remove_file(&path)?;
        let _ = std::fs::remove_file(path.with_extension("txt"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_confirmed_recordings_longest() {
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path().join("samples");
        let start = chrono::Local::now();
        let ids: Vec<String> = (0..4)
            .map(|i| save(&dir, &[0.1; 160], start + chrono::Duration::seconds(i)).unwrap())
            .collect();
        confirm(&dir, &ids[0], " Делай коммит. ").unwrap();
        confirm(&dir, "нет-такой", "текст").unwrap();
        assert_eq!(count(&dir), (4, 1));

        prune(&dir, 2).unwrap();
        assert_eq!(count(&dir), (2, 1));
        let left = confirmed(&dir);
        assert_eq!(
            (left[0].0.as_str(), left[0].2.as_str()),
            (ids[0].as_str(), "Делай коммит.")
        );

        clear(&dir).unwrap();
        assert_eq!(count(&dir), (0, 0));
    }

    #[test]
    fn recordings_are_private() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let dir = dir.path().join("samples");
        let id = save(&dir, &[0.0; 160], chrono::Local::now()).unwrap();
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&dir), 0o700);
        assert_eq!(mode(&dir.join(format!("{id}.wav"))), 0o600);
    }
}
