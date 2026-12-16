//! Свой движок GigaAM v4 e2e RNN-T на C (`native/gigaam`), без ONNX Runtime.
//!
//! Веса лежат одним файлом, который отображается в память через `mmap`: они
//! не копируются в кучу, и под нехваткой памяти система просто отбрасывает
//! их страницы, а не пишет в своп. Собственная память движка — рабочие
//! буферы одной фразы, порядка двадцати мегабайт. ONNX Runtime на той же
//! модели держит около 425 МБ.
//!
//! Файл весов получается из ONNX-модели скриптом `tools/gigaam_export.py`.
//! Токены совпадают с путём через ONNX Runtime на всех проверочных записях;
//! выход энкодера отличается в пределах квантования активаций.

use anyhow::{bail, Result};
use std::ffi::{c_char, c_int, CStr, CString};
use std::path::Path;

/// Имя файла весов в папке модели.
pub const WEIGHTS_FILE: &str = "gigaam_v4.gamc";

#[repr(C)]
struct Raw {
    _private: [u8; 0],
}

extern "C" {
    fn gigaam_open(
        path: *const c_char,
        threads: c_int,
        err: *mut c_char,
        err_len: usize,
    ) -> *mut Raw;
    fn gigaam_close(g: *mut Raw);
    fn gigaam_transcribe(
        g: *mut Raw,
        pcm: *const f32,
        n: usize,
        max_tokens: c_int,
        ids: *mut c_int,
        cap: c_int,
    ) -> c_int;
    fn gigaam_error(g: *const Raw) -> *const c_char;
}

/// Больше восьми потоков не нужно: на M2 Pro узкие ядра отстают и держат
/// остальных на барьере — то же, что замерено для tinyasr.
const MAX_THREADS: usize = 8;

pub struct Native {
    raw: *mut Raw,
}

// Движок не разделяется между потоками: им владеет один `GigaAm`, а вызовы
// идут через `&mut self`. Переносить же его в другой поток безопасно.
unsafe impl Send for Native {}

impl Native {
    pub fn load(path: &Path) -> Result<Self> {
        let c_path = CString::new(path.to_string_lossy().as_bytes())?;
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(MAX_THREADS);
        let mut err = [0 as c_char; 256];
        // SAFETY: путь и буфер ошибки живут до конца вызова, длина буфера верна.
        let raw = unsafe {
            gigaam_open(
                c_path.as_ptr(),
                threads as c_int,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if raw.is_null() {
            // SAFETY: движок пишет в буфер строку с нулём в конце.
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            bail!("свой движок GigaAM не открылся: {msg}");
        }
        Ok(Self { raw })
    }

    /// Номера токенов для записи 16 кГц, моно.
    pub fn transcribe(&mut self, samples: &[f32], max_tokens: usize) -> Result<Vec<usize>> {
        // Кадр энкодера — 40 мс (640 сэмплов), на кадр не больше max_tokens.
        let cap = (samples.len() / 640 + 4) * max_tokens.max(1);
        let mut ids = vec![0 as c_int; cap];
        // SAFETY: self.raw жив до Drop; срез и буфер токенов живут до конца вызова.
        let count = unsafe {
            gigaam_transcribe(
                self.raw,
                samples.as_ptr(),
                samples.len(),
                max_tokens as c_int,
                ids.as_mut_ptr(),
                cap as c_int,
            )
        };
        if count < 0 {
            // SAFETY: строка ошибки принадлежит движку и жива, пока жив он.
            let msg = unsafe { CStr::from_ptr(gigaam_error(self.raw)) }.to_string_lossy();
            bail!("свой движок GigaAM: {msg}");
        }
        ids.truncate(count as usize);
        Ok(ids.into_iter().map(|id| id as usize).collect())
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        // SAFETY: raw получен из gigaam_open и закрывается ровно один раз.
        unsafe { gigaam_close(self.raw) }
    }
}
