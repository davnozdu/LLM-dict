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
use std::ffi::{c_char, c_int, c_void, CStr, CString};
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
    #[cfg(test)]
    fn gigaam_transcribe(
        g: *mut Raw,
        pcm: *const f32,
        n: usize,
        max_tokens: c_int,
        ids: *mut c_int,
        cap: c_int,
    ) -> c_int;
    fn gigaam_encode(g: *mut Raw, pcm: *const f32, n: usize, out: *mut *mut f32) -> c_int;
    fn gigaam_vocab_size(g: *const Raw) -> c_int;
    fn gigaam_project(g: *mut Raw, enc: *const f32, frames: c_int, out: *mut f32) -> c_int;
    fn gigaam_predict(g: *const Raw, token: c_int, h: *mut f32, c: *mut f32, pred: *mut f32);
    fn gigaam_joint(g: *const Raw, frame: *const f32, pred: *const f32, logits: *mut f32);
    fn free(p: *mut c_void);
    fn gigaam_error(g: *const Raw) -> *const c_char;
}

/// Ширина состояний предиктора, `GIGAAM_HID`.
const HID: usize = 320;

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

    fn error(&self) -> anyhow::Error {
        // SAFETY: строка ошибки принадлежит движку и жива, пока жив он.
        let msg = unsafe { CStr::from_ptr(gigaam_error(self.raw)) }.to_string_lossy();
        anyhow::anyhow!("свой движок GigaAM: {msg}")
    }

    /// Запись после энкодера — готова к декодированию в `crate::beam`.
    pub fn encode(&mut self, samples: &[f32]) -> Result<Encoded<'_>> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: срез жив до конца вызова; буфер выделяет движок.
        let count = unsafe { gigaam_encode(self.raw, samples.as_ptr(), samples.len(), &mut raw) };
        if count < 0 {
            return Err(self.error());
        }
        let mut frames = vec![0.0; count as usize * HID];
        // SAFETY: в raw лежит count кадров; frames вмещает их проекции. Буфер
        // выделен malloc, освобождается один раз и дальше не используется.
        let rc = unsafe {
            let rc = gigaam_project(self.raw, raw, count, frames.as_mut_ptr());
            free(raw.cast());
            rc
        };
        if rc != 0 {
            return Err(self.error());
        }
        // SAFETY: движок открыт.
        let vocab = unsafe { gigaam_vocab_size(self.raw) } as usize;
        Ok(Encoded {
            native: self,
            frames,
            vocab,
        })
    }

    /// Номера токенов для записи 16 кГц, моно: декодер целиком на C. Рабочий
    /// путь идёт через `encode`, этот остаётся эталоном для сверки.
    #[cfg(test)]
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
            return Err(self.error());
        }
        ids.truncate(count as usize);
        Ok(ids.into_iter().map(|id| id as usize).collect())
    }
}

pub struct Encoded<'a> {
    native: &'a Native,
    frames: Vec<f32>,
    vocab: usize,
}

/// Состояние предиктора: LSTM и его проекция для joint.
pub struct Predictor {
    h: [f32; HID],
    c: [f32; HID],
    pred: [f32; HID],
}

impl crate::beam::Transducer for Encoded<'_> {
    type State = Predictor;

    fn frames(&self) -> usize {
        self.frames.len() / HID
    }

    fn blank(&self) -> usize {
        self.vocab - 1
    }

    fn predict(&self, state: Option<&Predictor>, token: usize) -> Predictor {
        let mut next = match state {
            Some(s) => Predictor {
                h: s.h,
                c: s.c,
                pred: [0.0; HID],
            },
            None => Predictor {
                h: [0.0; HID],
                c: [0.0; HID],
                pred: [0.0; HID],
            },
        };
        assert!(token < self.vocab);
        // SAFETY: все массивы длиной GIGAAM_HID, токен в пределах словаря.
        unsafe {
            gigaam_predict(
                self.native.raw,
                token as c_int,
                next.h.as_mut_ptr(),
                next.c.as_mut_ptr(),
                next.pred.as_mut_ptr(),
            )
        };
        next
    }

    fn logits(&self, frame: usize, state: &Predictor, out: &mut Vec<f32>) {
        out.resize(self.vocab, 0.0);
        let frame = &self.frames[frame * HID..(frame + 1) * HID];
        // SAFETY: кадр и проекция длиной GIGAAM_HID, выход — размером со словарь.
        unsafe {
            gigaam_joint(
                self.native.raw,
                frame.as_ptr(),
                state.pred.as_ptr(),
                out.as_mut_ptr(),
            )
        };
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        // SAFETY: raw получен из gigaam_open и закрывается ровно один раз.
        unsafe { gigaam_close(self.raw) }
    }
}
