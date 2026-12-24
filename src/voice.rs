//! Отсев чужой речи по отпечатку голоса, целиком на этой машине.
//!
//! Отпечаток считает WeSpeaker ResNet34-LM (`assets/speaker`). Прежняя версия
//! сравнивала усреднённый спектр: на русской речи семи дикторов она пропускала
//! 91% чужих фрагментов, а куски «непохожего» спектра заменяла тишиной прямо
//! посреди слов. Теперь решение принимается по целым фразам между паузами:
//!
//! - судим только фрагменты от полутора секунд, короче отпечаток ненадёжен;
//! - чужая фраза вырезается целиком, внутри фразы ничего не режется;
//! - если своей речи не нашлось, запись не выбрасывается — это решает вызвавший.
//!
//! Это не биометрическая аутентификация, а фильтр от голосов из видео.

use anyhow::{Context, Result};
use ort::{session::Session, value::TensorRef};
use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use std::ops::Range;
use std::sync::Arc;

const MODEL: &[u8] = include_bytes!("../assets/speaker/model.onnx");
/// Длина отпечатка. Профили прежних версий короче и не годятся.
pub const PROFILE_LEN: usize = 256;
/// Косинус, ниже которого голос считается чужим. На тех же записях от 1,5 с
/// отброшено 0% своих и пропущено 3–5% чужих фрагментов.
pub const DEFAULT_THRESHOLD: f32 = 0.30;

const MELS: usize = 80;
const FRAME: usize = 400;
const HOP: usize = 160;
const FFT: usize = 512;

/// Кадр для поиска пауз, 20 мс.
const ENERGY_FRAME: usize = 320;
/// Пауза, на которой заканчивается фраза: 400 мс.
const PAUSE_FRAMES: usize = 20;
/// Запас по краям фразы, 100 мс: тихие начала слов ниже порога громкости.
const PAD: usize = 1_600;
/// Короче полутора секунд отпечаток не судим.
const MIN_JUDGED: usize = 24_000;
/// Столько речи нужно для образца, 3 секунды.
const MIN_ENROLL: usize = 48_000;

pub struct Speaker {
    session: Session,
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    mels: Vec<Vec<(usize, f32)>>,
}

impl Speaker {
    pub fn load() -> Result<Self> {
        let session = Session::builder()?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("потоки модели голоса: {e}"))?
            .commit_from_memory(MODEL)
            .context("не загрузить модель голоса")?;
        Ok(Self {
            session,
            fft: FftPlanner::new().plan_fft_forward(FFT),
            window: (0..FRAME)
                .map(|i| {
                    let a = 2.0 * std::f32::consts::PI * i as f32 / (FRAME - 1) as f32;
                    0.54 - 0.46 * a.cos()
                })
                .collect(),
            mels: mel_bank(),
        })
    }

    /// Отпечаток записи 16 кГц, нормированный к единичной длине.
    pub fn embed(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let features = self.features(samples);
        let frames = features.len() / MELS;
        anyhow::ensure!(frames >= 10, "слишком короткий фрагмент");
        let outputs = self.session.run(ort::inputs![
            "input_features" => TensorRef::from_array_view(([1, frames, MELS], &features[..]))?
        ])?;
        let (_, data) = outputs["last_hidden_state"].try_extract_tensor::<f32>()?;
        anyhow::ensure!(data.len() == PROFILE_LEN, "неожиданный размер отпечатка");
        let norm = data.iter().map(|v| v * v).sum::<f32>().sqrt();
        anyhow::ensure!(norm.is_finite() && norm > 0.0, "отпечаток не посчитался");
        Ok(data.iter().map(|v| v / norm).collect())
    }

    /// Образец голоса: отпечаток только речи, без пауз.
    pub fn enroll(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let speech = join(samples, &phrases(samples));
        anyhow::ensure!(
            speech.len() >= MIN_ENROLL,
            "в записи слишком мало речи — говорите всё время записи"
        );
        self.embed(&speech)
    }

    pub fn filter(&mut self, samples: &[f32], profile: &[f32], threshold: f32) -> Result<Verdict> {
        filter(samples, threshold, |part| {
            let own = self.embed(part)?;
            Ok(own.iter().zip(profile).map(|(a, b)| a * b).sum())
        })
    }

    /// Логарифмы мел-полос по рецепту Kaldi, на котором обучена модель.
    fn features(&self, samples: &[f32]) -> Vec<f32> {
        if samples.len() < FRAME {
            return Vec::new();
        }
        let frames = 1 + (samples.len() - FRAME) / HOP;
        let mut out = Vec::with_capacity(frames * MELS);
        let mut buf = vec![Complex32::default(); FFT];
        let mut scratch = vec![Complex32::default(); self.fft.get_inplace_scratch_len()];
        for t in 0..frames {
            let frame = &samples[t * HOP..t * HOP + FRAME];
            let mean = frame.iter().sum::<f32>() / FRAME as f32;
            let at = |i: usize| (frame[i] - mean) * 32_768.0;
            buf.fill(Complex32::default());
            for (i, (out, weight)) in buf.iter_mut().zip(&self.window).enumerate() {
                out.re = (at(i) - 0.97 * at(i.saturating_sub(1))) * weight;
            }
            self.fft.process_with_scratch(&mut buf, &mut scratch);
            out.extend(self.mels.iter().map(|band| {
                let energy: f32 = band.iter().map(|&(k, w)| w * buf[k].norm_sqr()).sum();
                energy.max(f32::EPSILON).ln()
            }));
        }
        for band in 0..MELS {
            let mean = out.iter().skip(band).step_by(MELS).sum::<f32>() / frames as f32;
            out.iter_mut()
                .skip(band)
                .step_by(MELS)
                .for_each(|v| *v -= mean);
        }
        out
    }
}

fn mel_bank() -> Vec<Vec<(usize, f32)>> {
    let mel = |hz: f32| 1127.0 * (1.0 + hz / 700.0).ln();
    let (low, high) = (mel(20.0), mel(8_000.0));
    let step = (high - low) / (MELS + 1) as f32;
    (0..MELS)
        .map(|band| {
            let left = low + band as f32 * step;
            (0..FFT / 2)
                .filter_map(|k| {
                    let m = mel(k as f32 * 16_000.0 / FFT as f32);
                    let weight = ((m - left) / step).min((left + 2.0 * step - m) / step);
                    (weight > 0.0).then_some((k, weight))
                })
                .collect()
        })
        .collect()
}

#[derive(Debug, PartialEq)]
pub enum Verdict {
    /// Что распознавать: запись как есть или без чужих фраз.
    Keep(Vec<f32>),
    /// Своей речи не нашлось.
    Foreign,
}

fn filter(
    samples: &[f32],
    threshold: f32,
    mut score: impl FnMut(&[f32]) -> Result<f32>,
) -> Result<Verdict> {
    let phrases = phrases(samples);
    let judged = phrases.iter().any(|p| p.len() >= MIN_JUDGED);
    if !judged {
        let speech = join(samples, &phrases);
        if speech.len() >= MIN_JUDGED && score(&speech)? < threshold {
            return Ok(Verdict::Foreign);
        }
        return Ok(Verdict::Keep(samples.to_vec()));
    }
    let mut foreign = Vec::new();
    let mut own = false;
    for phrase in phrases.iter().filter(|p| p.len() >= MIN_JUDGED) {
        if score(&samples[phrase.clone()])? < threshold {
            foreign.push(phrase.clone());
        } else {
            own = true;
        }
    }
    if !own {
        return Ok(Verdict::Foreign);
    }
    let mut out = Vec::with_capacity(samples.len());
    let mut from = 0;
    for phrase in foreign {
        out.extend_from_slice(&samples[from..phrase.start]);
        from = phrase.end;
    }
    out.extend_from_slice(&samples[from..]);
    Ok(Verdict::Keep(out))
}

fn join(samples: &[f32], parts: &[Range<usize>]) -> Vec<f32> {
    parts
        .iter()
        .flat_map(|p| &samples[p.clone()])
        .copied()
        .collect()
}

/// Фразы между паузами. Порог громкости считается от самой записи: у тихого
/// микрофона и у громкого паузы разные.
fn phrases(samples: &[f32]) -> Vec<Range<usize>> {
    let rms: Vec<f32> = samples
        .chunks(ENERGY_FRAME)
        .map(|f| (f.iter().map(|v| v * v).sum::<f32>() / f.len() as f32).sqrt())
        .collect();
    if rms.is_empty() {
        return Vec::new();
    }
    let mut sorted = rms.clone();
    sorted.sort_by(f32::total_cmp);
    let threshold = (0.08 * sorted[(sorted.len() - 1) * 95 / 100]).max(0.002);

    let mut out: Vec<Range<usize>> = Vec::new();
    for (i, _) in rms.iter().enumerate().filter(|(_, v)| **v > threshold) {
        match out.last_mut() {
            Some(last) if i - last.end < PAUSE_FRAMES => last.end = i + 1,
            _ => out.push(i..i + 1),
        }
    }
    out.iter()
        .map(|p| {
            (p.start * ENERGY_FRAME).saturating_sub(PAD)
                ..(p.end * ENERGY_FRAME + PAD).min(samples.len())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// «Речь» громкостью `level` и тишина, длины в десятых секунды.
    fn clip(parts: &[(f32, usize)]) -> Vec<f32> {
        parts
            .iter()
            .flat_map(|&(level, tenths)| {
                (0..tenths * 1_600).map(move |i| level * if i % 2 == 0 { 1.0 } else { -1.0 })
            })
            .collect()
    }

    /// Вместо модели: «свой» голос — громкий.
    fn loud_is_own(part: &[f32]) -> Result<f32> {
        let peak = part.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        Ok(if peak > 0.15 { 0.8 } else { 0.1 })
    }

    #[test]
    fn own_recording_is_returned_untouched() {
        let audio = clip(&[(0.0, 5), (0.2, 20), (0.0, 8), (0.2, 25), (0.0, 5)]);
        assert_eq!(
            filter(&audio, 0.3, loud_is_own).unwrap(),
            Verdict::Keep(audio)
        );
    }

    #[test]
    fn foreign_phrase_is_cut_whole_and_own_stays_whole() {
        let own = clip(&[(0.2, 20), (0.0, 10)]);
        let mut audio = own.clone();
        audio.extend(clip(&[(0.1, 20), (0.0, 10), (0.2, 20)]));
        let Verdict::Keep(kept) = filter(&audio, 0.3, loud_is_own).unwrap() else {
            panic!("своя речь потеряна");
        };
        let loud = |a: &[f32]| a.iter().filter(|v| v.abs() > 0.15).count();
        assert_eq!(loud(&kept), loud(&audio));
        assert!(!kept.iter().any(|v| (0.05..0.15).contains(&v.abs())));
    }

    #[test]
    fn short_phrases_are_never_dropped_next_to_own_speech() {
        let audio = clip(&[(0.1, 5), (0.0, 10), (0.2, 20)]);
        assert_eq!(
            filter(&audio, 0.3, loud_is_own).unwrap(),
            Verdict::Keep(audio)
        );
    }

    #[test]
    fn too_little_speech_is_not_judged() {
        let audio = clip(&[(0.0, 5), (0.1, 8), (0.0, 5)]);
        let verdict = filter(&audio, 0.3, |_| panic!("судить нечего")).unwrap();
        assert_eq!(verdict, Verdict::Keep(audio));
    }

    #[test]
    fn only_foreign_speech_is_reported() {
        let audio = clip(&[(0.0, 5), (0.1, 30), (0.0, 5)]);
        assert_eq!(filter(&audio, 0.3, loud_is_own).unwrap(), Verdict::Foreign);
    }

    #[test]
    fn embedded_model_gives_unit_profile() {
        let mut speaker = Speaker::load().unwrap();
        let audio: Vec<f32> = (0..48_000)
            .map(|i| ((i as f32 * 0.05).sin() + (i as f32 * 0.31).sin()) * 0.1)
            .collect();
        let profile = speaker.embed(&audio).unwrap();
        assert_eq!(profile.len(), PROFILE_LEN);
        let norm: f32 = profile.iter().map(|v| v * v).sum();
        assert!((norm - 1.0).abs() < 1e-3);
        assert!(speaker.enroll(&audio[..16_000]).is_err());
    }

    /// VOICE_DIR — папка с `<диктор>_<номер>.wav`; первая запись каждого
    /// диктора служит образцом.
    #[test]
    #[ignore = "замер: нужны записи нескольких дикторов в VOICE_DIR"]
    fn separates_real_speakers() {
        let dir = std::env::var("VOICE_DIR").unwrap();
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "wav"))
            .collect();
        files.sort();
        let mut speaker = Speaker::load().unwrap();
        let name = |p: &std::path::Path| {
            let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
            stem.split('_').next().unwrap().to_owned()
        };
        let mut profiles: Vec<(String, Vec<f32>)> = Vec::new();
        let (mut own, mut own_lost, mut other, mut other_kept) = (0, 0, 0, 0);
        let mut clips = Vec::new();
        for path in &files {
            let samples = crate::audio::read_wav(&path.to_string_lossy()).unwrap();
            if profiles.iter().any(|(n, _)| *n == name(path)) {
                clips.push((name(path), samples));
            } else {
                profiles.push((name(path), speaker.enroll(&samples).unwrap()));
            }
        }
        let mut spent = std::time::Duration::ZERO;
        for (who, samples) in &clips {
            for (profile_name, profile) in &profiles {
                let started = std::time::Instant::now();
                let verdict = speaker.filter(samples, profile, DEFAULT_THRESHOLD).unwrap();
                spent += started.elapsed();
                if who == profile_name {
                    own += 1;
                    own_lost += usize::from(verdict != Verdict::Keep(samples.clone()));
                } else {
                    other += 1;
                    other_kept += usize::from(verdict != Verdict::Foreign);
                }
            }
        }
        println!(
            "своих {own}, урезано или отброшено {own_lost}; чужих {other}, пропущено хоть что-то \
             {other_kept}; {:.0} мс на запись",
            spent.as_secs_f64() * 1e3 / (own + other) as f64
        );
        assert_eq!(own_lost, 0);
    }
}
