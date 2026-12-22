//! Простая локальная идентификация говорящего.
//!
//! Это не биометрическая аутентификация: профиль используется только как
//! фильтр перед STT. Он состоит из нормализованных спектральных признаков и
//! не покидает компьютер.

const BANDS: usize = 16;
const FRAME: usize = 400; // 25 ms при 16 kHz
const HOP: usize = 160; // 10 ms
const WINDOW: usize = 16_000; // 1 s
const STEP: usize = 8_000; // 0.5 s

fn frame_features(frame: &[f32]) -> [f32; BANDS + 2] {
    let mut out = [0.0; BANDS + 2];
    let mut energy = 0.0;
    let mut crossings = 0.0;
    let mut prev = 0.0;
    for (i, &x) in frame.iter().enumerate() {
        let w = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / frame.len() as f32).cos();
        let y = x * w;
        energy += y * y;
        if i > 0 && (x >= 0.0) != (prev >= 0.0) {
            crossings += 1.0;
        }
        prev = x;
    }
    let rms = (energy / frame.len().max(1) as f32).sqrt();
    if rms < 0.008 {
        return out;
    }
    // Энергия в спектральных полосах: это уже признак тембра, а не форма
    // конкретной фразы. DFT маленького речевого кадра достаточно дешёв для
    // локального фильтра и не требует отдельной модели.
    for k in 2..=81 {
        let mut re = 0.0;
        let mut im = 0.0;
        for (i, &x) in frame.iter().enumerate() {
            let angle = 2.0 * std::f32::consts::PI * k as f32 * i as f32 / frame.len() as f32;
            re += x * angle.cos();
            im -= x * angle.sin();
        }
        let band = ((k - 2) * BANDS / 80).min(BANDS - 1);
        out[band] += (re * re + im * im).sqrt();
    }
    let sum = out[..BANDS].iter().sum::<f32>().max(1e-6);
    for v in &mut out[..BANDS] {
        *v = (*v / sum).sqrt();
    }
    out[BANDS] = (crossings / frame.len() as f32 * 10.0).min(1.0);
    out[BANDS + 1] = (rms * 20.0).min(1.0);
    out
}

fn aggregate(samples: &[f32]) -> Option<Vec<f32>> {
    let mut sum = [0.0f32; BANDS + 2];
    let mut count = 0.0;
    for frame in samples.windows(FRAME).step_by(HOP) {
        let f = frame_features(frame);
        if f[..BANDS].iter().any(|v| *v > 0.0) {
            for (a, b) in sum.iter_mut().zip(f) {
                *a += b;
            }
            count += 1.0;
        }
    }
    if count < 3.0 {
        return None;
    }
    Some(sum.iter().map(|x| x / count).collect())
}

pub fn profile_from_samples(samples: &[f32]) -> Option<Vec<f32>> {
    aggregate(samples)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    dot / (aa.sqrt() * bb.sqrt()).max(1e-6)
}

/// Оставляет только окна, похожие на записанный голос. Тишина сохраняется,
/// чтобы слова на границах окон не слипались.
pub fn filter_samples(samples: &[f32], profile: &[f32], threshold: f32) -> Option<Vec<f32>> {
    if profile.len() != BANDS + 2 {
        return None;
    }
    let mut out = vec![0.0; samples.len()];
    let mut any = false;
    let mut pos = 0;
    while pos < samples.len() {
        let end = (pos + WINDOW).min(samples.len());
        if let Some(f) = aggregate(&samples[pos..end]) {
            if cosine(&f, profile) >= threshold {
                out[pos..end].copy_from_slice(&samples[pos..end]);
                any = true;
            }
        }
        if end == samples.len() {
            break;
        }
        pos += STEP;
    }
    any.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_unmatched_audio_even_for_short_clips() {
        for len in [8000, 32000] {
            let audio: Vec<_> = (0..len).map(|i| (i as f32 * 0.08).sin() * 0.2).collect();
            let profile = profile_from_samples(&audio).unwrap();
            let mut other = vec![0.0; BANDS + 2];
            other[BANDS - 1] = 1.0;
            assert!(filter_samples(&audio, &other, 0.86).is_none());
            assert!(filter_samples(&audio, &[], 0.86).is_none());
            assert_eq!(filter_samples(&audio, &profile, 0.86).unwrap(), audio);
        }
    }

    #[test]
    fn profile_is_created_for_speech_like_signal() {
        let samples: Vec<f32> = (0..32_000).map(|i| (i as f32 * 0.03).sin() * 0.2).collect();
        assert!(profile_from_samples(&samples).is_some());
    }
}
