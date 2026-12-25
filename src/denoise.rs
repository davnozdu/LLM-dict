//! Fast-DPDFNet: native 16 kHz DSP + sequence ONNX inference on one CPU thread.
//! No Python, GPU, or inference in the microphone callback. The bounded worker
//! queue and finish deadline preserve the original recording on overload.
use anyhow::{bail, Context, Result};
use base64::Engine as _;
use ort::{
    session::{builder::GraphOptimizationLevel, Session},
    value::{DynValue, Tensor},
};
use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, SyncSender},
    Arc, OnceLock,
};
use std::time::{Duration, Instant};

pub const CHUNK: usize = 1600; // 100 ms: ten 10 ms frames per ONNX call.
const HOP: usize = 160;
const FFT: usize = 320;
/// 10 мс перекрытия окон и 40 мс заглядывания самой модели вперёд.
const DELAY: usize = 800;
const MODEL: &[u8] = include_bytes!("../assets/denoise/model.onnx");
/// Сколько ждать хвост после остановки. На него уходит до двух блоков, обычно
/// 2–15 мс; дальше выгоднее отдать исходную запись.
const FINISH_LIMIT: Duration = Duration::from_millis(60);
const STATE_NAMES: [&str; 9] = [
    "erb_c0_buf",
    "df_c0_buf",
    "h_enc",
    "h_erb",
    "h_df",
    "df_convp_buf",
    "mask_spec_buf",
    "coefs_buf",
    "df_spec_buf",
];

/// Доля исходного звука в результате: шум ослабляется не больше чем на 6 дБ.
///
/// Полная очистка вместе с шумом стирает тихие согласные, и распознавание от
/// неё хуже, чем без всякой очистки. На 70 записях с шумом 0 дБ ошибок в словах
/// 29,7% при полной очистке, 18,2% без неё и 16,4% при мягкой.
const KEEP: f32 = 0.5;

/// Подмешивает исходный звук к очищенному. Складывать можно только точно
/// совмещённые по времени записи, иначе получится эхо.
pub fn soften(raw: &[f32], mut clean: Vec<f32>) -> Vec<f32> {
    for (c, r) in clean.iter_mut().zip(raw) {
        *c = KEEP * r + (1.0 - KEEP) * *c;
    }
    clean
}

pub struct Denoiser {
    session: Session,
    states: Vec<DynValue>,
    init_erb: Vec<f32>,
    init_spec: Vec<f32>,
    erb: Vec<f32>,
    spec: Vec<f32>,
    bands: Vec<Vec<(usize, f32)>>,
    window: Vec<f32>,
    tail: [f32; HOP],
    ola: [f32; HOP],
    forward: Arc<dyn Fft<f32>>,
    inverse: Arc<dyn Fft<f32>>,
    fft: Vec<Complex32>,
    scratch: Vec<Complex32>,
}

impl Denoiser {
    pub fn load() -> Result<Self> {
        let session = Session::builder()?
            .with_intra_threads(1)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .with_inter_threads(1)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .with_parallel_execution(false)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .commit_from_memory(MODEL)?;
        let meta = session.metadata()?;
        if meta.custom("fast_dpdfnet_format").as_deref() != Some("seq_bt_v1") {
            bail!("неизвестный формат модели шумоподавления");
        }
        let parse = |key| -> Result<Vec<f32>> {
            meta.custom(key)
                .context("нет метаданных нормализации")?
                .split(',')
                .map(|s| Ok(s.parse::<f32>()?))
                .collect()
        };
        if meta.custom("fast_dpdfnet_fixed_t").as_deref() != Some("10") {
            bail!("модель шумоподавления должна принимать блоки по 100 мс");
        }
        let init_erb = parse("erb_norm_init")?;
        let init_spec = parse("spec_norm_init")?;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(meta.custom("erb_fb_f32_b64").context("нет ERB")?)?;
        if bytes.len() != 161 * 32 * 4 || init_erb.len() != 32 || init_spec.len() != 96 {
            bail!("неверные размеры метаданных шумоподавления");
        }
        let fb: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        drop(meta);
        let bands = (0..32)
            .map(|j| {
                (0..161)
                    .filter_map(|i| {
                        let w = fb[i * 32 + j];
                        (w != 0.0).then_some((i, w))
                    })
                    .collect()
            })
            .collect();
        let mut planner = FftPlanner::new();
        let forward = planner.plan_fft_forward(FFT);
        let inverse = planner.plan_fft_inverse(FFT);
        let scratch_len = forward
            .get_inplace_scratch_len()
            .max(inverse.get_inplace_scratch_len());
        let mut engine = Self {
            session,
            states: Vec::new(),
            erb: init_erb.clone(),
            spec: init_spec.clone(),
            init_erb,
            init_spec,
            bands,
            window: (0..FFT)
                .map(|i| {
                    let a = (std::f32::consts::PI * (i as f32 + 0.5) / FFT as f32).sin();
                    (0.5 * std::f32::consts::PI * a * a).sin()
                })
                .collect(),
            tail: [0.0; HOP],
            ola: [0.0; HOP],
            forward,
            inverse,
            fft: vec![Complex32::default(); FFT],
            scratch: vec![Complex32::default(); scratch_len],
        };
        engine.reset()?;
        // Force graph/prepacking initialization before accepting microphone data.
        engine.chunk(&[0.0; CHUNK])?;
        engine.reset()?;
        Ok(engine)
    }

    pub fn reset(&mut self) -> Result<()> {
        self.erb.clone_from(&self.init_erb);
        self.spec.clone_from(&self.init_spec);
        self.tail.fill(0.0);
        self.ola.fill(0.0);
        let shapes: &[&[usize]] = &[
            &[1, 1, 2, 32],
            &[1, 2, 2, 96],
            &[1, 1, 256],
            &[2, 1, 256],
            &[2, 1, 256],
            &[1, 64, 4, 96],
            &[1, 2, 161, 2],
            &[1, 2, 96, 5, 2],
            &[1, 4, 161, 2],
        ];
        self.states = shapes
            .iter()
            .map(|shape| {
                Ok(
                    Tensor::from_array((shape.to_vec(), vec![0.0f32; shape.iter().product()]))?
                        .into_dyn(),
                )
            })
            .collect::<Result<_>>()?;
        Ok(())
    }

    pub fn chunk(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        if pcm.len() != CHUNK {
            bail!("ожидалось {CHUNK} сэмплов");
        }
        let t_count = CHUNK / HOP;
        let mut scaled = vec![0.0; t_count * 161 * 2];
        let mut erb_feat = vec![0.0; t_count * 32];
        let mut spec_feat = vec![0.0; 2 * t_count * 96];
        for t in 0..t_count {
            for i in 0..HOP {
                self.fft[i] = Complex32::new(self.tail[i] * self.window[i], 0.0);
                self.fft[i + HOP] = Complex32::new(pcm[t * HOP + i] * self.window[i + HOP], 0.0);
            }
            self.tail.copy_from_slice(&pcm[t * HOP..(t + 1) * HOP]);
            self.forward
                .process_with_scratch(&mut self.fft, &mut self.scratch);
            let mut power = [0.0; 161];
            for (i, p) in power.iter_mut().enumerate() {
                let c = self.fft[i] * (1.0 / FFT as f32);
                scaled[(t * 161 + i) * 2] = c.re;
                scaled[(t * 161 + i) * 2 + 1] = c.im;
                *p = c.norm_sqr();
            }
            for j in 0..32 {
                let p: f32 = self.bands[j].iter().map(|&(i, w)| power[i] * w).sum();
                let raw = (p + 1e-10).ln() * (10.0 / std::f32::consts::LN_10);
                self.erb[j] = self.erb[j] * 0.98 + raw * 0.02;
                erb_feat[t * 32 + j] = (raw - self.erb[j]) * 0.025;
            }
            for i in 0..96 {
                self.spec[i] = self.spec[i] * 0.98 + power[i].sqrt() * 0.02;
                let div = 1.0 / (self.spec[i] + 1e-12).sqrt();
                for c in 0..2 {
                    spec_feat[(c * t_count + t) * 96 + i] = scaled[(t * 161 + i) * 2 + c] * div;
                }
            }
        }
        let mut inputs = ort::inputs![
            "erb_feat" => Tensor::from_array(([1,1,t_count,32], erb_feat))?,
            "spec_feat" => Tensor::from_array(([1,2,t_count,96], spec_feat))?,
            "spec_scaled" => Tensor::from_array(([1,t_count,161,2], scaled))?
        ];
        for (name, state) in STATE_NAMES.iter().zip(&self.states) {
            inputs.push(((*name).into(), state.into()));
        }
        let outputs = self.session.run(inputs)?;
        let (_, enhanced) = outputs[0].try_extract_tensor::<f32>()?;
        let mut clean = Vec::with_capacity(CHUNK);
        for t in 0..t_count {
            for i in 0..161 {
                self.fft[i] =
                    Complex32::new(enhanced[(t * 161 + i) * 2], enhanced[(t * 161 + i) * 2 + 1]);
            }
            for i in 161..FFT {
                self.fft[i] = self.fft[FFT - i].conj();
            }
            self.inverse
                .process_with_scratch(&mut self.fft, &mut self.scratch);
            for i in 0..HOP {
                clean.push(self.ola[i] + self.fft[i].re * self.window[i] / FFT as f32);
                self.ola[i] = self.fft[i + HOP].re * self.window[i + HOP] / FFT as f32;
            }
        }
        if clean.iter().any(|x| !x.is_finite()) {
            bail!("шумоподавление вернуло NaN/Inf");
        }
        self.states = outputs.into_iter().skip(1).map(|(_, v)| v).collect();
        Ok(clean)
    }

    /// Offline diagnostic path, using the same chunks, reset and tail flush.
    pub fn enhance(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
        self.reset()?;
        if pcm.is_empty() {
            return Ok(Vec::new());
        }
        let padded_len = (pcm.len() + DELAY).div_ceil(CHUNK) * CHUNK;
        let mut clean = Vec::with_capacity(padded_len);
        for offset in (0..padded_len).step_by(CHUNK) {
            let mut chunk = [0.0; CHUNK];
            let end = (offset + CHUNK).min(pcm.len());
            if offset < end {
                chunk[..end - offset].copy_from_slice(&pcm[offset..end]);
            }
            clean.extend(self.chunk(&chunk)?);
        }
        Ok(clean[DELAY..DELAY + pcm.len()].to_vec())
    }
}

enum Command {
    Start(u64),
    Audio(u64, Vec<f32>),
    Finish(u64, usize, mpsc::Sender<Vec<f32>>),
    Cancel(u64),
}
struct Service {
    tx: SyncSender<Command>,
    ready: Arc<AtomicBool>,
}
static SERVICE: OnceLock<Service> = OnceLock::new();
static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

pub fn warmup() {
    SERVICE.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel(8);
        let ready = Arc::new(AtomicBool::new(false));
        let status = ready.clone();
        std::thread::spawn(move || match Denoiser::load() {
            Ok(mut engine) => {
                status.store(true, Ordering::Release);
                serve(&mut engine, rx);
            }
            Err(e) => log::error!("шумоподавление недоступно: {e:#}"),
        });
        Service { tx, ready }
    });
}

pub struct Stream {
    id: u64,
    tx: SyncSender<Command>,
    active: bool,
}
impl Stream {
    pub fn start() -> Option<Self> {
        warmup();
        let service = SERVICE.get()?;
        if !service.ready.load(Ordering::Acquire) {
            log::warn!("шумоподавление ещё не готово; использую исходную запись");
            return None;
        }
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        service.tx.try_send(Command::Start(id)).ok()?;
        Some(Self {
            id,
            tx: service.tx.clone(),
            active: true,
        })
    }
    pub fn is_active(&self) -> bool {
        self.active
    }
    pub fn push(&mut self, samples: Vec<f32>) -> bool {
        if self.active && self.tx.try_send(Command::Audio(self.id, samples)).is_err() {
            self.active = false;
            log::warn!("шумоподавление отстаёт; использую исходную запись");
        }
        self.active
    }
    pub fn finish(mut self, raw: Vec<f32>) -> Vec<f32> {
        if !self.active {
            return raw;
        }
        let (tx, rx) = mpsc::channel();
        let started = Instant::now();
        let sent = self
            .tx
            .try_send(Command::Finish(self.id, raw.len(), tx))
            .is_ok();
        self.active = false;
        if sent {
            if let Ok(clean) = rx.recv_timeout(FINISH_LIMIT) {
                if clean.len() == raw.len() {
                    log::info!(
                        "шумоподавление: завершение за {:.1} мс",
                        started.elapsed().as_secs_f64() * 1000.0
                    );
                    return soften(&raw, clean);
                }
            }
        }
        log::warn!("шумоподавление: превышен срок завершения; использую исходную запись");
        raw
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        let _ = self.tx.try_send(Command::Cancel(self.id));
    }
}

fn serve(engine: &mut Denoiser, rx: Receiver<Command>) {
    let mut current = None;
    let mut pending = Vec::new();
    let mut clean = Vec::new();
    while let Ok(command) = rx.recv() {
        let result: Result<()> = (|| {
            match command {
                Command::Start(id) => {
                    current = None;
                    pending.clear();
                    clean.clear();
                    engine.reset()?;
                    current = Some(id);
                }
                Command::Audio(id, audio) if current == Some(id) => {
                    pending.extend(audio);
                    let n = pending.len() / CHUNK * CHUNK;
                    for chunk in pending[..n].chunks_exact(CHUNK) {
                        clean.extend(engine.chunk(chunk)?);
                    }
                    pending.drain(..n);
                }
                Command::Finish(id, len, reply) if current == Some(id) => {
                    // Flush the partial chunk and the 50 ms algorithmic delay.
                    let n = (pending.len() + DELAY).div_ceil(CHUNK) * CHUNK;
                    pending.resize(n, 0.0);
                    for chunk in pending.chunks_exact(CHUNK) {
                        clean.extend(engine.chunk(chunk)?);
                    }
                    if clean.len() >= DELAY + len {
                        let out = clean[DELAY..DELAY + len].to_vec();
                        let _ = reply.send(out);
                    }
                    current = None;
                    pending.clear();
                    clean.clear();
                }
                Command::Cancel(id) if current == Some(id) => {
                    current = None;
                    pending.clear();
                    clean.clear();
                }
                _ => {}
            }
            Ok(())
        })();
        if let Err(e) = result {
            log::error!("ошибка шумоподавления: {e:#}");
            current = None;
            pending.clear();
            clean.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (i as f32 * 0.081).sin() * 0.25 + (i as f32 * 0.713).sin() * 0.02)
            .collect()
    }

    #[test]
    fn model_preserves_lengths_flushes_tail_and_resets() {
        let mut engine = Denoiser::load().unwrap();
        assert!(engine.chunk(&[0.0; 159]).is_err());
        for n in [0, 1, 159, 160, 319, 320, CHUNK - 1, CHUNK, CHUNK + 1, 16007] {
            let x = signal(n);
            let y = engine.enhance(&x).unwrap();
            assert_eq!(y.len(), n);
            assert!(y.iter().all(|v| v.is_finite()));
            assert_eq!(
                y,
                engine.enhance(&x).unwrap(),
                "state leaked between recordings"
            );
        }
        let silence = engine.enhance(&vec![0.0; CHUNK * 2]).unwrap();
        assert!(silence.iter().all(|x| x.abs() < 1e-10));
    }

    /// Очищенный звук должен совпадать с исходным по времени. До 0.17.1
    /// задержка модели была занижена на 480 сэмплов, и у каждой диктовки
    /// пропадали последние 30 мс. Сдвиг виден по остатку белого шума: он
    /// похож на исходный только при точном совпадении.
    #[test]
    fn output_is_aligned_with_input() {
        let mut seed = 1u32;
        let x: Vec<f32> = (0..32_000)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed as f32 / u32::MAX as f32 - 0.5) * 0.4
            })
            .collect();
        let y = Denoiser::load().unwrap().enhance(&x).unwrap();
        let score = |lag: isize| -> f32 {
            (2_000..30_000)
                .map(|i: usize| x[i] * y[i.wrapping_add_signed(lag)])
                .sum()
        };
        let best = (-1_000..1_000).max_by(|&i, &j| score(i).total_cmp(&score(j)));
        assert_eq!(best, Some(0), "сдвиг очищенного звука");
    }

    #[test]
    fn worker_handles_partial_chunks_cancellation_and_recording_ids() {
        let mut engine = Denoiser::load().unwrap();
        let raw = signal(CHUNK * 2 + 57);
        let expected = engine.enhance(&raw).unwrap();
        let (tx, rx) = mpsc::sync_channel(32);
        let worker = std::thread::spawn(move || serve(&mut engine, rx));
        tx.send(Command::Start(1)).unwrap();
        tx.send(Command::Audio(1, signal(CHUNK))).unwrap();
        tx.send(Command::Cancel(1)).unwrap();
        tx.send(Command::Start(2)).unwrap();
        tx.send(Command::Audio(1, signal(CHUNK))).unwrap();
        tx.send(Command::Cancel(1)).unwrap();
        for part in raw.chunks(137) {
            tx.send(Command::Audio(2, part.to_vec())).unwrap();
        }
        let (reply, result) = mpsc::channel();
        tx.send(Command::Finish(2, raw.len(), reply)).unwrap();
        let clean = result.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(clean, expected);
        drop(tx);
        worker.join().unwrap();
    }

    #[test]
    fn softening_limits_attenuation() {
        assert_eq!(soften(&[1.0, -0.5], vec![0.0, -0.5]), [KEEP, -0.5]);
    }

    #[test]
    fn overloaded_or_stalled_worker_returns_original_pcm() {
        let raw = signal(173);
        let (tx, _rx) = mpsc::sync_channel(1);
        let mut stream = Stream {
            id: 1,
            tx,
            active: true,
        };
        assert!(stream.push(vec![0.0; CHUNK]));
        assert!(!stream.push(vec![0.0; CHUNK]));
        assert_eq!(stream.finish(raw.clone()), raw);
        let (tx, _rx) = mpsc::sync_channel(2);
        let stream = Stream {
            id: 2,
            tx,
            active: true,
        };
        assert_eq!(stream.finish(raw.clone()), raw);
    }

    /// Optional cross-language parity check generated by tools/verify_denoise.py.
    #[test]
    #[ignore]
    fn matches_python_reference() {
        let dir = std::env::var("DENOISE_FIXTURE_DIR").expect("set DENOISE_FIXTURE_DIR");
        let read = |name| -> Vec<f32> {
            std::fs::read(std::path::Path::new(&dir).join(name))
                .unwrap()
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        };
        let input = read("input.f32");
        let reference = read("expected.f32");
        let actual = Denoiser::load().unwrap().enhance(&input).unwrap();
        assert_eq!(actual.len(), reference.len());
        let energy: f64 = reference.iter().map(|&v| (v as f64).powi(2)).sum();
        let error: f64 = reference
            .iter()
            .zip(&actual)
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum();
        let snr = 10.0 * (energy / error.max(1e-30)).log10();
        eprintln!("Rust/Python parity: {snr:.2} dB");
        // FFT libraries and ONNX Runtime versions can put an activation on
        // opposite sides of an INT8 rounding boundary. Require <0.32% RMS
        // deviation (50 dB), while catching scaling, delay and state errors.
        assert!(snr > 50.0, "DSP diverges from reference: {snr} dB");
    }
}

#[cfg(test)]
mod latency_test {
    use super::*;

    #[test]
    #[ignore = "трёхсекундный замер потоковой очистки без микрофона"]
    fn paced_stream_finishes_without_offline_catchup() {
        let mut engine = Denoiser::load().unwrap();
        let raw: Vec<f32> = (0..48037).map(|i| (i as f32 * 0.081).sin() * 0.2).collect();
        let expected = soften(&raw, engine.enhance(&raw).unwrap());
        let (tx, rx) = mpsc::sync_channel(8);
        let worker = std::thread::spawn(move || serve(&mut engine, rx));
        tx.send(Command::Start(7)).unwrap();
        let mut stream = Stream {
            id: 7,
            tx: tx.clone(),
            active: true,
        };
        let complete = raw.len() / CHUNK * CHUNK;
        for chunk in raw[..complete].chunks_exact(CHUNK) {
            assert!(stream.push(chunk.to_vec()));
            std::thread::sleep(Duration::from_millis(100));
        }
        assert!(stream.push(raw[complete..].to_vec()));
        let started = Instant::now();
        let actual = stream.finish(raw);
        eprintln!(
            "stream finish latency: {:.2} ms",
            started.elapsed().as_secs_f64() * 1000.0
        );
        assert_eq!(
            actual, expected,
            "stream fell back instead of completing on time"
        );
        drop(tx);
        worker.join().unwrap();
    }
}
