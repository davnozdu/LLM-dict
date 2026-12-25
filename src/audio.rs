//! Запись с микрофона через cpal, приведение к 16 кГц моно и упаковка в WAV.
//!
//! `cpal::Stream` не `Send`, поэтому поток живёт внутри отдельного треда:
//! наружу торчат только канал остановки и канал с готовыми сэмплами.

use anyhow::{anyhow, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;

pub const TARGET_RATE: u32 = 16_000;

/// Текущая громкость 0.0..1.0 для индикатора в UI.
#[derive(Debug, Default)]
pub struct Level(AtomicU32);

impl Level {
    pub fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
    fn set(&self, v: f32) {
        self.0.store(v.to_bits(), Ordering::Relaxed);
    }
}

/// Готовая запись, 16 кГц моно.
#[derive(Default)]
pub struct Take {
    /// Что распознавать.
    pub samples: Vec<f32>,
    /// Звук до шумоподавления, если оно работало.
    pub raw: Option<Vec<f32>>,
}

pub struct Recording {
    stop_tx: Sender<bool>,
    done_rx: Receiver<Take>,
    started: std::time::Instant,
    level: Arc<Level>,
    /// Когда в последний раз слышали что-то громче порога тишины.
    last_sound: std::time::Instant,
}

/// Ниже этого уровня считаем, что говорить перестали. Порог низкий:
/// комнатный шум и дыхание сюда попадать не должны, а тихая речь — должна.
const SILENCE_LEVEL: f32 = 0.02;

impl Recording {
    /// Останавливает запись и отдаёт накопленные сэмплы (16 кГц, моно, f32).
    pub fn finish(self) -> Take {
        let _ = self.stop_tx.send(true);
        self.done_rx.recv().unwrap_or_default()
    }

    /// Отменяет запись без ожидания финальной очистки.
    pub fn cancel(self) {
        let _ = self.stop_tx.send(false);
        let _ = self.done_rx.recv();
    }

    /// Причина оборвать запись, если она есть.
    ///
    /// Проверяется снаружи, из рабочего потока: сам поток записи о настройках
    /// не знает, а держать их копию в двух местах ни к чему.
    pub fn should_stop(&mut self, max_secs: u32, silence_secs: u32) -> Option<&'static str> {
        if self.level.get() > SILENCE_LEVEL {
            self.last_sound = std::time::Instant::now();
        }
        if max_secs > 0 && self.started.elapsed().as_secs() >= max_secs as u64 {
            return Some("достигнут предел длины записи");
        }
        if silence_secs > 0 && self.last_sound.elapsed().as_secs() >= silence_secs as u64 {
            return Some("тишина");
        }
        None
    }
}

pub fn input_device_name() -> Option<String> {
    let device = cpal::default_host().default_input_device()?;
    device.description().ok().map(|d| d.name().to_string())
}

/// Полуширина фильтра в отсчётах более низкой из двух частот. С окном Кайзера
/// этого хватает на 80 дБ подавления при переходе шириной около 1,7 кГц.
const FILTER_HALF: usize = 24;
const KAISER_BETA: f64 = 8.0;

/// Приводит поток произвольной частоты и числа каналов к 16 кГц моно.
///
/// Прежнее усреднение по окну пропускало всё выше 8 кГц лишь на 5–10 дБ тише,
/// и этот шум ложился поверх речи, а сами «с», «ш», «щ» приглушались. Здесь
/// обычный полифазный фильтр: коэффициенты для каждого дробного сдвига
/// посчитаны заранее, в потоке записи остаются одни умножения.
struct Downmix {
    channels: usize,
    src: u64,
    /// Коэффициенты: фаза за фазой, по `2 * half` на каждую.
    filter: Vec<f32>,
    phases: u64,
    half: usize,
    /// Входные отсчёты, которые ещё нужны фильтру; `history[0]` — отсчёт
    /// с номером `first - half`.
    history: Vec<f32>,
    first: u64,
    received: u64,
    produced: u64,
}

impl Downmix {
    fn new(src_rate: u32, channels: u16) -> Self {
        let src = u64::from(src_rate.max(1));
        let dst = u64::from(TARGET_RATE);
        let phases = dst / gcd(src, dst);
        let low = src.min(dst) as f64;
        let half = (FILTER_HALF as f64 * src as f64 / low).ceil() as usize;
        // Срез чуть ниже половины низкой частоты: 7,4 кГц для 16 кГц.
        let cutoff = 0.925 * low / src as f64;
        let mut filter = Vec::with_capacity(phases as usize * 2 * half);
        for phase in 0..phases {
            let shift = phase as f64 / phases as f64;
            let row: Vec<f64> = (0..2 * half)
                .map(|i| {
                    let x = i as f64 - (half as f64 - 1.0) - shift;
                    let arg = std::f64::consts::PI * cutoff * x;
                    let sinc = if arg.abs() < 1e-9 {
                        1.0
                    } else {
                        arg.sin() / arg
                    };
                    let edge = 1.0 - (x / half as f64).powi(2);
                    sinc * bessel_i0(KAISER_BETA * edge.max(0.0).sqrt())
                })
                .collect();
            let sum: f64 = row.iter().sum();
            filter.extend(row.iter().map(|v| (v / sum) as f32));
        }
        Self {
            channels: channels.max(1) as usize,
            src,
            filter,
            phases,
            half,
            history: vec![0.0; half],
            first: 0,
            received: 0,
            produced: 0,
        }
    }

    fn push(&mut self, interleaved: &[f32], out: &mut Vec<f32>) {
        let channels = self.channels as f32;
        let mono = interleaved
            .chunks(self.channels)
            .map(|frame| frame.iter().sum::<f32>() / channels);
        if self.src == u64::from(TARGET_RATE) {
            out.extend(mono);
            return;
        }
        let before = self.history.len();
        self.history.extend(mono);
        self.received += (self.history.len() - before) as u64;
        self.drain(u64::MAX, out);
    }

    /// Досчитывает хвост, которому фильтр ждал продолжения записи.
    fn finish(&mut self, out: &mut Vec<f32>) {
        if self.src == u64::from(TARGET_RATE) {
            return;
        }
        let total = (self.received * u64::from(TARGET_RATE) + self.src / 2) / self.src;
        self.history.extend(std::iter::repeat_n(0.0, self.half + 1));
        self.drain(total, out);
    }

    fn drain(&mut self, limit: u64, out: &mut Vec<f32>) {
        let dst = u64::from(TARGET_RATE);
        let width = 2 * self.half;
        while self.produced < limit {
            let time = self.produced * self.src;
            // Окно фильтра начинается с отсчёта `time / dst - half + 1`.
            let start = (time / dst - self.first) as usize + 1;
            let Some(window) = self.history.get(start..start + width) else {
                break;
            };
            let phase = (time % dst * self.phases / dst) as usize;
            let row = &self.filter[phase * width..(phase + 1) * width];
            out.push(window.iter().zip(row).map(|(x, h)| x * h).sum());
            self.produced += 1;
        }
        let used = (self.produced * self.src / dst - self.first) as usize;
        let used = used.min(self.history.len());
        self.history.drain(..used);
        self.first += used as u64;
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Модифицированная функция Бесселя нулевого порядка — для окна Кайзера.
fn bessel_i0(x: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..40 {
        term *= (x / (2.0 * k as f64)).powi(2);
        sum += term;
    }
    sum
}

pub fn start(level: Arc<Level>, noise_suppression: bool) -> Result<Recording> {
    let denoise = noise_suppression
        .then(crate::denoise::Stream::start)
        .flatten();
    let level_out = level.clone();
    let (stop_tx, stop_rx) = mpsc::channel::<bool>();
    let (done_tx, done_rx) = mpsc::channel::<Take>();
    let (ready_tx, ready_rx) = mpsc::channel::<Result<(), String>>();

    std::thread::spawn(move || {
        let build = || -> Result<_> {
            let host = cpal::default_host();
            let device = host
                .default_input_device()
                .ok_or_else(|| anyhow!("не найден микрофон по умолчанию"))?;
            let supported = device.default_input_config()?;
            let sample_format = supported.sample_format();
            let config: cpal::StreamConfig = supported.into();
            Ok((device, config, sample_format))
        };

        let (device, config, sample_format) = match build() {
            Ok(v) => v,
            Err(e) => {
                let _ = ready_tx.send(Err(e.to_string()));
                let _ = done_tx.send(Take::default());
                return;
            }
        };

        let buffer = Arc::new(std::sync::Mutex::new(Vec::<f32>::with_capacity(
            TARGET_RATE as usize * 30,
        )));
        let mut dm = Downmix::new(config.sample_rate, config.channels);
        let buf_cb = buffer.clone();
        let level_cb = level.clone();

        let mut on_samples = move |data: &[f32]| {
            let peak = data.iter().fold(0.0f32, |m, s| m.max(s.abs()));
            // Плавное затухание, иначе индикатор дёргается.
            let prev = level_cb.get();
            level_cb.set(if peak > prev { peak } else { prev * 0.85 });

            if let Ok(mut b) = buf_cb.lock() {
                dm.push(data, &mut b);
            }
        };

        let err_fn = |e: cpal::Error| match e.kind() {
            // Перегрузка звуковой системы. Все 14 случаев, которые удалось
            // сопоставить с историей, пришлись на сам запуск микрофона.
            cpal::ErrorKind::Xrun => log::warn!("заминка звуковой системы при записи"),
            _ => log::error!("ошибка потока записи: {e}"),
        };
        let mut converted = Vec::new();
        let stream = match sample_format {
            cpal::SampleFormat::F32 => device.build_input_stream(
                config,
                move |data: &[f32], _: &_| on_samples(data),
                err_fn,
                None,
            ),
            cpal::SampleFormat::I16 => device.build_input_stream(
                config,
                move |data: &[i16], _: &_| {
                    converted.clear();
                    converted.extend(data.iter().map(|s| *s as f32 / i16::MAX as f32));
                    on_samples(&converted)
                },
                err_fn,
                None,
            ),
            cpal::SampleFormat::U16 => device.build_input_stream(
                config,
                move |data: &[u16], _: &_| {
                    converted.clear();
                    converted.extend(data.iter().map(|s| (*s as f32 - 32768.0) / 32768.0));
                    on_samples(&converted)
                },
                err_fn,
                None,
            ),
            other => {
                let _ = ready_tx.send(Err(format!("неподдерживаемый формат сэмплов: {other:?}")));
                let _ = done_tx.send(Take::default());
                return;
            }
        };

        let stream = match stream.and_then(|s| s.play().map(|_| s)) {
            Ok(s) => s,
            Err(e) => {
                let _ = ready_tx.send(Err(format!("не удалось открыть микрофон: {e}")));
                let _ = done_tx.send(Take::default());
                return;
            }
        };

        let _ = ready_tx.send(Ok(()));
        // The callback only captures audio. Feed inference from this recording
        // thread, in bounded 100 ms messages, while retaining the original PCM.
        let mut denoise = denoise;
        let mut sent = 0;
        let keep = loop {
            if denoise.is_none() {
                break stop_rx.recv().unwrap_or(false);
            }
            match stop_rx.recv_timeout(std::time::Duration::from_millis(20)) {
                Ok(keep) => break keep,
                Err(mpsc::RecvTimeoutError::Disconnected) => break false,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
            if let Some(cleaner) = denoise.as_mut() {
                let fresh = buffer
                    .lock()
                    .map(|b| {
                        let end =
                            sent + (b.len() - sent) / crate::denoise::CHUNK * crate::denoise::CHUNK;
                        let fresh = b[sent..end].to_vec();
                        sent = end;
                        fresh
                    })
                    .unwrap_or_default();
                for chunk in fresh.chunks(crate::denoise::CHUNK) {
                    if !cleaner.push(chunk.to_vec()) {
                        break;
                    }
                }
                if !cleaner.is_active() {
                    denoise = None;
                }
            }
        };
        drop(stream);
        level.set(0.0);

        let samples = buffer
            .lock()
            .map(|mut b| std::mem::take(&mut *b))
            .unwrap_or_default();
        if !keep {
            drop(denoise);
            let _ = done_tx.send(Take::default());
            return;
        }
        let take = if let Some(mut cleaner) = denoise {
            for chunk in samples[sent..].chunks(crate::denoise::CHUNK) {
                if !cleaner.push(chunk.to_vec()) {
                    break;
                }
            }
            let raw = samples.clone();
            Take {
                samples: cleaner.finish(samples),
                raw: Some(raw),
            }
        } else {
            Take { samples, raw: None }
        };
        let _ = done_tx.send(take);
    });

    match ready_rx.recv() {
        Ok(Ok(())) => Ok(Recording {
            stop_tx,
            done_rx,
            started: std::time::Instant::now(),
            level: level_out,
            last_sound: std::time::Instant::now(),
        }),
        Ok(Err(e)) => Err(anyhow!(e)),
        Err(_) => Err(anyhow!("поток записи не запустился")),
    }
}

/// WAV 16 кГц моно 16 бит — принимается и Groq, и whisper.cpp без конвертации.
pub fn to_wav(samples: &[f32]) -> Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: TARGET_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut cursor = std::io::Cursor::new(Vec::<u8>::new());
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec)?;
        for s in samples {
            writer.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
        }
        writer.finalize()?;
    }
    Ok(cursor.into_inner())
}

pub fn duration_secs(samples: &[f32]) -> f32 {
    samples.len() as f32 / TARGET_RATE as f32
}

/// Читает WAV и приводит к 16 кГц моно — для режима замера.
pub fn read_wav(path: &str) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::open(path)?;
    let spec = reader.spec();
    anyhow::ensure!(
        spec.sample_rate > 0,
        "в WAV указана нулевая частота дискретизации"
    );
    anyhow::ensure!(spec.channels > 0, "в WAV указано ноль каналов");

    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample.saturating_sub(1))) as f32;
            reader
                .samples::<i32>()
                .map(|r| r.map(|s| s as f32 * scale))
                .collect::<std::result::Result<Vec<_>, _>>()?
        }
    };

    if spec.sample_rate == TARGET_RATE && spec.channels == 1 {
        return Ok(raw);
    }
    let mut dm = Downmix::new(spec.sample_rate, spec.channels);
    let mut out = Vec::new();
    dm.push(&raw, &mut out);
    dm.finish(&mut out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::Downmix;
    use std::time::Duration;

    #[test]
    fn upsampling_preserves_duration() {
        let mut downmix = Downmix::new(8_000, 1);
        let mut output = Vec::new();
        downmix.push(&[0.0; 8_000], &mut output);
        downmix.finish(&mut output);
        assert_eq!(output.len(), 16_000);
    }

    /// Громкость тона `freq` после приведения к 16 кГц, в децибелах к исходной.
    fn tone_gain_db(rate: u32, freq: f32) -> f32 {
        let input: Vec<f32> = (0..rate)
            .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / rate as f32).sin())
            .collect();
        let mut downmix = Downmix::new(rate, 1);
        let mut out = Vec::new();
        for part in input.chunks(437) {
            downmix.push(part, &mut out);
        }
        downmix.finish(&mut out);
        let body = &out[1_000..out.len() - 1_000];
        let rms = (body.iter().map(|v| v * v).sum::<f32>() / body.len() as f32).sqrt();
        20.0 * (rms * std::f32::consts::SQRT_2).max(1e-9).log10()
    }

    /// Всё, что выше 8 кГц, обязано исчезнуть, а не лечь поверх речи.
    #[test]
    fn resampling_keeps_speech_and_removes_aliases() {
        for rate in [44_100, 48_000, 96_000] {
            for freq in [300.0, 3_000.0, 6_500.0] {
                let gain = tone_gain_db(rate, freq);
                assert!(
                    gain.abs() < 0.5,
                    "{rate}: {freq} Гц ослаблен до {gain:.1} дБ"
                );
            }
            for freq in [9_000.0, 10_000.0, 14_000.0] {
                let gain = tone_gain_db(rate, freq);
                assert!(gain < -50.0, "{rate}: {freq} Гц остался на {gain:.1} дБ");
            }
        }
    }

    #[test]
    fn resampling_does_not_depend_on_block_size_and_keeps_length() {
        let input: Vec<f32> = (0..44_100).map(|i| (i as f32 * 0.05).sin()).collect();
        let run = |block: usize| {
            let mut downmix = Downmix::new(44_100, 1);
            let mut out = Vec::new();
            for part in input.chunks(block) {
                downmix.push(part, &mut out);
            }
            downmix.finish(&mut out);
            out
        };
        let whole = run(input.len());
        assert_eq!(whole.len(), 16_000);
        assert_eq!(whole, run(1));
        assert_eq!(whole, run(512));
    }

    /// Сколько аудио теряется между нажатием клавиши и первым сэмплом.
    ///
    /// Поток записи открывается заново на каждую диктовку, и всё сказанное до
    /// первого колбэка в запись не попадает. Число нужно, чтобы решать, стоит
    /// ли держать поток открытым постоянно: это убирает потерю, но оставляет
    /// значок микрофона в строке меню горящим всё время.
    ///
    /// Меряется без правок в рабочем коде: сравнивается реальное время от
    /// вызова `start` до остановки с длиной полученной записи.
    ///
    /// Запуск: cargo test --offline --bin llm-dict открытие_микрофона -- --ignored --nocapture
    /// macOS спросит доступ к микрофону у тестового бинарника — один раз.
    #[test]
    #[ignore = "нужен микрофон и разрешение на запись"]
    fn открытие_микрофона_не_теряет_начало_фразы() {
        const RUNS: usize = 5;
        const HOLD: Duration = Duration::from_millis(600);
        let mut opened = Vec::new();
        let mut lost = Vec::new();

        for run in 0..RUNS {
            let level = std::sync::Arc::new(super::Level::default());
            let started = std::time::Instant::now();
            let rec = match super::start(level, false) {
                Ok(rec) => rec,
                Err(e) => panic!("микрофон не открылся: {e}"),
            };
            opened.push(started.elapsed());
            std::thread::sleep(HOLD);

            let before_finish = std::time::Instant::now();
            let samples = rec.finish().samples;
            let captured = super::duration_secs(&samples);
            // Запись покрывает промежуток от первого колбэка до остановки.
            // Всё остальное — потери на открытие устройства.
            let window = (before_finish - started).as_secs_f32();
            lost.push((window - captured).max(0.0));
            println!(
                "прогон {}: открытие {:?}, записано {captured:.3} с из {window:.3} с",
                run + 1,
                opened[run]
            );
        }

        let median = |v: &mut Vec<Duration>| {
            v.sort();
            v[v.len() / 2]
        };
        let median_lost = {
            lost.sort_by(|a, b| a.total_cmp(b));
            lost[lost.len() / 2]
        };
        println!(
            "\nмедиана: открытие потока {:?}, потеряно в начале {:.0} мс",
            median(&mut opened),
            median_lost * 1000.0
        );
        assert!(
            median_lost < HOLD.as_secs_f32(),
            "замер не сошёлся: потеря больше самого удержания"
        );
    }
}
