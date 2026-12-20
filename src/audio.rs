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

pub struct Recording {
    stop_tx: Sender<bool>,
    done_rx: Receiver<Vec<f32>>,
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
    pub fn finish(self) -> Vec<f32> {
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

/// Приводит поток произвольной частоты и числа каналов к 16 кГц моно
/// усреднением по окну. Для речи этого достаточно, а зависимостей не тянет.
struct Downmix {
    channels: usize,
    ratio: f64,
    pos: f64,
    acc: f32,
    acc_n: u32,
    previous: Option<f32>,
}

impl Downmix {
    fn new(src_rate: u32, channels: u16) -> Self {
        Self {
            channels: channels.max(1) as usize,
            ratio: TARGET_RATE as f64 / src_rate.max(1) as f64,
            pos: 0.0,
            acc: 0.0,
            acc_n: 0,
            previous: None,
        }
    }

    fn push(&mut self, interleaved: &[f32], out: &mut Vec<f32>) {
        for frame in interleaved.chunks(self.channels) {
            let mono = frame.iter().sum::<f32>() / self.channels as f32;
            if self.ratio > 1.0 {
                // Линейная интерполяция при повышении частоты. Число выходных
                // сэмплов определяется отношением частот, в том числе дробным.
                let previous = self.previous.unwrap_or(mono);
                self.pos += self.ratio;
                while self.pos >= 1.0 {
                    self.pos -= 1.0;
                    let t = (1.0 - self.pos / self.ratio) as f32;
                    out.push(previous + (mono - previous) * t);
                }
                self.previous = Some(mono);
                continue;
            }
            self.acc += mono;
            self.acc_n += 1;
            self.pos += self.ratio;
            if self.pos >= 1.0 {
                self.pos -= 1.0;
                out.push(self.acc / self.acc_n as f32);
                self.acc = 0.0;
                self.acc_n = 0;
            }
        }
    }
}

pub fn start(level: Arc<Level>, noise_suppression: bool) -> Result<Recording> {
    let denoise = noise_suppression
        .then(crate::denoise::Stream::start)
        .flatten();
    let level_out = level.clone();
    let (stop_tx, stop_rx) = mpsc::channel::<bool>();
    let (done_tx, done_rx) = mpsc::channel::<Vec<f32>>();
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
                let _ = done_tx.send(Vec::new());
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

        let err_fn = |e| log::error!("ошибка потока записи: {e}");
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
                let _ = done_tx.send(Vec::new());
                return;
            }
        };

        let stream = match stream.and_then(|s| s.play().map(|_| s)) {
            Ok(s) => s,
            Err(e) => {
                let _ = ready_tx.send(Err(format!("не удалось открыть микрофон: {e}")));
                let _ = done_tx.send(Vec::new());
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
            let _ = done_tx.send(Vec::new());
            return;
        }
        let samples = if let Some(mut cleaner) = denoise {
            for chunk in samples[sent..].chunks(crate::denoise::CHUNK) {
                if !cleaner.push(chunk.to_vec()) {
                    break;
                }
            }
            cleaner.finish(samples)
        } else {
            samples
        };
        let _ = done_tx.send(samples);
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
        assert_eq!(output.len(), 16_000);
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
            let samples = rec.finish();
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
