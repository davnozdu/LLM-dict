//! Локальное распознавание GigaAM v3 и v4 (e2e CTC и RNN-T) через ONNX Runtime.
//!
//! Модель отдаёт сразу оформленный текст: с пунктуацией, заглавными буквами
//! и числами цифрами. Отдельного прохода языковой моделью ради знаков
//! препинания она не требует.
//!
//! Версии отличаются только именами файлов и ограничением декодера, которое
//! лежит в `config.json`: у v3 три токена на кадр, у v4 десять. Интерфейсы
//! ONNX (768 каналов энкодера, 320 в предикторе, 1025 токенов у e2e RNN-T)
//! совпадают, поэтому движок у них общий.

use anyhow::{bail, Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;

/// Файлы модели в папке, куда её скачал `models::download`.
pub const MODEL_FILE: &str = "v3_e2e_ctc.int8.onnx";
pub const VOCAB_FILE: &str = "v3_e2e_ctc_vocab.txt";
pub const RNNT_ENCODER_FILE: &str = "v3_e2e_rnnt_encoder.int8.onnx";
pub const RNNT_DECODER_FILE: &str = "v3_e2e_rnnt_decoder.int8.onnx";
pub const RNNT_JOINT_FILE: &str = "v3_e2e_rnnt_joint.int8.onnx";
pub const RNNT_VOCAB_FILE: &str = "v3_e2e_rnnt_vocab.txt";

/// GigaAM v4: имена файлов другие, интерфейсы ONNX те же. Энкодер общий с
/// raw-головой, а у e2e — свои декодер и joint, поэтому их имена и скачиваются.
pub const V4_RNNT_ENCODER_FILE: &str = "v4_rnnt_encoder.int8.onnx";
pub const V4_RNNT_DECODER_FILE: &str = "v4_rnnt_e2e_decoder.int8.onnx";
pub const V4_RNNT_JOINT_FILE: &str = "v4_rnnt_e2e_joint.int8.onnx";
pub const V4_RNNT_VOCAB_FILE: &str = "v4_rnnt_e2e_vocab.txt";
pub const V4_CTC_FILE: &str = "v4_ctc.int8.onnx";
pub const V4_CTC_VOCAB_FILE: &str = "v4_ctc_e2e_vocab.txt";
/// Параметры модели, в том числе ограничение декодера RNN-T.
pub const CONFIG_FILE: &str = "config.json";

/// Препроцессор из onnx-asr: считает те самые лог-мел-признаки, на которых
/// модель обучалась. Лежит в бинарнике — 44 КБ, а свой расчёт мел-фильтров
/// был бы лишним риском. Происхождение и лицензия — в `assets/README.md`.
const PREPROCESSOR: &[u8] = include_bytes!("../assets/gigaam_v3.onnx");

/// Меньше одного окна анализа препроцессор не переварит.
/// Известные названия, которые модель часто пишет русскими буквами. Здесь нет
/// созвучных обычным русским словам (Cursor, Signal, Redis): такие можно
/// добавить в личный словарь.
const COMMON_TERMS: &str = include_str!("../assets/terms.txt");
const MIN_SAMPLES: usize = 320;

/// Имена файлов своей версии. Версии различаются только ими: интерфейсы
/// ONNX совпадают (768 каналов энкодера, 320 в предикторе, 1025 токенов у
/// e2e RNN-T), поэтому движок один на обе.
struct Files {
    encoder: &'static str,
    decoder: &'static str,
    joint: &'static str,
    rnnt_vocab: &'static str,
    ctc: &'static str,
    ctc_vocab: &'static str,
    ctc_output: &'static str,
}

impl Files {
    /// Версию видно по файлам: каталог скачивает только свою.
    fn detect(dir: &Path) -> Self {
        if dir.join(V4_RNNT_ENCODER_FILE).is_file()
            || dir.join(V4_CTC_FILE).is_file()
            || dir.join(crate::gigaam_native::WEIGHTS_FILE).is_file()
        {
            Self {
                encoder: V4_RNNT_ENCODER_FILE,
                decoder: V4_RNNT_DECODER_FILE,
                joint: V4_RNNT_JOINT_FILE,
                rnnt_vocab: V4_RNNT_VOCAB_FILE,
                ctc: V4_CTC_FILE,
                ctc_vocab: V4_CTC_VOCAB_FILE,
                ctc_output: "e2e_log_probs",
            }
        } else {
            Self {
                encoder: RNNT_ENCODER_FILE,
                decoder: RNNT_DECODER_FILE,
                joint: RNNT_JOINT_FILE,
                rnnt_vocab: RNNT_VOCAB_FILE,
                ctc: MODEL_FILE,
                ctc_vocab: VOCAB_FILE,
                ctc_output: "log_probs",
            }
        }
    }
}

/// Сколько токенов разрешено на кадр. У v3 в `config.json` три, у v4 десять:
/// с меньшим значением v4 теряет слова на длинных фразах. Без файла настроек
/// (установка прежней версии) остаётся прежнее поведение.
fn max_tokens_per_step(dir: &Path) -> usize {
    const DEFAULT: usize = 3;
    let Ok(text) = std::fs::read_to_string(dir.join(CONFIG_FILE)) else {
        return DEFAULT;
    };
    let Ok(config) = serde_json::from_str::<serde_json::Value>(&text) else {
        log::warn!("config.json модели GigaAM не разобрался, беру {DEFAULT} токена на кадр");
        return DEFAULT;
    };
    config
        .get("max_tokens_per_step")
        .and_then(|value| value.as_u64())
        .filter(|value| *value > 0)
        .map(|value| value as usize)
        .unwrap_or(DEFAULT)
}

pub struct GigaAm {
    /// Препроцессор ONNX нужен только пути через ONNX Runtime: свой движок
    /// считает признаки сам.
    preprocessor: Option<Session>,
    model: AcousticModel,
    vocab: Vocab,
    /// Сколько токенов разрешено на кадр в RNN-T. У v3 три, у v4 десять;
    /// значение лежит в `config.json` рядом с весами.
    max_tokens: usize,
    /// Имя выхода CTC: у v4 в одном файле две головы, raw и e2e, и нам нужна
    /// вторая — она отдаёт пунктуацию и числа.
    ctc_output: &'static str,
    formatter: Option<crate::gigaam_format::Formatter>,
}

enum AcousticModel {
    Ctc(Session),
    Rnnt(Box<Rnnt>),
    /// Свой движок на C (`native/gigaam`): веса через mmap, без ONNX Runtime.
    Native(crate::gigaam_native::Native),
}

struct Rnnt {
    encoder: Session,
    decoder: Session,
    joint: Session,
}

/// Жадное декодирование transducer: blank переводит на следующий кадр,
/// остальные токены (включая повторы) остаются в тексте. После `max_tokens`
/// токенов кадр меняется принудительно, как в onnx-asr. Ограничение берётся
/// из `config.json` модели: у v3 это три, у v4 — десять, и меньшее значение
/// срезало бы часть текста. refresh сообщает декодеру, что предыдущий токен
/// принят и нужно обновить prediction/LSTM.
fn greedy_rnnt(
    frames: usize,
    blank: usize,
    max_tokens: usize,
    mut next: impl FnMut(usize, usize, bool) -> Result<usize>,
) -> Result<Vec<usize>> {
    let mut ids = Vec::new();
    let mut previous = blank;
    let mut refresh = true;
    for frame in 0..frames {
        for _ in 0..max_tokens {
            let token = next(frame, previous, refresh)?;
            refresh = token != blank;
            if token == blank {
                break;
            }
            ids.push(token);
            previous = token;
        }
    }
    Ok(ids)
}

impl Rnnt {
    fn transcribe(
        &mut self,
        features: Tensor<f32>,
        lengths: Tensor<i64>,
        vocab: &Vocab,
        max_tokens: usize,
    ) -> Result<Vec<usize>> {
        let outputs = self.encoder.run(ort::inputs![
            "audio_signal" => features,
            "length" => lengths
        ])?;
        let (shape, encoded) = outputs["encoded"].try_extract_tensor::<f32>()?;
        let (_, lengths) = outputs["encoded_len"].try_extract_tensor::<i32>()?;
        if shape.len() != 3 || shape[0] != 1 || shape[1] != 768 || shape[2] < 0 {
            bail!("неожиданная размерность энкодера RNN-T: {shape:?}");
        }
        let steps = shape[2] as usize;
        let frames = *lengths.first().context("нет длины выхода RNN-T")?;
        if frames < 0 || frames as usize > steps {
            bail!("неверная длина выхода RNN-T: {frames}, кадров: {steps}");
        }
        let mut h = vec![0.0f32; 320];
        let mut c = vec![0.0f32; 320];
        let mut prediction = Vec::new();
        // Алгоритм и имена ONNX-тензоров сверены с onnx-asr (MIT),
        // src/onnx_asr/models/gigaam.py; см. assets/README.md.
        greedy_rnnt(
            frames as usize,
            vocab.blank,
            max_tokens,
            |frame, previous, refresh| {
                if refresh {
                    let decoded = self.decoder.run(ort::inputs![
                        "x" => Tensor::from_array((vec![1, 1], vec![previous as i64]))?,
                        "h.1" => Tensor::from_array((vec![1, 1, 320], h.clone()))?,
                        "c.1" => Tensor::from_array((vec![1, 1, 320], c.clone()))?
                    ])?;
                    let (shape, data) = decoded["dec"].try_extract_tensor::<f32>()?;
                    if shape.as_ref() != [1, 1, 320] {
                        bail!("неожиданная размерность декодера RNN-T: {shape:?}");
                    }
                    prediction = data.to_vec();
                    h = decoded["h"].try_extract_tensor::<f32>()?.1.to_vec();
                    c = decoded["c"].try_extract_tensor::<f32>()?.1.to_vec();
                }
                // Энкодер отдаёт [batch, channel, time], joint принимает один
                // кадр [1, 768, 1]. prediction транспонирован в [1, 320, 1].
                let frame_data: Vec<f32> = (0..768).map(|ch| encoded[ch * steps + frame]).collect();
                let joint = self.joint.run(ort::inputs![
                    "enc" => Tensor::from_array((vec![1, 768, 1], frame_data))?,
                    "dec" => Tensor::from_array((vec![1, 320, 1], prediction.clone()))?
                ])?;
                let (_, logits) = joint["joint"].try_extract_tensor::<f32>()?;
                if logits.len() != vocab.tokens.len() {
                    bail!("выход joint RNN-T не соответствует словарю");
                }
                // В случае равных вероятностей, как numpy.argmax, берём первый.
                let token =
                    logits.iter().enumerate().fold(
                        0,
                        |best, (i, value)| {
                            if *value > logits[best] {
                                i
                            } else {
                                best
                            }
                        },
                    );
                Ok(token)
            },
        )
    }
}

/// Словарь модели: токен по индексу плюс индекс пустого кадра.
pub struct Vocab {
    pub tokens: Vec<String>,
    pub blank: usize,
}

/// Разбирает словарь формата «токен пробел индекс».
///
/// `▁` в начале токена у SentencePiece означает границу слова, поэтому
/// заменяется на пробел прямо при чтении — дальше словарь хранит уже готовые
/// куски текста.
pub fn parse_vocab(text: &str) -> Result<Vocab> {
    let mut tokens = Vec::new();
    let mut blank = None;
    for line in text.lines().filter(|l| !l.is_empty()) {
        // Индекс отделяется последним пробелом: сам токен пробел содержать
        // может, а вот разрезание по первому его бы испортило.
        let (token, id) = line
            .rsplit_once(' ')
            .ok_or_else(|| anyhow::anyhow!("строка словаря без индекса: {line}"))?;
        let id: usize = id
            .parse()
            .with_context(|| format!("нечисловой индекс в словаре: {line}"))?;
        if id != tokens.len() {
            bail!(
                "словарь идёт не подряд: после {} ожидался {id}",
                tokens.len()
            );
        }
        if token == "<blk>" {
            blank = Some(id);
        }
        tokens.push(token.replace('\u{2581}', " "));
    }
    let blank = blank.ok_or_else(|| anyhow::anyhow!("в словаре нет токена <blk>"))?;
    Ok(Vocab { tokens, blank })
}

/// Жадный разбор выхода CTC: по кадру берётся самый вероятный класс, повторы
/// схлопываются, пустые кадры выбрасываются.
pub fn greedy_ctc(log_probs: &[f32], classes: usize, blank: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut prev = blank;
    for frame in log_probs.chunks_exact(classes) {
        // При равных вероятностях берём первый класс — как numpy.argmax и как
        // жадный декодер RNN-T ниже. `max_by` вернул бы последний, и выбор
        // зависел бы от того, какой движок стоит в настройках.
        let best = frame.iter().enumerate().fold(
            0,
            |best, (i, value)| {
                if *value > frame[best] {
                    i
                } else {
                    best
                }
            },
        );
        if best != blank && best != prev {
            out.push(best);
        }
        prev = best;
    }
    out
}

/// Склеивает токены в текст.
///
/// Служебный `<unk>` выбрасывается: им модель помечает то, чего не разобрала,
/// и в тексте у пользователя ему делать нечего.
///
/// В словаре пробел приклеен к началу слова, поэтому перед знаком препинания
/// он оказывается лишним: «мир .» вместо «мир.». Лишние пробелы убираются,
/// но перед открывающей кавычкой или скобкой пробел остаётся — иначе она
/// прилипает к предыдущему слову.
pub fn assemble(tokens: &[&str]) -> String {
    const OPENERS: [char; 7] = ['«', '„', '“', '"', '(', '[', '{'];

    let joined: String = tokens.iter().filter(|t| **t != "<unk>").copied().collect();
    let mut out = String::with_capacity(joined.len());
    let mut chars = joined.chars().peekable();
    while let Some(c) = chars.next() {
        if c == ' ' {
            let keep = matches!(chars.peek(), Some(&next) if next.is_alphanumeric() || next == '_' || OPENERS.contains(&next));
            if !keep || out.is_empty() {
                continue;
            }
        }
        out.push(c);
    }
    out
}

impl GigaAm {
    /// Загружает модель из папки, куда её скачал каталог.
    pub fn load(dir: &Path) -> Result<Self> {
        let files = Files::detect(dir);
        // Своему движку ONNX-файлы не нужны: у его модели в каталоге их нет.
        let native_path = dir.join(crate::gigaam_native::WEIGHTS_FILE);
        let has_onnx = dir.join(files.encoder).is_file();
        let rnnt = has_onnx || native_path.is_file();
        let vocab_path = dir.join(if rnnt {
            files.rnnt_vocab
        } else {
            files.ctc_vocab
        });
        let vocab = parse_vocab(
            &std::fs::read_to_string(&vocab_path)
                .with_context(|| format!("не прочитать {}", vocab_path.display()))?,
        )?;

        // Свой движок берётся, когда рядом лежит его файл весов (пока только
        // у v4 RNN-T). Не открылся — остаётся путь через ONNX Runtime, если
        // ONNX-файлы есть; у модели своего движка их нет, и ошибка уходит наверх.
        if native_path.is_file() {
            match crate::gigaam_native::Native::load(&native_path) {
                Ok(native) => {
                    return Ok(Self {
                        preprocessor: None,
                        model: AcousticModel::Native(native),
                        vocab,
                        max_tokens: max_tokens_per_step(dir),
                        ctc_output: files.ctc_output,
                        formatter: None,
                    })
                }
                Err(e) if !has_onnx => return Err(e),
                Err(e) => log::warn!("{e:#}; распознаю через ONNX Runtime"),
            }
        }

        let preprocessor = Session::builder()?
            .commit_from_memory(PREPROCESSOR)
            .context("не собрать препроцессор GigaAM")?;
        let load = |name: &str| -> Result<Session> {
            let path = dir.join(name);
            Session::builder()?
                .commit_from_file(&path)
                .with_context(|| format!("не загрузить {}", path.display()))
        };
        let model = if rnnt {
            AcousticModel::Rnnt(Box::new(Rnnt {
                encoder: load(files.encoder)?,
                decoder: load(files.decoder)?,
                joint: load(files.joint)?,
            }))
        } else {
            AcousticModel::Ctc(load(files.ctc)?)
        };

        Ok(Self {
            preprocessor: Some(preprocessor),
            model,
            vocab,
            max_tokens: max_tokens_per_step(dir),
            ctc_output: files.ctc_output,
            formatter: None,
        })
    }

    pub fn drop_formatter(&mut self) {
        self.formatter = None;
    }

    pub fn format(&mut self, text: &str, margin: f32) -> String {
        use crate::gigaam_format::{self, Formatter};
        if !text.chars().any(gigaam_format::is_russian_letter) {
            return text.to_owned();
        }
        let spec = &crate::models::GIGAAM_FORMATTER;
        if spec.is_installed() {
            let result = (|| {
                if self.formatter.is_none() {
                    self.formatter = Some(Formatter::load(&spec.dir())?);
                }
                self.formatter.as_mut().unwrap().format(text, margin)
            })();
            match result {
                Ok(formatted) => return formatted,
                Err(e) => log::warn!("оформление GigaAM: {e:#}"),
            }
        } else {
            self.drop_formatter();
        }
        gigaam_format::capitalize_sentences(text)
    }

    /// Распознаёт запись 16 кГц, моно. `terms` — слова личного словаря, они
    /// подсказываются только своему движку.
    pub fn transcribe(&mut self, samples: &[f32], terms: &[String]) -> Result<String> {
        if samples.len() < MIN_SAMPLES {
            bail!("запись слишком короткая для распознавания");
        }

        if let AcousticModel::Native(native) = &mut self.model {
            let encoded = native.encode(samples)?;
            let vocab = &self.vocab.tokens;
            if crate::beam::Transducer::blank(&encoded) >= vocab.len() {
                bail!("файл весов GigaAM не соответствует словарю");
            }
            let text = |ids: Vec<usize>| {
                let tokens: Vec<&str> = ids.iter().map(|&id| vocab[id].as_str()).collect();
                assemble(&tokens)
            };
            let hot = crate::beam::Hotwords::new(
                terms.iter().map(String::as_str),
                COMMON_TERMS.lines(),
                vocab,
            );
            return Ok(text(crate::beam::search(&encoded, &hot, self.max_tokens)));
        }
        let preprocessor = self
            .preprocessor
            .as_mut()
            .context("нет препроцессора GigaAM")?;

        // Признаки считает отдельная сессия, поэтому её выход надо скопировать:
        // дальше заимствование препроцессора закончится, а данные нужны.
        let (features, feature_lengths) = {
            let samples_len = samples.len() as i64;
            let outputs = preprocessor.run(ort::inputs![
                "waveforms" => Tensor::from_array((vec![1, samples_len], samples.to_vec()))?,
                "waveforms_lens" => Tensor::from_array((vec![1], vec![samples_len]))?
            ])?;
            let (shape, data) = outputs["features"].try_extract_tensor::<f32>()?;
            let (_, lens) = outputs["features_lens"].try_extract_tensor::<i64>()?;
            (
                Tensor::from_array((shape.to_vec(), data.to_vec()))?,
                Tensor::from_array((vec![1], lens.to_vec()))?,
            )
        };

        let ids = match &mut self.model {
            AcousticModel::Ctc(model) => {
                let outputs = model.run(ort::inputs![
                    "features" => features,
                    "feature_lengths" => feature_lengths
                ])?;
                let (shape, log_probs) = outputs[self.ctc_output].try_extract_tensor::<f32>()?;
                let classes = *shape
                    .last()
                    .context("модель вернула тензор без размерности")?
                    as usize;
                if classes != self.vocab.tokens.len() {
                    bail!("выход CTC не соответствует словарю");
                }
                greedy_ctc(log_probs, classes, self.vocab.blank)
            }
            AcousticModel::Rnnt(model) => {
                model.transcribe(features, feature_lengths, &self.vocab, self.max_tokens)?
            }
            AcousticModel::Native(_) => unreachable!("свой движок разобран выше"),
        };
        let tokens: Vec<&str> = ids
            .iter()
            .map(|&id| self.vocab.tokens[id].as_str())
            .collect();
        Ok(assemble(&tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rnnt_blank_не_меняет_prediction_а_повтор_сохраняется() {
        let mut calls = Vec::new();
        let mut answers = [1, 3, 3, 1, 3].into_iter();
        let ids = greedy_rnnt(3, 3, 3, |frame, previous, refresh| {
            calls.push((frame, previous, refresh));
            Ok(answers.next().unwrap())
        })
        .unwrap();
        assert_eq!(ids, [1, 1]);
        assert_eq!(
            calls,
            [
                (0, 3, true),
                (0, 1, true),
                (1, 1, false),
                (2, 1, false),
                (2, 1, true)
            ]
        );
    }

    #[test]
    fn rnnt_ограничивает_токены_и_передаёт_ошибки() {
        let ids = greedy_rnnt(2, 3, 3, |_, _, refresh| {
            assert!(refresh);
            Ok(1)
        })
        .unwrap();
        assert_eq!(ids, [1; 6]);
        assert!(greedy_rnnt(1, 3, 3, |_, _, _| bail!("ошибка ONNX")).is_err());
        assert!(greedy_rnnt(0, 3, 3, |_, _, _| panic!("нет кадров"))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn словарь_читается_с_подчёркиванием_как_пробелом() {
        let v = parse_vocab("<unk> 0\n▁ 1\n▁и 2\n. 3\n<blk> 4\n").unwrap();
        assert_eq!(v.tokens[1], " ");
        assert_eq!(v.tokens[2], " и");
        assert_eq!(v.tokens[3], ".");
        assert_eq!(v.blank, 4, "пустой кадр ищется по токену <blk>");
    }

    /// Словарь индексируется напрямую номером класса, поэтому дыры в
    /// нумерации превратили бы соседние токены в чужие буквы.
    #[test]
    fn словарь_с_пропущенным_индексом_отвергается() {
        assert!(parse_vocab("а 0\nб 2\n<blk> 3\n").is_err());
    }

    #[test]
    fn повторы_схлопываются_а_пустые_кадры_выбрасываются() {
        // Три класса, пустой — второй. Кадры: а, а, пусто, а, б.
        let frames = [
            [0.9, 0.1, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 0.1, 0.9],
            [0.9, 0.1, 0.0],
            [0.1, 0.9, 0.0],
        ];
        let flat: Vec<f32> = frames.iter().flatten().copied().collect();
        assert_eq!(greedy_ctc(&flat, 3, 2), vec![0, 0, 1]);
    }

    #[test]
    fn при_равных_вероятностях_берётся_первый_класс() {
        // Так же поступает numpy.argmax и жадный декодер RNN-T. Иначе выход
        // зависел бы от того, какой движок стоит в настройках.
        let frames = [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]];
        let flat: Vec<f32> = frames.iter().flatten().copied().collect();
        assert_eq!(greedy_ctc(&flat, 3, 2), vec![0]);
    }

    #[test]
    fn пробелы_перед_знаками_препинания_убираются() {
        // Так выглядит выход модели: пробел приклеен к началу каждого слова.
        let text = assemble(&[" Привет", " мир", ".", " Как", " дела", "?"]);
        assert_eq!(text, "Привет мир. Как дела?");
    }

    /// Отступление от эталонной реализации onnx-asr: там пробел выкидывается
    /// перед любым незначащим символом, и открывающая кавычка приклеивается
    /// к предыдущему слову — «часть«Как избежать».
    #[test]
    fn пробел_перед_открывающей_кавычкой_остаётся() {
        let text = assemble(&[" часть", " «", "Как", " избежать", "»"]);
        assert_eq!(text, "часть «Как избежать»");
    }

    /// Нераспознанный кусок модель помечает служебным токеном, и вставлять
    /// его пользователю в текст нельзя — это не то, что он сказал.
    #[test]
    fn служебный_токен_не_попадает_в_текст() {
        assert_eq!(assemble(&[" сло", "<unk>", "во"]), "слово");
    }

    /// Случайно задетая клавиша даёт запись в доли секунды, и она не должна
    /// ронять распознавание — ни паникой, ни ошибкой.
    #[test]
    #[ignore = "нужна скачанная модель"]
    fn короткая_запись_не_ломает_распознавание() {
        let spec = crate::models::find("gigaam-v3-e2e-ctc-int8").expect("модели нет в каталоге");
        assert!(spec.is_installed(), "модель не скачана");
        let mut model = GigaAm::load(&spec.dir()).expect("не загрузить модель");

        for сэмплов in [MIN_SAMPLES, 480, 1600, 8000] {
            let тишина = vec![0.0f32; сэмплов];
            let text = model
                .transcribe(&тишина, &[])
                .unwrap_or_else(|e| panic!("{сэмплов} сэмплов: {e}"));
            println!("{сэмплов} сэмплов → «{text}»");
        }
    }

    /// Проверка всей цепочки на настоящей записи: препроцессор, модель,
    /// словарь. Требует скачанной модели и файла с речью, поэтому по
    /// умолчанию пропускается.
    ///
    /// Запуск: LLM_DICT_TEST_WAV=запись.wav LLM_DICT_TEST_TEXT='что сказано' \
    ///         cargo test распознаёт_запись -- --ignored --nocapture
    #[test]
    #[ignore = "нужна скачанная модель и файл с речью"]
    fn распознаёт_запись_целиком() {
        let wav = std::env::var("LLM_DICT_TEST_WAV").expect("LLM_DICT_TEST_WAV не задан");
        let expected = std::env::var("LLM_DICT_TEST_TEXT").expect("LLM_DICT_TEST_TEXT не задан");
        let model_id = std::env::var("LLM_DICT_TEST_MODEL")
            .unwrap_or_else(|_| "gigaam-v3-e2e-ctc-int8".into());
        let spec = crate::models::find(&model_id).expect("модели нет в каталоге");
        let dir = std::env::var_os("LLM_DICT_TEST_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| spec.dir());
        let samples = crate::audio::read_wav(&wav).expect("не прочитать запись");
        let mut model = GigaAm::load(&dir).expect("не загрузить модель");
        let started = std::time::Instant::now();
        let text = model
            .transcribe(&samples, &[])
            .expect("распознавание не удалось");

        println!("{model_id}: {:?}; распознано: {text}", started.elapsed());
        // Второй вызов должен начать с чистого состояния LSTM.
        assert_eq!(model.transcribe(&samples, &[]).unwrap(), text);
        assert_eq!(text, expected);
    }

    /// Замер подсказок словаря на своём движке. LLM_DICT_BENCH_DIR — папка с
    /// парами .wav и .txt. Подсказываются слова, в которых жадный разбор ошибся
    /// (по одному на запись), и посторонние термины, которых в речи нет.
    #[test]
    #[ignore = "замер: нужны модель на своём движке и LLM_DICT_BENCH_DIR"]
    fn подсказки_словаря_помогают_и_не_вредят() {
        use crate::quality::{normalize, wer};
        let id = std::env::var("LLM_DICT_TEST_MODEL").unwrap_or("gigaam-dev-rnnt-c".into());
        let spec = crate::models::find(&id).expect("модели нет в каталоге");
        let mut model = GigaAm::load(&spec.dir()).expect("не загрузить модель");
        let foreign: Vec<String> = "Kubernetes, GitHub, коммит, деплой, Telegram, промпт, Docker, \
            фронтенд, бэкенд, релиз, Claude, токен, репозиторий, Ollama, рефакторинг"
            .split(", ")
            .map(str::to_owned)
            .collect();
        let mut cases = Vec::new();
        for entry in std::fs::read_dir(std::env::var("LLM_DICT_BENCH_DIR").unwrap()).unwrap() {
            let wav = entry.unwrap().path();
            if wav.extension().is_some_and(|e| e == "wav") {
                let text = std::fs::read_to_string(wav.with_extension("txt")).unwrap();
                let samples = crate::audio::read_wav(&wav.to_string_lossy()).unwrap();
                cases.push((samples, normalize(&text)));
            }
        }
        let (mut words, mut greedy, mut plain, mut hinted, mut alien) = (0, 0, 0, 0, 0);
        let (mut missed, mut found, mut changed) = (0, 0, 0);
        let mut spent = [0.0f64; 2];
        for (samples, truth) in &cases {
            let t = std::time::Instant::now();
            let base = model.transcribe(samples, &[]).unwrap();
            spent[0] += t.elapsed().as_secs_f64();
            if let AcousticModel::Native(native) = &mut model.model {
                let ids = native.transcribe(samples, model.max_tokens).unwrap();
                let tokens: Vec<&str> = ids
                    .iter()
                    .map(|&i| model.vocab.tokens[i].as_str())
                    .collect();
                greedy += wer(truth, &normalize(&assemble(&tokens))).0;
            }
            let heard = normalize(&base);
            words += truth.len();
            plain += wer(truth, &heard).0;
            let t = std::time::Instant::now();
            let text = model.transcribe(samples, &foreign).unwrap();
            spent[1] += t.elapsed().as_secs_f64();
            alien += wer(truth, &normalize(&text)).0;
            if text != base {
                changed += 1;
                println!("посторонние термины:\n  {base}\n  {text}");
            }
            let miss = truth
                .iter()
                .find(|w| w.chars().count() >= 5 && !heard.contains(w));
            let Some(miss) = miss else {
                hinted += wer(truth, &heard).0;
                continue;
            };
            missed += 1;
            let mut terms = foreign.clone();
            terms.push(miss.clone());
            let text = normalize(&model.transcribe(samples, &terms).unwrap());
            found += usize::from(text.contains(miss));
            hinted += wer(truth, &text).0;
        }
        let rate = |e: usize| 100.0 * e as f64 / words as f64;
        println!(
            "записей {}, слов {words}\nодин вариант {:.2}%\nбез словаря {:.2}%, {:.0} мс\nпосторонние термины {:.2}%, \
             {:.0} мс, изменено записей {changed}\nнужный термин {:.2}%, найдено {found} из {missed}",
            cases.len(), rate(greedy), rate(plain), spent[0] * 1e3 / cases.len() as f64, rate(alien),
            spent[1] * 1e3 / cases.len() as f64, rate(hinted),
        );
    }
}
