//! Каталог локальных моделей и их загрузка.
//!
//! Модели весят сотни мегабайт, поэтому в бандл они не кладутся: приложение
//! качает выбранную модель в Application Support и держит её там.

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

/// Какой движок распознаёт речь.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Engine {
    /// OpenAI-совместимое облако: Groq и всё, что говорит на том же протоколе.
    Cloud,
    /// NVIDIA Parakeet TDT через ONNX Runtime.
    ///
    /// Псевдоним `Whisper` оставлен намеренно: локального whisper.cpp больше
    /// нет, и без него настройка со старым значением не прочиталась бы —
    /// сбросив заодно всё остальное. Такие конфиги молча переезжают сюда.
    #[serde(alias = "Whisper")]
    Parakeet,
    /// GigaAM v3 и v4 (e2e CTC и RNN-T) через ONNX Runtime: только русский и
    /// английский, зато на русском заметно точнее Parakeet и сам расставляет
    /// знаки препинания. Считается своим кодом — см. `gigaam.rs`.
    GigaAm,
    /// tinyasr: маленькие многоязычные модели Zipformer2 со своим движком и
    /// своим форматом весов, без ONNX Runtime. Русский, английский и
    /// украинский в одной модели весом 32 МБ. Считается библиотекой из
    /// GitHub — см. `tinyasr_asr.rs`.
    TinyAsr,
    /// Локальная языковая модель через llama.cpp. Не распознаёт речь —
    /// обрабатывает уже распознанный текст, поэтому в списке движков
    /// распознавания (`ALL`) её нет.
    Llm,
}

impl Engine {
    pub fn label(self) -> &'static str {
        match self {
            Engine::Cloud => "Groq (облако)",
            Engine::Parakeet => "Parakeet (локально)",
            Engine::GigaAm => "GigaAM (локально)",
            Engine::TinyAsr => "tinyasr (локально)",
            Engine::Llm => "Локальная языковая модель",
        }
    }

    pub fn is_local(self) -> bool {
        !matches!(self, Engine::Cloud)
    }

    pub const ALL: [Engine; 4] = [
        Engine::Cloud,
        Engine::GigaAm,
        Engine::TinyAsr,
        Engine::Parakeet,
    ];
}

pub struct ModelFile {
    pub name: &'static str,
    pub url: &'static str,
    /// Ожидаемый размер. Нужен и для прогресса, и чтобы отличить докачанный
    /// файл от оборванного.
    pub size: u64,
}

const V4_BASE: ModelFile = ModelFile {
    name: crate::gigaam_native::WEIGHTS_FILE,
    url: concat!(
        "https://huggingface.co/davnozdubv/gigaam-v4-rnnt-c/resolve/",
        "9123fb7f45878479e57200e207c7b483e82f7dc4/gigaam_v4.gamc"
    ),
    size: 250_668_416,
};
const V4_VOCAB: ModelFile = ModelFile {
    name: crate::gigaam::V4_RNNT_VOCAB_FILE,
    url: concat!(
        "https://huggingface.co/davnozdubv/gigaam-v4-rnnt-c/resolve/",
        "9123fb7f45878479e57200e207c7b483e82f7dc4/v4_rnnt_e2e_vocab.txt"
    ),
    size: 9_982,
};
const V4_CONFIG: ModelFile = ModelFile {
    name: crate::gigaam::CONFIG_FILE,
    url: concat!(
        "https://huggingface.co/davnozdubv/gigaam-v4-rnnt-c/resolve/",
        "9123fb7f45878479e57200e207c7b483e82f7dc4/config.json"
    ),
    size: 136,
};
pub struct ModelSpec {
    pub id: &'static str,
    pub engine: Engine,
    pub title: &'static str,
    pub note: &'static str,
    pub files: &'static [ModelFile],
}

impl ModelSpec {
    pub fn total_size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    pub fn dir(&self) -> PathBuf {
        models_dir().join(self.id)
    }

    /// Модель считается установленной, когда все файлы на месте и нужного
    /// размера: оборванная закачка иначе выглядела бы как готовая.
    pub fn is_installed(&self) -> bool {
        self.files.iter().all(|f| {
            std::fs::metadata(self.dir().join(f.name))
                .map(|m| m.len() == f.size)
                .unwrap_or(false)
        })
    }

    pub fn remove(&self) -> Result<()> {
        let dir = self.dir();
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        Ok(())
    }
}

/// Модель правки русской диктовки GigaAM. Ревизия закреплена: новая версия
/// модели на Hugging Face попадает в приложение только сменой ревизии здесь.
/// Если меняются файлы модели, меняется и `id`: установленной модель считается
/// по размерам файлов, а у переобученной версии они те же, и без новой папки
/// у пользователей молча осталась бы старая модель. Добавленный файл (словарь)
/// `id` не меняет: закачка пропускает уже скачанные файлы нужного размера.
pub static GIGAAM_FORMATTER: ModelSpec = ModelSpec {
    id: "sage-ru-dictation-s5-int8",
    engine: Engine::GigaAm,
    title: "Исправление ошибок GigaAM",
    note: "Дообученная модель sage-fredt5: запятые, регистр, окончания, опечатки и названия латиницей в русской диктовке. Слова не выбрасывает и не подменяет — такие правки отбрасываются.",
    files: &[
        ModelFile {
            name: crate::gigaam_format::ENCODER,
            url: concat!(
                "https://huggingface.co/davnozdubv/sage-ru-dictation-onnx/resolve/",
                "918d6950a22b3678e646ae13c79b10b528587535/encoder_model.int8.onnx"
            ),
            size: 45_036_678,
        },
        ModelFile {
            name: crate::gigaam_format::DECODER,
            url: concat!(
                "https://huggingface.co/davnozdubv/sage-ru-dictation-onnx/resolve/",
                "918d6950a22b3678e646ae13c79b10b528587535/decoder_model.int8.onnx"
            ),
            size: 154_770_142,
        },
        ModelFile {
            name: "tokenizer.json",
            url: concat!(
                "https://huggingface.co/davnozdubv/sage-ru-dictation-onnx/resolve/",
                "918d6950a22b3678e646ae13c79b10b528587535/tokenizer.json"
            ),
            size: 5_207_982,
        },
        ModelFile {
            name: crate::gigaam_format::LEXICON,
            url: concat!(
                "https://huggingface.co/davnozdubv/sage-ru-dictation-onnx/resolve/",
                "918d6950a22b3678e646ae13c79b10b528587535/ru_lemmas.fst"
            ),
            size: 4_121_487,
        },
    ],
};

pub static CATALOG: &[ModelSpec] = &[
    ModelSpec {
        id: "gigaam-v3-e2e-ctc-int8",
        engine: Engine::GigaAm,
        title: "GigaAM v3 e2e CTC (int8)",
        note: "Только русский и английский, зато на русском ошибается втрое реже \
               Parakeet и сама ставит знаки препинания. Самая быстрая из локальных.",
        files: &[
            ModelFile {
                name: "v3_e2e_ctc.int8.onnx",
                url: concat!(
                    "https://huggingface.co/istupakov/gigaam-v3-onnx/resolve/",
                    "322c3b29492673eb7d0b434bfa9dfb8653e34d02/v3_e2e_ctc.int8.onnx"
                ),
                size: 224_893_347,
            },
            ModelFile {
                name: "v3_e2e_ctc_vocab.txt",
                url: concat!(
                    "https://huggingface.co/istupakov/gigaam-v3-onnx/resolve/",
                    "322c3b29492673eb7d0b434bfa9dfb8653e34d02/v3_e2e_ctc_vocab.txt"
                ),
                size: 2_007,
            },
        ],
    },
    ModelSpec {
        id: "gigaam-v3-e2e-rnnt-int8",
        engine: Engine::GigaAm,
        title: "GigaAM v3 e2e RNN-T (int8)",
        note: "Русская диктовка с пунктуацией и числами. В тестах разработчиков \
               в среднем точнее CTC; последовательный декодер может работать медленнее.",
        files: &[
            ModelFile {
                name: "v3_e2e_rnnt_encoder.int8.onnx",
                url: concat!(
                    "https://huggingface.co/istupakov/gigaam-v3-onnx/resolve/",
                    "322c3b29492673eb7d0b434bfa9dfb8653e34d02/v3_e2e_rnnt_encoder.int8.onnx"
                ),
                size: 224_570_477,
            },
            ModelFile {
                name: "v3_e2e_rnnt_decoder.int8.onnx",
                url: concat!(
                    "https://huggingface.co/istupakov/gigaam-v3-onnx/resolve/",
                    "322c3b29492673eb7d0b434bfa9dfb8653e34d02/v3_e2e_rnnt_decoder.int8.onnx"
                ),
                size: 1_159_170,
            },
            ModelFile {
                name: "v3_e2e_rnnt_joint.int8.onnx",
                url: concat!(
                    "https://huggingface.co/istupakov/gigaam-v3-onnx/resolve/",
                    "322c3b29492673eb7d0b434bfa9dfb8653e34d02/v3_e2e_rnnt_joint.int8.onnx"
                ),
                size: 687_791,
            },
            ModelFile {
                name: "v3_e2e_rnnt_vocab.txt",
                url: concat!(
                    "https://huggingface.co/istupakov/gigaam-v3-onnx/resolve/",
                    "322c3b29492673eb7d0b434bfa9dfb8653e34d02/v3_e2e_rnnt_vocab.txt"
                ),
                size: 13_354,
            },
        ],
    },
    // GigaAM v4: тот же движок и те же интерфейсы ONNX, что у v3, поэтому в
    // коде хватает определения версии по именам файлов (см. `gigaam::Files`).
    // Отдельная запись, а не замена v3: установленной модель считается по
    // размерам файлов, и у уже скачанных v3 они не совпадают с новыми.
    ModelSpec {
        id: "gigaam-v4-e2e-rnnt-int8",
        engine: Engine::GigaAm,
        title: "GigaAM v4 e2e RNN-T (int8)",
        note: "Новое поколение: пунктуация, заглавные и числа от самой модели. \
               По замерам разработчиков заметно точнее v3 на живой речи \
               (среднее 5.99% против 9.51%). Считает быстрее, чем v3 RNN-T.",
        files: &[
            ModelFile {
                name: crate::gigaam::V4_RNNT_ENCODER_FILE,
                url: concat!(
                    "https://huggingface.co/istupakov/gigaam-v4-onnx/resolve/main",
                    "/v4_rnnt_encoder.int8.onnx"
                ),
                size: 246_558_713,
            },
            ModelFile {
                name: crate::gigaam::V4_RNNT_DECODER_FILE,
                url: concat!(
                    "https://huggingface.co/istupakov/gigaam-v4-onnx/resolve/main",
                    "/v4_rnnt_e2e_decoder.int8.onnx"
                ),
                size: 2_156_586,
            },
            ModelFile {
                name: crate::gigaam::V4_RNNT_JOINT_FILE,
                url: concat!(
                    "https://huggingface.co/istupakov/gigaam-v4-onnx/resolve/main",
                    "/v4_rnnt_e2e_joint.int8.onnx"
                ),
                size: 695_687,
            },
            ModelFile {
                name: crate::gigaam::V4_RNNT_VOCAB_FILE,
                url: concat!(
                    "https://huggingface.co/istupakov/gigaam-v4-onnx/resolve/main",
                    "/v4_rnnt_e2e_vocab.txt"
                ),
                size: 9_982,
            },
            // Без него декодер ограничился бы тремя токенами на кадр вместо
            // десяти и терял бы слова на длинных фразах.
            ModelFile {
                name: crate::gigaam::CONFIG_FILE,
                url: concat!(
                    "https://huggingface.co/istupakov/gigaam-v4-onnx/resolve/main",
                    "/config.json"
                ),
                size: 136,
            },
        ],
    },
    // Та же GigaAM v4 на своём движке на C (`native/gigaam`): веса одним
    // файлом через mmap, без ONNX Runtime. Отдельная запись, а не лишний файл
    // у ONNX-версии: установленной модель считается по полному набору файлов,
    // и у тех, кто уже скачал ONNX-версию, она внезапно стала бы «не
    // скачанной». Файлы закреплены на ревизии репозитория; веса получены из
    // ONNX-экспорта скриптом `tools/gigaam_export.py`.
    ModelSpec {
        id: "gigaam-v4-e2e-rnnt-c",
        engine: Engine::GigaAm,
        title: "GigaAM v4 e2e RNN-T (свой движок)",
        note: "Та же модель v4, но на своём движке на C без ONNX Runtime. Веса \
               читаются прямо из файла: память процесса +1 МБ вместо +425 МБ, \
               и при нехватке памяти они не уходят в своп. Распознаёт на пятую \
               часть быстрее, текст тот же.",
        files: &[V4_BASE, V4_VOCAB, V4_CONFIG],
    },
    ModelSpec {
        id: crate::gigaam_dev::ID,
        engine: Engine::GigaAm,
        title: "GigaAM-Dev (свой движок)",
        note: "Для русской диктовки с английскими IT-терминами. Использует веса установленной GigaAM v4 на C, если они есть. Работает независимо от неё.",
        // GAMC ставим последним: для сборки нужны обе головы.
        files: &[V4_VOCAB, V4_CONFIG, crate::gigaam_dev::DECODER, crate::gigaam_dev::JOINT, V4_BASE],
    },
    // tinyasr: движок свой, веса свои — общих файлов с ONNX-моделями нет.
    // Адреса закреплены на коммите: библиотека берётся из той же ревизии, и
    // подмена весов под тем же именем иначе прошла бы незамеченной (модель
    // считается установленной по размерам файлов).
    //
    // Лицензия модели — GPL-3.0-or-later: приложение с ней распространяется
    // под GPLv3, поэтому в заметке это сказано прямо.
    ModelSpec {
        id: "tinyasr-en-ru-uk",
        engine: Engine::TinyAsr,
        title: "tinyasr en-ru-uk (int4)",
        note: "Русский, английский и украинский в одной модели на 32 МБ — в шесть раз \
               меньше GigaAM и в двадцать раз меньше Parakeet. Пунктуация, заглавные \
               и числа от самой модели, таймстемпы по словам. Лицензия GPLv3.",
        files: &[
            ModelFile {
                name: crate::tinyasr_asr::MODEL_FILE,
                url: concat!(
                    "https://raw.githubusercontent.com/dkaraush/tinyasr/",
                    "5144cc9dc6251fc6f451d59f3431e1664ab07fc3/models/en-ru-uk.tzf.gz"
                ),
                size: 33_400_935,
            },
            ModelFile {
                name: crate::tinyasr_asr::VAD_FILE,
                url: concat!(
                    "https://raw.githubusercontent.com/dkaraush/tinyasr/",
                    "5144cc9dc6251fc6f451d59f3431e1664ab07fc3/models/silero_vad.onnx.gz"
                ),
                size: 1_936_861,
            },
        ],
    },
    ModelSpec {
        id: "parakeet-tdt-0.6b-v3-int8",
        engine: Engine::Parakeet,
        title: "Parakeet TDT 0.6B v3 (int8)",
        note: "25 языков с автоопределением, включая русский. \
               Считает только реальную длину записи, поэтому на коротких фразах отвечает быстро.",
        files: &[
            ModelFile {
                name: "encoder-model.int8.onnx",
                url: concat!(
                    "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main",
                    "/encoder-model.int8.onnx"
                ),
                size: 652_183_999,
            },
            ModelFile {
                name: "decoder_joint-model.int8.onnx",
                url: concat!(
                    "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main",
                    "/decoder_joint-model.int8.onnx"
                ),
                size: 18_202_004,
            },
            ModelFile {
                name: "vocab.txt",
                url: concat!(
                    "https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/resolve/main",
                    "/vocab.txt"
                ),
                size: 93_939,
            },
        ],
    },
    // Fluid Speech Pro — та же архитектура, что у Parakeet TDT v3 (FastConformer),
    // и тот же словарь: `vocab.txt` совпадает с истюпаковским байт в байт,
    // поэтому своего кода движок не требует, хватает записи в каталоге.
    //
    // Веса лежат отдельными файлами `.data` — это выгрузка ONNX Runtime с
    // внешними данными. Среда выполнения подхватывает их сама, если файлы
    // лежат рядом с графом модели, поэтому в списке они есть: без них
    // `encoder-model.int8.onnx` весит один мегабайт и не работает.
    ModelSpec {
        id: "fluid-speech-pro-int8",
        engine: Engine::Parakeet,
        title: "Fluid Speech Pro 0.6B (int8)",
        note: "Свежая модель того же движка: на чешском и английском в среднем \
               на 15–20% меньше ошибок, чем у Parakeet v3, и так же 25 языков \
               с автоопределением. Русский знает хуже GigaAM. Весит больше.",
        files: &[
            ModelFile {
                name: "encoder-model.int8.onnx",
                url: concat!(
                    "https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-onnx/resolve/main",
                    "/encoder-model.int8.onnx"
                ),
                size: 955_592,
            },
            ModelFile {
                name: "encoder-model.int8.onnx.data",
                url: concat!(
                    "https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-onnx/resolve/main",
                    "/encoder-model.int8.onnx.data"
                ),
                size: 745_971_712,
            },
            ModelFile {
                name: "decoder_joint-model.int8.onnx",
                url: concat!(
                    "https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-onnx/resolve/main",
                    "/decoder_joint-model.int8.onnx"
                ),
                size: 8_586,
            },
            ModelFile {
                name: "decoder_joint-model.int8.onnx.data",
                url: concat!(
                    "https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-onnx/resolve/main",
                    "/decoder_joint-model.int8.onnx.data"
                ),
                size: 53_817_344,
            },
            ModelFile {
                name: "vocab.txt",
                url: concat!(
                    "https://huggingface.co/FluidVoice-Labs/fluid-speech-pro-onnx/resolve/main",
                    "/vocab.txt"
                ),
                size: 93_939,
            },
        ],
    },
];

/// Языковые модели для локальной обработки текста.
///
/// Отобраны замером на реальных диктовках: в каталог попали только те, что
/// в среднем приближают текст к результату облачной модели. Проверенные и
/// отвергнутые — Gemma 3, EuroLLM, Ministral — портили текст чаще, чем
/// улучшали, и здесь их нет намеренно.
pub static LLM_CATALOG: &[ModelSpec] = &[
    ModelSpec {
        id: "gemma-4-e2b-q4",
        engine: Engine::Llm,
        title: "Gemma 4 E2B (Q4_K_M)",
        note: "Лучшая по качеству правки: на замере десять реплик из сорока шести \
               исправила ровно так же, как облачная модель. Около 3 ГБ памяти.",
        files: &[ModelFile {
            name: "gemma-4-e2b-q4.gguf",
            url: concat!(
                "https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/",
                "0314792d7f1f7e229411f620751375812bb9faf2/gemma-4-E2B-it-Q4_K_M.gguf"
            ),
            size: 3_106_738_272,
        }],
    },
    ModelSpec {
        id: "qwen3-4b-q4",
        engine: Engine::Llm,
        title: "Qwen3 4B (Q4_K_M)",
        note: "Чуть слабее Gemma 4 и вдвое медленнее, но осторожнее: реже меняет \
               то, что менять не следовало. Около 2.8 ГБ памяти.",
        files: &[ModelFile {
            name: "qwen3-4b-q4.gguf",
            url: concat!(
                "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/",
                "22c9fc8a8c7700b76a1789366280a6a5a1ad1120/Qwen3-4B-Q4_K_M.gguf"
            ),
            size: 2_497_281_312,
        }],
    },
    ModelSpec {
        id: "qwen3-1.7b-q6",
        engine: Engine::Llm,
        title: "Qwen3 1.7B (Q6_K)",
        note: "Для машин, где памяти жалко: около 1.9 ГБ. Правит заметно меньше, \
               зато почти не портит.",
        files: &[ModelFile {
            name: "qwen3-1.7b-q6.gguf",
            url: concat!(
                "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/",
                "d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q6_K.gguf"
            ),
            size: 1_417_755_200,
        }],
    },
];

pub fn find(id: &str) -> Option<&'static ModelSpec> {
    CATALOG.iter().chain(LLM_CATALOG).find(|m| m.id == id)
}

pub fn models_dir() -> PathBuf {
    crate::config::config_dir().join("models")
}

/// Состояние закачки, за которым следит интерфейс.
#[derive(Default)]
pub struct Progress {
    pub downloaded: AtomicU64,
    pub total: AtomicU64,
    pub cancel: AtomicBool,
}

impl Progress {
    pub fn fraction(&self) -> f32 {
        let total = self.total.load(Ordering::Relaxed);
        if total == 0 {
            return 0.0;
        }
        self.downloaded.load(Ordering::Relaxed) as f32 / total as f32
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

/// Качает недостающие файлы модели. Уже скачанные пропускает, оборванные
/// перекачивает целиком — докачка по диапазонам у зеркал HuggingFace
/// работает не всегда, а тихо получить обрезанный файл хуже, чем подождать.
pub fn download(spec: &ModelSpec, progress: Arc<Progress>) -> Result<()> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(download_async(spec, &progress))
}

/// Отмена проверяется и при отсутствии байтов от сервера. Таймаут считается
/// заново для каждого чтения, поэтому большая загрузка не ограничена целиком.
async fn interruptible<F: std::future::Future>(
    future: F,
    progress: &Progress,
    timeout: std::time::Duration,
) -> Result<F::Output> {
    let mut future = std::pin::pin!(future);
    let deadline = std::time::Instant::now() + timeout;
    loop {
        if progress.cancel.load(Ordering::Relaxed) {
            bail!("загрузка отменена");
        }
        let remaining = deadline
            .checked_duration_since(std::time::Instant::now())
            .ok_or_else(|| anyhow!("сервер загрузки не передаёт данные"))?;
        let poll = remaining.min(std::time::Duration::from_millis(100));
        if let Ok(result) = tokio::time::timeout(poll, future.as_mut()).await {
            if progress.cancel.load(Ordering::Relaxed) {
                bail!("загрузка отменена");
            }
            return Ok(result);
        }
    }
}

async fn download_async(spec: &ModelSpec, progress: &Progress) -> Result<()> {
    let dir = spec.dir();
    std::fs::create_dir_all(&dir).with_context(|| format!("mkdir {}", dir.display()))?;
    progress.total.store(spec.total_size(), Ordering::Relaxed);
    progress.downloaded.store(0, Ordering::Relaxed);
    let timeout = std::time::Duration::from_secs(30);
    let client = reqwest::Client::builder()
        .connect_timeout(timeout)
        .user_agent(concat!("LLM-dict/", env!("CARGO_PKG_VERSION")))
        .build()?;
    for file in spec.files {
        if progress.cancel.load(Ordering::Relaxed) {
            bail!("загрузка отменена");
        }
        let target = dir.join(file.name);
        let done = std::fs::metadata(&target).map(|m| m.len()).unwrap_or(0);
        if file.size > 0 && done == file.size {
            progress.downloaded.fetch_add(file.size, Ordering::Relaxed);
            continue;
        }
        // Изменяем только временную копию. Исходная v4 может быть открыта через mmap.
        let dev = spec.id == crate::gigaam_dev::ID;
        let mut out = tempfile::NamedTempFile::new_in(&dir)?;
        let shared = dev && [V4_BASE.name, V4_CONFIG.name, V4_VOCAB.name].contains(&file.name);
        let base = models_dir().join("gigaam-v4-e2e-rnnt-c").join(file.name);
        if shared && std::fs::metadata(&base).is_ok_and(|m| m.len() == file.size) {
            std::fs::copy(base, out.path())?;
            progress.downloaded.fetch_add(file.size, Ordering::Relaxed);
        } else {
            let mut resp = interruptible(client.get(file.url).send(), progress, timeout)
                .await??
                .error_for_status()?;
            let mut got = 0u64;
            while let Some(bytes) = interruptible(resp.chunk(), progress, timeout).await?? {
                got += bytes.len() as u64;
                if file.size > 0 && got > file.size {
                    bail!("{}: сервер передал больше ожидаемого размера", file.name);
                }
                out.write_all(&bytes)?;
                progress
                    .downloaded
                    .fetch_add(bytes.len() as u64, Ordering::Relaxed);
            }
            if file.size > 0 && got != file.size {
                bail!("{}: получено {} байт вместо {}", file.name, got, file.size);
            }
        }
        if dev && file.name == V4_BASE.name {
            crate::gigaam_dev::convert(out.as_file_mut(), &dir)?;
        }
        out.as_file().sync_all()?;
        if progress.cancel.load(Ordering::Relaxed) {
            bail!("загрузка отменена");
        }
        out.persist(&target).map_err(|e| e.error)?;
    }
    if !spec.is_installed() {
        bail!("после загрузки часть файлов модели отсутствует");
    }
    Ok(())
}

pub fn human_size(bytes: u64) -> String {
    const MB: f64 = 1024.0 * 1024.0;
    let mb = bytes as f64 / MB;
    if mb >= 1024.0 {
        format!("{:.1} ГБ", mb / 1024.0)
    } else {
        format!("{mb:.0} МБ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stalled_download_can_be_cancelled_or_time_out() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let progress = Arc::new(Progress::default());
        let cancel = progress.clone();
        let worker = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            cancel.cancel();
        });
        let error = rt
            .block_on(interruptible(
                std::future::pending::<()>(),
                &progress,
                std::time::Duration::from_secs(1),
            ))
            .unwrap_err();
        worker.join().unwrap();
        assert!(error.to_string().contains("отменена"));
        let error = rt
            .block_on(interruptible(
                std::future::pending::<()>(),
                &Progress::default(),
                std::time::Duration::from_millis(10),
            ))
            .unwrap_err();
        assert!(error.to_string().contains("не передаёт"));
    }

    /// Настройки, сделанные до удаления whisper.cpp, должны читаться.
    ///
    /// Без псевдонима serde отказался бы разобрать `"Whisper"`, и приложение
    /// молча сбросило бы все настройки к значениям по умолчанию — вместе с
    /// сочетаниями клавиш и действиями.
    #[test]
    fn старый_выбор_whisper_переезжает_на_parakeet() {
        let engine: Engine = serde_json::from_str("\"Whisper\"").expect("должно читаться");
        assert_eq!(engine, Engine::Parakeet);
    }

    #[test]
    fn гигаам_читается_из_настроек() {
        let engine: Engine = serde_json::from_str("\"GigaAm\"").unwrap();
        assert_eq!(engine, Engine::GigaAm);
    }

    /// У каждого локального движка своя загрузка, и модель одного движка в
    /// другом не заработает: перепутанный движок в каталоге означал бы
    /// падение при загрузке.
    #[test]
    fn модель_гигаам_числится_за_своим_движком() {
        let spec = find("gigaam-v3-e2e-ctc-int8").expect("модели нет в каталоге");
        assert_eq!(spec.engine, Engine::GigaAm);
        let names: Vec<&str> = spec.files.iter().map(|f| f.name).collect();
        assert!(
            names.contains(&crate::gigaam::MODEL_FILE),
            "нет файла модели"
        );
        assert!(names.contains(&crate::gigaam::VOCAB_FILE), "нет словаря");
    }

    #[test]
    fn каталог_rnnt_содержит_все_файлы_движка() {
        let spec = find("gigaam-v3-e2e-rnnt-int8").unwrap();
        assert_eq!(spec.engine, Engine::GigaAm);
        let names: Vec<_> = spec.files.iter().map(|f| f.name).collect();
        for name in [
            crate::gigaam::RNNT_ENCODER_FILE,
            crate::gigaam::RNNT_DECODER_FILE,
            crate::gigaam::RNNT_JOINT_FILE,
            crate::gigaam::RNNT_VOCAB_FILE,
        ] {
            assert!(names.contains(&name), "в каталоге нет {name}");
        }
    }

    /// v4 отличается от v3 только именами файлов, и каталог должен содержать
    /// ровно то, что ищет `gigaam::Files`, — вместе с `config.json`, из
    /// которого берётся ограничение декодера.
    #[test]
    fn каталог_v4_содержит_все_файлы_движка() {
        let spec = find("gigaam-v4-e2e-rnnt-int8").expect("модели нет в каталоге");
        assert_eq!(spec.engine, Engine::GigaAm);
        let names: Vec<&str> = spec.files.iter().map(|f| f.name).collect();
        for name in [
            crate::gigaam::V4_RNNT_ENCODER_FILE,
            crate::gigaam::V4_RNNT_DECODER_FILE,
            crate::gigaam::V4_RNNT_JOINT_FILE,
            crate::gigaam::V4_RNNT_VOCAB_FILE,
            crate::gigaam::CONFIG_FILE,
        ] {
            assert!(names.contains(&name), "в каталоге нет {name}");
        }
    }

    /// Своему движку нужны веса, словарь и `config.json` (без него декодер
    /// ограничился бы тремя токенами на кадр) — и ничего из ONNX.
    #[test]
    fn каталог_своего_движка_v4_содержит_все_файлы() {
        let spec = find("gigaam-v4-e2e-rnnt-c").expect("модели нет в каталоге");
        assert_eq!(spec.engine, Engine::GigaAm);
        let names: Vec<&str> = spec.files.iter().map(|f| f.name).collect();
        assert_eq!(
            names,
            [
                crate::gigaam_native::WEIGHTS_FILE,
                crate::gigaam::V4_RNNT_VOCAB_FILE,
                crate::gigaam::CONFIG_FILE,
            ]
        );
    }

    /// tinyasr — третий движок, и его файлы каталог обязан скачивать целиком:
    /// модель без VAD библиотека не загрузит.
    #[test]
    fn каталог_tinyasr_содержит_все_файлы_движка() {
        let spec = find("tinyasr-en-ru-uk").expect("модели нет в каталоге");
        assert_eq!(spec.engine, Engine::TinyAsr);
        let names: Vec<&str> = spec.files.iter().map(|f| f.name).collect();
        for name in [crate::tinyasr_asr::MODEL_FILE, crate::tinyasr_asr::VAD_FILE] {
            assert!(names.contains(&name), "в каталоге нет {name}");
        }
    }

    #[test]
    fn паракит_читается_как_прежде() {
        let engine: Engine = serde_json::from_str("\"Parakeet\"").unwrap();
        assert_eq!(engine, Engine::Parakeet);
    }

    /// Fluid Speech Pro грузится тем же `parakeet_rs::ParakeetTDT`, а он ищет в
    /// папке ровно эти имена. Внешние `.data` обязательны: без них граф весит
    /// килобайты и сессия не создаётся.
    #[test]
    fn каталог_fluid_содержит_файлы_движка_parakeet() {
        let spec = find("fluid-speech-pro-int8").expect("модели нет в каталоге");
        assert_eq!(spec.engine, Engine::Parakeet);
        let names: Vec<&str> = spec.files.iter().map(|f| f.name).collect();
        for name in [
            "encoder-model.int8.onnx",
            "encoder-model.int8.onnx.data",
            "decoder_joint-model.int8.onnx",
            "decoder_joint-model.int8.onnx.data",
            "vocab.txt",
        ] {
            assert!(names.contains(&name), "в каталоге нет {name}");
        }
    }

    /// Идентификаторы в каталоге уникальны: по ним ищется папка модели,
    /// и совпадение означало бы, что две модели пишут в одно место.
    #[test]
    fn идентификаторы_моделей_уникальны() {
        let mut ids: Vec<&str> = CATALOG.iter().chain(LLM_CATALOG).map(|m| m.id).collect();
        let count = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), count, "в каталоге повторяются идентификаторы");
    }
}
