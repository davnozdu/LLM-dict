//! Конфигурация приложения. Хранится в ~/Library/Application Support/LLM-dict/config.toml
//! API-ключ в конфиг НЕ пишется — он живёт в Keychain (см. `secrets`).

use crate::binding::Binding;
use crate::models::Engine;
use crate::provider::Provider;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

pub const KEYCHAIN_SERVICE: &str = "com.davnozdu.llm-dict";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HotKeyMode {
    /// Держим клавишу — пишем, отпустили — распознаём.
    Hold,
    /// Нажали — пишем, нажали ещё раз — распознаём.
    Toggle,
}

/// Что делать с распознанным текстом перед вставкой.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PostMode {
    /// Вставить как есть.
    Raw,
    /// Починить пунктуацию и опечатки, не меняя смысл.
    Correct,
    /// Перевести на целевой язык.
    Translate,
    /// Свой промпт из настроек.
    Custom,
}

impl PostMode {
    pub fn label(self) -> &'static str {
        match self {
            PostMode::Raw => "Без обработки",
            PostMode::Correct => "Корректура",
            PostMode::Translate => "Перевод",
            PostMode::Custom => "Свой промпт",
        }
    }
}

/// Что делает сочетание истории буфера обмена.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClipboardMode {
    /// Нажали — появился список. Выбор мышью или стрелками, Enter кладёт в буфер.
    List,
    /// Окна нет: каждое нажатие подставляет в буфер следующую запись.
    Cycle,
}

impl ClipboardMode {
    pub fn label(self) -> &'static str {
        match self {
            ClipboardMode::List => "Показать список",
            ClipboardMode::Cycle => "Листать нажатиями",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            ClipboardMode::List => {
                "Поверх экрана появляется полупрозрачный список. Стрелки ↑ ↓ или мышь, \
                 Enter — запись уходит в буфер, Esc — закрыть."
            }
            ClipboardMode::Cycle => {
                "Окно не открывается. Каждое нажатие кладёт в буфер следующую запись, \
                 а у курсора видно, какая именно. Через три секунды без нажатий \
                 отсчёт начинается заново."
            }
        }
    }

    pub const ALL: [ClipboardMode; 2] = [ClipboardMode::List, ClipboardMode::Cycle];
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SttConfig {
    /// Очистка микрофона Fast-DPDFNet во время записи, локально.
    pub noise_suppression: bool,
    /// Чем распознавать по умолчанию.
    pub engine: Engine,
    /// Чей адрес стоит в `base_url`. От этого зависит, под каким именем лежит
    /// ключ распознавания: у Groq, Gemini и DeepSeek записи в связке ключей
    /// разные. Пока место было одно, сохранение ключа нового сервиса молча
    /// затирало прежний — вместе с ключом для действий.
    pub provider: Provider,
    /// На что переключиться, если основной движок отказал.
    /// `None` — не переключаться, показать ошибку.
    pub fallback: Option<Engine>,
    /// OpenAI-совместимый эндпоинт. Для локального сервера поменять на http://localhost:...
    pub base_url: String,
    pub model: String,
    /// Код языка или `auto`. Локальные движки его игнорируют: Parakeet
    /// определяет язык сам, GigaAM знает только русский и английский.
    pub language: String,
    /// Подсказка для облачного распознавания: имена, термины, стиль
    /// пунктуации. Локальные движки её не принимают.
    pub prompt: String,
    /// Выбранная локальная модель распознавания.
    ///
    /// Старое поле `whisper_model` из прежних настроек просто игнорируется:
    /// serde пропускает незнакомые ключи, и при первом сохранении оно уйдёт.
    pub parakeet_model: String,
    /// Выбранная модель движка GigaAM.
    pub gigaam_model: String,
    /// Выбранная модель движка tinyasr.
    pub tinyasr_model: String,
    /// Исправлять регистр и пунктуацию в русской диктовке GigaAM.
    pub gigaam_formatting: bool,
    /// Загружать локальную модель при запуске, не дожидаясь первой диктовки.
    pub preload_local: bool,
    /// Нормализованный локальный отпечаток голоса для отсева речи из видео.
    pub voice_profile: Option<Vec<f32>>,
    /// Сходство с отпечатком, ниже которого фраза считается чужой. Имя новое:
    /// у прежнего `voice_threshold` была другая шкала.
    pub speaker_threshold: f32,
    /// Применять профиль к обычным диктовкам.
    pub voice_filter_enabled: bool,
    /// Личный словарь, см. `crate::dictionary`.
    pub dictionary: String,
    /// Пополнять словарь и подбирать пунктуацию по исправлениям.
    pub learn: bool,
    /// Замечать правки в поле, куда вставлена диктовка.
    pub learn_from_field: bool,
    /// Замены, которые уже добавлялись сами: удалённая пользователем не вернётся.
    pub learned: Vec<String>,
    /// Подобранный запас, с которым модель правки меняет текст.
    pub edit_margin: f32,
    /// На скольких проверенных текстах он подбирался.
    pub edit_margin_texts: usize,
    /// Сохранять звук диктовок для проверки качества.
    pub save_samples: bool,
}

impl Default for SttConfig {
    fn default() -> Self {
        Self {
            noise_suppression: false,
            engine: Engine::Cloud,
            provider: Provider::Groq,
            fallback: None,
            base_url: "https://api.groq.com/openai/v1".into(),
            model: "whisper-large-v3-turbo".into(),
            language: "ru".into(),
            prompt: String::new(),
            parakeet_model: "parakeet-tdt-0.6b-v3-int8".into(),
            gigaam_model: "gigaam-v3-e2e-ctc-int8".into(),
            tinyasr_model: "tinyasr-en-ru-uk".into(),
            gigaam_formatting: true,
            preload_local: true,
            voice_profile: None,
            speaker_threshold: crate::voice::DEFAULT_THRESHOLD,
            voice_filter_enabled: false,
            dictionary: String::new(),
            learn: true,
            learn_from_field: false,
            learned: Vec::new(),
            edit_margin: crate::gigaam_format::MIN_EDIT_MARGIN,
            edit_margin_texts: 0,
            save_samples: false,
        }
    }
}

impl SttConfig {
    /// Имя записи, под которым лежит ключ распознавания.
    ///
    /// Пусто — ключ не нужен: локальный Ollama и распознавание на своей машине
    /// обходятся без него.
    pub fn key_account(&self) -> &'static str {
        if self.provider.needs_key() {
            self.provider.key_account()
        } else {
            ""
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmConfig {
    pub base_url: String,
    pub model: String,
    pub mode: PostMode,
    /// Целевой язык для режима «Перевод».
    pub target_language: String,
    pub custom_prompt: String,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            base_url: "https://api.groq.com/openai/v1".into(),
            model: "openai/gpt-oss-120b".into(),
            mode: PostMode::Raw,
            target_language: "English".into(),
            custom_prompt:
                "Перепиши текст в деловом стиле, сохранив смысл. Выведи только результат.".into(),
        }
    }
}

/// Локальная обработка текста.
///
/// Модель выбирается одна на всё приложение, а не на каждое действие: иначе
/// два действия с разными моделями держали бы в памяти обе.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalLlmConfig {
    /// Идентификатор модели из `models::LLM_CATALOG`.
    pub model: String,
    /// Держать модель загруженной постоянно, не дожидаясь первой надобности
    /// и не выгружая по простою. Быстрее отвечает, но всегда занимает память.
    pub keep_loaded: bool,
}

impl Default for LocalLlmConfig {
    fn default() -> Self {
        Self {
            model: "gemma-4-e2b-q4".into(),
            // По умолчанию модель не висит в памяти: у большинства работает
            // облако, и локальная нужна только когда его нет.
            keep_loaded: false,
        }
    }
}

/// Свой OpenAI-совместимый эндпоинт поверх загруженной локальной модели.
///
/// Модель и так живёт в памяти приложения; отдать её другим программам стоит
/// одного потока. Слушаем только 127.0.0.1 — открывать наружу нечего, а
/// доступ по сети означал бы, что любой в той же сети гоняет вашу модель.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub enabled: bool,
    pub port: u16,
    /// Ключ для заголовка `Authorization: Bearer`. Создаётся при первом
    /// включении: пускать без ключа даже на локальный адрес не стоит —
    /// к нему дотянется любая программа на этой машине, включая вкладку
    /// браузера.
    pub api_key: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            // Не 11434 и не 1234: занимать порт Ollama или LM Studio значило бы
            // ссориться с ними за адрес.
            port: 11435,
            api_key: String::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GeneralConfig {
    pub hotkey: Binding,
    pub hotkey_mode: HotKeyMode,
    /// Показывать иконку в доке (иначе только в верхней панели).
    pub show_in_dock: bool,
    /// Звуковые сигналы приложения: начало и конец диктовки, запуск действия,
    /// ошибка. Системный писк от нераспознанного сочетания к ним не относится —
    /// он убирается `swallow_hotkey`.
    pub play_sounds: bool,
    /// Возвращать в буфер обмена то, что там было до вставки.
    pub restore_clipboard: bool,
    /// Сколько записей диктовки показывать.
    pub history_limit: usize,
    /// Сколько дней хранить диктовки на диске. Ноль — не выбрасывать.
    pub history_days: u32,
    /// Предел длины одной диктовки в секундах. Запись оборвётся сама, даже
    /// если клавишу зажали и забыли.
    pub max_recording_secs: u32,
    /// Обрывать запись после стольких секунд тишины. Ноль — не обрывать.
    pub silence_stop_secs: u32,
    /// Показывать маленький индикатор у курсора во время диктовки.
    pub show_overlay: bool,
    /// Вести историю буфера обмена.
    pub clipboard_history: bool,
    /// Сколько дней её хранить. Ноль — не выбрасывать.
    pub clipboard_days: u32,
    /// Сочетание, открывающее окно выбора из истории буфера.
    pub clipboard_hotkey: Binding,
    /// Сочетание, вставляющее последний результат ещё раз. Выручает, когда
    /// фокус ушёл во время диктовки и текст остался только в истории.
    pub paste_last_hotkey: Binding,
    /// Что это сочетание делает: открывает список или листает записи.
    pub clipboard_mode: ClipboardMode,
    /// Сколько последних записей показывать в списке и листать по кругу.
    /// К поиску не относится: он идёт по всей сохранённой истории.
    pub clipboard_recent: usize,
    /// Буфер общий с телефоном. Сама ссылка лежит там же, где ключи.
    pub clipboard_shared: bool,
    /// Проверять обновления при запуске.
    pub check_updates: bool,
    /// Не пропускать обычную клавишу сочетания дальше в систему.
    ///
    /// Без этого программа получает сочетание, которого не знает, и отвечает
    /// системным писком. Модификаторы пропускаются всегда: диктовка обычно
    /// висит на модификаторе, и его проглатывание сломало бы обычные
    /// сочетания вроде ⌘C.
    pub swallow_hotkey: bool,
    /// Набор действий уже создавался: пустой список после этого — выбор
    /// пользователя, а не первый запуск.
    pub actions_initialised: bool,
    pub actions_validation_migrated: bool,
    /// Действия уже переведены на «вставлять сразу». Дальше галочка —
    /// выбор пользователя, и снятую повторно не включаем.
    pub actions_replace_migrated: bool,
    /// Через сколько минут простоя выгружать локальные модели из памяти.
    ///
    /// Правило общее для распознавания и языковой модели: обе живут в одном
    /// потоке и обе занимают гигабайты, разделять им таймеры незачем.
    /// Ноль — не выгружать.
    pub idle_unload_min: u32,
    /// Хранить ключ прямо в файле настроек, минуя Keychain.
    ///
    /// ACL записи в связке ключей привязан к подписи приложения, поэтому при
    /// нестабильной подписи macOS считает каждую сборку новой программой и
    /// переспрашивает пароль. Это запасной путь для таких случаев: файл лежит
    /// в домашнем каталоге и правами защищён слабее связки ключей.
    pub key_in_config: bool,
}

impl Default for GeneralConfig {
    fn default() -> Self {
        Self {
            hotkey: Binding::default(),
            hotkey_mode: HotKeyMode::Hold,
            show_in_dock: false,
            // По умолчанию тихо: приложение работает в фоне и подаёт голос
            // на каждую диктовку — это быстро надоедает.
            play_sounds: false,
            restore_clipboard: true,
            history_limit: 200,
            history_days: 180,
            max_recording_secs: 60,
            silence_stop_secs: 4,
            show_overlay: true,
            clipboard_history: true,
            clipboard_days: 30,
            clipboard_hotkey: Binding::new(Vec::new()),
            paste_last_hotkey: Binding::new(Vec::new()),
            clipboard_mode: ClipboardMode::List,
            clipboard_recent: 10,
            clipboard_shared: false,
            check_updates: true,
            swallow_hotkey: true,
            actions_initialised: false,
            actions_validation_migrated: false,
            actions_replace_migrated: false,
            idle_unload_min: 10,
            key_in_config: false,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Повреждённый исходный файл нельзя затереть значениями по умолчанию.
    #[serde(skip)]
    pub load_error: Option<String>,
    pub general: GeneralConfig,
    pub stt: SttConfig,
    pub llm: LlmConfig,
    pub local_llm: LocalLlmConfig,
    pub server: ServerConfig,
    /// Действия над выделенным текстом со своими сочетаниями клавиш.
    pub actions: Vec<crate::actions::TextAction>,
    /// Заполняется только при включённом `general.key_in_config`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub api_key: String,
    /// Ключи поставщиков, когда они хранятся в файле, а не в связке ключей.
    /// Ключ словаря — имя записи поставщика.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub provider_keys: std::collections::BTreeMap<String, String>,
}

/// Языки: 25 европейских из Parakeet TDT v3 плюс те, что часто нужны и
/// поддерживаются облачным распознаванием. Первым идёт автоопределение.
pub const LANGUAGES: &[(&str, &str)] = &[
    ("auto", "Автоопределение"),
    ("ru", "Русский"),
    ("en", "English"),
    ("uk", "Українська"),
    ("de", "Deutsch"),
    ("fr", "Français"),
    ("es", "Español"),
    ("it", "Italiano"),
    ("pt", "Português"),
    ("nl", "Nederlands"),
    ("pl", "Polski"),
    ("cs", "Čeština"),
    ("sk", "Slovenčina"),
    ("sl", "Slovenščina"),
    ("hr", "Hrvatski"),
    ("bg", "Български"),
    ("ro", "Română"),
    ("hu", "Magyar"),
    ("el", "Ελληνικά"),
    ("sv", "Svenska"),
    ("da", "Dansk"),
    ("fi", "Suomi"),
    ("et", "Eesti"),
    ("lv", "Latviešu"),
    ("lt", "Lietuvių"),
    ("mt", "Malti"),
    ("tr", "Türkçe"),
    ("he", "עברית"),
    ("ar", "العربية"),
    ("zh", "中文"),
    ("ja", "日本語"),
    ("ko", "한국어"),
];

pub fn language_name(code: &str) -> String {
    LANGUAGES
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, name)| name.to_string())
        .unwrap_or_else(|| format!("код «{code}»"))
}

/// Язык не задан — значит автоопределение. Пустую строку из старых конфигов
/// приводим к явному `auto`, чтобы дальше был один вариант вместо двух.
pub fn normalize_language(code: &str) -> &str {
    if code.trim().is_empty() {
        "auto"
    } else {
        code.trim()
    }
}

pub fn config_dir() -> PathBuf {
    directories::ProjectDirs::from("com", "davnozdu", "LLM-dict")
        .map(|d| d.config_dir().to_path_buf())
        .unwrap_or_else(|| PathBuf::from(".").join(".llm-dict"))
}

pub fn config_path() -> PathBuf {
    config_dir().join("config.toml")
}

impl Config {
    /// Copy all saved provider keys before committing the storage preference.
    /// The source is left intact until the new configuration is durable.
    pub fn switch_key_storage(&mut self, in_config: bool) -> Result<()> {
        self.switch_key_storage_with(in_config, secrets::read, secrets::set, Config::save)
    }

    fn switch_key_storage_with(
        &mut self,
        in_config: bool,
        mut read: impl FnMut(&str) -> Result<Option<String>>,
        mut write: impl FnMut(&str, &str) -> Result<()>,
        persist: impl FnOnce(&Config) -> Result<()>,
    ) -> Result<()> {
        if self.general.key_in_config == in_config {
            return Ok(());
        }
        let mut accounts: std::collections::BTreeSet<String> = crate::provider::Provider::ALL
            .iter()
            .filter(|p| p.needs_key())
            .map(|p| p.key_account().to_string())
            .collect();
        accounts.extend(self.provider_keys.keys().cloned());
        if self.general.clipboard_shared {
            accounts.insert(crate::shared_clipboard::ACCOUNT.to_string());
        }
        let mut keys = Vec::new();
        for account in accounts {
            let key = if self.general.key_in_config {
                self.key_for(&account)
            } else {
                read(&account)?.unwrap_or_default()
            };
            keys.push((account, key));
        }
        let mut next = self.clone();
        next.general.key_in_config = in_config;
        next.api_key.clear();
        next.provider_keys.clear();
        for (account, key) in keys {
            if in_config {
                if account == "groq_api_key" {
                    next.api_key = key;
                } else if !key.is_empty() {
                    next.provider_keys.insert(account, key);
                }
            } else {
                write(&account, &key)?;
            }
        }
        persist(&next)?;
        *self = next;
        Ok(())
    }

    pub fn load() -> Self {
        let path = config_path();
        match std::fs::read_to_string(&path) {
            Ok(text) => match toml::from_str(&text) {
                Ok(cfg) => cfg,
                Err(e) => {
                    log::warn!(
                        "не разобрать {}: {e}, беру значения по умолчанию",
                        path.display()
                    );
                    Config {
                        load_error: Some(format!("Повреждён {}: {e}. Исправьте файл и перезапустите приложение; исходник сохранён.", path.display())),
                        ..Config::default()
                    }
                }
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Config::default(),
            Err(e) => {
                log::warn!(
                    "не прочитать {}: {e}, беру значения по умолчанию",
                    path.display()
                );
                Config {
                    load_error: Some(format!(
                        "Не прочитать {}: {e}. Исправьте файл и перезапустите приложение; исходник сохранён.",
                        path.display()
                    )),
                    ..Config::default()
                }
            }
        }
    }

    /// Приводит поля к каноническому виду после чтения с диска.
    pub fn normalized(mut self) -> Self {
        if self.general.key_in_config {
            if let Some(key) = self.provider_keys.remove("groq_api_key") {
                self.api_key = key;
            }
        } else {
            // Ключами управляет Keychain; не оставляем старые копии в файле.
            self.provider_keys.clear();
            self.api_key.clear();
        }
        self.stt.language = normalize_language(&self.stt.language).to_string();
        // Пустой список при первом запуске заполняем набором по умолчанию,
        // а вот осознанно вычищенный трогать нельзя — отсюда флаг.
        if self.actions.is_empty() && !self.general.actions_initialised {
            self.actions = crate::actions::defaults();
            self.general.actions_initialised = true;
        }

        // Прежняя обработка диктовки жила отдельной настройкой. Теперь это
        // обычное действие с галочкой «после диктовки»: два механизма для
        // одного дела только путали. Переносим и выключаем старую.
        if !matches!(self.llm.mode, PostMode::Raw) {
            let mut action = crate::actions::correction_action(crate::provider::Endpoint {
                provider: crate::provider::Provider::Groq,
                base_url_override: if self.llm.base_url
                    == crate::provider::Provider::Groq.default_base_url()
                {
                    String::new()
                } else {
                    self.llm.base_url.clone()
                },
                model: self.llm.model.clone(),
            });
            action.name = format!("{} (перенесено)", self.llm.mode.label());
            if let PostMode::Custom = self.llm.mode {
                action.prompt = self.llm.custom_prompt.clone();
                action.correction_only = false;
            } else if let PostMode::Translate = self.llm.mode {
                action.correction_only = false;
                action.prompt = format!(
                    "Переведи текст пользователя на {}. Выведи только перевод.",
                    self.llm.target_language
                );
            }
            log::info!("прежняя обработка диктовки перенесена в действие");
            self.actions.push(action);
            self.llm.mode = PostMode::Raw;
        }
        if !self.general.actions_validation_migrated {
            let defaults = crate::actions::defaults();
            let answer = crate::actions::answer_action(crate::provider::Endpoint::default());
            for action in &mut self.actions {
                if action.prompt == crate::local_llm::CORRECT_PROMPT
                    || defaults
                        .iter()
                        .any(|a| a.correction_only && a.prompt == action.prompt)
                {
                    action.correction_only = true;
                }
                if action.prompt == answer.prompt {
                    action.require_context = true;
                }
            }
            self.general.actions_validation_migrated = true;
        }
        if !self.general.actions_replace_migrated {
            for action in &mut self.actions {
                action.output = crate::actions::Output::Replace;
            }
            self.general.actions_replace_migrated = true;
        }
        self
    }

    pub fn save(&self) -> Result<()> {
        if let Some(error) = &self.load_error {
            anyhow::bail!("{error}");
        }
        let dir = config_dir();
        std::fs::create_dir_all(&dir).with_context(|| format!("mkdir {}", dir.display()))?;
        let text = toml::to_string_pretty(self)?;
        crate::persistence::atomic_write(&config_path(), text.as_bytes())?;
        Ok(())
    }
}

impl Config {
    /// Читает ключ оттуда, куда его положили настройки.
    pub fn load_api_key(&self) -> String {
        self.key_for(self.stt.key_account())
    }

    /// Ключ поставщика: из файла настроек или из связки ключей — смотря что
    /// выбрано. Раньше действия ходили только в связку и не видели ключ,
    /// положенный в файл.
    pub fn key_for(&self, account: &str) -> String {
        if account.is_empty() {
            return String::new();
        }
        if self.general.key_in_config {
            if account == "groq_api_key" {
                return self.api_key.clone();
            }
            if let Some(key) = self.provider_keys.get(account) {
                return key.clone();
            }
            return String::new();
        }
        secrets::get(account).unwrap_or_default()
    }

    pub fn set_key_for(&mut self, account: &str, value: &str) -> anyhow::Result<()> {
        if account.is_empty() {
            return Ok(());
        }
        if self.general.key_in_config {
            if value.is_empty() || account == "groq_api_key" {
                self.provider_keys.remove(account);
            } else {
                self.provider_keys
                    .insert(account.to_string(), value.to_string());
            }
            if account == "groq_api_key" {
                self.api_key = value.to_string();
            }
            Ok(())
        } else {
            secrets::set(account, value)?;
            self.provider_keys.remove(account);
            if account == "groq_api_key" {
                self.api_key.clear();
            }
            Ok(())
        }
    }
}

/// API-ключ в Keychain. В конфиг и в репозиторий он не попадает.
pub mod secrets {
    use super::KEYCHAIN_SERVICE;
    use anyhow::Result;

    fn entry(account: &str) -> Result<keyring::Entry> {
        Ok(keyring::Entry::new(KEYCHAIN_SERVICE, account)?)
    }

    pub fn get(account: &str) -> Option<String> {
        read(account).ok().flatten()
    }

    pub fn read(account: &str) -> Result<Option<String>> {
        match entry(account)?.get_password() {
            Ok(key) => Ok(Some(key)),
            Err(keyring::Error::NoEntry) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    pub fn set(account: &str, value: &str) -> Result<()> {
        let e = entry(account)?;
        if value.is_empty() {
            match e.delete_credential() {
                Ok(()) | Err(keyring::Error::NoEntry) => {}
                Err(e) => return Err(e.into()),
            }
        } else {
            e.set_password(value)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod storage_tests {
    use super::*;

    #[test]
    fn actions_switch_to_replace_once() {
        let mut cfg = Config::default();
        cfg.general.actions_initialised = true;
        cfg.actions = vec![crate::actions::TextAction {
            output: crate::actions::Output::Clipboard,
            ..Default::default()
        }];
        let mut cfg = cfg.normalized();
        assert_eq!(cfg.actions[0].output, crate::actions::Output::Replace);
        // Снятая после переноса галочка остаётся снятой.
        cfg.actions[0].output = crate::actions::Output::Clipboard;
        let cfg = cfg.normalized();
        assert_eq!(cfg.actions[0].output, crate::actions::Output::Clipboard);
    }

    #[test]
    fn storage_migration_preserves_all_provider_keys() {
        let mut cfg = Config::default();
        cfg.switch_key_storage_with(
            true,
            |account| Ok(Some(format!("key-{account}"))),
            |_, _| panic!("source must not be changed"),
            |next| {
                assert!(next.general.key_in_config);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(cfg.api_key, "key-groq_api_key");
        for provider in crate::provider::Provider::ALL
            .into_iter()
            .filter(|p| p.needs_key())
        {
            assert_eq!(
                cfg.key_for(provider.key_account()),
                format!("key-{}", provider.key_account())
            );
        }
        let mut copied = std::collections::HashMap::new();
        cfg.switch_key_storage_with(
            false,
            |_| panic!("file is the source"),
            |account, key| {
                copied.insert(account.to_string(), key.to_string());
                Ok(())
            },
            |next| {
                assert!(next.api_key.is_empty());
                assert!(next.provider_keys.is_empty());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(copied["groq_api_key"], "key-groq_api_key");
        assert!(!cfg.general.key_in_config);
    }

    #[test]
    fn ключ_распознавания_живёт_в_своей_записи() {
        // Раньше место было одно, и сохранение ключа нового сервиса затирало
        // прежний — вместе с ключом для действий.
        let mut cfg = Config::default();
        cfg.general.key_in_config = true;
        cfg.stt.provider = Provider::Groq;
        cfg.set_key_for(cfg.stt.key_account(), "gsk_groq").unwrap();
        cfg.stt.provider = Provider::Gemini;
        cfg.set_key_for(cfg.stt.key_account(), "AIza_gemini")
            .unwrap();

        assert_eq!(cfg.key_for("groq_api_key"), "gsk_groq");
        assert_eq!(cfg.key_for("gemini_api_key"), "AIza_gemini");
        cfg.stt.provider = Provider::Groq;
        assert_eq!(cfg.load_api_key(), "gsk_groq");
        cfg.stt.provider = Provider::Gemini;
        assert_eq!(cfg.load_api_key(), "AIza_gemini");
    }

    /// Локальному Ollama ключ не нужен, и пустое имя записи не должно
    /// превращаться в обращение к связке ключей.
    #[test]
    fn без_ключа_имя_записи_пустое() {
        let mut cfg = Config::default();
        cfg.stt.provider = Provider::Ollama;
        assert_eq!(cfg.stt.key_account(), "");
        assert_eq!(cfg.load_api_key(), "");
        cfg.general.key_in_config = true;
        assert_eq!(cfg.load_api_key(), "");
    }

    /// Настройки, сделанные до появления выбора поставщика, должны читаться:
    /// иначе serde сбросил бы весь файл, а вместе с ним сочетания и действия.
    #[test]
    fn старая_настройка_распознавания_читается_как_groq() {
        let cfg: Config = toml::from_str(
            "[stt]\nengine = \"Cloud\"\nbase_url = \"https://api.groq.com/openai/v1\"\nmodel = \"whisper-large-v3-turbo\"\n",
        )
        .expect("старый файл должен читаться");
        assert_eq!(cfg.stt.provider, Provider::Groq);
        assert_eq!(cfg.stt.key_account(), "groq_api_key");
    }

    /// Настройки, сделанные до появления tinyasr, должны получать модель по
    /// умолчанию: без поля `tinyasr_model` движок остался бы без файла, и
    /// выбор молча падал бы на «модель не скачана».
    #[test]
    fn старый_файл_получает_модель_tinyasr_по_умолчанию() {
        let cfg: Config = toml::from_str("[stt]\nengine = \"TinyAsr\"\n")
            .expect("файл без нового поля должен читаться");
        assert_eq!(cfg.stt.engine, crate::models::Engine::TinyAsr);
        assert_eq!(cfg.stt.tinyasr_model, "tinyasr-en-ru-uk");
    }

    #[test]
    fn failed_keychain_read_does_not_switch_or_persist() {
        let mut cfg = Config::default();
        let original = cfg.clone();
        assert!(cfg
            .switch_key_storage_with(
                true,
                |_| anyhow::bail!("keychain locked"),
                |_, _| panic!("must not write"),
                |_| panic!("must not persist"),
            )
            .is_err());
        assert_eq!(cfg, original);
    }

    #[test]
    fn failed_write_or_save_keeps_source_configuration() {
        for fail_write in [true, false] {
            let mut cfg = Config {
                api_key: "saved-key".into(),
                ..Config::default()
            };
            cfg.general.key_in_config = true;
            let original = cfg.clone();
            assert!(cfg
                .switch_key_storage_with(
                    false,
                    |_| panic!("file is the source"),
                    |_, _| if fail_write {
                        anyhow::bail!("keychain unavailable")
                    } else {
                        Ok(())
                    },
                    |_| anyhow::bail!("disk unavailable"),
                )
                .is_err());
            assert_eq!(cfg, original);
        }
    }
}
