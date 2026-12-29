//! Окно настроек, статуса и истории.

use crate::actions::{Output, TextAction};
use crate::binding::Binding;
use crate::config::{ClipboardMode, Config, HotKeyMode};
use crate::engine::{self, Shared, Stage};
use crate::history;
use crate::insert;
use crate::models::{self, Engine};
use crate::permissions;
use crate::provider::{Endpoint, Provider};
use crate::{autostart, conflicts, macos, providers, updater};
use std::collections::HashMap;

use eframe::egui;
use std::sync::atomic::Ordering;
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
use tray_icon::{TrayIcon, TrayIconBuilder};

/// Момент в прошлом, пригодный как «давно не проверяли».
///
/// Прямое вычитание из `Instant::now()` паникует в первые секунды после
/// загрузки системы: отсчёт идёт от неё. Для приложения в автозапуске это
/// падение при входе в систему.
fn long_ago(secs: u64) -> Instant {
    Instant::now()
        .checked_sub(Duration::from_secs(secs))
        .unwrap_or_else(Instant::now)
}

/// Состояние системных разрешений, которое обновляет отдельный поток.
///
/// Три проверки вместе стоят около 14 мс: `microphone` — 9,2 мс,
/// `input_monitoring` — 4,6 мс. На потоке интерфейса это заметный рывок, а
/// спрашивать их чаще раза в пару секунд незачем — разрешение меняют руками
/// в системных настройках. Поэтому опрос идёт фоном, а окно читает числа.
struct Perms {
    ax: std::sync::atomic::AtomicU8,
    mic: std::sync::atomic::AtomicU8,
    listen: std::sync::atomic::AtomicU8,
}

impl Perms {
    fn new() -> Arc<Self> {
        use std::sync::atomic::AtomicU8;
        let not_asked = permissions::Status::NotAsked.code();
        let perms = Arc::new(Self {
            ax: AtomicU8::new(not_asked),
            mic: AtomicU8::new(not_asked),
            listen: AtomicU8::new(not_asked),
        });
        let worker = perms.clone();
        std::thread::spawn(move || loop {
            worker
                .ax
                .store(permissions::accessibility().code(), Ordering::Relaxed);
            worker
                .mic
                .store(permissions::microphone().code(), Ordering::Relaxed);
            worker
                .listen
                .store(permissions::input_monitoring().code(), Ordering::Relaxed);
            std::thread::sleep(Duration::from_secs(2));
        });
        perms
    }

    /// Универсальный доступ, микрофон, мониторинг ввода.
    fn get(
        &self,
    ) -> (
        permissions::Status,
        permissions::Status,
        permissions::Status,
    ) {
        use std::sync::atomic::Ordering;
        (
            permissions::Status::from_code(self.ax.load(Ordering::Relaxed)),
            permissions::Status::from_code(self.mic.load(Ordering::Relaxed)),
            permissions::Status::from_code(self.listen.load(Ordering::Relaxed)),
        )
    }
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Tab {
    Status,
    Actions,
    Settings,
    History,
    Clipboard,
    Permissions,
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum HistoryFilter {
    All,
    Transformed,
    Errors,
}

const MENU_OPEN: &str = "open";
const MENU_QUIT: &str = "quit";

/// Нажатия в меню значка, которые ещё не разобраны.
///
/// Своя очередь вместо канала tray-icon нужна из-за того, как eframe спит.
/// Клик по значку в панели идёт мимо winit: цикл событий о нём не знает и
/// кадра из-за него не выполняет. Пока окно скрыто и ничего не происходит,
/// никто не просит перерисовку — цикл стоит в ожидании системного события,
/// `logic` не вызывается, и разбирать канал некому. Нажатие «Открыть»
/// оставалось лежать в очереди до следующей диктовки, а «Выход» — до
/// завершения через «Мониторинг системы».
///
/// Обработчик срабатывает прямо в момент нажатия и будит интерфейс сам.
static MENU_QUEUE: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

pub struct App {
    shared: Arc<Shared>,
    cfg: Config,
    saved_cfg: Config,
    config_writer: crate::config_writer::Writer,
    key_migration: Option<Receiver<Result<(Config, String), String>>>,
    stored_keys: HashMap<Provider, String>,
    key_reads: HashMap<Provider, Receiver<String>>,
    api_key_input: String,
    tab: Tab,
    models: Vec<String>,
    model_check: Option<Receiver<Result<Vec<String>, String>>>,
    check_message: Option<(String, bool)>,
    tray: Option<TrayIcon>,
    tray_stage: Option<Stage>,
    autostart_on: bool,
    filter: HistoryFilter,
    toast: Option<(String, Instant)>,
    clipboard_link_input: String,
    /// Код со ссылкой общего буфера, пока его показывают.
    clipboard_code: Option<(usize, Vec<bool>)>,
    perms: Arc<Perms>,
    /// Имя микрофона: спрашивать его у CoreAudio каждый кадр стоит ~2 мс.
    device_name: Option<String>,
    device_checked: Instant,
    /// Вердикты о занятости сочетаний: `conflicts::check` запускает plutil,
    /// поэтому считается один раз на сочетание, а не на кадр.
    verdicts: HashMap<Binding, conflicts::Verdict>,
    /// Проверка файла сведений: путь → (размер, время правки, итог).
    context_checks: HashMap<String, ContextCheck>,
    /// Что из моделей уже скачано: stat по файлам на каждом кадре незачем.
    installed: HashMap<String, bool>,
    installed_checked: Instant,
    capture_target: Option<CaptureTarget>,
    capture_preview: Vec<u16>,
    verdict: conflicts::Verdict,
    verdict_for: Binding,
    update: UpdateState,
    update_checked: bool,
    /// Открыто окно выбора из буфера обмена.
    picker: bool,
    picker_query: String,
    picker_index: usize,
    /// Куда вернуть фокус после выбора.
    picker_return_pid: Option<i32>,
    picker_target: Option<crate::focus::Target>,
    /// Когда список открылся. Нужно на случай, если фокус так и не пришёл:
    /// без него список неуправляем, и висеть ему незачем.
    picker_opened: Instant,
    /// Когда список закрылся. Сразу после этого окно ещё отчитывается о
    /// размере списка, и запоминать его как обычный нельзя.
    picker_closed: Instant,
    /// Список уже получал фокус. До этого ни клавиши не разбираем, ни от
    /// потери фокуса не закрываемся: окно показывается из фонового прохода,
    /// и фокус доходит не в том же кадре.
    picker_focused: bool,
    /// Размер обычного окна, чтобы вернуть его после списка: список
    /// перекраивает то же самое окно, а не заводит своё.
    main_size: egui::Vec2,
    duplicates: Vec<String>,
    duplicates_checked: Instant,
    key_synced: bool,
    overlay: crate::overlay::Overlay,
    /// Значки программ-источников для истории буфера.
    icons: crate::appicon::Icons,
    /// Идущая загрузка модели: её id, прогресс и канал с результатом.
    download: Option<Download>,
    /// Показывать ключ эндпоинта открытым текстом.
    show_server_key: bool,
    /// Какое действие сейчас раскрыто в редакторе.
    editing_action: Option<String>,
    /// Списки моделей, считанные с поставщиков.
    provider_models: HashMap<Provider, Vec<String>>,
    /// Идущее чтение списка моделей.
    model_fetch: Option<ModelFetch>,
    /// Кто вошёл в ChatGPT: `None` — ещё не прочитано из связки ключей.
    chatgpt_account: Option<Option<String>>,
    /// Идущий вход, выход или чтение входа ChatGPT.
    chatgpt_job: Option<Receiver<Result<Option<String>, String>>>,
    /// Ключи поставщиков в полях ввода.
    provider_keys: HashMap<Provider, String>,
    voice_enrollment: Option<Receiver<Result<Vec<f32>, String>>>,
    learning: Option<Receiver<Learned>>,
    /// Исправляемая запись истории: метка и текст в поле ввода.
    correcting: Option<(chrono::DateTime<chrono::Local>, String)>,
    /// Замены, которые можно запомнить по последнему исправлению.
    suggested: Vec<(String, String)>,
}

/// Чему научились исправления, см. `crate::learning`.
struct Learned {
    replacements: Vec<(String, String)>,
    /// Новый запас правки и число текстов, на которых он подобран.
    margin: Option<(f32, usize)>,
}

/// Разбирает исправления из всей истории. Работает в фоновом потоке.
fn learn(stt: &crate::config::SttConfig) -> anyhow::Result<Learned> {
    use crate::learning;
    let entries = history::load(usize::MAX);
    let mut learned = Learned {
        replacements: Vec::new(),
        margin: None,
    };
    // Без словаря обычное слово не отличить от ошибки, и сами ничего не учим.
    let spec = &crate::models::GIGAAM_FORMATTER;
    if !spec.is_installed() {
        return Ok(learned);
    }
    let lexicon = crate::gigaam_format::lexicon(&spec.dir())?;
    learned.replacements = learning::replacements(&entries, |w| lexicon.contains(w));
    let texts = learning::texts(&entries);
    if stt.gigaam_formatting && texts.len() >= learning::MIN_TEXTS.max(stt.edit_margin_texts + 10) {
        // Последних хватает, а подбор на тысячах текстов занял бы минуты.
        let recent = &texts[..texts.len().min(150)];
        let margin =
            crate::gigaam_format::Formatter::load(&spec.dir())?.tune(recent, stt.edit_margin)?;
        learned.margin = Some((margin, texts.len()));
    }
    Ok(learned)
}

/// Для какой настройки прямо сейчас набирается сочетание клавиш.
#[derive(PartialEq, Eq, Clone)]
enum CaptureTarget {
    Dictation,
    Clipboard,
    PasteLast,
    Action(String),
}

/// Что именно спрашиваем у поставщика: список моделей или годность ключа.
#[derive(PartialEq, Eq, Clone, Copy)]
enum FetchKind {
    Models,
    KeyCheck,
}

/// Идущий запрос к поставщику.
type ModelFetch = (Provider, FetchKind, Receiver<Result<Vec<String>, String>>);

struct Download {
    model_id: String,
    progress: Arc<models::Progress>,
    result: Receiver<Result<(), String>>,
}

/// Итог проверки файла сведений, вместе с признаками, по которым видно, что
/// его переписали.
struct ContextCheck {
    size: u64,
    modified: Option<std::time::SystemTime>,
    /// Число символов или текст ошибки — ровно то, что показывается в окне.
    result: Result<Option<usize>, String>,
}

enum UpdateState {
    Idle,
    Checking(Receiver<Result<Option<updater::Release>, String>>),
    UpToDate,
    Available(updater::Release),
    Installing(Receiver<Result<std::path::PathBuf, String>>),
    Installed(std::path::PathBuf),
    Failed(String),
}

impl App {
    pub fn new(shared: Arc<Shared>) -> Self {
        let cfg = shared.config_snapshot();
        // Ключ читается фоном (см. `Shared::new`), и на главном потоке связку
        // ключей трогать нельзя: она умеет показать модальный запрос доступа.
        // Пока фоновое чтение не закончилось, поле остаётся пустым, а досылает
        // его `poll_api_key`.
        let api_key_input = if shared.key_loaded() {
            shared.key(cfg.stt.key_account())
        } else {
            String::new()
        };

        // Ставится до создания значка в панели: внутри muda обработчик лежит
        // в OnceLock, и первое же нажатие при пустом гнезде закрывает его
        // навсегда — поставить свой позже уже не выйдет.
        let waker = Arc::clone(&shared);
        MenuEvent::set_event_handler(Some(move |event: MenuEvent| {
            MENU_QUEUE.lock().unwrap().push(event.id.0.clone());
            waker.wake_ui();
        }));

        // Щелчок по значку в Dock — та же история: приходит мимо winit и сам
        // по себе кадра не вызывает.
        let waker = Arc::clone(&shared);
        macos::watch_dock_reopen(Box::new(move || waker.wake_ui()));

        // Окно создано прозрачным (см. `macos::set_window_opaque`) — в обычном
        // виде возвращаем ему плотный фон, иначе заголовок просвечивает.
        macos::set_window_opaque(true);

        Self {
            saved_cfg: cfg.clone(),
            config_writer: crate::config_writer::Writer::new(),
            key_migration: None,
            stored_keys: HashMap::new(),
            key_reads: HashMap::new(),
            cfg,
            api_key_input,
            shared,
            tab: Tab::Status,
            models: Vec::new(),
            model_check: None,
            check_message: None,
            tray: None,
            tray_stage: None,
            autostart_on: autostart::is_enabled(),
            filter: HistoryFilter::All,
            toast: None,
            clipboard_link_input: String::new(),
            clipboard_code: None,
            perms: Perms::new(),
            device_name: None,
            device_checked: long_ago(10),
            verdicts: HashMap::new(),
            context_checks: HashMap::new(),
            installed: HashMap::new(),
            installed_checked: long_ago(10),
            capture_target: None,
            capture_preview: Vec::new(),
            verdict: conflicts::Verdict::Free,
            verdict_for: Binding::new(Vec::new()),
            update: UpdateState::Idle,
            update_checked: false,
            picker: false,
            picker_query: String::new(),
            picker_index: 0,
            picker_return_pid: None,
            picker_target: None,
            picker_opened: long_ago(10),
            picker_focused: false,
            picker_closed: long_ago(10),
            main_size: egui::vec2(600.0, 680.0),
            duplicates: Vec::new(),
            duplicates_checked: long_ago(60),
            key_synced: false,
            overlay: crate::overlay::Overlay::new(),
            icons: crate::appicon::Icons::default(),
            download: None,
            show_server_key: false,
            editing_action: None,
            provider_models: HashMap::new(),
            model_fetch: None,
            chatgpt_account: None,
            chatgpt_job: None,
            provider_keys: HashMap::new(),
            voice_enrollment: None,
            learning: None,
            correcting: None,
            suggested: Vec::new(),
        }
    }

    /// Выводит главное окно на экран: из меню в панели или щелчком в Dock.
    fn show_main_window(&mut self, ctx: &egui::Context) {
        // Список и настройки живут в одном окне: не закрыв список, мы
        // показали бы настройки плашкой без рамки поверх всего.
        if self.picker {
            self.close_picker(ctx);
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
        ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        macos::activate();
        // Показ окна сам по себе прохода интерфейса не гарантирует, а окно
        // без него осталось бы пустым.
        ctx.request_repaint();
    }

    fn toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
    }

    fn apply_config(&mut self) {
        if self.cfg == self.saved_cfg {
            return;
        }
        *self.shared.config.write().unwrap() = self.cfg.clone();
        self.shared.sync_hotkey();
        self.shared
            .clipboard
            .set_days(self.cfg.general.clipboard_days);
        if self.cfg.general.show_in_dock != self.saved_cfg.general.show_in_dock {
            macos::set_dock_visible(self.cfg.general.show_in_dock);
        }
        self.config_writer.queue(self.cfg.clone());
        self.saved_cfg = self.cfg.clone();
    }

    fn flush_config(&mut self) -> bool {
        self.apply_config();
        match self.config_writer.flush() {
            Ok(()) => true,
            Err(e) => {
                self.toast(format!("Не сохранить настройки: {e}"));
                false
            }
        }
    }

    fn poll_config(&mut self) {
        while let Ok(error) = self.config_writer.errors.try_recv() {
            self.toast(format!(
                "Не сохранить настройки: {error}. Повторяю попытку."
            ));
        }
        let result = self
            .key_migration
            .as_ref()
            .and_then(|rx| match rx.try_recv() {
                Ok(result) => Some(result),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    Some(Err("Поток переноса ключей завершился".into()))
                }
                Err(_) => None,
            });
        if let Some(result) = result {
            self.key_migration = None;
            match result {
                Ok((cfg, key)) => {
                    self.cfg = cfg;
                    self.api_key_input = key.clone();
                    // Ключи переехали в другое хранилище — прежний кеш неверен.
                    self.shared.forget_keys();
                    self.shared.set_key(self.cfg.stt.key_account(), key);
                    self.key_synced = true;
                    self.provider_keys.clear();
                    self.stored_keys.clear();
                    self.key_reads.clear();
                    self.apply_config();
                    self.toast("Хранилище изменено, сохранённые ключи перенесены");
                }
                Err(e) => self.toast(format!("Не перенести ключи: {e}")),
            }
        }
    }

    fn poll_voice_enrollment(&mut self) {
        let Some(rx) = &self.voice_enrollment else {
            return;
        };
        match rx.try_recv() {
            Ok(Ok(profile)) => {
                self.cfg.stt.voice_profile = Some(profile);
                self.voice_enrollment = None;
                self.shared.set_stage(Stage::Idle);
                self.toast("Образец голоса сохранён локально");
            }
            Ok(Err(e)) => {
                self.voice_enrollment = None;
                self.shared.set_stage(Stage::Idle);
                self.toast(format!("Не записать образец: {e}"));
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.voice_enrollment = None;
                self.shared.set_stage(Stage::Idle);
                self.toast("Запись образца завершилась с ошибкой");
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
    }

    /// Учится в фоне, когда появились новые исправления, и применяет выученное.
    fn poll_learning(&mut self) {
        if let Some(rx) = &self.learning {
            match rx.try_recv() {
                Ok(learned) => {
                    self.learning = None;
                    self.apply_learned(learned);
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => self.learning = None,
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
            return;
        }
        if !self.cfg.stt.learn || !self.shared.corrected.swap(false, Ordering::AcqRel) {
            return;
        }
        let stt = self.cfg.stt.clone();
        let shared = self.shared.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        self.learning = Some(rx);
        std::thread::spawn(move || {
            match learn(&stt) {
                Ok(learned) => drop(tx.send(learned)),
                Err(e) => log::warn!("обучение на исправлениях: {e:#}"),
            }
            shared.wake_ui();
        });
    }

    fn apply_learned(&mut self, learned: Learned) {
        let mut added = Vec::new();
        for (heard, meant) in learned.replacements {
            let line = format!("{heard} = {meant}");
            if !self.cfg.stt.learned.contains(&line) {
                crate::dictionary::add(&mut self.cfg.stt.dictionary, &heard, &meant);
                added.push(line.clone());
                self.cfg.stt.learned.push(line);
            }
        }
        if let Some((margin, texts)) = learned.margin {
            self.cfg.stt.edit_margin = margin;
            self.cfg.stt.edit_margin_texts = texts;
        }
        if !added.is_empty() {
            self.toast(format!("Запомнил замену: {}", added.join("; ")));
        }
    }

    fn start_voice_enrollment(&mut self) {
        if self.voice_enrollment.is_some() || self.shared.stage() != Stage::Idle {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        self.voice_enrollment = Some(rx);
        let shared = self.shared.clone();
        let denoise = self.cfg.stt.noise_suppression;
        shared.set_stage(Stage::Recording);
        std::thread::spawn(move || {
            let result = (|| -> Result<Vec<f32>, String> {
                let rec = crate::audio::start(shared.level.clone(), denoise)
                    .map_err(|e| e.to_string())?;
                std::thread::sleep(Duration::from_secs(10));
                let samples = rec.finish().samples;
                crate::voice::Speaker::load()
                    .and_then(|mut speaker| speaker.enroll(&samples))
                    .map_err(|e| format!("{e:#}"))
            })();
            let _ = tx.send(result);
            shared.wake_ui();
        });
        self.toast("Говорите 10 секунд прямо в микрофон, как при диктовке…");
    }

    /// Иконка в панели: цвет кружка = стадия работы.
    fn tray_icon_for(stage: Stage) -> tray_icon::Icon {
        const S: usize = 22;
        let (r, g, b) = match stage {
            Stage::Idle => (140u8, 140u8, 140u8),
            Stage::LoadingModel => (150, 120, 200),
            Stage::ActionRunning => (90, 140, 240),
            Stage::Recording => (230, 60, 60),
            Stage::Transcribing => (230, 160, 40),
            Stage::PostProcessing => (90, 140, 240),
            Stage::Inserting => (60, 190, 110),
        };
        let mut rgba = vec![0u8; S * S * 4];
        let c = (S as f32 - 1.0) / 2.0;
        let radius = S as f32 * 0.36;
        for y in 0..S {
            for x in 0..S {
                let d = ((x as f32 - c).powi(2) + (y as f32 - c).powi(2)).sqrt();
                // Мягкий край, иначе кружок выглядит рваным.
                let a = ((radius + 0.5 - d).clamp(0.0, 1.0) * 255.0) as u8;
                let i = (y * S + x) * 4;
                rgba[i] = r;
                rgba[i + 1] = g;
                rgba[i + 2] = b;
                rgba[i + 3] = a;
            }
        }
        tray_icon::Icon::from_rgba(rgba, S as u32, S as u32)
            .expect("иконка трея фиксированного размера")
    }

    fn ensure_tray(&mut self) {
        if self.tray.is_some() {
            return;
        }
        let menu = Menu::new();
        let open = MenuItem::with_id(MENU_OPEN, "Открыть LLM-dict", true, None);
        let quit = MenuItem::with_id(MENU_QUIT, "Выход", true, None);
        let _ = menu.append(&open);
        let _ = menu.append(&PredefinedMenuItem::separator());
        let _ = menu.append(&quit);

        match TrayIconBuilder::new()
            .with_menu(Box::new(menu))
            .with_tooltip("LLM-dict")
            .with_icon(Self::tray_icon_for(Stage::Idle))
            .build()
        {
            Ok(t) => {
                log::info!("иконка в панели создана");
                self.tray = Some(t);
                self.tray_stage = Some(Stage::Idle);
            }
            Err(e) => log::error!("не создать иконку в панели: {e}"),
        }
    }

    fn sync_tray(&mut self) {
        let stage = self.shared.stage();
        if self.tray_stage == Some(stage) {
            return;
        }
        if let Some(tray) = &self.tray {
            let _ = tray.set_icon(Some(Self::tray_icon_for(stage)));
            let _ = tray.set_tooltip(Some(format!("LLM-dict — {}", stage.label())));
        }
        self.tray_stage = Some(stage);
    }

    fn poll_model_check(&mut self) {
        let Some(rx) = &self.model_check else { return };
        match rx.try_recv() {
            Ok(Ok(models)) => {
                let n = models.len();
                self.models = models;
                self.check_message = Some((format!("Ключ принят, моделей доступно: {n}"), true));
                self.model_check = None;
            }
            Ok(Err(e)) => {
                self.check_message = Some((format!("Ошибка: {e}"), false));
                self.model_check = None;
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => self.model_check = None,
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
    }

    /// Пересчитывает вердикт о занятости сочетания, но только когда оно
    /// изменилось: чтение системных настроек — это запуск plutil.
    fn refresh_verdict(&mut self) {
        if self.verdict_for != self.cfg.general.hotkey {
            self.verdict = conflicts::check(&self.cfg.general.hotkey);
            self.verdict_for = self.cfg.general.hotkey.clone();
        }
    }

    /// Вердикт для сочетания действия. Считается один раз на сочетание:
    /// `conflicts::check` запускает `plutil`, а редактор рисуется каждый кадр.
    fn verdict_cached(&mut self, binding: &Binding) -> conflicts::Verdict {
        if let Some(verdict) = self.verdicts.get(binding) {
            return verdict.clone();
        }
        let verdict = conflicts::check(binding);
        self.verdicts.insert(binding.clone(), verdict.clone());
        verdict
    }

    /// Читается ли файл сведений — с кешем по размеру и времени правки.
    ///
    /// Без кеша редактор действия перечитывал бы до 256 КБ на каждом кадре
    /// только ради строки «Файл читается: N символов».
    fn context_check(&mut self, pos: usize) -> Result<Option<usize>, String> {
        let path = self.cfg.actions[pos].context_file.trim().to_string();
        if path.is_empty() {
            return Ok(None);
        }
        let meta = std::fs::metadata(&path).ok();
        let size = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        let modified = meta.as_ref().and_then(|m| m.modified().ok());
        if let Some(cached) = self.context_checks.get(&path) {
            if cached.size == size && cached.modified == modified {
                return cached.result.clone();
            }
        }
        let action = self.cfg.actions[pos].clone();
        let result = action
            .load_context()
            .map(|text| text.map(|t| t.chars().count()))
            .map_err(|e| e.to_string());
        self.context_checks.insert(
            path,
            ContextCheck {
                size,
                modified,
                result: result.clone(),
            },
        );
        result
    }

    /// Скачана ли модель. `stat` по файлам на каждом кадре — лишняя работа.
    fn installed(&mut self, spec: &'static models::ModelSpec) -> bool {
        if self.installed_checked.elapsed() > Duration::from_secs(2) {
            self.installed.clear();
            self.installed_checked = Instant::now();
        }
        if let Some(known) = self.installed.get(spec.id) {
            return *known;
        }
        let installed = spec.is_installed();
        self.installed.insert(spec.id.to_string(), installed);
        installed
    }

    fn set_capturing(&mut self, target: Option<CaptureTarget>) {
        let on = target.is_some();
        self.capture_target = target;
        self.capture_preview.clear();
        let _ = self.shared.take_captured();
        self.shared.hotkey_state.set_capturing(on);
    }

    /// Ключ читается фоном, а поле ввода заполняется при создании окна —
    /// то есть заведомо раньше. Без досыла поле осталось бы пустым, и первое
    /// же «Сохранить» стёрло бы настоящий ключ.
    fn poll_api_key(&mut self) {
        if self.key_synced || !self.shared.key_loaded() {
            return;
        }
        self.key_synced = true;
        if self.api_key_input.is_empty() {
            self.api_key_input = self.shared.key(self.cfg.stt.key_account());
        }
    }

    fn poll_download(&mut self) {
        let Some(dl) = &self.download else { return };
        match dl.result.try_recv() {
            Ok(Ok(())) => {
                let id = dl.model_id.clone();
                self.toast(format!("Модель {id} скачана"));
                self.download = None;
                // Список моделей изменился: кеш «скачано» больше не верен.
                self.installed_checked = long_ago(10);
            }
            Ok(Err(e)) => {
                self.toast(format!("Загрузка не удалась: {e}"));
                self.download = None;
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => self.download = None,
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
    }

    fn start_download(&mut self, spec: &'static models::ModelSpec) {
        let progress = Arc::new(models::Progress::default());
        let (tx, rx) = std::sync::mpsc::channel();
        let p = progress.clone();
        std::thread::spawn(move || {
            let _ = tx.send(models::download(spec, p).map_err(|e| e.to_string()));
        });
        self.download = Some(Download {
            model_id: spec.id.to_string(),
            progress,
            result: rx,
        });
    }

    fn poll_capture(&mut self) {
        if self.capture_target.is_none() {
            return;
        }
        if let Some(keys) = self.shared.take_captured() {
            self.capture_preview = keys;
        }
    }

    fn start_update_check(&mut self) {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(updater::check().map_err(|e| e.to_string()));
        });
        self.update = UpdateState::Checking(rx);
    }

    fn start_update_install(&mut self, release: updater::Release) {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(updater::install(&release).map_err(|e| format!("{e:#}")));
        });
        self.update = UpdateState::Installing(rx);
    }

    fn poll_update(&mut self) {
        let next = match &self.update {
            UpdateState::Checking(rx) => match rx.try_recv() {
                Ok(Ok(Some(r))) => Some(UpdateState::Available(r)),
                Ok(Ok(None)) => Some(UpdateState::UpToDate),
                Ok(Err(e)) => Some(UpdateState::Failed(e)),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => Some(UpdateState::Idle),
                Err(_) => None,
            },
            UpdateState::Installing(rx) => match rx.try_recv() {
                Ok(Ok(path)) => Some(UpdateState::Installed(path)),
                Ok(Err(e)) => Some(UpdateState::Failed(e)),
                Err(std::sync::mpsc::TryRecvError::Disconnected) => Some(UpdateState::Idle),
                Err(_) => None,
            },
            _ => None,
        };
        if let Some(next) = next {
            self.update = next;
        }
    }

    /// Маленькая плашка у курсора: видно, что диктовка идёт, даже когда окно
    /// приложения закрыто. Окно не активируется и не перехватывает мышь,
    /// иначе оно уводило бы фокус из программы, куда мы собираемся вставлять.
    /// Плашка у курсора. Живёт в `logic`, а не в `ui`: пока главное окно
    /// скрыто, eframe не выполняет кадры интерфейса, и плашка на окне egui
    /// оставалась бы на экране навсегда.
    fn update_overlay(&mut self, ctx: &egui::Context) {
        if !self.cfg.general.show_overlay {
            self.overlay.hide();
            return;
        }

        let stage = self.shared.stage();
        let notice = self.shared.notice_with_fade();

        let (text, fade) = match (notice, stage) {
            (Some((msg, fade)), _) => (msg, fade),
            (None, Stage::Recording) => ("Слушаю…".to_string(), 1.0),
            (None, Stage::LoadingModel) => ("Загружаю модель…".to_string(), 1.0),
            (None, Stage::Transcribing) => ("Распознаю…".to_string(), 1.0),
            (None, Stage::PostProcessing) | (None, Stage::ActionRunning) => {
                ("Обрабатываю…".to_string(), 1.0)
            }
            (None, Stage::Inserting) => ("Вставляю…".to_string(), 1.0),
            (None, Stage::Idle) => {
                self.overlay.hide();
                return;
            }
        };

        let Some(pos) = macos::cursor_position() else {
            return;
        };
        // Полупрозрачная и гаснущая — просили ненавязчивую.
        self.overlay.show(&text, pos, 0.88 * fade);
        // Часто перерисовывать нужно только пока сообщение гаснет. В
        // остальное время плашка неподвижна, и лишние кадры только грузят
        // систему — на них жаловались как на подтормаживание курсора.
        let interval = if fade < 1.0 { 40 } else { 300 };
        ctx.request_repaint_after(Duration::from_millis(interval));
    }

    /// Сохраняет ключ в выбранном хранилище и обновляет рабочий кеш.
    fn save_api_key(&mut self) {
        let provider = self.cfg.stt.provider;
        let account = self.cfg.stt.key_account();
        if account.is_empty() {
            self.toast(format!("{} работает без ключа", provider.label()));
            return;
        }
        let key = self.api_key_input.trim().to_string();
        match self.cfg.set_key_for(account, &key) {
            Ok(()) if self.cfg.general.key_in_config => {
                self.toast("Ключ сохранён в файле настроек")
            }
            Ok(()) => self.toast("Ключ сохранён в Keychain"),
            Err(e) => {
                self.toast(format!("Keychain: {e}"));
                return;
            }
        }
        self.shared.set_key(account, key.clone());
        self.api_key_input = key.clone();
        self.stored_keys.insert(provider, key.clone());
        self.provider_keys.insert(provider, key);
        self.key_reads.remove(&provider);
    }

    fn start_model_check(&mut self) {
        let (tx, rx) = std::sync::mpsc::channel();
        let base = self.cfg.stt.base_url.clone();
        let key = self.api_key_input.trim().to_string();
        std::thread::spawn(move || {
            let res = providers::list_models(&base, &key).map_err(|e| e.to_string());
            let _ = tx.send(res);
        });
        self.model_check = Some(rx);
        self.check_message = Some(("Проверяю…".into(), true));
    }
}

impl eframe::App for App {
    /// Выполняется и когда окно скрыто — значит сюда идёт всё, что должно
    /// работать в фоне: значок в панели и плашка у курсора.
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_config();
        self.poll_voice_enrollment();
        self.poll_learning();
        if self.key_migration.is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        self.ensure_tray();
        self.sync_tray();
        self.update_overlay(ctx);

        // Очередь освобождаем сразу: обработчик меню пишет в неё с того же
        // главного потока, и держать замок во время показа окна незачем.
        let menu_events: Vec<String> = MENU_QUEUE.lock().unwrap().drain(..).collect();
        for id in menu_events {
            match id.as_str() {
                MENU_OPEN => {
                    log::info!("открываю окно из меню в панели");
                    self.show_main_window(ctx);
                }
                MENU_QUIT => {
                    if self.key_migration.is_some() {
                        self.toast("Дождитесь завершения переноса ключей");
                    } else if self.flush_config() {
                        std::process::exit(0);
                    }
                }
                _ => {}
            }
        }

        if macos::take_dock_reopen() {
            log::info!("открываю окно по щелчку в Dock");
            self.show_main_window(ctx);
        }

        // Список считается открытым, пока его рисует проход интерфейса. Если
        // окно так и не показалось, рисовать некому — и флаг заблокировал бы
        // все следующие вызовы, как это уже было со скрытым окном. Снимаем
        // его сами: лучше не открыть один раз, чем не открывать никогда.
        if self.picker
            && !self.picker_focused
            && self.picker_opened.elapsed() > Duration::from_secs(5)
        {
            log::warn!("список буфера не вышел на экран, сбрасываю состояние");
            self.close_picker(ctx);
        }

        // Запрос на список буфера приходит из перехватчика клавиш и
        // разбирается именно здесь, а не в `ui`: пока окно скрыто, eframe не
        // выполняет ни одного прохода интерфейса, и флаг некому было бы
        // забрать. Открывалось один раз — пока окно ещё было на экране после
        // запуска, — а дальше молчало до перезапуска.
        if self
            .shared
            .clipboard_requested
            .swap(false, std::sync::atomic::Ordering::Relaxed)
            && self.key_migration.is_none()
            // Список мог остаться «открытым», если его окно скрыли мимо нас:
            // тогда проходов интерфейса нет и закрыть его некому.
            && (!self.picker || macos::frontmost_app_pid() != Some(std::process::id() as i32))
        {
            self.open_picker(ctx);
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let ctx = &ctx;

        // Закрытие окна (в том числе ⌘W) прячет его, а не завершает процесс —
        // обрабатываем раньше любых ранних возвратов (миграция ключей, пикер).
        if ctx.input(|i| i.viewport().close_requested()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            if self.picker {
                self.close_picker(ctx);
            } else {
                self.set_capturing(None);
                ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
            }
            return;
        }

        if self.key_migration.is_some() {
            ui.spinner();
            ui.label("Переношу ключи...");
            ctx.request_repaint_after(Duration::from_millis(100));
            return;
        }
        self.poll_model_check();
        self.poll_model_fetch();

        // Список из буфера занимает всё окно: ни вкладок, ни строки состояния
        // у него нет — только записи на полупрозрачной плашке.
        if self.picker {
            self.ui_picker_window(ui);
            self.apply_config();
            ctx.request_repaint_after(Duration::from_millis(50));
            return;
        }

        // Размер обычного окна запоминаем, пока оно обычное: списку оно
        // достаётся перекроенным, и вернуть надо именно то, что было.
        //
        // Не сразу после закрытия списка: окно отчитывается о размере с
        // задержкой в кадр, и на пути «список открыт → настройки из трея»
        // мы запомнили бы размер списка как обычный. Дальше окно настроек
        // так и открывалось бы с него.
        if self.picker_closed.elapsed() > Duration::from_millis(400) {
            if let Some(rect) = ctx.input(|i| i.viewport().inner_rect) {
                if rect.width() > 100.0 && rect.height() > 100.0 {
                    self.main_size = rect.size();
                }
            }
        }

        self.poll_api_key();
        self.poll_download();
        self.poll_capture();
        self.poll_update();
        self.refresh_verdict();

        // Проверка обновлений один раз за запуск, чтобы не дёргать GitHub.
        if self.cfg.general.check_updates && !self.update_checked {
            self.update_checked = true;
            self.start_update_check();
        }

        // Разрешения опрашивает фоновый поток (`Perms`): три проверки вместе
        // стоят ~14 мс, и на каждом кадре это заметный рывок. Здесь только
        // редкое обновление имени микрофона — тоже системный вызов на 2 мс.
        if self.device_checked.elapsed() > Duration::from_secs(5) {
            self.device_name = crate::audio::input_device_name();
            self.device_checked = Instant::now();
        }

        let prev_tab = self.tab;
        egui::Panel::top("tabs").show(ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, Tab::Status, "Статус");
                ui.selectable_value(&mut self.tab, Tab::Actions, "Действия");
                ui.selectable_value(&mut self.tab, Tab::Settings, "Настройки");
                ui.selectable_value(&mut self.tab, Tab::History, "История");
                ui.selectable_value(&mut self.tab, Tab::Clipboard, "Буфер");
                let (ax, mic, _) = self.perms.get();
                let perms_ok = ax.is_ok() && mic.is_ok();
                let label = if perms_ok {
                    "Права"
                } else {
                    "Права — нужны"
                };
                ui.selectable_value(&mut self.tab, Tab::Permissions, label);
            });
            ui.add_space(4.0);
        });
        if self.tab != prev_tab && self.capture_target.is_some() {
            self.set_capturing(None);
        }

        egui::Panel::bottom("status_bar").show(ui, |ui| {
            ui.add_space(3.0);
            ui.horizontal(|ui| {
                let stage = self.shared.stage();
                // Слежение за клавишей — это и есть «работает»: без него
                // приложение висит в памяти и ничего не делает.
                let listening = self.shared.tap_running.load(Ordering::Relaxed)
                    && !self.shared.hotkey_state.is_disabled_by_system();
                let dot = match stage {
                    Stage::Idle if listening => egui::Color32::from_rgb(60, 190, 110),
                    Stage::Idle => egui::Color32::from_rgb(220, 130, 40),
                    Stage::LoadingModel => egui::Color32::from_rgb(150, 120, 200),
                    Stage::ActionRunning => egui::Color32::from_rgb(90, 140, 240),
                    Stage::Recording => egui::Color32::from_rgb(230, 60, 60),
                    Stage::Transcribing => egui::Color32::from_rgb(230, 160, 40),
                    Stage::PostProcessing => egui::Color32::from_rgb(90, 140, 240),
                    Stage::Inserting => egui::Color32::from_rgb(60, 190, 110),
                };
                // Кружок рисуем, а не пишем символом: подходящего глифа может
                // не оказаться в шрифте, и вместо него вылезет пустой квадрат.
                let (rect, _) =
                    ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().circle_filled(rect.center(), 4.0, dot);
                ui.label(match stage {
                    Stage::Idle if listening => "Работает",
                    Stage::Idle => "Не работает",
                    other => other.label(),
                });
                ui.separator();
                ui.label(format!(
                    "{} · {}",
                    self.cfg.general.hotkey.label(),
                    engine::hotkey_mode_label(self.cfg.general.hotkey_mode)
                ));
                ui.separator();
                ui.label(self.cfg.stt.engine.label());
                if !crate::net::is_online() {
                    ui.separator();
                    ui.colored_label(egui::Color32::from_rgb(220, 130, 40), "нет сети");
                }
                if let Some((msg, at)) = &self.toast {
                    if at.elapsed() < Duration::from_secs(4) {
                        ui.separator();
                        ui.label(msg);
                    }
                }
            });
            ui.add_space(3.0);
        });

        egui::CentralPanel::default().show(ui, |ui| match self.tab {
            Tab::Status => self.ui_status(ui),
            Tab::Actions => self.ui_actions(ui),
            Tab::Settings => self.ui_settings(ui),
            Tab::History => self.ui_history(ui),
            Tab::Clipboard => self.ui_clipboard(ui),
            Tab::Permissions => self.ui_permissions(ui),
        });

        self.apply_config();

        // Во время набора сочетания опрос должен успевать за пальцами: при
        // 500 мс между кадрами третья клавиша не попадала в превью, и казалось,
        // что приложение читает только две.
        if self.capture_target.is_some() {
            ctx.request_repaint_after(Duration::from_millis(16));
        } else if self.shared.stage().is_busy()
            || self.model_check.is_some()
            || self.voice_enrollment.is_some()
        {
            ctx.request_repaint_after(Duration::from_millis(60));
        } else {
            ctx.request_repaint_after(Duration::from_millis(500));
        }
    }

    /// Окно создано прозрачным — иначе список из буфера не смог бы стать
    /// полупрозрачным на ходу: режим смешивания выбирается один раз, при
    /// создании поверхности. В обычном виде заливаем непрозрачным, и окно
    /// выглядит как всегда.
    fn clear_color(&self, visuals: &egui::Visuals) -> [f32; 4] {
        if self.picker {
            egui::Color32::TRANSPARENT.to_normalized_gamma_f32()
        } else {
            visuals.panel_fill.to_opaque().to_normalized_gamma_f32()
        }
    }
}

impl App {
    fn ui_status(&mut self, ui: &mut egui::Ui) {
        let stage = self.shared.stage();
        let hotkey_hint = format!(
            "{} — {}. Текст встанет туда, где стоит курсор.",
            self.cfg.general.hotkey.label(),
            engine::hotkey_mode_hint(self.cfg.general.hotkey_mode)
        );
        let level = self.shared.level.get();
        let listening = self.shared.tap_running.load(Ordering::Relaxed)
            && !self.shared.hotkey_state.is_disabled_by_system();
        let status_color = match stage {
            Stage::Idle if listening => egui::Color32::from_rgb(56, 193, 133),
            Stage::Idle => egui::Color32::from_rgb(246, 177, 75),
            Stage::Recording => egui::Color32::from_rgb(255, 103, 119),
            Stage::LoadingModel | Stage::PostProcessing | Stage::ActionRunning => {
                egui::Color32::from_rgb(96, 184, 255)
            }
            Stage::Transcribing => egui::Color32::from_rgb(246, 177, 75),
            Stage::Inserting => egui::Color32::from_rgb(56, 193, 133),
        };

        ui.add_space(8.0);
        egui::Frame::new()
            .fill(egui::Color32::from_rgb(28, 35, 43))
            .stroke(egui::Stroke::new(1.0, egui::Color32::from_rgb(53, 67, 82)))
            .corner_radius(egui::CornerRadius::same(12))
            .inner_margin(egui::Margin::same(14))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    let (dot, _) =
                        ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::hover());
                    ui.painter().circle_filled(dot.center(), 5.0, status_color);
                    ui.vertical(|ui| {
                        ui.label(egui::RichText::new("Состояние").small().weak());
                        ui.heading(stage.label());
                    });
                });
                ui.add_space(8.0);
                ui.label(
                    egui::RichText::new(hotkey_hint).color(egui::Color32::from_rgb(188, 201, 214)),
                );
                ui.add_space(10.0);
                ui.add(
                    egui::ProgressBar::new(level.min(1.0))
                        .desired_width(ui.available_width())
                        .text(if matches!(stage, Stage::Recording) {
                            "уровень сигнала"
                        } else {
                            ""
                        }),
                );
            });

        ui.add_space(10.0);
        ui.separator();
        ui.add_space(6.0);

        ui.weak("Обработка после диктовки настраивается на вкладке «Действия».");

        ui.add_space(8.0);

        // Без «Мониторинга ввода» работают только сочетания из модификаторов.
        // Диктовка на правом ⌘ при этом идёт как ни в чём не бывало, поэтому
        // без явного предупреждения причина неочевидна.
        let (ax, mic, listen) = self.perms.get();
        if !listen.is_ok() {
            ui.colored_label(
                egui::Color32::from_rgb(220, 80, 80),
                "Нет разрешения «Мониторинг ввода»",
            );
            ui.label(
                "Сочетания с буквами и цифрами работать не будут: macOS отдаёт \
                 приложению только модификаторы. Сочетания из одних модификаторов \
                 при этом работают, поэтому со стороны похоже на выборочный сбой.",
            );
            ui.horizontal(|ui| {
                if ui.button("Выдать разрешение").clicked() {
                    permissions::prompt_input_monitoring();
                }
                if ui.button("Открыть настройки").clicked() {
                    permissions::open_input_monitoring_settings();
                }
            });
            ui.weak("После выдачи приложение нужно перезапустить.");
            ui.add_space(10.0);
        }

        // Без сети облачные действия отказывают сразу, а не по таймауту —
        // но об этом надо сказать, иначе выглядит как поломка.
        if !crate::net::is_online() {
            ui.colored_label(
                egui::Color32::from_rgb(220, 130, 40),
                "Сети нет — облачные модели недоступны",
            );
            let local_ok = self.cfg.stt.fallback.map(|f| f.is_local()).unwrap_or(false)
                || self.cfg.stt.engine.is_local();
            ui.label(if local_ok {
                "Диктовка работает через локальную модель. Перевод и другие действия \
                 через облако будут отказывать сразу, без ожидания."
            } else {
                "Запасной локальный движок не выбран — диктовка тоже не сработает. \
                 Настройте его в разделе «Распознавание речи»."
            });
            ui.add_space(8.0);
        }

        let missing = engine::missing_permissions(ax, mic, listen);
        if !missing.is_empty() {
            ui.colored_label(
                egui::Color32::from_rgb(220, 130, 40),
                format!("Не выданы разрешения: {}", missing.join(", ")),
            );
            ui.horizontal(|ui| {
                if ui.button("Выдать разрешения").clicked() {
                    self.grant_permissions();
                }
                if ui.button("Вкладка «Права»").clicked() {
                    self.tab = Tab::Permissions;
                }
            });
            ui.add_space(6.0);
        } else if !self.shared.tap_running.load(Ordering::Relaxed) {
            ui.colored_label(
                egui::Color32::from_rgb(220, 130, 40),
                "Слежение за клавишей не запущено — перезапустите приложение.",
            );
            ui.add_space(6.0);
        } else if self.shared.hotkey_state.is_disabled_by_system() {
            ui.colored_label(
                egui::Color32::from_rgb(220, 130, 40),
                "Система отключила слежение за клавишей — перезапустите приложение.",
            );
            ui.add_space(6.0);
        }

        if self.cfg.stt.engine == Engine::Cloud
            && self.cfg.stt.provider.needs_key()
            && self.api_key_input.trim().is_empty()
            && self.shared.key_loaded()
        {
            ui.colored_label(
                egui::Color32::from_rgb(220, 130, 40),
                "Не задан API-ключ — распознавание работать не будет.",
            );
            if ui.button("Задать ключ").clicked() {
                self.tab = Tab::Settings;
            }
            ui.add_space(6.0);
        }

        if let Some(err) = self.shared.last_error.lock().unwrap().clone() {
            ui.colored_label(egui::Color32::from_rgb(220, 80, 80), err);
            ui.add_space(6.0);
        }

        let last = self.shared.last_text.lock().unwrap().clone();
        if let Some(text) = last {
            ui.label(egui::RichText::new("Последняя вставка").strong());
            ui.add_space(2.0);
            egui::ScrollArea::vertical()
                .max_height(140.0)
                .id_salt("last_text")
                .show(ui, |ui| {
                    ui.label(&text);
                });
            ui.add_space(4.0);
            if ui.button("Скопировать").clicked() {
                let _ = insert::write_clipboard(&text);
                self.toast("Скопировано");
            }
        }

        ui.add_space(10.0);
        if let Some(dev) = &self.device_name {
            ui.weak(format!("Микрофон: {dev}"));
        }
    }

    fn ui_settings(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.add_space(6.0);
            ui.label(egui::RichText::new("Доступ к API").strong());
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(format!("Ключ {}:", self.cfg.stt.provider.label()));
                let hint = match self.cfg.stt.provider {
                    Provider::Groq => "gsk_...",
                    Provider::Gemini => "AIza...",
                    Provider::DeepSeek => "sk-...",
                    Provider::OllamaCloud => "ключ ollama.com",
                    _ => "ключ API",
                };
                ui.add(
                    egui::TextEdit::singleline(&mut self.api_key_input)
                        .password(true)
                        .desired_width(300.0)
                        .hint_text(hint),
                );
            });
            ui.horizontal(|ui| {
                if ui.button("Сохранить").clicked() {
                    self.save_api_key();
                }
                if ui.button("Проверить ключ").clicked() {
                    self.start_model_check();
                }
            });
            let mut in_config = self.cfg.general.key_in_config;
            if ui
                .checkbox(
                    &mut in_config,
                    "Хранить ключ в файле настроек, а не в Keychain",
                )
                .changed()
                && self.flush_config()
            {
                let mut cfg = self.cfg.clone();
                let (tx, rx) = std::sync::mpsc::channel();
                std::thread::spawn(move || {
                    let result = cfg
                        .switch_key_storage(in_config)
                        .map(|()| {
                            let key = cfg.load_api_key();
                            (cfg, key)
                        })
                        .map_err(|e| e.to_string());
                    let _ = tx.send(result);
                });
                self.key_migration = Some(rx);
                ui.disable();
            }
            if let Some((msg, ok)) = &self.check_message {
                let color = if *ok {
                    egui::Color32::from_rgb(60, 160, 90)
                } else {
                    egui::Color32::from_rgb(220, 80, 80)
                };
                ui.colored_label(color, msg);
            }
            if self.cfg.general.key_in_config {
                ui.colored_label(
                    egui::Color32::from_rgb(220, 130, 40),
                    "Ключ лежит в обычном файле — это менее надёжно, чем связка ключей.",
                );
            } else {
                ui.weak(
                    "Ключ хранится в системной связке ключей. Если macOS спрашивает пароль \
                     при каждом запуске — нажмите в её окне «Всегда разрешать».",
                );
            }

            ui.add_space(12.0);
            ui.separator();
            ui.add_space(6.0);
            ui.label(egui::RichText::new("Горячая клавиша").strong());
            ui.add_space(4.0);

            if self.capture_target == Some(CaptureTarget::Dictation) {
                let shown = if self.capture_preview.is_empty() {
                    "нажмите клавиши…".to_string()
                } else {
                    format!(
                        "{}  ({})",
                        Binding::new(self.capture_preview.clone()).label(),
                        self.capture_preview.len()
                    )
                };
                ui.horizontal(|ui| {
                    ui.add_sized(
                        [220.0, 24.0],
                        egui::Label::new(
                            egui::RichText::new(shown)
                                .color(egui::Color32::from_rgb(90, 140, 240))
                                .strong(),
                        ),
                    );
                    let can_save = !self.capture_preview.is_empty();
                    if ui
                        .add_enabled(can_save, egui::Button::new("Сохранить"))
                        .clicked()
                    {
                        self.cfg.general.hotkey = Binding::new(self.capture_preview.clone());
                        self.set_capturing(None);
                    }
                    if ui.button("Отмена").clicked() {
                        self.set_capturing(None);
                    }
                });
                ui.weak(
                    "Зажмите нужное сочетание целиком — до трёх клавиш. \
                     Записывается самый полный набор, который вы удерживали.",
                );
                if !self.perms.get().2.is_ok() {
                    ui.colored_label(
                        egui::Color32::from_rgb(220, 80, 80),
                        "Буквы и цифры сейчас не поймаются — нет «Мониторинга ввода»",
                    );
                }
            } else {
                ui.horizontal(|ui| {
                    ui.add_sized(
                        [220.0, 24.0],
                        egui::Label::new(
                            egui::RichText::new(self.cfg.general.hotkey.label()).strong(),
                        ),
                    );
                    if ui.button("Задать сочетание").clicked() {
                        self.set_capturing(Some(CaptureTarget::Dictation));
                    }
                });

                match &self.verdict {
                    conflicts::Verdict::Free => {
                        ui.colored_label(
                            egui::Color32::from_rgb(60, 160, 90),
                            "Сочетание свободно",
                        );
                    }
                    conflicts::Verdict::Taken(why) => {
                        ui.colored_label(
                            egui::Color32::from_rgb(220, 80, 80),
                            format!("Занято — {why}"),
                        );
                    }
                    conflicts::Verdict::Risky(why) => {
                        ui.colored_label(
                            egui::Color32::from_rgb(220, 130, 40),
                            format!("Осторожно — {why}"),
                        );
                    }
                }
            }

            ui.add_space(8.0);
            ui.label("Как срабатывает:");
            ui.radio_value(
                &mut self.cfg.general.hotkey_mode,
                HotKeyMode::Hold,
                "Push to Talk — держите клавишу, пока говорите",
            );
            ui.radio_value(
                &mut self.cfg.general.hotkey_mode,
                HotKeyMode::Toggle,
                "Переключатель — нажали, говорите, нажали ещё раз",
            );
            ui.weak("Esc во время записи — отменить диктовку без вставки и сохранения в историю.");
            ui.weak(
                "Если эта клавиша входит в макрос, на набор сочетания даётся 150 мс. \
                 Можно также сначала нажать Option, затем Command и букву.",
            );
            ui.add_space(4.0);
            ui.checkbox(
                &mut self.cfg.general.swallow_hotkey,
                "Не пропускать клавишу дальше — убирает системный писк",
            );
            if self.cfg.general.swallow_hotkey {
                ui.weak(
                    "Обычная клавиша сочетания не уходит дальше в систему, поэтому программа \
                     не получает незнакомое сочетание и не пищит. Модификаторы пропускаются \
                     всегда — иначе сломались бы обычные ⌘C и ⌘V.",
                );
            } else {
                ui.weak(
                    "Сочетание уходит дальше в программу. Если она его не знает, macOS \
                     отвечает системным писком.",
                );
            }

            ui.add_space(8.0);
            let capturing_last = self.capture_target == Some(CaptureTarget::PasteLast);
            ui.horizontal(|ui| {
                ui.add_sized([130.0, 20.0], egui::Label::new("Вставить последнее"));
                if capturing_last {
                    let shown = if self.capture_preview.is_empty() {
                        "нажмите клавиши…".to_string()
                    } else {
                        Binding::new(self.capture_preview.clone()).label()
                    };
                    ui.colored_label(egui::Color32::from_rgb(90, 140, 240), shown);
                    if ui
                        .add_enabled(!self.capture_preview.is_empty(), egui::Button::new("ОК"))
                        .clicked()
                    {
                        self.cfg.general.paste_last_hotkey =
                            Binding::new(self.capture_preview.clone());
                        self.set_capturing(None);
                    }
                    if ui.button("Отмена").clicked() {
                        self.set_capturing(None);
                    }
                } else {
                    ui.label(self.cfg.general.paste_last_hotkey.label());
                    if ui.button("Задать").clicked() {
                        self.set_capturing(Some(CaptureTarget::PasteLast));
                    }
                    if !self.cfg.general.paste_last_hotkey.is_empty()
                        && ui.button("Убрать").clicked()
                    {
                        self.cfg.general.paste_last_hotkey = Binding::new(Vec::new());
                    }
                }
            });
            let last = &self.cfg.general.paste_last_hotkey;
            if !last.is_empty() && *last == self.cfg.general.hotkey {
                ui.colored_label(
                    egui::Color32::from_rgb(220, 80, 80),
                    "Занято — это сочетание уже стоит на диктовке",
                );
            } else if !last.is_empty() && *last == self.cfg.general.clipboard_hotkey {
                ui.colored_label(
                    egui::Color32::from_rgb(220, 80, 80),
                    "Занято — это сочетание уже открывает буфер обмена",
                );
            }
            ui.weak(
                "Вставляет последний результат туда, где сейчас курсор. Выручает, если \
                 фокус ушёл во время диктовки: текст сохранён в истории, открывать окно \
                 не нужно.",
            );

            ui.add_space(12.0);
            ui.separator();
            ui.add_space(6.0);
            ui.label(egui::RichText::new("История буфера обмена").strong());
            ui.add_space(4.0);
            ui.checkbox(
                &mut self.cfg.general.clipboard_history,
                "Запоминать всё, что попадает в буфер",
            );
            self.shared
                .clipboard
                .set_enabled(self.cfg.general.clipboard_history);

            let capturing_clip = self.capture_target == Some(CaptureTarget::Clipboard);
            ui.horizontal(|ui| {
                ui.add_sized([130.0, 20.0], egui::Label::new("Сочетание"));
                if capturing_clip {
                    let shown = if self.capture_preview.is_empty() {
                        "нажмите клавиши…".to_string()
                    } else {
                        Binding::new(self.capture_preview.clone()).label()
                    };
                    ui.colored_label(egui::Color32::from_rgb(90, 140, 240), shown);
                    if ui
                        .add_enabled(!self.capture_preview.is_empty(), egui::Button::new("ОК"))
                        .clicked()
                    {
                        self.cfg.general.clipboard_hotkey =
                            Binding::new(self.capture_preview.clone());
                        self.set_capturing(None);
                    }
                    if ui.button("Отмена").clicked() {
                        self.set_capturing(None);
                    }
                } else {
                    ui.label(self.cfg.general.clipboard_hotkey.label());
                    if ui.button("Задать").clicked() {
                        self.set_capturing(Some(CaptureTarget::Clipboard));
                    }
                    if !self.cfg.general.clipboard_hotkey.is_empty()
                        && ui.button("Убрать").clicked()
                    {
                        self.cfg.general.clipboard_hotkey = Binding::new(Vec::new());
                    }
                }
            });
            ui.add_space(4.0);
            ui.label("Что делает это сочетание:");
            for m in ClipboardMode::ALL {
                ui.radio_value(&mut self.cfg.general.clipboard_mode, m, m.label());
            }
            ui.weak(self.cfg.general.clipboard_mode.hint());
            if self.cfg.general.clipboard_mode == ClipboardMode::Cycle
                && !self.cfg.general.show_overlay
            {
                ui.colored_label(
                    egui::Color32::from_rgb(220, 130, 40),
                    "Плашка у курсора выключена — листать придётся вслепую. \
                     Включите её ниже, в «Поведении».",
                );
            }
            ui.add_space(4.0);

            labeled(ui, "Показывать последние", |ui| {
                ui.add(egui::DragValue::new(&mut self.cfg.general.clipboard_recent).range(1..=100));
                ui.weak(match self.cfg.general.clipboard_mode {
                    ClipboardMode::List => "записей в списке; поиск идёт по всей истории",
                    ClipboardMode::Cycle => "записей в круге листания",
                });
            });

            labeled(ui, "Хранить дней", |ui| {
                ui.add(egui::DragValue::new(&mut self.cfg.general.clipboard_days).range(0..=365));
                ui.weak(if self.cfg.general.clipboard_days == 0 {
                    "не выбрасывать"
                } else {
                    "старые записи удаляются сами"
                });
            });

            ui.add_space(8.0);
            self.ui_shared_clipboard(ui);

            ui.add_space(12.0);
            ui.separator();
            ui.add_space(6.0);
            ui.label(egui::RichText::new("Распознавание речи").strong());
            ui.add_space(4.0);

            ui.label("Движок по умолчанию:");
            for e in Engine::ALL {
                ui.radio_value(&mut self.cfg.stt.engine, e, e.label());
            }
            if self.cfg.stt.fallback == Some(self.cfg.stt.engine) {
                self.cfg.stt.fallback = None;
            }

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label("Если откажет:");
                egui::ComboBox::from_id_salt("fallback")
                    .width(200.0)
                    .selected_text(match self.cfg.stt.fallback {
                        None => "ничего, показать ошибку".to_string(),
                        Some(e) => format!("перейти на {}", e.label()),
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.cfg.stt.fallback,
                            None,
                            "ничего, показать ошибку",
                        );
                        for e in Engine::ALL {
                            if e == self.cfg.stt.engine {
                                continue;
                            }
                            ui.selectable_value(
                                &mut self.cfg.stt.fallback,
                                Some(e),
                                format!("перейти на {}", e.label()),
                            );
                        }
                    });
            });
            ui.weak(
                "Откат срабатывает молча: пропала сеть, кончился лимит, протух ключ — \
                 диктовка всё равно доводится до конца.",
            );

            ui.add_space(10.0);
            labeled(ui, "Язык речи", |ui| {
                egui::ComboBox::from_id_salt("stt_lang")
                    .width(220.0)
                    .selected_text(crate::config::language_name(&self.cfg.stt.language))
                    .show_ui(ui, |ui| {
                        for (code, name) in crate::config::LANGUAGES {
                            ui.selectable_value(
                                &mut self.cfg.stt.language,
                                code.to_string(),
                                *name,
                            );
                        }
                    });
            });
            if self.cfg.stt.engine == Engine::Parakeet {
                ui.weak(
                    "Parakeet определяет язык сам и выбор здесь не учитывает — \
                     он влияет только на облачное распознавание.",
                );
            } else if self.cfg.stt.engine == Engine::GigaAm {
                ui.weak(
                    "GigaAM знает русский и английский и выбор здесь не учитывает — \
                     он влияет только на облачное распознавание.",
                );
            } else if self.cfg.stt.engine == Engine::TinyAsr {
                if self.cfg.stt.language == "auto" {
                    ui.colored_label(
                        egui::Color32::from_rgb(220, 130, 40),
                        "«Автоопределение» у tinyasr ненадёжно: русскую речь он часто \
                         принимает за украинскую. Укажите язык явно.",
                    );
                    if ui.button("Поставить «Русский»").clicked() {
                        self.cfg.stt.language = "ru".to_string();
                    }
                } else {
                    ui.weak(
                        "tinyasr знает английский, русский и украинский. Указанный язык \
                         считает один проход и втрое быстрее перебора; английские термины \
                         внутри русской фразы остаются латиницей.",
                    );
                }
            } else if self.cfg.stt.language == "auto" {
                ui.weak(
                    "Автоопределение стоит лишнего прохода по записи и иногда ошибается \
                     на коротких фразах. Если язык всегда один, укажите его явно.",
                );
            }

            // --- облако ---
            ui.add_space(10.0);
            ui.label(egui::RichText::new("Облако").weak());
            // Поставщик выбирается явно: от него зависит не только адрес, но и
            // то, под каким именем лежит ключ. Одно поле на всех означало, что
            // сохранение ключа нового сервиса затирало прежний.
            labeled(ui, "Поставщик", |ui| {
                let mut provider = self.cfg.stt.provider;
                egui::ComboBox::from_id_salt("stt_provider")
                    .width(220.0)
                    .selected_text(provider.label())
                    .show_ui(ui, |ui| {
                        for p in Provider::ALL.into_iter().filter(|p| p.transcribes()) {
                            ui.selectable_value(&mut provider, p, p.label());
                        }
                    });
                if provider != self.cfg.stt.provider {
                    let previous = self.cfg.stt.provider;
                    // Набранный, но не сохранённый ключ пропадёт при смене
                    // поставщика — об этом лучше сказать, чем молча стереть.
                    let typed = self.api_key_input.trim().to_string();
                    if !typed.is_empty() && typed != self.shared.key(previous.key_account()) {
                        self.toast(format!("Ключ {} не был сохранён", previous.label()));
                    }
                    self.cfg.stt.provider = provider;
                    self.cfg.stt.base_url = provider.default_base_url().to_string();
                    if provider == Provider::Groq {
                        self.cfg.stt.model = "whisper-large-v3-turbo".to_string();
                    }
                    // Ключ у каждого сервиса свой — показываем сохранённый.
                    self.api_key_input = self.shared.key(provider.key_account());
                    self.models.clear();
                    self.model_check = None;
                    self.check_message = None;
                }
            });
            labeled(ui, "Адрес API", |ui| {
                ui.add(egui::TextEdit::singleline(&mut self.cfg.stt.base_url).desired_width(320.0));
            });
            labeled(ui, "Модель", |ui| {
                model_picker(
                    ui,
                    "stt_model",
                    &mut self.cfg.stt.model,
                    &self.models,
                    "whisper",
                );
            });
            labeled(ui, "Подсказка", |ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.cfg.stt.prompt)
                        .desired_width(320.0)
                        .hint_text("имена и термины, которые часто путает"),
                );
            });

            // --- локальные модели ---
            ui.add_space(12.0);
            ui.label(egui::RichText::new("Локальные модели").weak());
            ui.add_space(4.0);
            self.ui_local_models(ui);
            ui.add_space(4.0);
            ui.checkbox(
                &mut self.cfg.stt.preload_local,
                "Загружать локальную модель при запуске",
            );
            ui.weak(
                "Загрузка занимает несколько секунд. Без неё первая диктовка после \
                 запуска будет заметно дольше остальных.",
            );

            ui.add_space(8.0);
            if ui.checkbox(&mut self.cfg.stt.noise_suppression, "Шумоподавление Fast-DPDFNet").changed()
                && self.cfg.stt.noise_suppression {
                crate::denoise::warmup();
            }
            ui.weak("Слегка ослабляет фоновый шум во время записи, локально. Помогает в шумном месте; \
                     в тихой комнате разницы нет.");

            ui.add_space(8.0);
            ui.label(egui::RichText::new("Распознавание именно вашего голоса").strong());
            ui.weak("Запишите образец в тихом месте. Во время диктовки приложение вырежет целые фразы, сказанные чужим голосом, — например, из видео. Короткие реплики не проверяются, а если своей речи не нашлось совсем, текст сохранится в истории без вставки. Образец хранится только на этом компьютере.");
            ui.horizontal(|ui| {
                let recording = self.voice_enrollment.is_some();
                if ui.add_enabled(!recording && self.shared.stage() == Stage::Idle,
                    egui::Button::new(if recording { "Идёт запись…" } else { "Записать образец голоса" })).clicked() {
                    self.start_voice_enrollment();
                }
                if self.cfg.stt.voice_profile.is_some() && ui.button("Удалить образец").clicked() {
                    self.cfg.stt.voice_profile = None;
                    self.cfg.stt.voice_filter_enabled = false;
                }
            });
            if self
                .cfg
                .stt
                .voice_profile
                .as_ref()
                .is_some_and(|p| p.len() != crate::voice::PROFILE_LEN)
            {
                ui.colored_label(
                    egui::Color32::from_rgb(220, 130, 40),
                    "Образец от прежней версии не подходит, фильтр не работает. Запишите его заново.",
                );
            }
            if self.cfg.stt.voice_profile.is_some() {
                ui.checkbox(&mut self.cfg.stt.voice_filter_enabled, "Фильтровать чужую речь");
                labeled(ui, "Чувствительность", |ui| {
                    ui.add(egui::Slider::new(&mut self.cfg.stt.speaker_threshold, 0.10..=0.60));
                });
                ui.weak("Выше — строже фильтр, но возрастает риск принять за чужой свой голос.");
            }

            // --- личный словарь и обучение ---
            ui.add_space(12.0);
            ui.label(egui::RichText::new("Личный словарь").strong());
            ui.weak("По строке на запись: термин («Kubernetes») или замена («комит, камит = коммит»). \
                     GigaAM на своём движке учитывает термины уже при распознавании.");
            ui.add(
                egui::TextEdit::multiline(&mut self.cfg.stt.dictionary)
                    .desired_width(420.0)
                    .desired_rows(4)
                    .hint_text("комит = коммит"),
            );
            ui.add_space(4.0);
            ui.checkbox(&mut self.cfg.stt.learn, "Учиться на моих исправлениях");
            ui.weak("Повторные исправления из истории сами попадают в словарь, а строгость правки \
                     подбирается по проверенным текстам. Всё происходит на этом компьютере.");
            if self.cfg.stt.learn {
                ui.checkbox(
                    &mut self.cfg.stt.learn_from_field,
                    "Замечать правки прямо в поле, куда вставлен текст",
                );
                ui.weak("Полторы минуты после вставки приложение читает это поле и запоминает только \
                         исправленную диктовку. Поля паролей не читаются. Работает не во всех программах.");
            }
            ui.add_space(4.0);
            ui.checkbox(
                &mut self.cfg.stt.save_samples,
                "Сохранять записи диктовок для проверки качества",
            );
            ui.horizontal(|ui| {
                let (all, confirmed) = crate::samples::count(&crate::samples::dir());
                ui.weak(format!(
                    "Записей {all}, проверено {confirmed}. Хранится до 300, только на этом \
                     компьютере. Замер: llm-dict --quality"
                ));
                if ui.button("Удалить записи").clicked() {
                    match crate::samples::clear(&crate::samples::dir()) {
                        Ok(()) => self.toast("Записи диктовок удалены"),
                        Err(e) => self.toast(format!("Не удалить записи: {e}")),
                    }
                }
            });

            // --- локальная обработка текста ---
            ui.add_space(12.0);
            ui.separator();
            ui.add_space(6.0);
            ui.label(egui::RichText::new("Локальная обработка текста").strong());
            ui.weak(
                "Правит надиктованное без сети. Включается сама, когда облако \
                 не ответило, — и только тогда, чтобы не занимать память зря.",
            );
            ui.add_space(6.0);
            self.ui_llm_models(ui);
            ui.add_space(4.0);
            ui.checkbox(
                &mut self.cfg.local_llm.keep_loaded,
                "Держать модель в памяти постоянно",
            );
            ui.weak(
                "Быстрее отвечает, но несколько гигабайт заняты всё время. \
                 Без этого модель грузится при первой надобности.",
            );
            ui.add_space(6.0);
            labeled(ui, "Выгружать через", |ui| {
                ui.add(
                    egui::DragValue::new(&mut self.cfg.general.idle_unload_min)
                        .range(0..=120)
                        .suffix(" мин"),
                );
                ui.weak("простоя, 0 — не выгружать");
            });
            ui.weak(
                "Касается и распознавания, и языковой модели: обе освобождают \
                 память, пока ими не пользуются.",
            );

            // --- свой эндпоинт ---
            ui.add_space(12.0);
            ui.separator();
            ui.add_space(6.0);
            ui.label(egui::RichText::new("Отдавать модель другим программам").strong());
            ui.weak(
                "Поднимает OpenAI-совместимый адрес поверх той же локальной модели. \
                 Второй копии в памяти не появится.",
            );
            ui.add_space(6.0);
            let was_enabled = self.cfg.server.enabled;
            ui.checkbox(&mut self.cfg.server.enabled, "Включить локальный эндпоинт");
            if self.cfg.server.enabled && !was_enabled && self.cfg.server.api_key.trim().is_empty()
            {
                self.cfg.server.api_key = crate::server::new_key();
            }
            if self.cfg.server.enabled {
                labeled(ui, "Порт", |ui| {
                    ui.add(egui::DragValue::new(&mut self.cfg.server.port).range(1024..=65535));
                    ui.weak(format!("http://127.0.0.1:{}/v1", self.cfg.server.port));
                });
                labeled(ui, "Ключ", |ui| {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.cfg.server.api_key)
                            .desired_width(300.0)
                            .password(!self.show_server_key),
                    );
                    if ui
                        .small_button(if self.show_server_key {
                            "Скрыть"
                        } else {
                            "Показать"
                        })
                        .clicked()
                    {
                        self.show_server_key = !self.show_server_key;
                    }
                    if ui.small_button("Копировать").clicked() {
                        ui.ctx().copy_text(self.cfg.server.api_key.clone());
                        self.toast("Ключ скопирован");
                    }
                    if ui.small_button("Новый").clicked() {
                        self.cfg.server.api_key = crate::server::new_key();
                        self.toast("Ключ заменён — обновите его в других программах");
                    }
                });
                ui.colored_label(
                    egui::Color32::from_rgb(220, 130, 40),
                    "Адрес и порт применяются после перезапуска приложения",
                );
                ui.weak(
                    "Слушает только 127.0.0.1 — из сети не доступен. Пока идёт диктовка, \
                     внешние запросы получают отказ: программа в первую очередь ваша. \
                     Чтобы не ждать загрузку модели на каждом холодном запросе, включите \
                     «Держать модель в памяти постоянно».",
                );
            }

            ui.add_space(12.0);
            ui.separator();
            ui.add_space(6.0);
            ui.label(egui::RichText::new("Обработка после диктовки").strong());
            ui.add_space(4.0);
            let after: Vec<String> = self
                .cfg
                .actions
                .iter()
                .filter(|a| a.enabled && a.after_dictation)
                .map(|a| a.name.clone())
                .collect();
            if after.is_empty() {
                ui.weak("Надиктованное вставляется как есть.");
            } else {
                ui.label(format!("Применяется по порядку: {}", after.join(" → ")));
            }
            ui.weak(
                "Настраивается на вкладке «Действия»: у каждого промпта есть галочка \
                 «Использовать после диктовки».",
            );
            if ui.button("Открыть «Действия»").clicked() {
                self.tab = Tab::Actions;
            }

            ui.add_space(12.0);
            ui.separator();
            ui.add_space(6.0);
            ui.label(egui::RichText::new("Поведение").strong());
            ui.add_space(4.0);
            ui.checkbox(
                &mut self.cfg.general.show_in_dock,
                "Показывать иконку в доке",
            );
            ui.checkbox(
                &mut self.cfg.general.play_sounds,
                "Звуки начала и конца записи",
            );
            ui.checkbox(
                &mut self.cfg.general.restore_clipboard,
                "Возвращать прежнее содержимое буфера обмена",
            );
            ui.checkbox(
                &mut self.cfg.general.show_overlay,
                "Плашка у курсора: что сейчас происходит",
            );
            if ui
                .checkbox(&mut self.autostart_on, "Запускать при входе в систему")
                .changed()
            {
                match autostart::set(self.autostart_on) {
                    Ok(()) => self.toast(if self.autostart_on {
                        "Автозапуск включён"
                    } else {
                        "Автозапуск выключен"
                    }),
                    Err(e) => {
                        self.autostart_on = autostart::is_enabled();
                        self.toast(format!("Автозапуск: {e}"));
                    }
                }
            }
            labeled(ui, "Показывать диктовок", |ui| {
                ui.add(egui::DragValue::new(&mut self.cfg.general.history_limit).range(10..=5000));
            });
            labeled(ui, "Хранить диктовки, дней", |ui| {
                ui.add(egui::DragValue::new(&mut self.cfg.general.history_days).range(0..=3650));
                ui.weak("ноль — не выбрасывать; срок применяется при запуске");
            });

            ui.add_space(8.0);
            ui.label(egui::RichText::new("Пределы записи").weak());
            labeled(ui, "Максимум диктовки", |ui| {
                ui.add(
                    egui::DragValue::new(&mut self.cfg.general.max_recording_secs)
                        .range(5..=1800)
                        .suffix(" с"),
                );
                ui.weak("запись оборвётся сама, даже если клавишу зажали и забыли");
            });
            labeled(ui, "Обрыв по тишине", |ui| {
                ui.add(
                    egui::DragValue::new(&mut self.cfg.general.silence_stop_secs)
                        .range(0..=60)
                        .suffix(" с"),
                );
                ui.weak(if self.cfg.general.silence_stop_secs == 0 {
                    "выключено"
                } else {
                    "столько тишины подряд — и запись останавливается"
                });
            });

            ui.add_space(12.0);
            ui.separator();
            ui.add_space(6.0);
            ui.label(egui::RichText::new("Обновление").strong());
            ui.add_space(4.0);
            ui.weak(format!("Текущая версия: {}", updater::current_version()));
            ui.checkbox(
                &mut self.cfg.general.check_updates,
                "Проверять обновления при запуске",
            );
            ui.add_space(4.0);
            self.ui_update_block(ui);

            ui.add_space(12.0);
            ui.separator();
            ui.add_space(6.0);
            ui.label(egui::RichText::new("Диагностика").strong());
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.button("Открыть журнал").clicked() {
                    let _ = open::that(crate::logging::log_path());
                }
                if ui.button("Показать папку настроек").clicked() {
                    let _ = open::that(crate::config::config_dir());
                }
                if ui.button("Проверить плашку").clicked() {
                    self.shared.notify("Так выглядит плашка у курсора");
                }
            });
            ui.add_space(8.0);
            ui.weak(format!(
                "Настройки: {}",
                crate::config::config_path().display()
            ));
            ui.weak(format!("Журнал: {}", crate::logging::log_path().display()));
            ui.add_space(12.0);
        });
    }

    /// Список локальных моделей: что скачано, что качается, что можно удалить.
    fn ui_local_models(&mut self, ui: &mut egui::Ui) {
        self.ui_model_list(
            ui,
            models::CATALOG.iter().chain([&models::GIGAAM_FORMATTER]),
        );
    }

    /// Языковые модели для локальной обработки текста.
    fn ui_llm_models(&mut self, ui: &mut egui::Ui) {
        self.ui_model_list(ui, models::LLM_CATALOG);
    }

    fn ui_model_list(
        &mut self,
        ui: &mut egui::Ui,
        catalog: impl IntoIterator<Item = &'static models::ModelSpec>,
    ) {
        let mut to_download: Option<&'static models::ModelSpec> = None;
        let mut to_remove: Option<&'static models::ModelSpec> = None;
        let mut cancel = false;

        for spec in catalog {
            let installed = self.installed(spec);
            let downloading = self
                .download
                .as_ref()
                .is_some_and(|d| d.model_id == spec.id);

            // Активная модель одна на всё приложение.
            //
            // Раньше радиокнопка означала «выбрана в своём движке»: у каждого
            // движка была своя, и в списке одновременно горели три галочки —
            // по ним нельзя было понять, чем распознаётся прямо сейчас.
            let active = crate::stt::selected(&self.cfg.stt);
            let chosen = match spec.engine {
                Engine::Parakeet | Engine::GigaAm | Engine::TinyAsr => {
                    active == (spec.engine, spec.id)
                }
                Engine::Llm => self.cfg.local_llm.model == spec.id,
                Engine::Cloud => false,
            };

            ui.push_id(spec.id, |ui| {
                ui.horizontal(|ui| {
                    if spec.id == models::GIGAAM_FORMATTER.id {
                        ui.checkbox(&mut self.cfg.stt.gigaam_formatting, spec.title);
                    } else if ui.radio(chosen, spec.title).clicked() {
                        // Модели у каждого движка свои, поэтому выбор модели —
                        // это и выбор движка: без этого галочка врала бы.
                        let switched = self.cfg.stt.engine != spec.engine;
                        match spec.engine {
                            Engine::Parakeet => {
                                self.cfg.stt.engine = Engine::Parakeet;
                                self.cfg.stt.parakeet_model = spec.id.to_string();
                            }
                            Engine::GigaAm => {
                                self.cfg.stt.engine = Engine::GigaAm;
                                self.cfg.stt.gigaam_model = spec.id.to_string();
                            }
                            Engine::TinyAsr => {
                                self.cfg.stt.engine = Engine::TinyAsr;
                                self.cfg.stt.tinyasr_model = spec.id.to_string();
                            }
                            Engine::Llm => self.cfg.local_llm.model = spec.id.to_string(),
                            Engine::Cloud => {}
                        }
                        if switched {
                            self.toast(format!("Распознавание: {}", spec.engine.label()));
                        }
                    }
                    ui.weak(models::human_size(spec.total_size()));
                    // В списке распознавания три движка, и по одному названию
                    // модели не видно, к какому она относится.
                    if spec.id != models::GIGAAM_FORMATTER.id
                        && matches!(
                            spec.engine,
                            Engine::GigaAm | Engine::TinyAsr | Engine::Parakeet
                        )
                    {
                        ui.weak(spec.engine.label());
                    }
                    if installed {
                        ui.colored_label(egui::Color32::from_rgb(60, 160, 90), "скачана");
                    }
                });
                ui.weak(spec.note);

                if downloading {
                    let p = self.download.as_ref().map(|d| d.progress.clone());
                    if let Some(p) = p {
                        let done = p.downloaded.load(Ordering::Relaxed);
                        let total = p.total.load(Ordering::Relaxed);
                        ui.add(
                            egui::ProgressBar::new(p.fraction())
                                .desired_width(320.0)
                                .text(format!(
                                    "{} из {}",
                                    models::human_size(done),
                                    models::human_size(total)
                                )),
                        );
                        if ui.small_button("Отменить").clicked() {
                            p.cancel();
                            cancel = true;
                        }
                    }
                } else {
                    ui.horizontal(|ui| {
                        if !installed && ui.small_button("Скачать").clicked() {
                            to_download = Some(spec);
                        }
                        if installed && ui.small_button("Удалить").clicked() {
                            to_remove = Some(spec);
                        }
                    });
                }
                ui.add_space(6.0);
            });
        }

        if let Some(spec) = to_download {
            if self.download.is_some() {
                self.toast("Дождитесь окончания текущей загрузки");
            } else {
                self.start_download(spec);
            }
        }
        if let Some(spec) = to_remove {
            match spec.remove() {
                Ok(()) => {
                    self.toast(format!("Модель {} удалена", spec.title));
                    self.installed_checked = long_ago(10);
                }
                Err(e) => self.toast(format!("Не удалить: {e}")),
            }
        }
        if cancel {
            self.toast("Отменяю загрузку...");
        }

        ui.weak(format!("Папка моделей: {}", models::models_dir().display()));
    }

    fn poll_model_fetch(&mut self) {
        let Some((provider, kind, rx)) = &self.model_fetch else {
            return;
        };
        let provider = *provider;
        let kind = *kind;
        match rx.try_recv() {
            Ok(Ok(models)) => {
                if kind == FetchKind::KeyCheck {
                    self.toast(format!("Ключ {} принят", provider.label()));
                } else {
                    let n = models.len();
                    self.provider_models.insert(provider, models);
                    self.toast(format!("{}: моделей {n}", provider.label()));
                }
                self.model_fetch = None;
            }
            Ok(Err(e)) => {
                self.toast(format!("{}: {e}", provider.label()));
                self.model_fetch = None;
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => self.model_fetch = None,
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
    }

    fn fetch_models(&mut self, endpoint: &Endpoint) {
        let provider = endpoint.provider;
        let base_url = endpoint.base_url();
        let key = self
            .provider_keys
            .get(&provider)
            .map(|k| k.trim().to_string());
        let cfg = self.cfg.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let models = if provider.signs_in() {
                crate::chatgpt::list_models()
            } else {
                let key = key.unwrap_or_else(|| cfg.key_for(provider.key_account()));
                providers::list_models(&base_url, &key)
            };
            let _ = tx.send(models.map_err(|e| e.to_string()));
        });
        self.model_fetch = Some((provider, FetchKind::Models, rx));
        self.toast(format!("Читаю модели с {}…", provider.label()));
    }

    /// Вход в ChatGPT вместо ключа: кто вошёл, кнопки входа и выхода.
    fn ui_chatgpt_account(&mut self, ui: &mut egui::Ui, endpoint: &Endpoint) {
        let polled = self.chatgpt_job.as_ref().map(|rx| rx.try_recv());
        match polled {
            Some(Ok(Ok(account))) => {
                if let Some(who) = &account {
                    self.toast(format!("ChatGPT: {who}"));
                    // Набор моделей зависит от аккаунта: без списка выбрать
                    // модель нельзя, поэтому читаем его сразу после входа.
                    if self.model_fetch.is_none()
                        && !self.provider_models.contains_key(&endpoint.provider)
                    {
                        self.fetch_models(endpoint);
                    }
                } else {
                    self.provider_models.remove(&endpoint.provider);
                }
                self.chatgpt_account = Some(account);
                self.chatgpt_job = None;
            }
            Some(Ok(Err(e))) => {
                self.toast(format!("ChatGPT: {e}"));
                self.chatgpt_job = None;
                // После неудачи перечитываем, что на самом деле сохранено.
                self.chatgpt_account = None;
            }
            Some(Err(std::sync::mpsc::TryRecvError::Disconnected)) => {
                self.chatgpt_job = None;
                self.chatgpt_account = None;
            }
            Some(Err(std::sync::mpsc::TryRecvError::Empty)) | None => {}
        }
        if self.chatgpt_account.is_none() && self.chatgpt_job.is_none() {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _ = tx.send(crate::chatgpt::account().map_err(|e| e.to_string()));
            });
            self.chatgpt_job = Some(rx);
        }

        let busy = self.chatgpt_job.is_some();
        let mut sign_in = false;
        let mut other_account = false;
        let mut sign_out = false;
        let mut cancel = false;
        match &self.chatgpt_account {
            None => {
                ui.label("Читаю вход в ChatGPT...");
            }
            Some(Some(who)) => {
                ui.horizontal(|ui| {
                    ui.label(format!("ChatGPT: {who}"));
                    sign_out = ui.add_enabled(!busy, egui::Button::new("Выйти")).clicked();
                });
            }
            Some(None) => {
                ui.horizontal(|ui| {
                    sign_in = ui
                        .add_enabled(!busy, egui::Button::new("Продолжить с ChatGPT"))
                        .clicked();
                    if !busy && crate::chatgpt::remembers_account() {
                        other_account = ui.button("Войти другим аккаунтом").clicked();
                    }
                    if busy {
                        ui.label("Жду ответа из браузера...");
                        cancel = ui.button("Отменить вход").clicked();
                    }
                });
                ui.weak(
                    "Откроется страница OpenAI в браузере. Ключ не нужен: тратится \
                     лимит вашей подписки ChatGPT Plus или Pro.",
                );
            }
        }
        if ui
            .link("Расход плана и недельный лимит для LLM-dict")
            .clicked()
        {
            let _ = open::that(crate::chatgpt::USAGE_URL);
        }
        if busy {
            ui.ctx().request_repaint_after(Duration::from_millis(200));
        }

        if cancel {
            crate::chatgpt::cancel_sign_in();
        }
        if sign_in || other_account || sign_out {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let result = if sign_out {
                    crate::chatgpt::sign_out().map(|()| None)
                } else {
                    crate::chatgpt::sign_in(other_account).map(Some)
                };
                let _ = tx.send(result.map_err(|e| e.to_string()));
            });
            self.chatgpt_job = Some(rx);
        }
    }

    /// Ключ поставщика: поле, кнопка сохранения и ссылка, где его взять.
    fn ui_provider_key(&mut self, ui: &mut egui::Ui, endpoint: &Endpoint) {
        let provider = endpoint.provider;
        if !provider.needs_key() {
            ui.weak("Ollama работает локально, ключ не нужен.");
            return;
        }
        if !self.stored_keys.contains_key(&provider) {
            if let Some(rx) = self.key_reads.get(&provider) {
                match rx.try_recv() {
                    Ok(key) => {
                        self.stored_keys.insert(provider, key);
                        self.key_reads.remove(&provider);
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        self.stored_keys.insert(provider, String::new());
                        self.key_reads.remove(&provider);
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => {}
                }
            } else {
                let cfg = self.cfg.clone();
                let (tx, rx) = std::sync::mpsc::channel();
                std::thread::spawn(move || {
                    let _ = tx.send(cfg.key_for(provider.key_account()));
                });
                self.key_reads.insert(provider, rx);
            }
            if !self.stored_keys.contains_key(&provider) {
                ui.label("Читаю сохранённый ключ...");
                ui.ctx().request_repaint_after(Duration::from_millis(100));
                return;
            }
        }
        let stored = self.stored_keys[&provider].clone();
        let entry = self.provider_keys.entry(provider).or_insert(stored);
        let mut value = entry.clone();
        let hint = if value.is_empty() {
            "не задан"
        } else {
            ""
        };

        ui.horizontal(|ui| {
            ui.label("Ключ:");
            ui.add(
                egui::TextEdit::singleline(&mut value)
                    .password(true)
                    .desired_width(260.0)
                    .hint_text(hint),
            );
        });
        self.provider_keys.insert(provider, value.clone());

        // Видно, лежит ли ключ на самом деле: набранное в поле ещё не сохранено.
        let stored_now = &self.stored_keys[&provider];
        if stored_now.is_empty() {
            ui.colored_label(
                egui::Color32::from_rgb(220, 130, 40),
                "Ключ не сохранён — наберите его и нажмите «Сохранить ключ»",
            );
        } else if stored_now != value.trim() {
            ui.colored_label(
                egui::Color32::from_rgb(220, 130, 40),
                "В поле не то, что сохранено — нажмите «Сохранить ключ»",
            );
        }

        ui.horizontal(|ui| {
            if ui.button("Сохранить ключ").clicked() {
                let account = provider.key_account();
                match self.cfg.set_key_for(account, value.trim()) {
                    Ok(()) => {
                        self.stored_keys.insert(provider, value.trim().to_string());
                        self.shared.set_key(account, value.trim().to_string());
                        // Тот же ключ мог быть и ключом распознавания: поле
                        // наверху окна должно показывать то, что сохранено.
                        if provider == self.cfg.stt.provider {
                            self.api_key_input = value.trim().to_string();
                        }
                        self.toast(format!("Ключ {} сохранён", provider.label()));
                    }
                    Err(e) => self.toast(format!("Не сохранить ключ: {e}")),
                }
            }
            if ui.button("Проверить ключ").clicked() {
                self.verify_key_now(endpoint);
            }
            if let Some(url) = provider.key_url() {
                if ui.button("Где взять").clicked() {
                    let _ = open::that(url);
                }
            }
        });
    }

    /// Проверяет ключ настоящим запросом к модели, а не чтением списка.
    ///
    /// Берётся то, что набрано в поле, — иначе «Проверить» проверял бы
    /// сохранённый ключ, а не тот, который пользователь только что вставил.
    fn verify_key_now(&mut self, endpoint: &Endpoint) {
        let provider = endpoint.provider;
        let endpoint = endpoint.clone();
        let cfg = self.cfg.clone();
        let typed = self
            .provider_keys
            .get(&provider)
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty());
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let key = typed.unwrap_or_else(|| cfg.key_for(provider.key_account()));
            let _ = tx.send(
                providers::verify_key(&endpoint, &key)
                    .map(|()| Vec::new())
                    .map_err(|e| e.to_string()),
            );
        });
        self.model_fetch = Some((provider, FetchKind::KeyCheck, rx));
        self.toast(format!("Проверяю ключ {}…", provider.label()));
    }

    /// Открывает список истории буфера поверх экрана.
    ///
    /// Отдельного окна под него нет: главное всё равно скрыто, и проще снять
    /// с него рамку и поднять наверх, чем заводить второй viewport со своей
    /// поверхностью отрисовки.
    ///
    /// Запоминает, кто был впереди: после выбора фокус надо вернуть туда,
    /// иначе вставка уйдёт в наше же окно.
    fn open_picker(&mut self, ctx: &egui::Context) {
        let own_pid = std::process::id() as i32;
        let front_pid = macos::frontmost_app_pid().filter(|&p| p != own_pid);
        self.picker_return_pid = front_pid;
        self.picker_target = crate::focus::Target::capture().filter(|t| t.pid != own_pid);
        self.picker = true;
        self.picker_query.clear();
        self.picker_index = 0;
        self.picker_opened = Instant::now();
        self.picker_focused = false;

        let size = self.picker_size();
        // Список — полупрозрачная плашка, поэтому окно снова прозрачное.
        macos::set_window_opaque(false);
        ctx.send_viewport_cmd(egui::ViewportCommand::Decorations(false));
        ctx.send_viewport_cmd(egui::ViewportCommand::WindowLevel(
            egui::WindowLevel::AlwaysOnTop,
        ));
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(size));
        ctx.send_viewport_cmd(egui::ViewportCommand::OuterPosition(self.picker_pos(size)));
        ctx.send_viewport_cmd(egui::ViewportCommand::Visible(true));
        ctx.send_viewport_cmd(egui::ViewportCommand::Focus);
        macos::activate();
        // Показ окна сам по себе прохода интерфейса не гарантирует, а список
        // рисуется именно там.
        ctx.request_repaint();
    }

    /// Высота — по числу показываемых записей: список на десять строк не
    /// должен занимать пол-экрана, а на полсотни — ползать в щели.
    fn picker_size(&self) -> egui::Vec2 {
        // По настройке, но не больше, чем записей на руках: круг из ста при
        // трёх записях дал бы окно с пустотой на две трети.
        let have = self.shared.clipboard.entries.lock().unwrap().len().max(1);
        let rows = self.cfg.general.clipboard_recent.clamp(1, 100).min(have) as f32;
        egui::vec2(560.0, (120.0 + rows * 24.0).clamp(200.0, 560.0))
    }

    /// Ставим список под курсором, но так, чтобы он целиком влез в экран.
    fn picker_pos(&self, size: egui::Vec2) -> egui::Pos2 {
        let (sw, sh) = macos::screen_size().unwrap_or((1440.0, 900.0));
        let (cx, cy) = macos::cursor_position().unwrap_or((sw / 2.0, sh / 3.0));
        let (x, y) = (cx - size.x / 2.0, cy + 24.0);
        // Границы известны только для главного экрана. Если курсор не на нём,
        // подгонка увела бы список на соседний монитор — там ставим как есть.
        if (0.0..sw).contains(&cx) && (0.0..sh).contains(&cy) {
            return egui::pos2(
                x.clamp(12.0, (sw - size.x - 12.0).max(12.0)),
                y.clamp(12.0, (sh - size.y - 12.0).max(12.0)),
            );
        }
        egui::pos2(x, y)
    }

    fn close_picker(&mut self, ctx: &egui::Context) {
        self.picker = false;
        self.picker_closed = Instant::now();
        ctx.send_viewport_cmd(egui::ViewportCommand::Visible(false));
        macos::set_window_opaque(true);
        // Обычный вид возвращаем сразу, пока окно скрыто: иначе настройки,
        // открытые из трея, показались бы плашкой без рамки поверх всего.
        ctx.send_viewport_cmd(egui::ViewportCommand::Decorations(true));
        ctx.send_viewport_cmd(egui::ViewportCommand::WindowLevel(
            egui::WindowLevel::Normal,
        ));
        ctx.send_viewport_cmd(egui::ViewportCommand::InnerSize(self.main_size));
        if let Some(pid) = self.picker_return_pid.take() {
            macos::activate_app(pid);
        }
    }

    /// Кладёт выбранное в буфер и вставляет туда, откуда пришёл пользователь.
    /// Буфер после вставки не восстанавливается: запись должна остаться в нём,
    /// чтобы её можно было вставить ещё раз руками.
    fn paste_from_picker(&mut self, ctx: &egui::Context, text: String) {
        let target = self.picker_target.take();
        let return_pid = self.picker_return_pid;
        self.close_picker(ctx);
        let shared = self.shared.clone();
        std::thread::spawn(move || {
            // Ждём, пока система вернёт фокус прежней программе: вставка
            // раньше этого уйдёт в никуда.
            let result = (|| -> anyhow::Result<bool> {
                if let Some(target) = target {
                    let deadline = Instant::now() + Duration::from_millis(800);
                    let mut reactivated = false;
                    while Instant::now() < deadline {
                        if target.is_current() {
                            // Небольшая пауза, чтобы окно-получатель успело
                            // восстановить first responder после возврата фокуса.
                            std::thread::sleep(Duration::from_millis(40));
                            return insert::insert_into(&text, false, &target);
                        }
                        if !reactivated {
                            // ViewportCommand::Visible(false) выполняется в конце
                            // кадра, поэтому повторяем активацию уже после скрытия.
                            std::thread::sleep(Duration::from_millis(30));
                            macos::activate_app(target.pid);
                            reactivated = true;
                        } else {
                            std::thread::sleep(Duration::from_millis(25));
                        }
                    }
                } else if let Some(pid) = return_pid {
                    let deadline = Instant::now() + Duration::from_millis(800);
                    while Instant::now() < deadline {
                        if macos::frontmost_app_pid() == Some(pid) {
                            std::thread::sleep(Duration::from_millis(40));
                            insert::insert(&text, false, None)?;
                            return Ok(true);
                        }
                        macos::activate_app(pid);
                        std::thread::sleep(Duration::from_millis(30));
                    }
                }
                insert::write_clipboard(&text)?;
                Ok(false)
            })();
            match result {
                Ok(true) => {}
                Ok(false) => {
                    log::warn!("вставка из списка: прежнее окно не вернулось вперёд");
                    shared.notify("Цель вставки не подтверждена, текст в буфере");
                }
                Err(e) => shared.notify(format!("Не вставить из истории: {e}")),
            }
        });
    }

    /// Только в буфер, без вставки: бывает нужно унести кусок в программу,
    /// куда ⌘V не проходит.
    fn copy_from_picker(&mut self, ctx: &egui::Context, text: String) {
        self.close_picker(ctx);
        let _ = insert::write_clipboard(&text);
    }

    /// Плашка списка: полупрозрачная, со скруглением, без рамки окна.
    fn ui_picker_window(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        // Клик мимо списка должен его убирать — но только после того, как
        // фокус хоть раз пришёл. Окно показывается из фонового прохода, и
        // до появления на экране оно не сфокусировано; закрываться на этом
        // основании значило бы закрыться сразу после открытия.
        let focused = ctx.input(|i| i.viewport().focused.unwrap_or(true));
        self.picker_focused |= focused;
        if self.picker_focused && !focused {
            self.close_picker(&ctx);
            return;
        }
        // Фокуса нет и через три секунды — списком всё равно не управлять:
        // ни Esc, ни стрелки до него не дойдут.
        if !self.picker_focused && self.picker_opened.elapsed() > Duration::from_secs(3) {
            log::warn!("список буфера так и не получил фокус, закрываю");
            self.close_picker(&ctx);
            return;
        }

        let frame = egui::Frame::new()
            .fill(egui::Color32::from_rgba_unmultiplied(20, 20, 24, 234))
            .stroke(egui::Stroke::new(
                1.0,
                egui::Color32::from_rgba_unmultiplied(255, 255, 255, 38),
            ))
            .corner_radius(egui::CornerRadius::same(14))
            .inner_margin(egui::Margin::same(12));
        egui::CentralPanel::default()
            .frame(frame)
            .show(ui, |ui| self.ui_picker(ui));
    }

    fn ui_picker(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();

        // Плашка тёмная всегда, а тема приложения может быть светлой —
        // цвета текста и полей задаём явно, иначе на тёмном будет тёмное.
        {
            let v = &mut ui.style_mut().visuals;
            v.override_text_color = Some(egui::Color32::from_rgb(232, 232, 238));
            v.extreme_bg_color = egui::Color32::from_rgba_unmultiplied(255, 255, 255, 18);
            v.selection.bg_fill = egui::Color32::from_rgb(58, 104, 190);
            v.widgets.hovered.weak_bg_fill =
                egui::Color32::from_rgba_unmultiplied(255, 255, 255, 22);
        }

        let recent = self.cfg.general.clipboard_recent.clamp(1, 100);

        // Клавиши списка забираем у поля поиска заранее: иначе ↑↓ двигали бы
        // ещё и каретку в самом поле, а Enter уходил бы в него. `consume_key`
        // убирает событие из очереди, поэтому поле его уже не увидит.
        let (nav_down, nav_up, enter, shift_enter, escape) = if self.picker_focused {
            ui.input_mut(|i| {
                (
                    i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowDown),
                    i.consume_key(egui::Modifiers::NONE, egui::Key::ArrowUp),
                    i.consume_key(egui::Modifiers::NONE, egui::Key::Enter),
                    i.consume_key(egui::Modifiers::SHIFT, egui::Key::Enter),
                    i.consume_key(egui::Modifiers::NONE, egui::Key::Escape),
                )
            })
        } else {
            (false, false, false, false, false)
        };

        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("Буфер обмена").strong());
            ui.label(
                egui::RichText::new("↑ ↓ — выбор,  Enter — вставить,  ⇧Enter — в буфер,  Esc")
                    .size(11.0)
                    .color(egui::Color32::from_rgb(150, 150, 162)),
            );
        });
        ui.add_space(6.0);

        let search = ui.add(
            egui::TextEdit::singleline(&mut self.picker_query)
                .desired_width(f32::INFINITY)
                .hint_text("поиск по всей истории"),
        );
        // Фокус в поле поиска: окно открылось по горячей клавише, и печатать
        // пользователь начнёт сразу.
        if !search.has_focus() {
            search.request_focus();
        }

        let query = self.picker_query.trim().to_lowercase();
        // Без запроса — ровно столько последних записей, сколько попросили в
        // настройках. С запросом ищем по всей истории: иначе поиск отвечал бы
        // «ничего нет» о том, что лежит парой строк ниже предела.
        //
        // Копируем только то, что покажем. В истории до пятисот записей, а в
        // одну помещается до 64 КБ; копировать это целиком на каждом кадре
        // означало бы десятки мегабайт в секунду на ровном месте.
        let (found, total) = {
            let entries = self.shared.clipboard.entries.lock().unwrap();
            let found: Vec<Arc<crate::clipboard::Entry>> = if query.is_empty() {
                entries.iter().take(recent).cloned().collect()
            } else {
                entries
                    .iter()
                    .filter(|e| e.text.to_lowercase().contains(&query))
                    .take(200)
                    .cloned()
                    .collect()
            };
            (found, entries.len())
        };

        // Пока окно было скрыто, eframe копил ввод и отдаёт его одним махом
        // в первом же проходе. Разбирать клавиши до прихода фокуса значило бы
        // закрыть список чужим Esc, нажатым когда-то раньше.
        let keys = self.picker_focused;
        if keys && escape {
            self.close_picker(&ctx);
            return;
        }
        let moved = keys && (nav_down || nav_up);
        if keys && nav_down && !found.is_empty() {
            self.picker_index = (self.picker_index + 1).min(found.len() - 1);
        }
        if keys && nav_up {
            self.picker_index = self.picker_index.saturating_sub(1);
        }
        if self.picker_index >= found.len() {
            self.picker_index = found.len().saturating_sub(1);
        }
        if keys && (enter || shift_enter) {
            if let Some(entry) = found.get(self.picker_index) {
                let text = entry.text.clone();
                if shift_enter {
                    self.copy_from_picker(&ctx, text);
                } else {
                    self.paste_from_picker(&ctx, text);
                }
                return;
            }
        }

        ui.add_space(6.0);
        if found.is_empty() {
            ui.label(if total == 0 {
                "История пуста. Скопируйте что-нибудь, и оно появится здесь."
            } else {
                "Ничего не нашлось."
            });
            return;
        }

        let mut chosen: Option<String> = None;
        egui::ScrollArea::vertical().show(ui, |ui| {
            for (i, entry) in found.iter().enumerate() {
                let selected = i == self.picker_index;
                let response = picker_row(ui, &mut self.icons, entry, i + 1, selected);
                if response.clicked() {
                    chosen = Some(entry.text.clone());
                }
                if selected && moved {
                    response.scroll_to_me(None);
                }
            }
        });

        if let Some(text) = chosen {
            self.paste_from_picker(&ctx, text);
        }
    }

    fn ui_actions(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        ui.label(egui::RichText::new("Действия над выделенным текстом").strong());
        ui.weak(
            "Выделяете текст, нажимаете сочетание — результат ложится в буфер обмена, \
             и у курсора появляется плашка «в буфере». Вставляете сами, ⌘V.",
        );
        ui.add_space(8.0);

        ui.horizontal(|ui| {
            if ui.button("+  Новое действие").clicked() {
                let action = TextAction::default();
                self.set_capturing(None);
                self.editing_action = Some(action.id.clone());
                self.cfg.actions.push(action);
            }
            if ui.button("+  Ответ по моим данным").clicked() {
                let action = crate::actions::answer_action(Endpoint::default());
                self.set_capturing(None);
                self.editing_action = Some(action.id.clone());
                self.cfg.actions.push(action);
            }
        });
        ui.weak(
            "«Ответ по моим данным» — заготовка: указываете файл со сведениями о себе, \
             выделяете чужое сообщение, жмёте сочетание и получаете готовый ответ на \
             языке этого сообщения.",
        );
        ui.add_space(6.0);

        let ids: Vec<String> = self.cfg.actions.iter().map(|a| a.id.clone()).collect();
        let mut to_remove: Option<String> = None;
        let mut to_move: Option<(usize, isize)> = None;

        egui::ScrollArea::vertical().show(ui, |ui| {
            for (index, id) in ids.iter().enumerate() {
                let Some(pos) = self.cfg.actions.iter().position(|a| &a.id == id) else {
                    continue;
                };
                let expanded = self.editing_action.as_deref() == Some(id.as_str());

                ui.push_id(id, |ui| {
                    ui.horizontal(|ui| {
                        // Галочка без подписи читалась как непонятный квадратик.
                        let mut e = self.cfg.actions[pos].enabled;
                        let response = ui.checkbox(&mut e, "вкл").on_hover_text(
                            "Выключенное действие не срабатывает по своему сочетанию \
                                 и не занимает его",
                        );
                        if response.changed() {
                            self.cfg.actions[pos].enabled = e;
                        }
                        let name = self.cfg.actions[pos].name.clone();
                        let hotkey = self.cfg.actions[pos].hotkey.clone();
                        let after = self.cfg.actions[pos].after_dictation;
                        let mut title = if hotkey.is_empty() {
                            format!("{name}  —  сочетание не задано")
                        } else {
                            format!("{name}  —  {}", hotkey.label())
                        };
                        if after {
                            title.push_str("  ·  после диктовки");
                        }
                        if ui.selectable_label(expanded, title).clicked() {
                            self.set_capturing(None);
                            self.editing_action = if expanded { None } else { Some(id.clone()) };
                        }
                        if index > 0 && ui.small_button("↑").clicked() {
                            to_move = Some((pos, -1));
                        }
                        if index + 1 < ids.len() && ui.small_button("↓").clicked() {
                            to_move = Some((pos, 1));
                        }
                        if ui.small_button("Удалить").clicked() {
                            to_remove = Some(id.clone());
                        }
                    });

                    if expanded {
                        ui.add_space(4.0);
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            self.ui_action_editor(ui, pos);
                        });
                        ui.add_space(6.0);
                    }
                });
            }
        });

        if let Some((pos, delta)) = to_move {
            let target = (pos as isize + delta).clamp(0, self.cfg.actions.len() as isize - 1);
            self.cfg.actions.swap(pos, target as usize);
        }
        if let Some(id) = to_remove {
            self.cfg.actions.retain(|a| a.id != id);
            if self.editing_action.as_deref() == Some(id.as_str()) {
                self.editing_action = None;
            }
            if matches!(&self.capture_target, Some(CaptureTarget::Action(cid)) if cid == &id) {
                self.set_capturing(None);
            }
        }
    }

    fn ui_action_editor(&mut self, ui: &mut egui::Ui, pos: usize) {
        let id = self.cfg.actions[pos].id.clone();

        labeled(ui, "Название", |ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.cfg.actions[pos].name).desired_width(280.0),
            );
        });

        // --- сочетание клавиш ---
        let capturing =
            matches!(&self.capture_target, Some(CaptureTarget::Action(cid)) if cid == &id);
        ui.horizontal(|ui| {
            ui.add_sized([130.0, 20.0], egui::Label::new("Сочетание"));
            if capturing {
                let shown = if self.capture_preview.is_empty() {
                    "нажмите клавиши…".to_string()
                } else {
                    format!(
                        "{}  ({})",
                        Binding::new(self.capture_preview.clone()).label(),
                        self.capture_preview.len()
                    )
                };
                ui.colored_label(egui::Color32::from_rgb(90, 140, 240), shown);
                if ui
                    .add_enabled(!self.capture_preview.is_empty(), egui::Button::new("ОК"))
                    .clicked()
                {
                    self.cfg.actions[pos].hotkey = Binding::new(self.capture_preview.clone());
                    self.set_capturing(None);
                }
                if ui.button("Отмена").clicked() {
                    self.set_capturing(None);
                }
            } else {
                ui.label(self.cfg.actions[pos].hotkey.label());
                if ui.button("Задать").clicked() {
                    self.set_capturing(Some(CaptureTarget::Action(id.clone())));
                }
                if !self.cfg.actions[pos].hotkey.is_empty() && ui.button("Убрать").clicked() {
                    self.cfg.actions[pos].hotkey = Binding::new(Vec::new());
                }
            }
        });

        // Сочетание действия не должно совпадать с диктовкой, буфером и другими действиями.
        let own = self.cfg.actions[pos].hotkey.clone();
        if !own.is_empty() {
            if own == self.cfg.general.hotkey {
                ui.colored_label(
                    egui::Color32::from_rgb(220, 80, 80),
                    "Занято — это сочетание уже стоит на диктовке",
                );
            } else if own == self.cfg.general.clipboard_hotkey {
                ui.colored_label(
                    egui::Color32::from_rgb(220, 80, 80),
                    "Занято — это сочетание уже открывает буфер обмена",
                );
            } else if own == self.cfg.general.paste_last_hotkey {
                ui.colored_label(
                    egui::Color32::from_rgb(220, 80, 80),
                    "Занято — это сочетание уже вставляет последнее",
                );
            } else if let Some(other) =
                self.cfg.actions.iter().enumerate().find(|(i, a)| {
                    *i != pos && a.enabled && a.hotkey == own && !a.hotkey.is_empty()
                })
            {
                ui.colored_label(
                    egui::Color32::from_rgb(220, 80, 80),
                    format!("Занято — это сочетание уже у действия «{}»", other.1.name),
                );
            } else {
                match self.verdict_cached(&own) {
                    conflicts::Verdict::Free => {
                        ui.colored_label(
                            egui::Color32::from_rgb(60, 160, 90),
                            "Сочетание свободно",
                        );
                    }
                    conflicts::Verdict::Taken(why) => {
                        ui.colored_label(
                            egui::Color32::from_rgb(220, 80, 80),
                            format!("Занято — {why}"),
                        );
                    }
                    conflicts::Verdict::Risky(why) => {
                        ui.colored_label(
                            egui::Color32::from_rgb(220, 130, 40),
                            format!("Осторожно — {why}"),
                        );
                    }
                }
            }
        }

        // --- поставщик и модель ---
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.add_sized([130.0, 20.0], egui::Label::new("Поставщик"));
            let mut provider = self.cfg.actions[pos].endpoint.provider;
            egui::ComboBox::from_id_salt(format!("prov-{id}"))
                .width(200.0)
                .selected_text(provider.label())
                .show_ui(ui, |ui| {
                    for p in Provider::ALL {
                        ui.selectable_value(&mut provider, p, p.label());
                    }
                });
            self.cfg.actions[pos].endpoint.set_provider(provider);
        });

        let provider = self.cfg.actions[pos].endpoint.provider;
        if provider == Provider::Custom
            || !self.cfg.actions[pos].endpoint.base_url_override.is_empty()
        {
            labeled(ui, "Адрес API", |ui| {
                ui.add(
                    egui::TextEdit::singleline(
                        &mut self.cfg.actions[pos].endpoint.base_url_override,
                    )
                    .desired_width(320.0)
                    .hint_text(provider.default_base_url()),
                );
            });
        }

        // У локального поставщика поля модели нет: она одна на всё
        // приложение и выбирается в настройках распознавания. Иначе два
        // действия могли бы указать разные модели, и в памяти оказались бы
        // обе — по три гигабайта каждая.
        if provider.is_local() {
            let chosen = crate::models::find(&self.cfg.local_llm.model);
            let ready = chosen.is_some_and(|spec| self.installed(spec));
            labeled(ui, "Модель", |ui| match chosen {
                Some(spec) if ready => {
                    ui.label(spec.title);
                }
                Some(spec) => {
                    ui.colored_label(
                        egui::Color32::from_rgb(220, 130, 40),
                        format!("{} — не скачана", spec.title),
                    );
                }
                None => {
                    ui.colored_label(
                        egui::Color32::from_rgb(220, 130, 40),
                        "не выбрана в настройках распознавания",
                    );
                }
            });
        } else {
            ui.horizontal(|ui| {
                ui.add_sized([130.0, 20.0], egui::Label::new("Модель"));
                let known = self
                    .provider_models
                    .get(&provider)
                    .cloned()
                    .unwrap_or_default();
                if known.is_empty() {
                    ui.add(
                        egui::TextEdit::singleline(&mut self.cfg.actions[pos].endpoint.model)
                            .desired_width(240.0),
                    );
                } else {
                    let current = self.cfg.actions[pos].endpoint.model.clone();
                    egui::ComboBox::from_id_salt(format!("model-{id}"))
                        .width(240.0)
                        .selected_text(if current.is_empty() {
                            "выберите модель".to_string()
                        } else {
                            current
                        })
                        .show_ui(ui, |ui| {
                            for m in &known {
                                ui.selectable_value(
                                    &mut self.cfg.actions[pos].endpoint.model,
                                    m.clone(),
                                    m,
                                );
                            }
                        });
                }
                if ui.button("Считать модели").clicked() {
                    let endpoint = self.cfg.actions[pos].endpoint.clone();
                    self.fetch_models(&endpoint);
                }
            });
            if provider.signs_in() {
                ui.add_space(4.0);
                let endpoint = self.cfg.actions[pos].endpoint.clone();
                self.ui_chatgpt_account(ui, &endpoint);
            } else {
                ui.weak(
                    "Список моделей у части поставщиков отдаётся без ключа, поэтому \
                     успешное чтение ещё не значит, что ключ рабочий — для этого есть \
                     отдельная проверка ниже.",
                );

                ui.add_space(4.0);
                let endpoint = self.cfg.actions[pos].endpoint.clone();
                self.ui_provider_key(ui, &endpoint);
            }
        }

        // --- промпт и вывод ---
        ui.add_space(8.0);
        ui.label("Промпт:");
        ui.add(
            egui::TextEdit::multiline(&mut self.cfg.actions[pos].prompt)
                .desired_rows(4)
                .desired_width(f32::INFINITY),
        );
        ui.weak("Выделенный текст приходит модели отдельным сообщением, вставлять его в промпт не нужно.");

        ui.add_space(6.0);
        let mut replace = self.cfg.actions[pos].output == Output::Replace;
        if ui
            .checkbox(
                &mut replace,
                "Вставлять сразу — заменить выделенный текст результатом",
            )
            .changed()
        {
            self.cfg.actions[pos].output = if replace {
                Output::Replace
            } else {
                Output::Clipboard
            };
        }
        ui.weak(self.cfg.actions[pos].output.hint());

        // --- файл со сведениями ---
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            ui.add_sized([130.0, 20.0], egui::Label::new("Файл с данными"));
            ui.add(
                egui::TextEdit::singleline(&mut self.cfg.actions[pos].context_file)
                    .desired_width(240.0)
                    .hint_text("не задан"),
            );
            if ui.button("Выбрать").clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Текст и Markdown", &["md", "markdown", "txt"])
                    .pick_file()
                {
                    self.cfg.actions[pos].context_file = path.to_string_lossy().to_string();
                }
            }
            if !self.cfg.actions[pos].context_file.is_empty() && ui.button("Убрать").clicked()
            {
                self.cfg.actions[pos].context_file.clear();
            }
        });
        ui.checkbox(
            &mut self.cfg.actions[pos].require_context,
            "Не запускать без файла данных",
        );
        if self.cfg.actions[pos].missing_context() {
            ui.colored_label(
                egui::Color32::from_rgb(220, 130, 40),
                "Для этого действия требуется файл данных",
            );
        } else if self.cfg.actions[pos].context_file.trim().is_empty()
            && self.cfg.actions[pos].expects_context()
        {
            ui.weak("Промпт упоминает сведения; при необходимости включите требование файла выше.");
        }
        // Обратный случай к проверке выше: файл выбран, а промпт про него
        // молчит. Тогда сведения уходят в каждый запрос впустую, а
        // пользователь считает, что действие ими пользуется, — именно так
        // файл и оказывается прикреплённым не к тому действию.
        if !self.cfg.actions[pos].context_file.trim().is_empty() {
            let prompt = self.cfg.actions[pos].prompt.to_lowercase();
            let mentions = ["сведени", "данны", "файл", "информаци", "контекст"]
                .iter()
                .any(|w| prompt.contains(w));
            if !mentions {
                ui.colored_label(
                    egui::Color32::from_rgb(220, 130, 40),
                    "Файл выбран, но промпт на него не ссылается — сведения уходят \
                     в каждый запрос впустую",
                );
            }
        }
        if !self.cfg.actions[pos].context_file.is_empty() {
            match self.context_check(pos) {
                Ok(Some(chars)) => {
                    ui.colored_label(
                        egui::Color32::from_rgb(60, 160, 90),
                        format!("Файл читается: {chars} символов"),
                    );
                }
                Ok(None) => {}
                Err(e) => {
                    ui.colored_label(egui::Color32::from_rgb(220, 80, 80), e);
                }
            }
            ui.weak(
                "Содержимое уходит в каждый запрос отдельным сообщением. Файл \
                 перечитывается при каждом запуске, так что правки подхватываются \
                 без перезапуска приложения.",
            );
        }

        ui.add_space(6.0);
        ui.checkbox(
            &mut self.cfg.actions[pos].after_dictation,
            "Использовать после диктовки",
        );
        ui.checkbox(
            &mut self.cfg.actions[pos].correction_only,
            "Строго проверять как корректуру",
        );
        ui.weak(
            "Надиктованный текст пройдёт через этот промпт до вставки. Результат \
             и сочетание клавиш здесь ни при чём — они для ручного запуска.",
        );
        if self.cfg.actions[pos].after_dictation {
            ui.colored_label(
                egui::Color32::from_rgb(220, 130, 40),
                "Время ответа модели добавляется к каждой диктовке",
            );
            ui.weak(
                "Крупная модель здесь обойдётся дорого по ожиданию: разница между \
                 быстрой и большой на короткой фразе — секунды против десятка секунд.",
            );
        }

        ui.add_space(6.0);
        let has_context = !self.cfg.actions[pos].context_file.trim().is_empty();
        ui.checkbox(
            &mut self.cfg.actions[pos].fallback_local,
            "Обработать локальной моделью, если поставщик не ответил",
        );
        if has_context {
            ui.weak(
                "Файл сведений уйдёт и локальной модели: контекст подбирается под \
                 запрос. Если файл окажется слишком велик, действие скажет об этом, \
                 а текст вставится без обработки.",
            );
        }
        if self.cfg.actions[pos].fallback_local {
            if self.cfg.local_llm.model.is_empty() {
                ui.colored_label(
                    egui::Color32::from_rgb(220, 130, 40),
                    "Локальная модель не выбрана — выберите её в настройках распознавания",
                );
            } else if !crate::models::find(&self.cfg.local_llm.model)
                .is_some_and(|m| self.installed(m))
            {
                ui.colored_label(
                    egui::Color32::from_rgb(220, 130, 40),
                    "Выбранная локальная модель не скачана — до этого дело не дойдёт",
                );
            }
        }
    }

    fn ui_update_block(&mut self, ui: &mut egui::Ui) {
        let mut install: Option<updater::Release> = None;
        let mut relaunch: Option<std::path::PathBuf> = None;
        let mut recheck = false;

        match &self.update {
            UpdateState::Idle => {
                if ui.button("Проверить обновления").clicked() {
                    recheck = true;
                }
            }
            UpdateState::Checking(_) => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Проверяю…");
                });
            }
            UpdateState::UpToDate => {
                ui.colored_label(
                    egui::Color32::from_rgb(60, 160, 90),
                    "Установлена последняя версия",
                );
                if ui.button("Проверить ещё раз").clicked() {
                    recheck = true;
                }
            }
            UpdateState::Available(r) => {
                ui.colored_label(
                    egui::Color32::from_rgb(90, 140, 240),
                    format!("Доступна версия {}", r.version),
                );
                if !r.notes.trim().is_empty() {
                    ui.collapsing("Что нового", |ui| {
                        ui.weak(r.notes.trim());
                    });
                }
                if ui.button("Установить и перезапустить").clicked() {
                    install = Some(r.clone());
                }
                ui.weak(
                    "Образ скачивается самим приложением, поэтому карантин на него \
                     не ставится и снимать его вручную не придётся.",
                );
            }
            UpdateState::Installing(_) => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Скачиваю и ставлю…");
                });
            }
            UpdateState::Installed(path) => {
                ui.colored_label(
                    egui::Color32::from_rgb(60, 160, 90),
                    "Обновление установлено",
                );
                if ui.button("Перезапустить сейчас").clicked() {
                    relaunch = Some(path.clone());
                }
            }
            UpdateState::Failed(e) => {
                ui.colored_label(egui::Color32::from_rgb(220, 80, 80), format!("Ошибка: {e}"));
                if ui.button("Попробовать снова").clicked() {
                    recheck = true;
                }
            }
        }

        if recheck {
            self.start_update_check();
        }
        if let Some(r) = install {
            self.start_update_install(r);
        }
        if let Some(path) = relaunch {
            if self.key_migration.is_none() && self.flush_config() {
                updater::relaunch(&path);
            }
        }
    }

    fn ui_history(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.filter, HistoryFilter::All, "Все");
            ui.selectable_value(&mut self.filter, HistoryFilter::Transformed, "С обработкой");
            ui.selectable_value(&mut self.filter, HistoryFilter::Errors, "Ошибки");
            ui.separator();
            if ui.button("Очистить историю").clicked() {
                match self.shared.clear_history() {
                    Ok(()) => self.toast("История очищена"),
                    Err(e) => self.toast(format!("Не очистить историю: {e}")),
                }
            }
        });
        ui.add_space(6.0);

        let entries = self.shared.history.lock().unwrap().clone();
        let filtered: Vec<&history::Entry> = entries
            .iter()
            .map(AsRef::as_ref)
            .filter(|e| match self.filter {
                HistoryFilter::All => true,
                HistoryFilter::Transformed => e.was_transformed(),
                HistoryFilter::Errors => e.error.is_some(),
            })
            .collect();

        if filtered.is_empty() {
            ui.weak("Пока пусто.");
            return;
        }

        let mut forget = false;
        let mut remember = None;
        for (i, (heard, meant)) in self.suggested.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.label(format!("Всегда заменять «{heard}» на «{meant}»?"));
                if ui.small_button("Запомнить").clicked() {
                    remember = Some(i);
                }
                forget |= ui.small_button("Нет").clicked();
            });
        }
        if let Some(i) = remember {
            let (heard, meant) = self.suggested.remove(i);
            crate::dictionary::add(&mut self.cfg.stt.dictionary, &heard, &meant);
            self.toast("Добавлено в личный словарь");
        } else if forget {
            self.suggested.clear();
        }

        let mut copy: Option<String> = None;
        let mut correct: Option<(chrono::DateTime<chrono::Local>, String, String)> = None;
        let mut correcting = self.correcting.take();
        egui::ScrollArea::vertical().show(ui, |ui| {
            for (i, e) in filtered.iter().enumerate() {
                ui.push_id(i, |ui| {
                    ui.horizontal(|ui| {
                        ui.weak(e.at.format("%d.%m %H:%M:%S").to_string());
                        ui.weak("·");
                        ui.weak(&e.mode);
                        ui.weak("·");
                        if let Some(engine) = &e.engine {
                            ui.weak(engine);
                            ui.weak("·");
                        }
                        ui.weak(format!("{:.1} с речи", e.duration_secs));
                        ui.weak("·");
                        ui.weak(format!("{} мс", e.latency_ms));
                    });

                    if let Some(err) = &e.error {
                        ui.colored_label(egui::Color32::from_rgb(220, 80, 80), err);
                    }
                    if !e.final_text.is_empty() {
                        ui.label(&e.final_text);
                        if e.was_transformed() {
                            ui.collapsing("Исходное распознавание", |ui| {
                                ui.weak(&e.raw_text);
                            });
                        }
                        ui.horizontal(|ui| {
                            if ui.small_button("Копировать").clicked() {
                                copy = Some(e.final_text.clone());
                            }
                            if e.was_transformed()
                                && ui.small_button("Копировать оригинал").clicked()
                            {
                                copy = Some(e.raw_text.clone());
                            }
                            if e.raw_text.is_empty() {
                                return; // действие над текстом, а не диктовка
                            }
                            if e.corrected.is_some() {
                                ui.weak("проверено");
                            } else if ui
                                .small_button("Верно")
                                .on_hover_text("Текст распознан точно — годится для обучения")
                                .clicked()
                            {
                                correct = Some((e.at, e.final_text.clone(), e.final_text.clone()));
                            }
                            if ui.small_button("Исправить").clicked() {
                                correcting =
                                    Some((e.at, e.truth().unwrap_or(&e.final_text).to_owned()));
                            }
                        });
                        let mut close = false;
                        if let Some((_, text)) = correcting.as_mut().filter(|(at, _)| *at == e.at) {
                            ui.add(egui::TextEdit::multiline(text).desired_width(f32::INFINITY));
                            ui.horizontal(|ui| {
                                if ui.button("Сохранить").clicked() && !text.trim().is_empty()
                                {
                                    let fixed = text.trim().to_owned();
                                    correct = Some((e.at, e.final_text.clone(), fixed));
                                    close = true;
                                }
                                close |= ui.button("Отмена").clicked();
                            });
                        } else if let Some(truth) = e.truth().filter(|t| *t != e.final_text) {
                            ui.weak(format!("Исправлено: {truth}"));
                        }
                        if close {
                            correcting = None;
                        }
                    }
                    ui.separator();
                });
            }
        });

        self.correcting = correcting;
        if let Some((at, was, now)) = correct {
            match self.shared.correct_history(at, &now) {
                Ok(()) => self.suggested = crate::dictionary::suggest(&was, &now),
                Err(e) => self.toast(format!("Не сохранить исправление: {e}")),
            }
        }
        if let Some(text) = copy {
            let _ = insert::write_clipboard(&text);
            self.toast("Скопировано");
        }
    }

    /// Общий буфер с телефоном: ссылка, состояние и код для камеры.
    fn ui_shared_clipboard(&mut self, ui: &mut egui::Ui) {
        use crate::shared_clipboard::{qr, Link, Status, ACCOUNT};
        ui.label("Общий буфер с телефоном");
        let sharing = self.shared.sharing.clone();
        let Some(link) = sharing.link() else {
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.clipboard_link_input)
                        .password(true)
                        .hint_text("dictator://clipboard/…")
                        .desired_width(260.0),
                );
                let link = Link::parse(&self.clipboard_link_input);
                let clicked = ui
                    .add_enabled(link.is_some(), egui::Button::new("Подключить"))
                    .clicked();
                if let Some(link) = link.filter(|_| clicked) {
                    match self.cfg.set_key_for(ACCOUNT, &link.to_string()) {
                        Ok(()) => {
                            self.cfg.general.clipboard_shared = true;
                            self.clipboard_link_input.clear();
                            self.clipboard_code = qr(&link.to_string()).ok();
                            sharing.join(Some(link));
                        }
                        Err(e) => self.toast(format!("Не сохранить ссылку: {e}")),
                    }
                }
            });
            ui.weak(
                "Скопированное на компьютере появляется в клавиатуре Dictator и наоборот. \
                 Записи шифруются ключом из ссылки, посредник прочитать их не может. \
                 Пароли из менеджеров паролей не передаются.",
            );
            return;
        };
        let green = egui::Color32::from_rgb(70, 160, 90);
        let orange = egui::Color32::from_rgb(220, 130, 40);
        match sharing.status() {
            Status::Connected => ui.colored_label(green, "Подключён"),
            Status::Off | Status::Connecting => ui.weak("Подключается…"),
            Status::Unreachable(e) => ui.colored_label(orange, format!("Нет связи: {e}")),
            Status::Refused => ui.colored_label(
                orange,
                "Ссылка больше не действует. Отключите буфер и вставьте новую.",
            ),
        };
        ui.horizontal(|ui| {
            let shown = self.clipboard_code.is_some();
            let label = if shown {
                "Скрыть код"
            } else {
                "Показать код для телефона"
            };
            if ui.button(label).clicked() {
                self.clipboard_code = if shown { None } else { qr(&link).ok() };
            }
            if ui.button("Отключить").clicked() {
                sharing.join(None);
                self.clipboard_code = None;
                self.cfg.general.clipboard_shared = false;
                if let Err(e) = self.cfg.set_key_for(ACCOUNT, "") {
                    self.toast(format!("Не удалить ссылку: {e}"));
                }
            }
        });
        if let Some((side, dark)) = &self.clipboard_code {
            ui.weak(
                "Наведите камеру телефона и откройте ссылку в Dictator. Если камера показывает \
                 её просто текстом, скопируйте его и откройте в Dictator «Буфер обмена» → \
                 «Общий буфер обмена». Не показывайте код другим: по нему можно читать всё, \
                 что вы копируете.",
            );
            paint_code(ui, *side, dark);
        }
        // Состояние меняется в другом потоке.
        ui.ctx().request_repaint_after(Duration::from_millis(500));
    }

    fn ui_clipboard(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new("История буфера обмена").strong());
            if !self.cfg.general.clipboard_hotkey.is_empty() {
                ui.weak(format!(
                    "быстрый выбор: {}",
                    self.cfg.general.clipboard_hotkey.label()
                ));
            }
        });
        if !self.cfg.general.clipboard_history {
            ui.colored_label(
                egui::Color32::from_rgb(220, 130, 40),
                "Запоминание выключено — включите в настройках.",
            );
        }
        ui.add_space(6.0);

        ui.horizontal(|ui| {
            if ui.button("Очистить историю").clicked() {
                match self.shared.clipboard.clear() {
                    Ok(()) => self.toast("История буфера очищена"),
                    Err(e) => self.toast(format!("Не очистить историю буфера: {e}")),
                }
            }
            let days = self.cfg.general.clipboard_days;
            if days > 0 {
                ui.weak(format!("хранится {days} дн."));
            }
        });
        ui.add_space(6.0);

        // Как и в списке выбора: копируем только показываемое.
        let entries: Vec<Arc<crate::clipboard::Entry>> = {
            let guard = self.shared.clipboard.entries.lock().unwrap();
            guard.iter().take(300).cloned().collect()
        };
        if entries.is_empty() {
            ui.weak("Пока пусто. Скопируйте что-нибудь, и оно появится здесь.");
            return;
        }

        let mut copy: Option<String> = None;
        egui::ScrollArea::vertical().show(ui, |ui| {
            for (i, entry) in entries.iter().enumerate() {
                ui.push_id(i, |ui| {
                    ui.horizontal(|ui| {
                        let (icon, _) =
                            ui.allocate_exact_size(egui::vec2(18.0, 18.0), egui::Sense::hover());
                        self.icons.draw(ui, icon, entry);
                        ui.weak(entry.at.format("%d.%m %H:%M").to_string());
                        let kind = crate::appicon::kind_of(entry);
                        match &entry.source {
                            Some(source) => {
                                ui.weak("·");
                                // Имя источника цветом своего вида: список
                                // из полусотни записей так читается взглядом,
                                // а не вычитывается построчно.
                                ui.colored_label(kind.color(), source);
                            }
                            None => {
                                ui.weak("·");
                                ui.weak(kind.label());
                            }
                        }
                    });
                    ui.label(entry.preview(160));
                    if ui.small_button("Вернуть в буфер").clicked() {
                        copy = Some(entry.text.clone());
                    }
                    ui.separator();
                });
            }
        });

        if let Some(text) = copy {
            let _ = insert::write_clipboard(&text);
            self.toast("Скопировано");
        }
    }

    fn ui_permissions(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            self.ui_permissions_inner(ui);
        });
    }

    /// Выдаёт все недостающие разрешения одним нажатием.
    ///
    /// У невыданного разрешения сначала стирается запись TCC: после смены
    /// подписи в списке остаётся строка от прежней сборки — тумблер выглядит
    /// включённым, а текущему процессу отказывают, и простое переключение
    /// ничего не меняет. Выданное не трогаем: сброс отобрал бы работающий
    /// доступ.
    fn grant_permissions(&mut self) {
        let (ax, mic, listen) = self.perms.get();
        let mut asked: Vec<&str> = Vec::new();
        if !ax.is_ok() {
            if let Err(e) = permissions::reset_accessibility() {
                self.toast(format!("tccutil: {e}"));
            }
            permissions::prompt_accessibility();
            asked.push("«Универсальный доступ»");
        }
        if !listen.is_ok() {
            if let Err(e) = permissions::reset_input_monitoring() {
                self.toast(format!("tccutil: {e}"));
            }
            permissions::prompt_input_monitoring();
            asked.push("«Мониторинг ввода»");
        }
        if !mic.is_ok() {
            if mic == permissions::Status::Denied {
                let _ = permissions::reset_microphone();
            }
            permissions::prompt_microphone();
            asked.push("«Микрофон»");
        }
        if asked.is_empty() {
            self.toast("Все разрешения уже выданы");
            return;
        }
        // Открываем панель первого невыданного: остальные — соседними
        // пунктами в том же окне, искать их по меню не нужно.
        if !ax.is_ok() {
            permissions::open_accessibility_settings();
        } else if !listen.is_ok() {
            permissions::open_input_monitoring_settings();
        } else {
            permissions::open_microphone_settings();
        }
        self.toast(format!("Включите LLM-dict: {}", asked.join(", ")));
    }

    fn ui_permissions_inner(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        ui.label(egui::RichText::new("Системные разрешения").strong());
        ui.add_space(8.0);

        // Одно нажатие вместо поиска по Системным настройкам: сброс записей,
        // которые остались от прежней подписи, системные диалоги и нужная
        // панель. Раздельные кнопки ниже остаются для точечных случаев.
        ui.horizontal(|ui| {
            if ui
                .button(egui::RichText::new("Выдать разрешения").strong())
                .clicked()
            {
                self.grant_permissions();
            }
            if let Some(app) = bundle_path() {
                if ui.small_button("Перезапустить приложение").clicked() {
                    updater::relaunch(&app);
                }
            }
        });
        ui.weak(
            "Сбрасывает записи, оставшиеся от прежней сборки, показывает системные \
             диалоги и открывает нужную панель. После выдачи — «Перезапустить».",
        );
        ui.add_space(10.0);

        let (ax, mic, listen) = self.perms.get();

        perm_row(
            ui,
            "Универсальный доступ",
            ax,
            "нужен, чтобы слышать горячую клавишу и вставлять текст",
        );
        ui.horizontal(|ui| {
            if ui.button("Запросить").clicked() {
                permissions::prompt_accessibility();
            }
            if ui.button("Открыть настройки").clicked() {
                permissions::open_accessibility_settings();
            }
            if ui.button("Сбросить и выдать заново").clicked() {
                match permissions::reset_accessibility() {
                    Ok(()) => {
                        self.toast("Запись сброшена — выдайте доступ заново");
                        permissions::prompt_accessibility();
                    }
                    Err(e) => self.toast(format!("tccutil: {e}")),
                }
            }
        });
        if !ax.is_ok() {
            ui.add_space(2.0);
            ui.weak(
                "Если в Системных настройках тумблер выглядит включённым, а здесь \
                 написано «запрещён» — там осталась запись от прежней сборки с другой \
                 подписью. Нажмите «Сбросить и выдать заново», затем перезапустите \
                 приложение.",
            );
        }

        ui.add_space(12.0);
        perm_row(
            ui,
            "Мониторинг ввода",
            listen,
            "нужен, чтобы получать клавиши раньше других программ",
        );
        ui.horizontal(|ui| {
            if ui.button("Запросить").clicked() {
                permissions::prompt_input_monitoring();
            }
            if ui.button("Открыть настройки").clicked() {
                permissions::open_input_monitoring_settings();
            }
            if ui.button("Сбросить и выдать заново").clicked() {
                match permissions::reset_input_monitoring() {
                    Ok(()) => {
                        self.toast("Запись сброшена — выдайте доступ заново");
                        permissions::prompt_input_monitoring();
                    }
                    Err(e) => self.toast(format!("tccutil: {e}")),
                }
            }
        });
        if !listen.is_ok() {
            ui.weak(
                "Если тумблер в настройках включён, а здесь написано «запрещён» — \
                 там осталась запись от прежней сборки. Нажмите «Сбросить и выдать \
                 заново», удалите строку LLM-dict из системного списка кнопкой −, \
                 затем перезапустите приложение.",
            );
        }
        if !listen.is_ok() {
            ui.weak(
                "Без него перехватчик работает уровнем выше, и сочетания, которые \
                 забирает другая программа, до нас не доходят.",
            );
        }

        ui.add_space(12.0);
        perm_row(ui, "Микрофон", mic, "нужен для записи речи");
        ui.horizontal(|ui| {
            if ui.button("Запросить").clicked() {
                permissions::prompt_microphone();
            }
            if ui.button("Открыть настройки").clicked() {
                permissions::open_microphone_settings();
            }
            if ui.button("Сбросить").clicked() {
                match permissions::reset_microphone() {
                    Ok(()) => self.toast("Запись сброшена"),
                    Err(e) => self.toast(format!("tccutil: {e}")),
                }
            }
        });

        // Дубликаты ищем не каждый кадр: mdfind — это запуск процесса.
        if self.duplicates_checked.elapsed() > Duration::from_secs(30) {
            self.duplicates = permissions::duplicate_bundles();
            self.duplicates_checked = Instant::now();
        }
        if !self.duplicates.is_empty() {
            ui.add_space(14.0);
            ui.colored_label(
                egui::Color32::from_rgb(220, 130, 40),
                "Найдены другие копии приложения",
            );
            ui.weak(
                "У них тот же идентификатор, но другая подпись. macOS заводит на них \
                 отдельные записи разрешений, а в списке показывает один пункт — \
                 отсюда «доступ выдан, но не работает». Оставьте одну копию.",
            );
            for path in &self.duplicates {
                ui.weak(format!("• {path}"));
            }
        }

        ui.add_space(16.0);
        ui.separator();
        ui.add_space(6.0);
        ui.label(egui::RichText::new("Что видит приложение").strong());
        ui.add_space(4.0);

        let (held, events, regular) = self.shared.hotkey_state.diagnostics();

        // Уровень перехватчика решает, увидим ли мы сочетания, занятые
        // другими программами, — и увидим ли вообще нажатия клавиш.
        if self.shared.hotkey_state.is_hid_level() {
            ui.colored_label(
                egui::Color32::from_rgb(60, 160, 90),
                "Перехватчик на HID-уровне — видит клавиши раньше других программ",
            );
        } else {
            ui.colored_label(
                egui::Color32::from_rgb(220, 130, 40),
                "Перехватчик на уровне сессии",
            );
            ui.weak(
                "Сочетания, которые забирает другая программа, до нас не дойдут. \
                 Выдайте «Мониторинг ввода» выше и перезапустите приложение.",
            );
        }
        ui.add_space(6.0);
        if events == 0 {
            ui.colored_label(
                egui::Color32::from_rgb(220, 80, 80),
                "Ни одного события клавиатуры не получено — слежение не работает. \
                 Выдайте «Универсальный доступ» и перезапустите приложение.",
            );
        } else {
            let shown = if held.is_empty() {
                "ничего не зажато".to_string()
            } else {
                format!(
                    "{}  ({} шт.)",
                    held.iter()
                        .map(|k| crate::binding::key_label(*k))
                        .collect::<Vec<_>>()
                        .join(" + "),
                    held.len()
                )
            };
            ui.horizontal(|ui| {
                ui.label("Сейчас зажато:");
                ui.colored_label(egui::Color32::from_rgb(90, 140, 240), shown);
            });
            ui.weak(format!(
                "Событий получено: {events}. Зажмите нужные клавиши — если здесь \
                 они не появляются, до приложения они не доходят."
            ));

            ui.add_space(4.0);
            // Считаем только количество, без кодов: журнал не должен
            // превращаться в запись того, что печатают.
            let color = if regular == 0 {
                egui::Color32::from_rgb(220, 80, 80)
            } else {
                egui::Color32::from_rgb(60, 160, 90)
            };
            ui.colored_label(color, format!("Нажатий обычных клавиш получено: {regular}"));
            if regular == 0 {
                ui.weak(
                    "Напечатайте несколько букв в любом окне. Если счётчик не растёт, \
                     значит обычные клавиши до перехватчиков не доходят — сочетание с \
                     буквой задать не получится, берите сочетание из модификаторов.",
                );
            }

            let recent = self.shared.hotkey_state.recent_events();
            if !recent.is_empty() {
                ui.add_space(4.0);
                ui.collapsing(
                    "Последние события клавиатуры",
                    |ui| {
                        ui.weak(
                            "Сырой список до всякого разбора. Если здесь нет строк \
                         «нажатие» для обычных клавиш, значит система их \
                         перехватчикам не отдаёт.",
                        );
                        for line in recent.iter().take(14) {
                            ui.monospace(line);
                        }
                    },
                );
            }
        }

        ui.add_space(10.0);
        ui.label(egui::RichText::new("Проверка захвата выделенного").strong());
        ui.weak(
            "Выделите текст в любой программе, вернитесь сюда и нажмите кнопку. \
             Так видно, доходит ли выделение до приложения.",
        );
        if ui.button("Прочитать выделенное").clicked() {
            match crate::insert::copy_selection() {
                Ok((text, _)) => {
                    let preview: String = text.chars().take(120).collect();
                    self.toast(format!(
                        "Прочитано {} симв.: {preview}",
                        text.chars().count()
                    ));
                }
                Err(e) => self.toast(format!("Не прочитать: {e}")),
            }
        }

        ui.add_space(16.0);
        ui.separator();
        ui.add_space(6.0);
        ui.weak(
            "После выдачи «Универсального доступа» приложение нужно перезапустить: \
             macOS не отдаёт разрешение уже запущенному процессу.",
        );
        ui.add_space(4.0);
        ui.weak(format!(
            "Запущено из: {}",
            std::env::current_exe()
                .ok()
                .and_then(|p| p.parent()?.parent()?.parent().map(|p| p.to_path_buf()))
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "неизвестно".into())
        ));
    }
}

fn perm_row(ui: &mut egui::Ui, name: &str, status: permissions::Status, hint: &str) {
    ui.horizontal(|ui| {
        let color = if status.is_ok() {
            egui::Color32::from_rgb(60, 160, 90)
        } else {
            egui::Color32::from_rgb(220, 130, 40)
        };
        let (rect, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
        ui.painter().circle_filled(rect.center(), 4.0, color);
        ui.label(egui::RichText::new(name).strong());
        ui.weak(format!("— {}", status.label()));
    });
    ui.weak(hint);
}

/// Клетки рисуются по целым пикселям и на белом с полями: иначе камера код не
/// читает, особенно в тёмной теме.
fn paint_code(ui: &mut egui::Ui, side: usize, dark: &[bool]) {
    const MARGIN: usize = 4;
    let pixel = 1.0 / ui.ctx().pixels_per_point();
    let cell = (5.0 / pixel).round() * pixel;
    let size = (side + 2 * MARGIN) as f32 * cell;
    let (rect, _) = ui.allocate_exact_size(egui::vec2(size, size), egui::Sense::hover());
    let origin = egui::pos2(
        (rect.min.x / pixel).round() * pixel,
        (rect.min.y / pixel).round() * pixel,
    );
    let painter = ui.painter();
    painter.rect_filled(rect, 4.0, egui::Color32::WHITE);
    for (i, _) in dark.iter().enumerate().filter(|(_, dark)| **dark) {
        let at = egui::vec2(
            (i % side + MARGIN) as f32 * cell,
            (i / side + MARGIN) as f32 * cell,
        );
        painter.rect_filled(
            egui::Rect::from_min_size(origin + at, egui::vec2(cell, cell)),
            0.0,
            egui::Color32::BLACK,
        );
    }
}

fn labeled(ui: &mut egui::Ui, label: &str, content: impl FnOnce(&mut egui::Ui)) {
    ui.horizontal(|ui| {
        ui.add_sized([130.0, 20.0], egui::Label::new(label));
        content(ui);
    });
}

/// Путь к бандлу приложения: перезапуск через `open` принимает его, а не сам
/// бинарник внутри `Contents/MacOS`.
fn bundle_path() -> Option<std::path::PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let macos = exe.parent()?;
    let contents = macos.parent()?;
    contents.parent().map(|bundle| bundle.to_path_buf())
}

/// Список моделей появляется после успешной проверки ключа; до этого — обычное поле.
/// Строка списка выбора: значок источника, номер, время и начало текста.
///
/// Рисуется вручную, а не через `selectable_label`: картинку тому не задать,
/// а разложить строку горизонтально значило бы, что клик по значку записи
/// не выбирает. Здесь вся строка — один отклик.
fn picker_row(
    ui: &mut egui::Ui,
    icons: &mut crate::appicon::Icons,
    entry: &crate::clipboard::Entry,
    number: usize,
    selected: bool,
) -> egui::Response {
    let height = 26.0;
    let (rect, response) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), height),
        egui::Sense::click(),
    );

    if selected {
        ui.painter().rect_filled(
            rect,
            egui::CornerRadius::same(6),
            egui::Color32::from_rgb(58, 104, 190),
        );
    } else if response.hovered() {
        ui.painter().rect_filled(
            rect,
            egui::CornerRadius::same(6),
            egui::Color32::from_rgba_unmultiplied(255, 255, 255, 20),
        );
    }

    // Обрезка по строке: превью укорочено по числу знаков, а не по ширине,
    // и длинное слово иначе вылезло бы за край плашки.
    let painter = ui.painter().with_clip_rect(rect);
    let dim = egui::Color32::from_rgb(158, 158, 172);
    let fg = egui::Color32::from_rgb(232, 232, 238);
    let mut x = rect.left() + 8.0;

    let number = painter.text(
        egui::pos2(x, rect.center().y),
        egui::Align2::LEFT_CENTER,
        format!("{number:>2}"),
        egui::FontId::proportional(11.0),
        dim,
    );
    x = number.right() + 8.0;

    let icon =
        egui::Rect::from_center_size(egui::pos2(x + 8.0, rect.center().y), egui::vec2(16.0, 16.0));
    icons.draw(ui, icon, entry);
    x = icon.right() + 8.0;

    let time = painter.text(
        egui::pos2(x, rect.center().y),
        egui::Align2::LEFT_CENTER,
        entry.at.format("%d.%m %H:%M").to_string(),
        egui::FontId::proportional(11.0),
        dim,
    );
    painter.text(
        egui::pos2(time.right() + 10.0, rect.center().y),
        egui::Align2::LEFT_CENTER,
        entry.preview(80),
        egui::FontId::proportional(13.0),
        fg,
    );

    let kind = crate::appicon::kind_of(entry).label();
    match entry.source.as_deref() {
        Some(source) => response.on_hover_text(format!("из «{source}» — {kind}")),
        None => response.on_hover_text(format!("источник неизвестен — {kind}")),
    }
}

fn model_picker(ui: &mut egui::Ui, id: &str, value: &mut String, models: &[String], filter: &str) {
    let filtered: Vec<&String> = models
        .iter()
        .filter(|m| filter.is_empty() || m.contains(filter))
        .collect();
    if filtered.is_empty() {
        ui.add(egui::TextEdit::singleline(value).desired_width(320.0));
        return;
    }
    egui::ComboBox::from_id_salt(id)
        .width(320.0)
        .selected_text(value.clone())
        .show_ui(ui, |ui| {
            for m in filtered {
                ui.selectable_value(value, m.clone(), m);
            }
        });
}
