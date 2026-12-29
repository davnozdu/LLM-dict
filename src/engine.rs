//! Общее состояние и рабочий поток: горячая клавиша → запись → распознавание →
//! пост-обработка → вставка → запись в историю.

use crate::audio;
use crate::config::{ClipboardMode, Config, HotKeyMode};
use crate::history;
use crate::hotkey::{self, HotKeyEvent, HotKeyState};
use crate::insert;
use crate::models::Engine;
use crate::permissions;
use crate::providers;
use crate::stt::{self, LocalEngines};

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Idle,
    /// Локальная модель грузится в память — это секунды, и об этом надо сказать.
    LoadingModel,
    /// Идёт действие над выделенным текстом.
    ActionRunning,
    Recording,
    Transcribing,
    PostProcessing,
    Inserting,
}

impl Stage {
    pub fn label(self) -> &'static str {
        match self {
            Stage::Idle => "Готов",
            Stage::LoadingModel => "Загрузка модели",
            Stage::ActionRunning => "Обработка выделенного",
            Stage::Recording => "Идёт запись",
            Stage::Transcribing => "Распознавание",
            Stage::PostProcessing => "Обработка моделью",
            Stage::Inserting => "Вставка",
        }
    }

    pub fn is_busy(self) -> bool {
        !matches!(self, Stage::Idle)
    }
}

pub struct Shared {
    pub config: RwLock<Config>,
    /// Ключи поставщиков, уже прочитанные из хранилища.
    ///
    /// Связка ключей отвечает за единицы миллисекунд, а спрашивается она на
    /// каждой диктовке — на потоке, который в этот момент держит вставку.
    /// Кеш сбрасывается при сохранении ключа и при смене хранилища.
    keys: Mutex<std::collections::HashMap<String, String>>,
    /// Поколение кеша ключей: не даёт фоновому чтению из связки перезаписать
    /// ключ, который пользователь успел сохранить за время ожидания.
    keys_gen: AtomicU64,
    pub stage: Mutex<Stage>,
    pub level: Arc<audio::Level>,
    pub last_error: Mutex<Option<String>>,
    pub last_text: Mutex<Option<String>>,
    /// Появились исправления, на которых ещё не учились.
    pub corrected: AtomicBool,
    /// Номер диктовки, за полем которой идёт наблюдение.
    watched: AtomicU64,
    pub history: Mutex<Vec<Arc<history::Entry>>>,
    pub hotkey_state: Arc<HotKeyState>,
    pub tap_running: AtomicBool,
    /// Ключ из Keychain уже прочитан: до этого пустое поле означает
    /// «ещё читаем», а не «ключа нет».
    key_loaded: AtomicBool,
    /// Последнее сочетание, набранное пользователем в настройках.
    captured: Mutex<Option<Vec<u16>>>,
    /// Короткое сообщение поверх экрана: что действие отработало.
    /// Показывается у курсора, потому что окно обычно закрыто.
    notice: Mutex<Option<(String, std::time::Instant)>>,
    /// Разбудить интерфейс. Пока главное окно скрыто, eframe не выполняет
    /// кадры сам, а плашку у курсора рисовать всё равно надо.
    #[allow(clippy::type_complexity)]
    wake: Mutex<Option<Box<dyn Fn() + Send + Sync>>>,
    /// Пользователь попросил окно выбора из буфера обмена.
    pub clipboard_requested: AtomicBool,
    /// История буфера обмена.
    pub clipboard: Arc<crate::clipboard::History>,
    /// Общий буфер обмена с телефоном.
    pub sharing: Arc<crate::shared_clipboard::Sharing>,
    /// Локальная языковая модель.
    ///
    /// Лежит здесь, а не в потоке диктовки, потому что действия по горячей
    /// клавише работают в своих потоках. Одна на всех: иначе в памяти
    /// оказалось бы несколько копий по три гигабайта. Мьютекс заодно не даёт
    /// двум запросам считать одновременно.
    pub llm: Mutex<crate::local_llm::LocalLlm>,
}

impl Shared {
    pub fn new(config: Config) -> Arc<Self> {
        let hotkey_state = Arc::new(HotKeyState::new(
            config.general.hotkey.clone(),
            config.general.hotkey_mode,
        ));
        hotkey_state.set_swallow(config.general.swallow_hotkey);
        hotkey_state.set_actions(collect_bindings(&config));
        let limit = config.general.history_limit;
        let clipboard = crate::clipboard::History::new(
            config.general.clipboard_history,
            config.general.clipboard_days,
        );
        let sharing = {
            let history = clipboard.clone();
            crate::shared_clipboard::Sharing::new(move |sharing, clips| {
                crate::clipboard::receive(&history, sharing, clips);
            })
        };
        crate::clipboard::spawn(clipboard.clone(), sharing.clone());
        let load_error = config.load_error.clone();
        if let Err(e) = history::rotate(config.general.history_days) {
            log::warn!("не обновить срок хранения истории: {e}");
        }
        let shared = Arc::new(Self {
            config: RwLock::new(config),
            keys: Mutex::new(std::collections::HashMap::new()),
            keys_gen: AtomicU64::new(0),
            stage: Mutex::new(Stage::Idle),
            level: Arc::new(audio::Level::default()),
            last_error: Mutex::new(load_error),
            last_text: Mutex::new(None),
            corrected: AtomicBool::new(true),
            watched: AtomicU64::new(0),
            history: Mutex::new(history::load(limit).into_iter().map(Arc::new).collect()),
            hotkey_state,
            tap_running: AtomicBool::new(false),
            key_loaded: AtomicBool::new(false),
            captured: Mutex::new(None),
            notice: Mutex::new(None),
            wake: Mutex::new(None),
            clipboard_requested: AtomicBool::new(false),
            clipboard,
            sharing,
            llm: Mutex::new(crate::local_llm::LocalLlm::default()),
        });

        // Keychain умеет показать модальный запрос доступа — например когда
        // сменилась подпись сборки. На главном потоке это подвесило бы окно
        // ещё до его появления, поэтому ключ подтягивается фоном.
        {
            let shared = shared.clone();
            std::thread::spawn(move || {
                let gen = shared.keys_gen.load(Ordering::Acquire);
                let cfg = shared.config_snapshot();
                let account = cfg.stt.key_account();
                let key = cfg.key_for(account);
                shared.set_key_if_unchanged(account, key, gen);
                shared.key_loaded.store(true, Ordering::Release);
                if cfg.general.clipboard_shared {
                    let link = cfg.key_for(crate::shared_clipboard::ACCOUNT);
                    shared
                        .sharing
                        .join(crate::shared_clipboard::Link::parse(&link));
                }
            });
        }

        shared
    }

    pub fn key_loaded(&self) -> bool {
        self.key_loaded.load(Ordering::Acquire)
    }

    /// Ключ поставщика с кешем: связка ключей спрашивается один раз на запуск,
    /// а не на каждую диктовку.
    pub fn key(&self, account: &str) -> String {
        if account.is_empty() {
            return String::new();
        }
        if let Some(key) = self.keys.lock().unwrap().get(account) {
            return key.clone();
        }
        let gen = self.keys_gen.load(Ordering::Acquire);
        let key = self.config_snapshot().key_for(account);
        self.set_key_if_unchanged(account, key.clone(), gen);
        key
    }

    fn set_key_if_unchanged(&self, account: &str, key: String, expected_gen: u64) {
        if account.is_empty() {
            return;
        }
        let mut guard = self.keys.lock().unwrap();
        if self.keys_gen.load(Ordering::Acquire) == expected_gen {
            guard.insert(account.to_string(), key);
        }
    }

    /// Запоминает ключ после сохранения: следующая диктовка не пойдёт в связку.
    pub fn set_key(&self, account: &str, key: String) {
        if account.is_empty() {
            return;
        }
        let mut guard = self.keys.lock().unwrap();
        self.keys_gen.fetch_add(1, Ordering::AcqRel);
        guard.insert(account.to_string(), key);
    }

    /// Сбрасывает кеш: после смены хранилища ключей или правки адреса.
    pub fn forget_keys(&self) {
        let mut guard = self.keys.lock().unwrap();
        self.keys_gen.fetch_add(1, Ordering::AcqRel);
        guard.clear();
    }

    fn add_history(&self, entry: history::Entry, limit: usize) {
        let mut hist = self.history.lock().unwrap();
        if let Err(e) = history::append(&entry) {
            log::warn!("не сохранить историю: {e}");
        }
        hist.insert(0, Arc::new(entry));
        hist.truncate(limit);
    }

    /// Запоминает верный текст диктовки: в истории и рядом с её записью.
    pub fn correct_history(
        &self,
        at: chrono::DateTime<chrono::Local>,
        text: &str,
    ) -> anyhow::Result<()> {
        self.change_history(at, |entry| {
            entry.corrected = Some(text.to_owned());
            match &entry.sample {
                Some(id) => crate::samples::confirm(&crate::samples::dir(), id, text),
                None => Ok(()),
            }
        })
    }

    fn change_history(
        &self,
        at: chrono::DateTime<chrono::Local>,
        change: impl FnOnce(&mut history::Entry) -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let mut history = self.history.lock().unwrap();
        let entry = history
            .iter_mut()
            .find(|e| e.at == at)
            .ok_or_else(|| anyhow::anyhow!("запись уже вытеснена из истории"))?;
        let mut fixed = entry.as_ref().clone();
        change(&mut fixed)?;
        history::update(&fixed)?;
        *entry = Arc::new(fixed);
        self.corrected.store(true, Ordering::Release);
        Ok(())
    }

    pub fn clear_history(&self) -> anyhow::Result<()> {
        let mut history = self.history.lock().unwrap();
        crate::history::clear()?;
        history.clear();
        Ok(())
    }

    pub fn set_wake(&self, f: Box<dyn Fn() + Send + Sync>) {
        *self.wake.lock().unwrap() = Some(f);
    }

    pub fn wake_ui(&self) {
        if let Some(f) = self.wake.lock().unwrap().as_ref() {
            f();
        }
    }

    pub fn notify(&self, text: impl Into<String>) {
        *self.notice.lock().unwrap() = Some((text.into(), std::time::Instant::now()));
        self.wake_ui();
    }

    /// Сообщение и сколько ему осталось жить, от 1 до 0 — для плавного гашения.
    pub fn notice_with_fade(&self) -> Option<(String, f32)> {
        let guard = self.notice.lock().unwrap();
        let (text, at) = guard.as_ref()?;
        let left = NOTICE_LIFETIME.checked_sub(at.elapsed())?;
        let fade = (left.as_secs_f32() / 0.3).min(1.0);
        Some((text.clone(), fade))
    }

    /// Забирает набранное в настройках сочетание, если оно появилось.
    pub fn take_captured(&self) -> Option<Vec<u16>> {
        self.captured.lock().unwrap().take()
    }

    pub fn stage(&self) -> Stage {
        *self.stage.lock().unwrap()
    }

    pub fn set_stage(&self, s: Stage) {
        self.hotkey_state
            .set_busy(!matches!(s, Stage::Idle | Stage::Recording));
        *self.stage.lock().unwrap() = s;
        self.wake_ui();
    }

    fn set_error(&self, e: Option<String>) {
        if let Some(msg) = &e {
            log::error!("{msg}");
        }
        *self.last_error.lock().unwrap() = e;
    }

    pub fn config_snapshot(&self) -> Config {
        self.config.read().unwrap().clone()
    }

    /// Применяет изменения горячей клавиши к живому тапу без перезапуска.
    pub fn sync_hotkey(&self) {
        let cfg = self.config.read().unwrap();
        self.hotkey_state.set_binding(cfg.general.hotkey.clone());
        self.hotkey_state.set_mode(cfg.general.hotkey_mode);
        self.hotkey_state.set_swallow(cfg.general.swallow_hotkey);
        self.hotkey_state.set_actions(collect_bindings(&cfg));
    }
}

/// Сколько живёт сообщение о готовности. Секунда — чтобы заметить и не
/// раздражаться: плашка висит поверх всего.
/// Особое имя для сочетания, открывающего окно выбора из буфера.
/// Проходит тем же путём, что и действия, — отдельная ветка в перехватчике
/// только усложнила бы разбор вложенных сочетаний.
pub const CLIPBOARD_ACTION_ID: &str = "__clipboard_picker__";

/// Особое имя для сочетания «вставить последнее» — тем же путём.
pub const PASTE_LAST_ACTION_ID: &str = "__paste_last__";

pub const NOTICE_LIFETIME: std::time::Duration = std::time::Duration::from_millis(1000);

/// Слишком короткое нажатие — это промах по клавише, а не диктовка.
const MIN_DURATION_SECS: f32 = 0.35;

pub fn spawn(shared: Arc<Shared>) -> Sender<HotKeyEvent> {
    let (tx, rx) = mpsc::channel::<HotKeyEvent>();

    // Поток тапа: только читает события и шлёт их сюда.
    let (ready_tx, ready_rx) = mpsc::sync_channel::<bool>(1);
    let _tap_handle = hotkey::spawn(shared.hotkey_state.clone(), tx.clone(), ready_tx);
    {
        let shared = shared.clone();
        std::thread::spawn(move || {
            let started = ready_rx.recv().unwrap_or(false);
            if started {
                shared.tap_running.store(true, Ordering::Relaxed);
            } else {
                shared.tap_running.store(false, Ordering::Relaxed);
                shared.set_error(Some(
                    "Горячая клавиша не работает: нет разрешения «Универсальный доступ»".into(),
                ));
            }
        });
    }

    let worker_shared = shared.clone();
    std::thread::spawn(move || worker(worker_shared, rx));
    tx
}

fn worker(shared: Arc<Shared>, rx: Receiver<HotKeyEvent>) {
    let mut recording: Option<audio::Recording> = None;
    let mut dictation_delay = DictationDelay::default();
    let mut early: Option<audio::Recording> = None;
    // Модели живут здесь: загрузка занимает секунды, повторять её на каждую
    // фразу бессмысленно. Владеет ими только этот поток.
    let mut local = LocalEngines::default();
    let mut cycle = ClipboardCycle::default();

    {
        // Первое обращение к звуковой системе занимает до 100 мс. Спрашиваем
        // только имя устройства: сам микрофон при этом не включается.
        std::thread::spawn(audio::input_device_name);
        let cfg = shared.config_snapshot();
        if cfg.stt.noise_suppression {
            crate::denoise::warmup();
        }
        if cfg.stt.preload_local && cfg.stt.engine.is_local() {
            let (engine, id) = crate::stt::selected(&cfg.stt);
            shared.set_stage(Stage::LoadingModel);
            local.preload(engine, id);
            shared.set_stage(Stage::Idle);
        }
        if cfg.local_llm.keep_loaded && !cfg.local_llm.model.is_empty() {
            shared.set_stage(Stage::LoadingModel);
            shared.llm.lock().unwrap().preload(&cfg.local_llm.model);
            shared.set_stage(Stage::Idle);
        }
    }

    // Событие, отложенное до следующего захода. Появляется, когда обрыв
    // записи по тишине или по пределу длины совпал с нажатием клавиши:
    // остановку надо разобрать первой, но и нажатие терять нельзя.
    let mut deferred: Option<HotKeyEvent> = None;

    loop {
        // Пока сочетание ещё может дорасти до макроса, ждём его продолжение.
        // При записи заодно регулярно проверяем пределы и тишину.
        let timeout = dictation_delay.timeout(Instant::now()).unwrap_or_else(|| {
            if recording.is_some() {
                Duration::from_millis(200)
            } else {
                Duration::from_secs(30)
            }
        });
        let event = if let Some(event) = deferred.take() {
            Some(event)
        } else {
            match rx.recv_timeout(timeout) {
                Ok(e) => Some(e),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if recording.is_none() && dictation_delay.pending.is_none() {
                        drop_stale_model(&shared, &mut local);
                        unload_idle(&shared, &mut local);
                    }
                    None
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        };
        let delay = match event.as_ref() {
            Some(event @ (HotKeyEvent::StartRecording | HotKeyEvent::StopRecording)) => {
                dictation_transition_delay(&shared.config_snapshot(), event)
            }
            _ => Duration::ZERO,
        };
        let event = dictation_delay.handle(event, delay, Instant::now());
        match dictation_delay.early_mic(event.as_ref()) {
            // Ошибку покажет обычный запуск, если это и правда диктовка.
            EarlyMic::Open if early.is_none() && recording.is_none() => {
                early = open_microphone(&shared).ok();
            }
            EarlyMic::Open | EarlyMic::Use => {}
            // Поток записи закроется сам: действие его не ждёт.
            EarlyMic::Close => early = None,
        }

        // Проверка пределов до разбора события: остановиться надо и тогда,
        // когда пользователь ничего не нажимает.
        let mut forced_stop = false;
        if let Some(rec) = recording.as_mut() {
            let cfg = shared.config_snapshot();
            if let Some(reason) = rec.should_stop(
                cfg.general.max_recording_secs,
                cfg.general.silence_stop_secs,
            ) {
                log::info!("запись оборвана: {reason}");
                shared.notify(format!("Запись остановлена: {reason}"));
                forced_stop = true;
            }
        }

        let event = recording_event(event, forced_stop, &mut deferred);
        if forced_stop {
            dictation_delay.pending = None;
        }

        let Some(event) = event else { continue };

        match event {
            HotKeyEvent::StartRecording => {
                if recording.is_some() {
                    continue;
                }
                recording = begin_recording(&shared, early.take());
            }

            HotKeyEvent::CancelRecording => {
                shared.hotkey_state.set_recording(false);
                if let Some(rec) = recording.take() {
                    rec.cancel();
                    shared.notify("Диктовка отменена");
                }
                shared.set_stage(Stage::Idle);
            }

            HotKeyEvent::Action(id) if id == CLIPBOARD_ACTION_ID => {
                let cfg = shared.config_snapshot();
                match cfg.general.clipboard_mode {
                    ClipboardMode::List => {
                        // Окно рисует интерфейс, поэтому здесь только поднимаем флаг.
                        shared.clipboard_requested.store(true, Ordering::Relaxed);
                        shared.wake_ui();
                    }
                    ClipboardMode::Cycle => cycle_clipboard(&shared, &cfg, &mut cycle),
                }
            }

            HotKeyEvent::Action(id) if id == PASTE_LAST_ACTION_ID => {
                if let Some(rec) = recording.take() {
                    rec.cancel();
                    shared.hotkey_state.set_recording(false);
                }
                paste_last(&shared);
                discard_busy_events(&shared, &rx);
                shared.set_stage(Stage::Idle);
            }

            HotKeyEvent::Action(id) => {
                // Запись могла успеть начаться по более короткому сочетанию,
                // и в режиме переключателя она бы так и осталась включённой.
                if let Some(rec) = recording.take() {
                    rec.cancel();
                    shared.hotkey_state.set_recording(false);
                    shared.set_stage(Stage::Idle);
                }
                run_action(&shared, &id);
                discard_busy_events(&shared, &rx);
                shared.set_stage(Stage::Idle);
            }

            HotKeyEvent::Captured(keys) => {
                *shared.captured.lock().unwrap() = Some(keys);
                shared.wake_ui();
            }

            HotKeyEvent::StopRecording => {
                let Some(rec) = recording.take() else {
                    shared.hotkey_state.set_recording(false);
                    continue;
                };
                shared.hotkey_state.set_recording(false);
                // Куда вставлять, известно в момент остановки: пока идёт
                // распознавание, пользователь может уйти в другое окно.
                let target = crate::focus::Target::capture();
                let audio::Take { samples, raw } = rec.finish();
                let cfg = shared.config_snapshot();

                if audio::duration_secs(&samples) < MIN_DURATION_SECS {
                    shared.set_stage(Stage::Idle);
                    continue;
                }
                if cfg.general.play_sounds {
                    insert::play_sound("Pop");
                }
                let started = Instant::now();
                let spoken = audio::duration_secs(&samples);
                let original = cfg
                    .stt
                    .save_samples
                    .then(|| raw.unwrap_or_else(|| samples.clone()));
                let result = process(&shared, &mut local, &cfg, samples, target.as_ref());
                // Сохраняем после вставки: диск не должен задерживать текст.
                let sample = original.and_then(|audio| {
                    crate::samples::save(&crate::samples::dir(), &audio, chrono::Local::now())
                        .map_err(|e| log::warn!("не сохранить запись диктовки: {e:#}"))
                        .ok()
                });
                record_result(&shared, &cfg, result, started, spoken, sample);
                discard_busy_events(&shared, &rx);
                shared.set_stage(Stage::Idle);
            }
        }
    }
}

/// Короткая пауза только для сочетаний диктовки, вложенных в макросы.
const MACRO_GRACE: Duration = Duration::from_millis(150);

fn dictation_transition_delay(cfg: &Config, event: &HotKeyEvent) -> Duration {
    // В Hold отпускание уже однозначно: сочетание макроса распалось.
    if *event == HotKeyEvent::StopRecording && cfg.general.hotkey_mode == HotKeyMode::Hold {
        return Duration::ZERO;
    }
    let dictation = &cfg.general.hotkey;
    if !dictation.is_empty()
        && collect_bindings(cfg).iter().any(|(_, binding)| {
            binding.keys.len() > dictation.keys.len()
                && dictation.keys.iter().all(|key| binding.keys.contains(key))
        })
    {
        MACRO_GRACE
    } else {
        Duration::ZERO
    }
}

/// Что делать с микрофоном, пока неясно, диктовка это или начало макроса.
#[derive(Debug, PartialEq)]
enum EarlyMic {
    /// Клавиша нажата: пишем сразу, но на экране пока ничего не показываем.
    Open,
    /// Это диктовка: записанное за время паузы идёт в дело.
    Use,
    /// Это не диктовка: записанное выбрасываем.
    Close,
}

#[derive(Default)]
struct DictationDelay {
    pending: Option<(HotKeyEvent, Instant)>,
}

impl DictationDelay {
    /// `event` — то, что вернул `handle`.
    fn early_mic(&self, event: Option<&HotKeyEvent>) -> EarlyMic {
        if matches!(self.pending, Some((HotKeyEvent::StartRecording, _))) {
            EarlyMic::Open
        } else if event == Some(&HotKeyEvent::StartRecording) {
            EarlyMic::Use
        } else {
            EarlyMic::Close
        }
    }

    fn timeout(&self, now: Instant) -> Option<Duration> {
        self.pending
            .as_ref()
            .map(|(_, deadline)| deadline.saturating_duration_since(now))
    }

    fn handle(
        &mut self,
        event: Option<HotKeyEvent>,
        delay: Duration,
        now: Instant,
    ) -> Option<HotKeyEvent> {
        match event {
            Some(event @ (HotKeyEvent::StartRecording | HotKeyEvent::StopRecording)) => {
                self.pending = None;
                if delay.is_zero() {
                    Some(event)
                } else {
                    self.pending = Some((event, now + delay));
                    None
                }
            }
            Some(event @ (HotKeyEvent::CancelRecording | HotKeyEvent::Action(_))) => {
                self.pending = None;
                Some(event)
            }
            None if self.timeout(now).is_some_and(|left| left.is_zero()) => {
                self.pending.take().map(|(event, _)| event)
            }
            event => event,
        }
    }
}

fn open_microphone(shared: &Shared) -> anyhow::Result<audio::Recording> {
    audio::start(
        shared.level.clone(),
        shared.config_snapshot().stt.noise_suppression,
    )
}

fn begin_recording(shared: &Shared, early: Option<audio::Recording>) -> Option<audio::Recording> {
    shared.set_stage(Stage::Recording);
    match early.map_or_else(|| open_microphone(shared), Ok) {
        Ok(rec) => {
            shared.set_error(None);
            if shared.config_snapshot().general.play_sounds {
                insert::play_sound("Tink");
            }
            Some(rec)
        }
        Err(e) => {
            shared.set_stage(Stage::Idle);
            shared.hotkey_state.set_recording(false);
            shared.set_error(Some(format!("Микрофон недоступен: {e}")));
            None
        }
    }
}

/// Отмена важнее предела записи: даже при совпадении с тишиной или таймером
/// сэмплы надо выбросить. Остальные события сохраняем до следующего захода.
fn recording_event(
    event: Option<HotKeyEvent>,
    forced_stop: bool,
    deferred: &mut Option<HotKeyEvent>,
) -> Option<HotKeyEvent> {
    match (forced_stop, event) {
        (_, Some(HotKeyEvent::CancelRecording)) => Some(HotKeyEvent::CancelRecording),
        (true, event) => {
            *deferred = event;
            Some(HotKeyEvent::StopRecording)
        }
        (false, event) => event,
    }
}

/// Нажатия, пришедшие до выставления busy, не должны запускать отложенную
/// операцию над уже другим выделением. Захваченные настройки сохраняем.
fn discard_busy_events(shared: &Shared, rx: &Receiver<HotKeyEvent>) {
    while let Ok(event) = rx.try_recv() {
        if let HotKeyEvent::Captured(keys) = event {
            *shared.captured.lock().unwrap() = Some(keys);
        }
    }
    shared.hotkey_state.set_recording(false);
}

struct Outcome {
    raw_text: String,
    final_text: String,
    duration_secs: f32,
    clipboard_before: Option<String>,
    engine: Engine,
    /// Чем обработан текст после распознавания. При откате это локальная
    /// модель, и по истории должно быть видно, что сработал именно откат.
    llm_model: Option<String>,
    insertion_error: Option<String>,
}

/// Все сочетания, кроме диктовки: действия над текстом и окно буфера.
fn collect_bindings(cfg: &Config) -> Vec<(String, crate::binding::Binding)> {
    let mut out: Vec<(String, crate::binding::Binding)> = cfg
        .actions
        .iter()
        .filter(|a| a.enabled && !a.hotkey.is_empty())
        .map(|a| (a.id.clone(), a.hotkey.clone()))
        .collect();
    if !cfg.general.clipboard_hotkey.is_empty() {
        out.push((
            CLIPBOARD_ACTION_ID.to_string(),
            cfg.general.clipboard_hotkey.clone(),
        ));
    }
    if !cfg.general.paste_last_hotkey.is_empty() {
        out.push((
            PASTE_LAST_ACTION_ID.to_string(),
            cfg.general.paste_last_hotkey.clone(),
        ));
    }
    out
}

/// Через сколько листание считается законченным. Следующее нажатие после
/// этого начинает круг заново, а не продолжает с середины: возвращаться к
/// списку через минуту и попадать на десятую запись — не то, чего ждёшь.
const CYCLE_RESET: Duration = Duration::from_secs(3);

/// Где мы находимся в листании истории буфера.
#[derive(Default)]
struct ClipboardCycle {
    pos: usize,
    last: Option<Instant>,
}

/// Куда встать при очередном нажатии.
///
/// Первое нажатие в круге пропускает самую свежую запись, если она и так
/// лежит в буфере: подставлять её же означало бы не сделать ничего. Дальше
/// идём по кругу — и по остатку от деления, потому что предел мог смениться
/// в настройках прямо посреди листания.
fn next_cycle_pos(pos: usize, limit: usize, fresh: bool, newest_in_clipboard: bool) -> usize {
    if fresh {
        usize::from(limit > 1 && newest_in_clipboard)
    } else {
        (pos + 1) % limit
    }
}

/// Кладёт в буфер следующую запись истории и показывает у курсора, какую.
///
/// Окно при этом не открывается: в этом весь смысл режима — руки остаются
/// на клавишах, а нужный кусок ищется на глаз по плашке.
fn cycle_clipboard(shared: &Arc<Shared>, cfg: &Config, cycle: &mut ClipboardCycle) {
    // Сколько записей листаем. Настройка ограничена сверху тем, что реально
    // сохранено: круг из десяти при трёх записях гонял бы по пустоте.
    let entries = shared.clipboard.entries.lock().unwrap();
    let limit = cfg
        .general
        .clipboard_recent
        .clamp(1, 100)
        .min(entries.len());
    if limit == 0 {
        drop(entries);
        shared.notify("История буфера пуста");
        return;
    }

    let fresh = cycle
        .last
        .map(|t| t.elapsed() > CYCLE_RESET)
        .unwrap_or(true);
    let newest_in_clipboard = insert::read_clipboard().as_deref() == Some(entries[0].text.as_str());
    cycle.pos = next_cycle_pos(cycle.pos, limit, fresh, newest_in_clipboard);
    cycle.last = Some(Instant::now());

    let entry = entries[cycle.pos].clone();
    drop(entries);

    // Своя же запись не должна вернуться в историю новой строкой, иначе
    // листание перемешивало бы список под собственными руками.
    if let Err(e) = insert::write_clipboard(&entry.text) {
        shared.notify(format!("Буфер: {e}"));
        return;
    }
    shared.notify(format!(
        "{}/{}  {}",
        cycle.pos + 1,
        limit,
        entry.preview(48)
    ));
}

/// Какие действия применялись после диктовки — для колонки в истории.
fn post_names(cfg: &Config) -> String {
    let names: Vec<&str> = cfg
        .actions
        .iter()
        .filter(|a| a.enabled && a.after_dictation)
        .map(|a| a.name.as_str())
        .collect();
    if names.is_empty() {
        "Без обработки".to_string()
    } else {
        names.join(" → ")
    }
}

/// Какая модель распознала запись: у облака она из настроек, у локальных
/// движков — своя, и в истории должно быть видно именно её.
fn stt_model_name(cfg: &Config, engine: Engine) -> String {
    if engine == Engine::Cloud {
        cfg.stt.model.clone()
    } else {
        crate::stt::model_id_for(&cfg.stt, engine).to_string()
    }
}

/// Ошибку тоже надо записать с реальной длительностью речи: иначе в истории
/// у неудачных попыток стоит ноль, и не понять, писался ли звук вообще.
fn error_entry(cfg: &Config, msg: String, duration_secs: f32, latency_ms: u64) -> history::Entry {
    history::Entry {
        at: chrono::Local::now(),
        duration_secs,
        raw_text: String::new(),
        final_text: String::new(),
        mode: post_names(cfg),
        stt_model: stt_model_name(cfg, cfg.stt.engine),
        llm_model: None,
        latency_ms,
        clipboard_before: None,
        error: Some(msg),
        engine: Some(cfg.stt.engine.label().to_string()),
        corrected: None,
        observed: None,
        sample: None,
    }
}

/// Распознаёт основным движком, а при отказе — запасным, если он задан.
/// Возвращает текст и движок, который его выдал.
fn recognize(
    shared: &Arc<Shared>,
    local: &mut LocalEngines,
    cfg: &Config,
    samples: &[f32],
) -> anyhow::Result<(String, Engine)> {
    let key = shared.key(cfg.stt.key_account());
    let mut primary = cfg.stt.engine;

    // Без сети облако даже не пробуем: ждать таймаута там, где ответ известен
    // заранее, — это те самые «тупняки». Сразу берём локальный движок.
    if primary == Engine::Cloud
        && !crate::net::is_local_url(&cfg.stt.base_url)
        && !crate::net::is_online()
    {
        if let Some(local_engine) = cfg.stt.fallback.filter(|f| f.is_local()) {
            log::info!("сети нет — распознаю через {}", local_engine.label());
            shared.notify("Нет сети — распознаю локально");
            primary = local_engine;
        }
    }

    match stt::transcribe(local, cfg, &key, primary, samples) {
        Ok(text) => Ok((text, primary)),
        Err(e) => {
            let Some(fallback) = cfg.stt.fallback.filter(|f| *f != primary) else {
                return Err(e);
            };
            log::warn!(
                "{} не справился ({e}), пробую {}",
                primary.label(),
                fallback.label()
            );
            shared.set_error(Some(format!(
                "{} не отвечает, переключаюсь на {}",
                primary.label(),
                fallback.label()
            )));
            let text = stt::transcribe(local, cfg, &key, fallback, samples).map_err(|second| {
                anyhow::anyhow!("{}: {e}\n{}: {second}", primary.label(), fallback.label())
            })?;
            Ok((text, fallback))
        }
    }
}

/// Чем и как обработан текст.
struct Applied {
    text: String,
    /// Название модели для истории.
    model: String,
    /// Сработала локальная модель, а не облако.
    local: bool,
}

/// Прогоняет текст через действие: облако, а при его отказе — локальная
/// модель.
///
/// Локальная включается ровно в двух случаях: поставщик выбран локальным
/// вручную, либо облако отказало так, что модель на своей машине это
/// исправит. Отвергнутый запрос — неверный ключ, несуществующая модель,
/// кривой запрос — сюда не попадает: подменить его локальной обработкой
/// значило бы скрыть поломку, и пользователь месяцами не знал бы, что
/// облако у него не работает вовсе.
fn apply_action(
    shared: &Arc<Shared>,
    cfg: &Config,
    action: &crate::actions::TextAction,
    api_key: &str,
    context: Option<&str>,
    text: &str,
) -> anyhow::Result<Applied> {
    let only_local = action.endpoint.provider.is_local();

    if !only_local {
        match providers::run_prompt(&action.endpoint, api_key, &action.prompt, context, text) {
            Ok(text) => {
                return Ok(Applied {
                    text,
                    model: action.endpoint.model.clone(),
                    local: false,
                })
            }
            Err(e) => {
                if !action.fallback_local || !e.worth_local_retry() {
                    return Err(e.into());
                }
                log::info!("«{}»: облако отказало ({e}), пробую локально", action.name);
                shared.notify("Облако недоступно — обрабатываю локально");
            }
        }
    }

    let model_id = cfg.local_llm.model.trim();
    if model_id.is_empty() {
        anyhow::bail!("локальная модель не выбрана в настройках");
    }

    shared.set_stage(Stage::LoadingModel);
    // Инструкция берётся у самого действия: подменять её своей значило бы
    // делать не то, что настроил пользователь.
    // Правку надиктованного проверяем строго — там выход обязан походить на
    // вход. Перевод и ответ по данным дают другой текст по замыслу, и такие
    // проверки забраковали бы исправное.
    let guard = action.guard();
    let out = shared
        .llm
        .lock()
        .unwrap()
        .run(model_id, &action.prompt, context, text, guard);
    shared.set_stage(Stage::PostProcessing);
    Ok(Applied {
        text: out?,
        model: model_id.to_string(),
        local: true,
    })
}

/// Убирает из памяти модель, которую в настройках больше не выбирают.
///
/// Без этого прежняя модель жила бы до таймаута простоя или до следующей
/// диктовки: сменив движок, пользователь продолжал бы платить за старый
/// сотнями мегабайт. Порог простоя здесь ни при чём — эта модель не нужна
/// уже сейчас, сколько бы ей ни оставалось.
fn drop_stale_model(shared: &Arc<Shared>, local: &mut LocalEngines) {
    let cfg = shared.config_snapshot();
    if !local.drop_if_stale(&cfg.stt) {
        return;
    }

    // Выбранную модель просили держать наготове — значит, и новую тоже.
    // Поток всё равно ничем не занят: событие ждали полминуты и не дождались.
    let (engine, model_id) = crate::stt::selected(&cfg.stt);
    if cfg.stt.preload_local && engine.is_local() {
        shared.set_stage(Stage::LoadingModel);
        local.preload(engine, model_id);
        shared.set_stage(Stage::Idle);
    }
}

/// Выгружает локальные модели, если ими давно не пользовались.
///
/// Правило одно на распознавание и языковую модель: обе занимают гигабайты
/// в программе, которая большую часть времени ничего не делает. Модель,
/// которую велено держать наготове, не трогаем — это осознанный выбор
/// пользователя в пользу скорости.
fn unload_idle(shared: &Arc<Shared>, local: &mut LocalEngines) {
    let cfg = shared.config_snapshot();
    let minutes = cfg.general.idle_unload_min;
    if minutes == 0 {
        return;
    }
    let limit = u64::from(minutes) * 60;

    // Прогретую при запуске модель распознавания не выгружаем: её просили
    // держать готовой, чтобы первая диктовка не ждала.
    let keep_stt = cfg.stt.preload_local && cfg.stt.engine.is_local();
    if !keep_stt && local.idle_secs().is_some_and(|s| s >= limit) {
        local.unload();
    }
    if !cfg.local_llm.keep_loaded {
        let Ok(mut llm) = shared.llm.try_lock() else {
            return;
        };
        if llm.idle_secs().is_some_and(|s| s >= limit) {
            llm.unload();
        }
    }
}

fn process(
    shared: &Arc<Shared>,
    local: &mut LocalEngines,
    cfg: &Config,
    samples: Vec<f32>,
    target: Option<&crate::focus::Target>,
) -> anyhow::Result<Outcome> {
    let mut foreign = false;
    let samples = match cfg.stt.voice_profile.as_deref() {
        Some(profile) if cfg.stt.voice_filter_enabled => {
            if profile.len() == crate::voice::PROFILE_LEN {
                shared.set_stage(Stage::Transcribing);
                match local.filter_voice(&samples, profile, cfg.stt.speaker_threshold) {
                    crate::voice::Verdict::Keep(own) => own,
                    crate::voice::Verdict::Foreign => {
                        foreign = true;
                        samples
                    }
                }
            } else {
                static TOLD: AtomicBool = AtomicBool::new(false);
                if !TOLD.swap(true, Ordering::Relaxed) {
                    shared.notify("Фильтр голоса обновлён: запишите образец заново в настройках");
                }
                samples
            }
        }
        _ => samples,
    };
    let duration_secs = audio::duration_secs(&samples);
    shared.set_stage(Stage::Transcribing);
    let (raw_text, used_engine) = recognize(shared, local, cfg, &samples)?;
    if raw_text.trim().is_empty() {
        anyhow::bail!("распознавание вернуло пустой текст — тишина или слишком тихий микрофон");
    }

    // Чужую речь не вставляем, но и не теряем: фильтр может ошибиться, и тогда
    // текст берётся из истории или вставкой последнего результата.
    if foreign {
        return Ok(Outcome {
            final_text: raw_text.clone(),
            raw_text,
            duration_secs,
            clipboard_before: None,
            engine: used_engine,
            llm_model: None,
            insertion_error: Some(
                "Голос не похож на образец — текст не вставлен, он сохранён в истории".into(),
            ),
        });
    }

    // Действия, помеченные «после диктовки», прогоняются по порядку.
    // Отказ одного из них не должен ронять всю диктовку: лучше вставить
    // распознанное как есть, чем потерять сказанное.
    let mut final_text = local.polish(&cfg.stt, used_engine, &raw_text);
    let mut used_llm: Option<String> = None;
    let after: Vec<_> = cfg
        .actions
        .iter()
        .filter(|a| a.enabled && a.after_dictation)
        .collect();
    if !after.is_empty() {
        shared.set_stage(Stage::PostProcessing);
        for action in after {
            let action_key = shared.key(action.endpoint.key_account());
            if action.missing_context() {
                log::warn!("«{}»: файл сведений не выбран", action.name);
                shared.notify(format!("«{}»: файл сведений не выбран", action.name));
                continue;
            }
            let context = match action.load_context() {
                Ok(context) => context,
                Err(e) => {
                    log::warn!("{}: {e}", action.name);
                    shared.notify(format!("«{}»: {e} — действие пропущено", action.name));
                    continue;
                }
            };
            match apply_action(
                shared,
                cfg,
                action,
                &action_key,
                context.as_deref(),
                &final_text,
            ) {
                Ok(done) => {
                    final_text = done.text;
                    used_llm = Some(done.model);
                }
                Err(e) => {
                    // Текст важнее обработки: вставляем распознанное как есть.
                    log::warn!("«{}» не отработало: {e}", action.name);
                    shared.notify(format!("{e} — вставляю без обработки"));
                }
            }
        }
    }

    // Применяется и без LLM, и при отказе обработки с возвратом к STT.
    // Исходное распознавание остаётся в истории без изменений.
    let final_text = crate::typography::normalize(&final_text);
    shared.set_stage(Stage::Inserting);
    wait_keys_released(shared);
    let (clipboard_before, insertion_error) =
        match insert::insert(&final_text, cfg.general.restore_clipboard, target) {
            Ok((previous, true)) => (previous, None),
            Ok((previous, false)) => (
                previous,
                Some(
                    "Окно сменилось во время распознавания — текст в буфере обмена, вставьте ⌘V"
                        .into(),
                ),
            ),
            Err(e) => (
                None,
                Some(format!("Текст сохранён в истории, но не вставлен: {e}")),
            ),
        };

    Ok(Outcome {
        raw_text,
        final_text,
        duration_secs,
        clipboard_before,
        engine: used_engine,
        llm_model: used_llm,
        insertion_error,
    })
}

fn record_result(
    shared: &Arc<Shared>,
    cfg: &Config,
    result: anyhow::Result<Outcome>,
    started: Instant,
    spoken_secs: f32,
    sample: Option<String>,
) {
    let latency_ms = started.elapsed().as_millis() as u64;
    let mut entry = match result {
        Ok(out) => {
            *shared.last_text.lock().unwrap() = Some(out.final_text.clone());
            shared.set_error(out.insertion_error.clone());
            if let Some(error) = &out.insertion_error {
                shared.notify(error.clone());
            }
            history::Entry {
                at: chrono::Local::now(),
                duration_secs: out.duration_secs,
                raw_text: out.raw_text,
                final_text: out.final_text,
                mode: post_names(cfg),
                stt_model: stt_model_name(cfg, out.engine),
                // Чем обработали текст. Пусто — обработки не было; при
                // откате здесь стоит локальная модель, и по истории видно,
                // что облако не сработало.
                llm_model: out.llm_model,
                latency_ms,
                clipboard_before: out.clipboard_before,
                error: out.insertion_error,
                engine: Some(out.engine.label().to_string()),
                corrected: None,
                observed: None,
                sample: None,
            }
        }
        Err(e) => {
            let msg = e.to_string();
            shared.set_error(Some(msg.clone()));
            if cfg.general.play_sounds {
                insert::play_sound("Basso");
            }
            error_entry(cfg, msg, spoken_secs, latency_ms)
        }
    };

    entry.sample = sample;
    let inserted = (entry.error.is_none() && !entry.final_text.is_empty())
        .then(|| (entry.at, entry.final_text.clone()));
    shared.add_history(entry, cfg.general.history_limit);
    if let Some((at, text)) = inserted.filter(|_| cfg.stt.learn && cfg.stt.learn_from_field) {
        watch_field(shared, at, text);
    }
}

/// Полторы минуты смотрит, не исправил ли пользователь вставленный текст.
/// Запоминается только сама исправленная диктовка, остальное содержимое поля
/// никуда не попадает.
fn watch_field(shared: &Arc<Shared>, at: chrono::DateTime<chrono::Local>, inserted: String) {
    let Some(field) = crate::focus::Field::focused() else {
        return;
    };
    let turn = shared.watched.fetch_add(1, Ordering::AcqRel) + 1;
    let shared = shared.clone();
    std::thread::spawn(move || {
        let mut edit = None;
        for _ in 0..45 {
            std::thread::sleep(Duration::from_secs(2));
            // Поле очистили (сообщение ушло) или началась новая диктовка.
            let text = field.text().filter(|t| !t.trim().is_empty());
            let Some(text) = text else { break };
            edit = crate::learning::edited(&inserted, &text);
            if shared.watched.load(Ordering::Acquire) != turn {
                break;
            }
        }
        if let Some(edit) = edit {
            let saved = shared.change_history(at, |entry| {
                entry.observed = Some(edit);
                Ok(())
            });
            if let Err(e) = saved {
                log::warn!("не запомнить правку: {e:#}");
            }
            shared.wake_ui();
        }
    });
}

/// Дождаться, пока клавиши сочетания отпустят.
///
/// Копирование и вставка изображаются нажатием ⌘C и ⌘V. Если послать его,
/// пока пользователь ещё держит, скажем, ⌘⌥C, программа-получатель
/// увидит ⌘⌥C, а не ⌘C, ничего не скопирует — и действие тихо упрётся
/// в таймаут.
fn wait_keys_released(shared: &Arc<Shared>) {
    if !shared.hotkey_state.anything_held() {
        return;
    }
    let wait_until = Instant::now() + Duration::from_millis(1500);
    while Instant::now() < wait_until {
        if !shared.hotkey_state.anything_held() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    // Небольшая пауза сверх этого: система обрабатывает отпускание
    // модификаторов не мгновенно.
    std::thread::sleep(Duration::from_millis(60));
}

/// Последний непустой результат: сначала из памяти, затем из истории на
/// диске — она переживает перезапуск после сбоя.
fn last_result(shared: &Shared) -> Option<String> {
    if let Some(text) = shared.last_text.lock().unwrap().clone() {
        return Some(text);
    }
    shared
        .history
        .lock()
        .unwrap()
        .iter()
        .find(|e| !e.final_text.trim().is_empty())
        .map(|e| e.final_text.clone())
}

/// Вставляет последний результат ещё раз — туда, где сейчас курсор.
/// В историю не пишет: текст там уже есть.
fn paste_last(shared: &Arc<Shared>) {
    let cfg = shared.config_snapshot();
    let Some(text) = last_result(shared) else {
        shared.notify("Вставлять нечего — история пуста");
        return;
    };
    shared.set_stage(Stage::Inserting);
    wait_keys_released(shared);
    match insert::insert(&text, cfg.general.restore_clipboard, None) {
        Ok(_) => {
            shared.set_error(None);
            shared.notify("Вставлено последнее");
        }
        Err(e) => {
            let msg = format!("Не вставить последнее: {e}");
            shared.set_error(Some(msg.clone()));
            shared.notify(msg);
            if cfg.general.play_sounds {
                insert::play_sound("Basso");
            }
        }
    }
}

/// Выполняет действие над выделенным текстом.
///
/// Рабочий поток выполняет операции последовательно. Event tap живёт в
/// отдельном потоке и продолжает читать клавиатуру во время запроса.
fn run_action(shared: &Arc<Shared>, id: &str) {
    let cfg = shared.config_snapshot();
    let Some(action) = cfg
        .actions
        .iter()
        .find(|a| a.id == id && a.enabled)
        .cloned()
    else {
        return;
    };

    {
        shared.set_stage(Stage::ActionRunning);
        let target = crate::macos::frontmost_app_pid();
        let selection_target = crate::focus::Target::capture();
        shared.set_error(None);
        if cfg.general.play_sounds {
            insert::play_sound("Tink");
        }

        wait_keys_released(shared);

        let started = Instant::now();
        let mut replaced = false;
        let mut insertion_error = None;
        let outcome = (|| -> anyhow::Result<(String, Option<String>, String, bool)> {
            if target.is_none() || crate::macos::frontmost_app_pid() != target {
                anyhow::bail!("активное приложение сменилось — повторите действие");
            }
            let (selection, previous) = insert::copy_selection()?;
            let key = shared.key(action.endpoint.key_account());
            // Молчаливое «не знаю» вместо ответа — самый непонятный отказ:
            // модель отработала, а сведений ей не дали.
            if action.missing_context() {
                anyhow::bail!(
                    "«{}» опирается на файл сведений, но файл не выбран в настройках действия",
                    action.name
                );
            }
            let context = action.load_context()?;
            // Тот же путь, что и после диктовки: облако, а при подходящем
            // отказе — локальная модель. Раньше здесь отката не было вовсе,
            // и флажок в настройках действия ничего не делал.
            let done = apply_action(shared, &cfg, &action, &key, context.as_deref(), &selection)?;
            let result = done.text;

            let insertion = (|| -> anyhow::Result<()> {
                match action.output {
                    crate::actions::Output::Replace => {
                        // Возвращаем в буфер то, что там было до нашего ⌘C,
                        // а не скопированное выделение.
                        if let Some(target) = &selection_target {
                            replaced = insert::insert_into(
                                &result,
                                cfg.general.restore_clipboard,
                                target,
                            )?;
                        } else if crate::macos::frontmost_app_pid() == target {
                            // Выделение через Accessibility не видно — браузеры
                            // и Electron его не отдают. Но ⌘C только что
                            // сработал в этой же программе, значит выделение
                            // на месте: вставляем поверх него.
                            insert::insert(&result, cfg.general.restore_clipboard, None)?;
                            replaced = true;
                        } else {
                            insert::write_clipboard(&result)?;
                        }
                    }
                    crate::actions::Output::Clipboard => {
                        insert::write_clipboard(&result)?;
                    }
                }
                Ok(())
            })();
            insertion_error = insertion
                .err()
                .map(|e| format!("Не вставить результат: {e}"));
            // История сохраняет результат даже при ошибке вставки.
            Ok((result, previous, done.model, done.local))
        })();

        let latency_ms = started.elapsed().as_millis() as u64;
        match outcome {
            Ok((text, clipboard_before, used_model, went_local)) => {
                let note = match action.output {
                    crate::actions::Output::Clipboard => {
                        format!("{} — в буфере, вставьте ⌘V", action.name)
                    }
                    crate::actions::Output::Replace if replaced => {
                        format!("{} — готово", action.name)
                    }
                    crate::actions::Output::Replace => {
                        format!(
                            "{}: цель вставки не подтверждена, результат в буфере",
                            action.name
                        )
                    }
                };
                if let Some(error) = &insertion_error {
                    shared.set_error(Some(error.clone()));
                    shared.notify(format!("{error}. Текст сохранён в истории."));
                } else {
                    shared.notify(note);
                }
                *shared.last_text.lock().unwrap() = Some(text.clone());
                let entry = history::Entry {
                    at: chrono::Local::now(),
                    duration_secs: 0.0,
                    raw_text: String::new(),
                    final_text: text,
                    mode: action.name.clone(),
                    stt_model: String::new(),
                    // Что реально обработало: при откате это локальная модель.
                    llm_model: Some(used_model),
                    latency_ms,
                    clipboard_before,
                    error: insertion_error,
                    engine: Some(if went_local {
                        crate::provider::Provider::Local.label().to_string()
                    } else {
                        action.endpoint.provider.label().to_string()
                    }),
                    corrected: None,
                    observed: None,
                    sample: None,
                };
                shared.add_history(entry, cfg.general.history_limit);
            }
            Err(e) => {
                let msg = format!("{}: {e}", action.name);
                shared.set_error(Some(msg.clone()));
                shared.notify(msg);
                if cfg.general.play_sounds {
                    insert::play_sound("Basso");
                }
            }
        }
    }
}

/// Разрешения, которых не хватает для работы. Для баннера в UI.
///
/// Значения приходят снаружи: опрашивает их фоновый поток, потому что три
/// проверки вместе стоят около 14 мс.
pub fn missing_permissions(
    ax: permissions::Status,
    mic: permissions::Status,
    listen: permissions::Status,
) -> Vec<&'static str> {
    let mut out = Vec::new();
    if !ax.is_ok() {
        out.push("Универсальный доступ");
    }
    if !mic.is_ok() {
        out.push("Микрофон");
    }
    if !listen.is_ok() {
        out.push("Мониторинг ввода");
    }
    out
}

pub fn hotkey_mode_label(mode: HotKeyMode) -> &'static str {
    match mode {
        HotKeyMode::Hold => "Push to Talk",
        HotKeyMode::Toggle => "Переключатель",
    }
}

pub fn hotkey_mode_hint(mode: HotKeyMode) -> &'static str {
    match mode {
        HotKeyMode::Hold => "держите клавишу, пока говорите — отпустили, и текст пошёл",
        HotKeyMode::Toggle => "нажали и отпустили, говорите, нажали ещё раз — текст пошёл",
    }
}

#[cfg(test)]
mod tests {
    use super::{
        collect_bindings, dictation_transition_delay, next_cycle_pos, recording_event,
        DictationDelay, EarlyMic, MACRO_GRACE, PASTE_LAST_ACTION_ID,
    };
    use crate::actions::TextAction;
    use crate::binding::{Binding, K_RIGHT_COMMAND as CMD, K_RIGHT_OPTION as OPT};
    use crate::config::{Config, GeneralConfig, HotKeyMode};
    use crate::hotkey::{HotKeyEvent, Matcher};
    use std::time::{Duration, Instant};

    const KEY_C: u16 = 8;

    fn macro_config(mode: HotKeyMode) -> Config {
        Config {
            general: GeneralConfig {
                hotkey: Binding::new(vec![CMD]),
                hotkey_mode: mode,
                clipboard_hotkey: Binding::new(vec![]),
                ..Default::default()
            },
            actions: vec![TextAction {
                id: "macro".into(),
                hotkey: Binding::new(vec![CMD, OPT, KEY_C]),
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    #[test]
    fn command_first_macro_prevents_start_and_toggle_stop() {
        for (mode, recording) in [
            (HotKeyMode::Hold, false),
            (HotKeyMode::Toggle, false),
            (HotKeyMode::Toggle, true),
        ] {
            let cfg = macro_config(mode);
            let actions = collect_bindings(&cfg);
            let mut matcher = Matcher::default();
            let mut delay = DictationDelay::default();
            let now = Instant::now();
            let events = matcher.decide(
                &[CMD],
                true,
                &cfg.general.hotkey,
                &actions,
                recording,
                mode == HotKeyMode::Toggle,
            );
            assert_eq!(events.len(), 1);
            for event in events {
                let grace = dictation_transition_delay(&cfg, &event);
                assert!(delay.handle(Some(event), grace, now).is_none());
            }
            let events = matcher.decide(
                &[CMD, OPT],
                true,
                &cfg.general.hotkey,
                &actions,
                !recording,
                mode == HotKeyMode::Toggle,
            );
            assert_eq!(events, vec![HotKeyEvent::CancelRecording]);
            assert_eq!(
                delay.handle(
                    Some(events[0].clone()),
                    Duration::ZERO,
                    now + Duration::from_millis(50)
                ),
                Some(HotKeyEvent::CancelRecording)
            );
            // Букву можно нажать и позже: после Option таймер уже отменён.
            assert!(delay
                .handle(None, Duration::ZERO, now + Duration::from_secs(1))
                .is_none());
            assert_eq!(
                matcher.decide(
                    &[CMD, OPT, KEY_C],
                    true,
                    &cfg.general.hotkey,
                    &actions,
                    false,
                    mode == HotKeyMode::Toggle
                ),
                vec![
                    HotKeyEvent::CancelRecording,
                    HotKeyEvent::Action("macro".into())
                ]
            );
            assert!(matcher
                .decide(
                    &[CMD, OPT],
                    false,
                    &cfg.general.hotkey,
                    &actions,
                    false,
                    mode == HotKeyMode::Toggle
                )
                .is_empty());
            assert!(matcher
                .decide(
                    &[CMD],
                    false,
                    &cfg.general.hotkey,
                    &actions,
                    false,
                    mode == HotKeyMode::Toggle
                )
                .is_empty());
            assert!(matcher
                .decide(
                    &[],
                    false,
                    &cfg.general.hotkey,
                    &actions,
                    false,
                    mode == HotKeyMode::Toggle
                )
                .is_empty());
        }
    }

    /// Микрофон открывается по самому нажатию, а не после паузы на макрос:
    /// иначе у клавиши, вложенной в сочетания, терялось начало фразы.
    #[test]
    fn microphone_opens_on_press_and_closes_if_it_was_a_macro() {
        let now = Instant::now();
        let press = || {
            let mut delay = DictationDelay::default();
            let event = delay.handle(Some(HotKeyEvent::StartRecording), MACRO_GRACE, now);
            assert_eq!(delay.early_mic(event.as_ref()), EarlyMic::Open);
            delay
        };

        let mut delay = press();
        let event = delay.handle(None, Duration::ZERO, now + MACRO_GRACE);
        assert_eq!(delay.early_mic(event.as_ref()), EarlyMic::Use);

        for other in [
            HotKeyEvent::Action("macro".into()),
            HotKeyEvent::CancelRecording,
            HotKeyEvent::StopRecording,
        ] {
            let mut delay = press();
            let event = delay.handle(Some(other), Duration::ZERO, now);
            assert_eq!(delay.early_mic(event.as_ref()), EarlyMic::Close);
        }

        // Отложенная остановка идущей записи микрофон не открывает.
        let mut delay = DictationDelay::default();
        let event = delay.handle(Some(HotKeyEvent::StopRecording), MACRO_GRACE, now);
        assert_eq!(delay.early_mic(event.as_ref()), EarlyMic::Close);
    }

    #[test]
    fn standalone_command_commits_after_grace() {
        for event in [HotKeyEvent::StartRecording, HotKeyEvent::StopRecording] {
            let mut delay = DictationDelay::default();
            let now = Instant::now();
            assert!(delay
                .handle(Some(event.clone()), MACRO_GRACE, now)
                .is_none());
            assert!(delay
                .handle(None, Duration::ZERO, now + MACRO_GRACE / 2)
                .is_none());
            assert_eq!(
                delay.handle(None, Duration::ZERO, now + MACRO_GRACE),
                Some(event)
            );
            assert!(delay.pending.is_none());
        }
    }

    #[test]
    fn option_first_macro_never_requests_recording() {
        for mode in [HotKeyMode::Hold, HotKeyMode::Toggle] {
            let cfg = macro_config(mode);
            let actions = collect_bindings(&cfg);
            let mut matcher = Matcher::default();
            for held in [&[OPT][..], &[CMD, OPT][..]] {
                assert!(matcher
                    .decide(
                        held,
                        true,
                        &cfg.general.hotkey,
                        &actions,
                        false,
                        mode == HotKeyMode::Toggle
                    )
                    .is_empty());
            }
            assert_eq!(
                matcher.decide(
                    &[CMD, OPT, KEY_C],
                    true,
                    &cfg.general.hotkey,
                    &actions,
                    false,
                    mode == HotKeyMode::Toggle
                ),
                vec![
                    HotKeyEvent::CancelRecording,
                    HotKeyEvent::Action("macro".into())
                ]
            );
        }
    }

    #[test]
    fn short_hold_tap_is_discarded_and_ordinary_release_stops_immediately() {
        let cfg = macro_config(HotKeyMode::Hold);
        let mut delay = DictationDelay::default();
        let now = Instant::now();
        delay.handle(Some(HotKeyEvent::StartRecording), MACRO_GRACE, now);
        let grace = dictation_transition_delay(&cfg, &HotKeyEvent::StopRecording);
        assert_eq!(
            delay.handle(
                Some(HotKeyEvent::StopRecording),
                grace,
                now + Duration::from_millis(50)
            ),
            Some(HotKeyEvent::StopRecording)
        );
        assert!(delay
            .handle(None, Duration::ZERO, now + MACRO_GRACE)
            .is_none());
    }

    #[test]
    fn cancellation_or_action_drops_pending_transition() {
        for event in [
            HotKeyEvent::CancelRecording,
            HotKeyEvent::Action("macro".into()),
        ] {
            let mut delay = DictationDelay::default();
            let now = Instant::now();
            delay.handle(Some(HotKeyEvent::StartRecording), MACRO_GRACE, now);
            assert_eq!(
                delay.handle(Some(event.clone()), Duration::ZERO, now),
                Some(event)
            );
            assert!(delay
                .handle(None, Duration::ZERO, now + MACRO_GRACE)
                .is_none());
        }
    }

    #[test]
    fn grace_only_applies_to_conflicting_enabled_bindings() {
        let mut cfg = macro_config(HotKeyMode::Toggle);
        assert_eq!(
            dictation_transition_delay(&cfg, &HotKeyEvent::StartRecording),
            MACRO_GRACE
        );
        cfg.actions[0].enabled = false;
        assert_eq!(
            dictation_transition_delay(&cfg, &HotKeyEvent::StartRecording),
            Duration::ZERO
        );
        cfg.general.clipboard_hotkey = Binding::new(vec![CMD, KEY_C]);
        assert_eq!(
            dictation_transition_delay(&cfg, &HotKeyEvent::StartRecording),
            MACRO_GRACE
        );
        cfg.general.hotkey_mode = HotKeyMode::Hold;
        assert_eq!(
            dictation_transition_delay(&cfg, &HotKeyEvent::StopRecording),
            Duration::ZERO
        );
    }

    #[test]
    fn paste_last_binding_reaches_tap() {
        let mut cfg = macro_config(HotKeyMode::Hold);
        assert!(!collect_bindings(&cfg)
            .iter()
            .any(|(id, _)| id == PASTE_LAST_ACTION_ID));
        cfg.general.paste_last_hotkey = Binding::new(vec![CMD, OPT, KEY_C + 1]);
        assert!(collect_bindings(&cfg)
            .iter()
            .any(|(id, _)| id == PASTE_LAST_ACTION_ID));
    }

    #[test]
    fn cancellation_wins_over_recording_limit() {
        let mut deferred = None;
        assert_eq!(
            recording_event(Some(HotKeyEvent::CancelRecording), true, &mut deferred),
            Some(HotKeyEvent::CancelRecording)
        );
        assert!(deferred.is_none());
    }

    #[test]
    fn recording_limit_preserves_other_events() {
        let mut deferred = None;
        let action = HotKeyEvent::Action("translation".into());
        assert_eq!(
            recording_event(Some(action.clone()), true, &mut deferred),
            Some(HotKeyEvent::StopRecording)
        );
        assert_eq!(deferred, Some(action));
    }

    #[test]
    fn первое_нажатие_пропускает_то_что_уже_в_буфере() {
        assert_eq!(next_cycle_pos(0, 10, true, true), 1);
    }

    #[test]
    fn первое_нажатие_берёт_свежую_если_в_буфере_чужое() {
        assert_eq!(next_cycle_pos(0, 10, true, false), 0);
    }

    #[test]
    fn единственная_запись_не_пропускается() {
        // Иначе пропускать было бы некуда, а индекс уехал бы за край.
        assert_eq!(next_cycle_pos(0, 1, true, true), 0);
    }

    #[test]
    fn листание_идёт_по_кругу() {
        assert_eq!(next_cycle_pos(1, 3, false, true), 2);
        assert_eq!(next_cycle_pos(2, 3, false, true), 0);
    }

    #[test]
    fn уменьшенный_предел_не_оставляет_индекс_за_краем() {
        // Настройку могли сменить посреди листания.
        assert!(next_cycle_pos(50, 3, false, true) < 3);
    }
}
