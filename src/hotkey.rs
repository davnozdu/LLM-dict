//! Глобальное сочетание клавиш через CGEventTap.
//!
//! Тап живёт в отдельном потоке с собственным CFRunLoop. Проглатывает он
//! только обычные клавиши собранного целиком сочетания и только когда это
//! включено в настройках; модификаторы уходят дальше всегда, иначе сломались
//! бы все ⌘C и ⌘V. Требует разрешения «Универсальный доступ».

use crate::binding::{self, Binding};
use crate::config::HotKeyMode;
use core_foundation::runloop::{
    kCFRunLoopCommonModes, kCFRunLoopDefaultMode, CFRunLoop, CFRunLoopRunResult,
};
use core_graphics::event::{
    CGEventTap, CGEventTapLocation, CGEventTapOptions, CGEventTapPlacement, CGEventType,
    CallbackResult, EventField,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HotKeyEvent {
    StartRecording,
    StopRecording,
    /// Запись отменена через Esc или более длинное сочетание — не распознавать.
    CancelRecording,
    /// Сработало действие над текстом; внутри его идентификатор.
    Action(String),
    /// Пользователь набирает новое сочетание в настройках.
    Captured(Vec<u16>),
}

/// Настройки, которые поток тапа перечитывает на лету, без перезапуска.
pub struct HotKeyState {
    binding: Mutex<Binding>,
    /// Сочетания действий над текстом: идентификатор действия и его клавиши.
    /// Окно выбора из буфера обмена ходит здесь же под своим именем.
    actions: Mutex<Vec<(String, Binding)>>,
    /// 0 = Hold, 1 = Toggle
    mode: AtomicU8,
    /// Идёт ли запись прямо сейчас.
    recording: AtomicBool,
    busy: AtomicBool,
    /// Режим набора сочетания: события уходят в UI, диктовка не запускается.
    capturing: AtomicBool,
    /// Проглатывать события клавиш сочетания, не пропуская их в систему.
    swallow: AtomicBool,
    /// Клавиши, зажатые прямо сейчас. Нужны, чтобы показать в настройках,
    /// что именно доходит до приложения: без этого «не срабатывает» не
    /// отличить от «не доходит».
    held_now: Mutex<Vec<u16>>,
    /// Событий от клавиатуры получено всего. Ноль означает, что тап молчит.
    events_seen: AtomicU64,
    /// Отдельно — нажатия обычных клавиш. Считаем только количество, без
    /// кодов: журнал не должен превращаться в запись того, что печатают.
    regular_seen: AtomicU64,
    /// Последние события в сыром виде, до всякого разбора. По журналу видно
    /// только модификаторы, и без этого не отличить «событие не пришло» от
    /// «пришло, но мы его выбросили».
    recent: Mutex<VecDeque<String>>,
    /// Перехватчик работает на HID-уровне. Иначе — на уровне сессии, где
    /// чужие программы могут забрать сочетание раньше нас.
    hid_level: AtomicBool,
    /// Система отключила тап — обычно за слишком долгий обработчик.
    /// Дальше горячая клавиша молча не работает, поэтому это надо показать.
    disabled_by_system: AtomicBool,
}

impl HotKeyState {
    pub fn new(binding: Binding, mode: HotKeyMode) -> Self {
        let s = Self {
            binding: Mutex::new(binding),
            actions: Mutex::new(Vec::new()),
            mode: AtomicU8::new(0),
            recording: AtomicBool::new(false),
            busy: AtomicBool::new(false),
            capturing: AtomicBool::new(false),
            swallow: AtomicBool::new(false),
            held_now: Mutex::new(Vec::new()),
            events_seen: AtomicU64::new(0),
            regular_seen: AtomicU64::new(0),
            hid_level: AtomicBool::new(false),
            recent: Mutex::new(VecDeque::new()),
            disabled_by_system: AtomicBool::new(false),
        };
        s.set_mode(mode);
        s
    }

    pub fn set_binding(&self, b: Binding) {
        *self.binding.lock().unwrap() = b;
    }

    pub fn set_actions(&self, actions: Vec<(String, Binding)>) {
        *self.actions.lock().unwrap() = actions;
    }

    pub fn set_mode(&self, mode: HotKeyMode) {
        self.mode
            .store(matches!(mode, HotKeyMode::Toggle) as u8, Ordering::Relaxed);
    }

    pub fn set_recording(&self, v: bool) {
        self.recording.store(v, Ordering::Relaxed);
    }

    pub fn set_busy(&self, busy: bool) {
        self.busy.store(busy, Ordering::Relaxed);
    }

    pub fn set_capturing(&self, v: bool) {
        self.capturing.store(v, Ordering::Relaxed);
    }

    pub fn is_capturing(&self) -> bool {
        self.capturing.load(Ordering::Relaxed)
    }

    pub fn set_swallow(&self, v: bool) {
        self.swallow.store(v, Ordering::Relaxed);
    }

    /// Ждать отпускания нужно только того, что зажато на самом деле: залипшая
    /// у нас клавиша стоила бы полутора секунд на каждой вставке.
    pub fn anything_held(&self) -> bool {
        self.held_now.lock().unwrap().iter().any(|&k| is_pressed(k))
    }

    /// Что зажато сейчас, сколько событий тап видел всего и сколько из них —
    /// нажатия обычных клавиш.
    pub fn diagnostics(&self) -> (Vec<u16>, u64, u64) {
        (
            self.held_now.lock().unwrap().clone(),
            self.events_seen.load(Ordering::Relaxed),
            self.regular_seen.load(Ordering::Relaxed),
        )
    }

    /// Последние сырые события, новые сверху.
    pub fn recent_events(&self) -> Vec<String> {
        self.recent.lock().unwrap().iter().rev().cloned().collect()
    }

    fn remember(&self, kind: RawKind, code: u16) {
        let mut recent = self.recent.lock().unwrap();
        if recent.len() >= 14 {
            recent.pop_front();
        }
        let name = match kind {
            RawKind::FlagsChanged => "модификатор",
            RawKind::KeyDown => "нажатие",
            RawKind::KeyUp => "отпускание",
            RawKind::Other => "прочее",
        };
        recent.push_back(format!(
            "{name}: {} (код {code})",
            crate::binding::key_label(code)
        ));
    }

    pub fn is_hid_level(&self) -> bool {
        self.hid_level.load(Ordering::Relaxed)
    }

    pub fn is_disabled_by_system(&self) -> bool {
        self.disabled_by_system.load(Ordering::Relaxed)
    }
}

/// Набор сочетания: копит самый полный вариант из тех, что пользователь
/// удерживал. Вынесено из замыкания тапа, чтобы поведение можно было проверить
/// тестами — именно здесь терялась третья клавиша.
#[derive(Default)]
pub struct Capture {
    best: Vec<u16>,
}

impl Capture {
    pub fn reset(&mut self) {
        self.best.clear();
    }

    /// Возвращает набор, который надо показать пользователю, если он изменился
    /// или его стоит подтвердить повторно.
    pub fn update(&mut self, held: &[u16], is_down: bool) -> Option<Vec<u16>> {
        if held.is_empty() {
            // Всё отпущено. Набранное не стираем — повторяем его, чтобы окно
            // наверняка получило полный вариант, а не огрызок от
            // неодновременного отпускания клавиш.
            return (!self.best.is_empty()).then(|| self.best.clone());
        }
        // Первое нажатие после полного отпускания начинает набор заново: иначе
        // нельзя было бы сменить сочетание из трёх клавиш на сочетание из двух.
        if is_down && held.len() == 1 {
            self.best.clear();
        }
        if held.len() >= self.best.len() {
            self.best = held.to_vec();
            return Some(self.best.clone());
        }
        None
    }
}

/// Решает, что делать по текущему набору зажатых клавиш.
///
/// Вынесено из замыкания тапа отдельно от него: без разрешения
/// «Универсальный доступ» тап не поднимается, и проверить решения вручную
/// нельзя. Здесь же они проверяются тестами.
#[derive(Default)]
pub struct Matcher {
    /// Действие, уже сработавшее на текущем удержании. KeyDown у обычных
    /// клавиш автоповторяется, и без этого действие запускалось бы очередью.
    fired: Option<String>,
    dictation_active: bool,
    suppressed: bool,
    /// Esc, отменивший запись: проглатываем и автоповтор, и отпускание.
    escape_swallowed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EscapeDecision {
    Pass,
    Swallow,
    Cancel,
}

impl Matcher {
    pub fn reset_transient(&mut self) {
        self.fired = None;
        self.dictation_active = false;
        self.suppressed = false;
        self.escape_swallowed = false;
    }

    fn escape(&mut self, kind: RawKind, code: u16, recording: bool) -> EscapeDecision {
        const ESC: u16 = 53;
        if code != ESC {
            return EscapeDecision::Pass;
        }
        match kind {
            RawKind::KeyDown if self.escape_swallowed => EscapeDecision::Swallow,
            RawKind::KeyDown if recording => {
                self.escape_swallowed = true;
                // В Hold клавиша диктовки ещё зажата. До её отпускания
                // запись не должна возобновиться от других нажатий.
                self.suppressed = self.dictation_active;
                EscapeDecision::Cancel
            }
            RawKind::KeyUp if self.escape_swallowed => {
                self.escape_swallowed = false;
                EscapeDecision::Swallow
            }
            _ => EscapeDecision::Pass,
        }
    }

    pub fn decide(
        &mut self,
        held: &[u16],
        is_down: bool,
        dictation: &Binding,
        actions: &[(String, Binding)],
        recording: bool,
        toggle: bool,
    ) -> Vec<HotKeyEvent> {
        // Всё отпущено — застрявший отменяющий Esc больше не ждём. Событие
        // отпускания могло не дойти, если система отключала перехватчик:
        // тогда флаг оставался поднятым и Esc перестал бы работать вовсе.
        if held.is_empty() {
            self.escape_swallowed = false;
        }
        let matches_dictation =
            |b: &Binding| !b.is_empty() && b.keys.iter().all(|k| held.contains(k));
        // Для действий требуем точное совпадение набора клавиш: иначе
        // действие на ⌥+Пробел или ⌘+C ложно срабатывало бы при ⌘+⌥+Пробел
        // или ⌘+⇧+C.
        let matches_action = |b: &Binding| {
            !b.is_empty() && b.keys.len() == held.len() && b.keys.iter().all(|k| held.contains(k))
        };

        // Сочетания могут вкладываться друг в друга: правый ⌘ под диктовку и
        // правый ⌘ + T под перевод. Побеждает самое длинное подходящее —
        // иначе действие никогда бы не сработало.
        let dictation_len = if matches_dictation(dictation) {
            dictation.keys.len()
        } else {
            0
        };
        let best_action = actions
            .iter()
            .filter(|(_, b)| matches_action(b))
            .max_by_key(|(_, b)| b.keys.len());
        let action_len = best_action.map(|(_, b)| b.keys.len()).unwrap_or(0);

        // Набор клавиш может быть ещё не дособран: диктовка на правом ⌘,
        // а действие — на правом ⌥ + правом ⌘ + букве. В промежутке между
        // вторым модификатором и буквой сочетание диктовки формально
        // подходит, и микрофон открывался на те доли секунды, что рука
        // тянется к букве.
        //
        // Лишним считается только тот зажатый модификатор, которого в
        // сочетании диктовки нет: сама клавиша диктовки, нажатая в
        // одиночку, — это по-прежнему диктовка, даже если какое-то
        // действие начинается с неё же. Рабочий поток даёт короткое время
        // на набор длинного сочетания до включения или выключения записи.
        let growing_into_action = actions.iter().any(|(_, b)| {
            b.keys.len() > held.len()
                && held.iter().all(|k| b.keys.contains(k))
                && held.iter().any(|k| !dictation.keys.contains(k))
        });

        let active = dictation_len > 0 && !growing_into_action;
        let was_active = std::mem::replace(&mut self.dictation_active, active);
        let was_suppressed = self.suppressed;
        // После макроса или Esc подавление живёт до отпускания самой
        // клавиши диктовки, даже если остальные клавиши отпускают по одной.
        if dictation_len == 0 {
            self.suppressed = false;
        }

        let mut out = Vec::new();

        if action_len > 0 && action_len >= dictation_len {
            if is_down {
                if let Some((id, _)) = best_action {
                    if self.fired.as_deref() != Some(id.as_str()) {
                        // Отмену шлём всегда, не глядя на флаг записи: клавиши
                        // приходят быстрее, чем рабочий поток успевает его
                        // выставить, и при быстром нажатии диктовка оставалась
                        // включённой. Лишняя отмена безвредна.
                        out.push(HotKeyEvent::CancelRecording);
                        self.suppressed = active;
                        self.fired = Some(id.clone());
                        out.push(HotKeyEvent::Action(id.clone()));
                    }
                }
            }
            return out;
        }

        // Сочетание разобрано — следующее нажатие сработает снова.
        self.fired = None;

        if self.suppressed || (was_suppressed && !active) {
            return out;
        }
        if growing_into_action && was_active {
            // Отменяем и ожидающий запуск, и ожидающую остановку в Toggle.
            // Иначе второй модификатор пришёл, а рабочий поток всё равно
            // успеет распознать запись раньше третьей клавиши макроса.
            out.push(HotKeyEvent::CancelRecording);
        } else if toggle {
            // В Toggle реагируем только на момент сборки сочетания.
            if active && !was_active && is_down {
                out.push(if recording {
                    HotKeyEvent::StopRecording
                } else {
                    HotKeyEvent::StartRecording
                });
            }
        } else if active && !was_active && is_down {
            out.push(HotKeyEvent::StartRecording);
        } else if !active && was_active {
            out.push(HotKeyEvent::StopRecording);
        }
        out
    }
}

/// Вид события клавиатуры. Отдельно от CGEventType, чтобы разбор можно было
/// проверить тестами, не поднимая перехватчик.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawKind {
    FlagsChanged,
    KeyDown,
    KeyUp,
    Other,
}

/// Как событие меняет набор зажатых клавиш.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyUpdate {
    /// Полное состояние модификаторов, вычисленное из флагов события.
    Modifiers(Vec<u16>),
    /// Нажатие обычной клавиши вместе со снимком не-Fn модификаторов из флагов.
    Down(u16, Vec<u16>),
    /// Отпускание обычной клавиши вместе со снимком не-Fn модификаторов из флагов.
    Up(u16, Vec<u16>),
    Ignore,
}

/// Читает зажатые модификаторы из флагов CGEvent.
///
/// Если клавиатура/виртуальный драйвер выставил только общий бит модификатора
/// (без device-dependent бита стороны), подставляем левый модификатор, чтобы
/// сочетание не терялось молча.
fn modifiers_from_flags(flags: u64, include_fn: bool) -> Vec<u16> {
    let mut mods: Vec<u16> = binding::HOLDABLE_MODIFIERS
        .iter()
        .copied()
        .filter(|&m| {
            (include_fn || m != binding::K_FN) && flags & binding::modifier_flag_mask(m) != 0
        })
        .collect();

    const GENERIC_FALLBACKS: [(u64, u16, u16); 4] = [
        (
            0x0010_0000,
            binding::K_LEFT_COMMAND,
            binding::K_RIGHT_COMMAND,
        ),
        (0x0002_0000, binding::K_LEFT_SHIFT, binding::K_RIGHT_SHIFT),
        (0x0008_0000, binding::K_LEFT_OPTION, binding::K_RIGHT_OPTION),
        (
            0x0004_0000,
            binding::K_LEFT_CONTROL,
            binding::K_RIGHT_CONTROL,
        ),
    ];
    for (generic_mask, left, right) in GENERIC_FALLBACKS {
        if flags & generic_mask != 0 && !mods.contains(&left) && !mods.contains(&right) {
            mods.push(left);
        }
    }
    mods
}

/// Состояние модификаторов берётся целиком из флагов события, а не копится
/// по одному нажатию.
///
/// Так набор не рассыпается, если событие потерялось, и в него не попадает
/// Caps Lock: он переключатель, и пока включён, его флаг выставлен постоянно —
/// код клавиши навсегда застревал в наборе и приклеивался к любому сочетанию.
pub fn classify(kind: RawKind, code: u16, flags: u64) -> KeyUpdate {
    match kind {
        RawKind::FlagsChanged => KeyUpdate::Modifiers(modifiers_from_flags(flags, true)),
        // На KeyDown/KeyUp macOS автоматически ставит бит Fn для стрелок и
        // функциональных клавиш, поэтому Fn читаем только из FlagsChanged, а
        // остальные модификаторы синхронизируем на каждом событии.
        RawKind::KeyDown if !binding::is_modifier(code) => {
            KeyUpdate::Down(code, modifiers_from_flags(flags, false))
        }
        RawKind::KeyUp if !binding::is_modifier(code) => {
            KeyUpdate::Up(code, modifiers_from_flags(flags, false))
        }
        _ => KeyUpdate::Ignore,
    }
}

/// Зажатые клавиши: модификаторы и всё остальное учитываются по-разному.
#[derive(Default)]
pub struct HeldKeys {
    modifiers: Vec<u16>,
    /// Обычные клавиши и время последнего нажатия, включая автоповтор.
    regular: BTreeMap<u16, Instant>,
}

/// Дольше самой длинной паузы перед автоповтором. Раньше этого срока системе
/// не верим: проглоченное нами нажатие она могла и не учесть.
const STUCK_AFTER: Duration = Duration::from_secs(2);

/// Зажата ли клавиша по мнению самой системы.
fn is_pressed(code: u16) -> bool {
    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn CGEventSourceKeyState(state: i32, key: u16) -> bool;
    }
    // 0 — вся сессия вместе с синтетическими нажатиями, 1 — само железо.
    // SAFETY: функция без указателей, вызывать можно из любого потока.
    unsafe { CGEventSourceKeyState(0, code) || CGEventSourceKeyState(1, code) }
}

impl HeldKeys {
    pub fn clear(&mut self) {
        self.modifiers.clear();
        self.regular.clear();
    }

    /// Забывает клавиши, отпускание которых до нас не дошло.
    ///
    /// Такое бывает, когда поле пароля включает защищённый ввод между
    /// нажатием и отпусканием. Действиям нужно точное совпадение набора, и
    /// одна залипшая клавиша выключала их все до перезапуска, а диктовка при
    /// этом работала — выглядело так, будто сочетание забрала другая программа.
    fn forget_stuck(&mut self, now: Instant, pressed: impl Fn(u16) -> bool) -> Vec<u16> {
        let stuck: Vec<u16> = self
            .regular
            .iter()
            .filter(|(&code, &at)| now.duration_since(at) > STUCK_AFTER && !pressed(code))
            .map(|(&code, _)| code)
            .collect();
        for code in &stuck {
            self.regular.remove(code);
        }
        stuck
    }

    fn sync_non_fn_modifiers(&mut self, mut mods: Vec<u16>) {
        if self.modifiers.contains(&binding::K_FN) && !mods.contains(&binding::K_FN) {
            mods.push(binding::K_FN);
        }
        self.modifiers = mods;
    }

    /// Применяет событие. Возвращает набор зажатых клавиш и было ли это
    /// нажатием, либо `None`, если событие нас не касается.
    pub fn apply(&mut self, update: KeyUpdate) -> Option<(Vec<u16>, bool)> {
        let is_down = match update {
            KeyUpdate::Modifiers(mods) => {
                let pressed = mods.len() > self.modifiers.len();
                self.modifiers = mods;
                pressed
            }
            KeyUpdate::Down(code, mods) => {
                self.sync_non_fn_modifiers(mods);
                self.regular.insert(code, Instant::now());
                true
            }
            KeyUpdate::Up(code, mods) => {
                self.sync_non_fn_modifiers(mods);
                self.regular.remove(&code);
                false
            }
            KeyUpdate::Ignore => return None,
        };

        let mut all: Vec<u16> = self.modifiers.clone();
        all.extend(self.regular.keys().copied());
        all.sort_unstable();
        Some((all, is_down))
    }
}

/// Запускает поток с event tap. Отправляет `true` в `ready`, когда тап успешно
/// поднят, или `false`, если создать его не удалось (обычно нет разрешения
/// «Универсальный доступ»).
pub fn spawn(
    state: Arc<HotKeyState>,
    tx: Sender<HotKeyEvent>,
    ready: std::sync::mpsc::SyncSender<bool>,
) -> std::thread::JoinHandle<bool> {
    std::thread::spawn(move || {
        // Тап отдаёт события по одному, а нам нужно знать, зажато ли
        // сочетание целиком.
        let pressed: Mutex<HeldKeys> = Mutex::new(HeldKeys::default());
        let capture: Mutex<Capture> = Mutex::new(Capture::default());
        let matcher: Mutex<Matcher> = Mutex::new(Matcher::default());
        let swallowed_keys: Mutex<BTreeSet<u16>> = Mutex::new(BTreeSet::new());

        let cb_state = state.clone();
        let cb_tx = tx.clone();

        // HID-уровень видит события раньше чужих перехватчиков, поэтому
        // сочетание, которое забрала другая программа, до нас всё равно
        // дойдёт. Но за него macOS спрашивает «Мониторинг ввода», и без
        // этого разрешения перехватчик создаётся успешно, а нажатия клавиш
        // молча не отдаются — приходят одни модификаторы. Поэтому уровень
        // выбирается по факту наличия разрешения.
        let use_hid = crate::permissions::input_monitoring().is_ok();
        let location = if use_hid {
            CGEventTapLocation::HID
        } else {
            log::warn!(
                "нет разрешения «Мониторинг ввода» — работаю на уровне сессии. \
                 Сочетания, занятые другими программами, доходить не будут."
            );
            CGEventTapLocation::Session
        };
        state.hid_level.store(use_hid, Ordering::Relaxed);

        let tap = CGEventTap::new(
            location,
            CGEventTapPlacement::HeadInsertEventTap,
            // Default, а не ListenOnly: только так можно проглотить событие,
            // когда включён перехват. Без перехвата всё возвращается как есть.
            CGEventTapOptions::Default,
            vec![
                CGEventType::FlagsChanged,
                CGEventType::KeyDown,
                CGEventType::KeyUp,
            ],
            move |_proxy, event_type, event| {
                if matches!(
                    event_type,
                    CGEventType::TapDisabledByTimeout | CGEventType::TapDisabledByUserInput
                ) {
                    log::error!("система отключила event tap: {event_type:?}");
                    // Сбрасываем состояние зажатых клавиш и матчера: потерянный
                    // KeyUp за время отключения иначе застрял бы навсегда.
                    pressed.lock().unwrap().clear();
                    cb_state.held_now.lock().unwrap().clear();
                    swallowed_keys.lock().unwrap().clear();
                    matcher.lock().unwrap().reset_transient();
                    capture.lock().unwrap().reset();
                    cb_state.disabled_by_system.store(true, Ordering::Relaxed);
                    // Будим цикл run_in_mode, чтобы включить тап обратно сразу,
                    // не дожидаясь окончания секундного интервала.
                    CFRunLoop::get_current().stop();
                    return CallbackResult::Keep;
                }

                // Не реагируем на собственные синтетические ⌘C и ⌘V из insert.rs.
                if event.get_integer_value_field(EventField::EVENT_SOURCE_USER_DATA)
                    == crate::insert::SYNTHETIC_EVENT_TAG
                {
                    return CallbackResult::Keep;
                }

                let kind = match event_type {
                    CGEventType::FlagsChanged => RawKind::FlagsChanged,
                    CGEventType::KeyDown => RawKind::KeyDown,
                    CGEventType::KeyUp => RawKind::KeyUp,
                    _ => RawKind::Other,
                };
                let code = event.get_integer_value_field(EventField::KEYBOARD_EVENT_KEYCODE) as u16;
                // Запоминаем событие до разбора: иначе выброшенные события
                // не попали бы в диагностику, а именно они и интересны.
                cb_state.remember(kind, code);
                cb_state.events_seen.fetch_add(1, Ordering::Relaxed);
                if matches!(kind, RawKind::KeyDown) && !binding::is_modifier(code) {
                    cb_state.regular_seen.fetch_add(1, Ordering::Relaxed);
                }

                let capturing = cb_state.is_capturing();
                let flags = event.get_flags().bits();
                if capturing {
                    log::debug!(
                        "событие при наборе: {kind:?} (тип {}) код={code} флаги=0x{flags:x}",
                        event_type as u32
                    );
                }

                let update = classify(kind, code, flags);
                let applied = {
                    let mut pressed = pressed.lock().unwrap();
                    let stuck = pressed.forget_stuck(Instant::now(), is_pressed);
                    if !stuck.is_empty() {
                        // Без кода клавиши: журнал не хранит, что печатали.
                        log::warn!("забыто залипших клавиш: {}", stuck.len());
                        let mut swallowed = swallowed_keys.lock().unwrap();
                        stuck.iter().for_each(|code| {
                            swallowed.remove(code);
                        });
                    }
                    pressed.apply(update)
                };
                let Some((held, is_down)) = applied else {
                    if capturing {
                        log::debug!("  ↑ событие отброшено разбором");
                    }
                    return CallbackResult::Keep;
                };
                *cb_state.held_now.lock().unwrap() = held.clone();

                if capturing {
                    if let Some(keys) = capture.lock().unwrap().update(&held, is_down) {
                        log::debug!("набрано сочетание: {keys:?}");
                        let _ = cb_tx.send(HotKeyEvent::Captured(keys));
                    }
                    // Во время набора сочетания проглатываем обычные клавиши,
                    // чтобы ⌘W/⌘Q/Пробел не закрывали окно и не нажимали кнопки.
                    if !binding::is_modifier(code) {
                        match kind {
                            RawKind::KeyDown => {
                                swallowed_keys.lock().unwrap().insert(code);
                                return CallbackResult::Drop;
                            }
                            RawKind::KeyUp if swallowed_keys.lock().unwrap().remove(&code) => {
                                return CallbackResult::Drop;
                            }
                            _ => {}
                        }
                    }
                    return CallbackResult::Keep;
                }
                capture.lock().unwrap().reset();

                // Esc отменяет только текущую запись. Обрабатываем раньше
                // пользовательских сочетаний и независимо от их перехвата,
                // чтобы отмена не закрывала окно активной программы.
                let escape = matcher.lock().unwrap().escape(
                    kind,
                    code,
                    cb_state.recording.load(Ordering::Relaxed)
                        && !cb_state.busy.load(Ordering::Relaxed),
                );
                match escape {
                    EscapeDecision::Cancel => {
                        cb_state.set_recording(false);
                        let _ = cb_tx.send(HotKeyEvent::CancelRecording);
                        return CallbackResult::Drop;
                    }
                    EscapeDecision::Swallow => return CallbackResult::Drop,
                    EscapeDecision::Pass => {}
                }

                let binding = cb_state.binding.lock().unwrap().clone();
                let actions = cb_state.actions.lock().unwrap().clone();

                // Клавиша из любого нашего сочетания — кандидат на
                // проглатывание. Остальная клавиатура не затрагивается.
                // Проглатываем только обычные клавиши и только когда сочетание
                // с ними собрано целиком; парный KeyUp тоже проглатываем, чтобы
                // он не утекал в активную программу без KeyDown.
                let swallow = if !binding::is_modifier(code) {
                    match kind {
                        RawKind::KeyDown if cb_state.swallow.load(Ordering::Relaxed) => {
                            let matched_dict = !binding.is_empty()
                                && binding.keys.contains(&code)
                                && binding.keys.iter().all(|k| held.contains(k));
                            let matched_action = actions.iter().any(|(_, b)| {
                                !b.is_empty()
                                    && b.keys.len() == held.len()
                                    && b.keys.contains(&code)
                                    && b.keys.iter().all(|k| held.contains(k))
                            });
                            if matched_dict || matched_action {
                                swallowed_keys.lock().unwrap().insert(code);
                                true
                            } else {
                                false
                            }
                        }
                        RawKind::KeyUp => swallowed_keys.lock().unwrap().remove(&code),
                        _ => false,
                    }
                } else {
                    false
                };

                let recording = cb_state.recording.load(Ordering::Relaxed);
                let toggle = cb_state.mode.load(Ordering::Relaxed) == 1;

                let events = matcher
                    .lock()
                    .unwrap()
                    .decide(&held, is_down, &binding, &actions, recording, toggle);
                for event in events {
                    // Состояние сочетания обновляется даже во время обработки,
                    // но новые операции тогда не ставятся в очередь.
                    if cb_state.busy.load(Ordering::Relaxed) {
                        continue;
                    }
                    match &event {
                        HotKeyEvent::StartRecording => cb_state.set_recording(true),
                        HotKeyEvent::StopRecording | HotKeyEvent::CancelRecording => {
                            cb_state.set_recording(false);
                        }
                        _ => {}
                    }
                    if let HotKeyEvent::Action(id) = &event {
                        log::info!("сработало действие {id}");
                    }
                    let _ = cb_tx.send(event);
                }

                if swallow {
                    CallbackResult::Drop
                } else {
                    CallbackResult::Keep
                }
            },
        );

        let tap = match tap {
            Ok(t) => t,
            Err(_) => {
                log::error!("не удалось создать CGEventTap — нет разрешения Accessibility?");
                let _ = ready.send(false);
                return false;
            }
        };

        let loop_source = match tap.mach_port().create_runloop_source(0) {
            Ok(s) => s,
            Err(_) => {
                log::error!("не удалось создать runloop source для тапа");
                let _ = ready.send(false);
                return false;
            }
        };

        let run_loop = CFRunLoop::get_current();
        unsafe {
            run_loop.add_source(&loop_source, kCFRunLoopCommonModes);
        }
        tap.enable();
        let _ = ready.send(true);
        log::info!("event tap запущен");

        // Не `run_current`: из неё уже не выйти, а тап приходится включать
        // обратно. Система отключает его сама — за обработчик, не уложившийся
        // в отведённое время, и после сна машины. Раньше в этом месте только
        // поднимался флаг, и сочетания молча не работали до перезапуска
        // приложения. Заход по секунде: сотая доля секунды впустую раз в
        // секунду ничего не стоит, а дольше секунды без клавиш не сидят.
        loop {
            let result = CFRunLoop::run_in_mode(
                unsafe { kCFRunLoopDefaultMode },
                std::time::Duration::from_secs(1),
                false,
            );
            if state.disabled_by_system.swap(false, Ordering::Relaxed) {
                log::warn!("система отключила event tap, включаю обратно");
                tap.enable();
            }
            // Источников в цикле не осталось — заход возвращается сразу же,
            // и без паузы это был бы холостой оборот на всё ядро.
            if matches!(result, CFRunLoopRunResult::Finished) {
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::{
        classify, Binding, Capture, EscapeDecision, HeldKeys, HotKeyEvent, KeyUpdate, Matcher,
        RawKind,
    };
    use crate::binding as b;

    /// Флаги события: device-dependent биты нужных модификаторов.
    fn flags(codes: &[u16]) -> u64 {
        codes.iter().map(|c| b::modifier_flag_mask(*c)).sum()
    }

    const CAPS_LOCK_FLAG: u64 = 0x0001_0000;

    const CAPS: u16 = 57;
    const L_CMD: u16 = 55;
    const L_OPT: u16 = 58;
    const R_CMD: u16 = 54;
    const R_OPT: u16 = 61;
    const KEY_C: u16 = 8;
    const SPACE: u16 = 49;
    const ESC: u16 = 53;

    fn actions(pairs: &[(&str, &[u16])]) -> Vec<(String, Binding)> {
        pairs
            .iter()
            .map(|(id, keys)| (id.to_string(), Binding::new(keys.to_vec())))
            .collect()
    }

    /// 24.12.2026: отпускание клавиши потерялось, и список буфера не открывался
    /// два часа, хотя диктовка работала.
    #[test]
    fn stuck_key_does_not_disable_actions() {
        use std::time::{Duration, Instant};
        const H: u16 = 4;
        const LOST: u16 = 38;
        let list = actions(&[("список", &[R_OPT, R_CMD, H])]);
        let dict = Binding::new(vec![R_CMD]);
        let mods = flags(&[R_OPT, R_CMD]);
        let mut keys = HeldKeys::default();
        keys.apply(classify(RawKind::KeyDown, LOST, 0));

        // сразу после нажатия клавишу не трогаем
        assert!(keys.forget_stuck(Instant::now(), |_| false).is_empty());
        let later = Instant::now() + Duration::from_secs(3);
        // действительно зажатую — тоже
        assert!(keys.forget_stuck(later, |_| true).is_empty());
        assert_eq!(keys.forget_stuck(later, |_| false), [LOST]);

        let (held, down) = keys.apply(classify(RawKind::KeyDown, H, mods)).unwrap();
        let events = Matcher::default().decide(&held, down, &dict, &list, false, true);
        assert!(events.contains(&HotKeyEvent::Action("список".into())));
    }

    #[test]
    fn escape_cancels_hold_until_dictation_key_is_released() {
        let mut m = Matcher::default();
        let dict = Binding::new(vec![R_CMD]);
        assert_eq!(
            m.decide(&[R_CMD], true, &dict, &[], false, false),
            vec![HotKeyEvent::StartRecording]
        );
        assert_eq!(
            m.escape(RawKind::KeyDown, ESC, true),
            EscapeDecision::Cancel
        );
        assert!(m
            .decide(&[R_CMD, ESC, KEY_C], true, &dict, &[], false, false)
            .is_empty());
        assert_eq!(
            m.escape(RawKind::KeyUp, ESC, false),
            EscapeDecision::Swallow
        );
        assert!(m
            .decide(&[R_CMD], false, &dict, &[], false, false)
            .is_empty());
        assert!(m.decide(&[], false, &dict, &[], false, false).is_empty());
        assert_eq!(
            m.decide(&[R_CMD], true, &dict, &[], false, false),
            vec![HotKeyEvent::StartRecording]
        );
    }

    #[test]
    fn escape_cancels_toggle_after_dictation_key_is_released() {
        let mut m = Matcher::default();
        let dict = Binding::new(vec![R_CMD]);
        assert_eq!(
            m.decide(&[R_CMD], true, &dict, &[], false, true),
            vec![HotKeyEvent::StartRecording]
        );
        assert!(m.decide(&[], false, &dict, &[], true, true).is_empty());
        assert_eq!(
            m.escape(RawKind::KeyDown, ESC, true),
            EscapeDecision::Cancel
        );
        assert_eq!(
            m.escape(RawKind::KeyUp, ESC, false),
            EscapeDecision::Swallow
        );
        assert_eq!(
            m.decide(&[R_CMD], true, &dict, &[], false, true),
            vec![HotKeyEvent::StartRecording]
        );
    }

    #[test]
    fn cancelling_escape_repeat_and_release_are_swallowed() {
        let mut m = Matcher::default();
        assert_eq!(
            m.escape(RawKind::KeyDown, ESC, true),
            EscapeDecision::Cancel
        );
        assert_eq!(
            m.escape(RawKind::KeyDown, ESC, false),
            EscapeDecision::Swallow
        );
        assert_eq!(
            m.escape(RawKind::KeyUp, ESC, false),
            EscapeDecision::Swallow
        );
        assert_eq!(m.escape(RawKind::KeyDown, ESC, false), EscapeDecision::Pass);
        assert_eq!(m.escape(RawKind::KeyUp, ESC, false), EscapeDecision::Pass);
    }

    #[test]
    fn idle_escape_and_other_keys_pass_through() {
        let mut m = Matcher::default();
        assert_eq!(m.escape(RawKind::KeyDown, ESC, false), EscapeDecision::Pass);
        assert_eq!(m.escape(RawKind::KeyUp, ESC, false), EscapeDecision::Pass);
        assert_eq!(
            m.escape(RawKind::KeyDown, KEY_C, true),
            EscapeDecision::Pass
        );
        // Esc по-прежнему можно назначить сочетанием, когда записи нет.
        let dict = Binding::new(vec![ESC]);
        assert_eq!(
            m.decide(&[ESC], true, &dict, &[], false, false),
            vec![HotKeyEvent::StartRecording]
        );
    }

    /// Сочетание, сохранённое со сломанным Caps Lock, должно чиститься при
    /// чтении: иначе оно не сработало бы уже никогда.
    #[test]
    fn caps_lock_вычищается_из_сочетания() {
        let saved = Binding::new(vec![CAPS, L_OPT, L_CMD, KEY_C]);
        assert_eq!(saved.keys, Binding::new(vec![L_OPT, L_CMD, KEY_C]).keys);
        assert!(!saved.keys.contains(&CAPS));
    }

    /// Caps Lock — переключатель: пока он включён, его флаг выставлен всегда.
    /// В набор зажатых клавиш он попадать не должен, иначе приклеивается
    /// к каждому сочетанию.
    #[test]
    fn caps_lock_не_попадает_в_набор() {
        let mut held = HeldKeys::default();

        // Caps Lock включён, пользователь жмёт ⌥ и ⌘.
        let (keys, _) = held
            .apply(classify(RawKind::FlagsChanged, CAPS, CAPS_LOCK_FLAG))
            .unwrap();
        assert!(keys.is_empty(), "Caps Lock не удерживают, он переключается");

        let (keys, _) = held
            .apply(classify(
                RawKind::FlagsChanged,
                L_OPT,
                CAPS_LOCK_FLAG | flags(&[L_OPT]),
            ))
            .unwrap();
        assert_eq!(keys, vec![L_OPT]);

        let (keys, _) = held
            .apply(classify(
                RawKind::FlagsChanged,
                L_CMD,
                CAPS_LOCK_FLAG | flags(&[L_OPT, L_CMD]),
            ))
            .unwrap();
        assert_eq!(keys, vec![L_CMD, L_OPT]);

        let (keys, is_down) = held
            .apply(classify(
                RawKind::KeyDown,
                KEY_C,
                CAPS_LOCK_FLAG | flags(&[L_OPT, L_CMD]),
            ))
            .unwrap();
        assert_eq!(keys, vec![KEY_C, L_CMD, L_OPT]);
        assert!(is_down);
    }

    /// Потерянное событие отпускания не должно оставлять модификатор навсегда:
    /// состояние берётся из флагов целиком и восстанавливается само.
    #[test]
    fn потерянное_отпускание_восстанавливается() {
        let mut held = HeldKeys::default();
        held.apply(classify(RawKind::FlagsChanged, L_CMD, flags(&[L_CMD])));
        held.apply(classify(
            RawKind::FlagsChanged,
            L_OPT,
            flags(&[L_CMD, L_OPT]),
        ));

        // Событие отпускания ⌘ до нас не дошло, но следующее событие несёт
        // полное состояние — лишний модификатор исчезает сам.
        let (keys, _) = held
            .apply(classify(RawKind::FlagsChanged, L_OPT, flags(&[L_OPT])))
            .unwrap();
        assert_eq!(keys, vec![L_OPT]);
    }

    /// Модификаторы не должны попадать в набор как обычные клавиши.
    #[test]
    fn модификаторы_не_считаются_обычными_клавишами() {
        assert_eq!(classify(RawKind::KeyDown, L_CMD, 0), KeyUpdate::Ignore);
        assert_eq!(classify(RawKind::KeyUp, L_OPT, 0), KeyUpdate::Ignore);
        assert_eq!(classify(RawKind::Other, KEY_C, 0), KeyUpdate::Ignore);
    }

    /// ⌘ + ⌥ + C — сочетание из трёх клавиш, оканчивающееся обычной.
    /// Именно на нём приложение молчало.
    #[test]
    fn действие_из_трёх_клавиш_срабатывает() {
        let mut m = Matcher::default();
        let dict = Binding::new(vec![R_CMD]);
        let acts = actions(&[("перевод", &[L_CMD, L_OPT, KEY_C])]);

        assert!(m
            .decide(&[L_CMD], true, &dict, &acts, false, false)
            .is_empty());
        assert!(m
            .decide(&[L_CMD, L_OPT], true, &dict, &acts, false, false)
            .is_empty());
        assert_eq!(
            m.decide(&[KEY_C, L_CMD, L_OPT], true, &dict, &acts, false, false),
            vec![
                HotKeyEvent::CancelRecording,
                HotKeyEvent::Action("перевод".into())
            ]
        );
    }

    /// ⌥ + пробел — второе сочетание, на котором ничего не происходило.
    #[test]
    fn действие_из_двух_клавиш_срабатывает() {
        let mut m = Matcher::default();
        let dict = Binding::new(vec![R_CMD]);
        let acts = actions(&[("правка", &[L_OPT, SPACE])]);

        assert!(m
            .decide(&[L_OPT], true, &dict, &acts, false, false)
            .is_empty());
        assert_eq!(
            m.decide(&[L_OPT, SPACE], true, &dict, &acts, false, false),
            vec![
                HotKeyEvent::CancelRecording,
                HotKeyEvent::Action("правка".into())
            ]
        );
    }

    /// Клавиши приходят быстрее, чем рабочий поток успевает отметить начало
    /// записи. Отмену надо слать и при `recording = false`, иначе в режиме
    /// переключателя диктовка остаётся включённой.
    #[test]
    fn действие_отменяет_диктовку_даже_если_флаг_отстал() {
        let mut m = Matcher::default();
        let dict = Binding::new(vec![R_CMD]);
        let acts = actions(&[("перевод", &[R_CMD, R_OPT])]);

        assert_eq!(
            m.decide(&[R_CMD], true, &dict, &acts, false, true),
            vec![HotKeyEvent::StartRecording]
        );
        // Рабочий поток ещё не выставил флаг, а действие уже сработало.
        assert_eq!(
            m.decide(&[R_CMD, R_OPT], true, &dict, &acts, false, true),
            vec![
                HotKeyEvent::CancelRecording,
                HotKeyEvent::Action("перевод".into())
            ]
        );
    }

    /// Диктовка на правом ⌘, действия на правом ⌥ + правом ⌘ + букве.
    /// Пока набор клавиш ещё может дорасти до действия, диктовку включать
    /// нельзя: микрофон открывался на те доли секунды, что рука тянется
    /// к букве.
    #[test]
    fn сочетание_действия_не_включает_диктовку() {
        let mut m = Matcher::default();
        let dict = Binding::new(vec![R_CMD]);
        let acts = actions(&[("чешский", &[R_OPT, R_CMD, KEY_C])]);

        assert!(m
            .decide(&[R_OPT], true, &dict, &acts, false, false)
            .is_empty());
        assert!(
            m.decide(&[R_OPT, R_CMD], true, &dict, &acts, false, false)
                .is_empty(),
            "диктовка включилась на полпути к действию"
        );
        assert_eq!(
            m.decide(&[R_OPT, R_CMD, KEY_C], true, &dict, &acts, false, false),
            vec![
                HotKeyEvent::CancelRecording,
                HotKeyEvent::Action("чешский".into())
            ]
        );
    }

    /// Тот же случай, но модификаторы нажаты в другом порядке: сначала
    /// клавиша диктовки. Запись успела начаться, и её надо оборвать сразу,
    /// а не оставлять микрофон открытым до буквы.
    #[test]
    fn второй_модификатор_обрывает_начатую_диктовку() {
        let mut m = Matcher::default();
        let dict = Binding::new(vec![R_CMD]);
        let acts = actions(&[("чешский", &[R_OPT, R_CMD, KEY_C])]);

        assert_eq!(
            m.decide(&[R_CMD], true, &dict, &acts, false, false),
            vec![HotKeyEvent::StartRecording]
        );
        assert_eq!(
            m.decide(&[R_CMD, R_OPT], true, &dict, &acts, true, false),
            vec![HotKeyEvent::CancelRecording],
            "запись должна обрываться, а не доживать до буквы"
        );
        assert_eq!(
            m.decide(&[R_CMD, R_OPT, KEY_C], true, &dict, &acts, false, false),
            vec![
                HotKeyEvent::CancelRecording,
                HotKeyEvent::Action("чешский".into())
            ]
        );
    }

    /// Одна клавиша диктовки — это всё ещё диктовка, даже если действия
    /// начинаются с неё же. Иначе лечение оказалось бы хуже болезни.
    #[test]
    fn клавиша_диктовки_сама_по_себе_включает_запись() {
        let mut m = Matcher::default();
        let dict = Binding::new(vec![R_CMD]);
        let acts = actions(&[("чешский", &[R_OPT, R_CMD, KEY_C])]);

        assert_eq!(
            m.decide(&[R_CMD], true, &dict, &acts, false, false),
            vec![HotKeyEvent::StartRecording]
        );
        assert_eq!(
            m.decide(&[], false, &dict, &acts, true, false),
            vec![HotKeyEvent::StopRecording]
        );
    }

    /// Автоповтор KeyDown не должен запускать действие очередью.
    #[test]
    fn автоповтор_не_повторяет_действие() {
        let mut m = Matcher::default();
        let dict = Binding::new(vec![R_CMD]);
        let acts = actions(&[("перевод", &[L_OPT, SPACE])]);

        assert_eq!(
            m.decide(&[L_OPT, SPACE], true, &dict, &acts, false, false)
                .len(),
            2
        );
        assert!(m
            .decide(&[L_OPT, SPACE], true, &dict, &acts, false, false)
            .is_empty());
        assert!(m
            .decide(&[L_OPT, SPACE], true, &dict, &acts, false, false)
            .is_empty());

        // Отпустили и нажали снова — срабатывает опять.
        m.decide(&[], false, &dict, &acts, false, false);
        assert_eq!(
            m.decide(&[L_OPT, SPACE], true, &dict, &acts, false, false)
                .len(),
            2
        );
    }

    /// Вложенные сочетания: правый ⌘ под диктовку, правый ⌘ + C под действие.
    #[test]
    fn длинное_сочетание_побеждает_короткое() {
        let mut m = Matcher::default();
        let dict = Binding::new(vec![R_CMD]);
        let acts = actions(&[("перевод", &[R_CMD, KEY_C])]);

        assert_eq!(
            m.decide(&[R_CMD], true, &dict, &acts, false, false),
            vec![HotKeyEvent::StartRecording]
        );
        // Запись уже идёт — её надо отменить, пользователь метил в действие.
        assert_eq!(
            m.decide(&[KEY_C, R_CMD], true, &dict, &acts, true, false),
            vec![
                HotKeyEvent::CancelRecording,
                HotKeyEvent::Action("перевод".into())
            ]
        );
    }

    /// Диктовка удержанием продолжает работать как раньше.
    #[test]
    fn диктовка_удержанием_работает() {
        let mut m = Matcher::default();
        let dict = Binding::new(vec![R_CMD]);
        let acts: Vec<(String, Binding)> = Vec::new();

        assert_eq!(
            m.decide(&[R_CMD], true, &dict, &acts, false, false),
            vec![HotKeyEvent::StartRecording]
        );
        assert_eq!(
            m.decide(&[], false, &dict, &acts, true, false),
            vec![HotKeyEvent::StopRecording]
        );
    }

    #[test]
    fn отпускание_до_готовности_микрофона_всё_равно_останавливает_запись() {
        let mut m = Matcher::default();
        let dict = Binding::new(vec![R_CMD]);
        let acts: Vec<(String, Binding)> = Vec::new();
        assert_eq!(
            m.decide(&[R_CMD], true, &dict, &acts, false, false),
            vec![HotKeyEvent::StartRecording]
        );
        // Флаг рабочего потока ещё не успел стать true.
        assert_eq!(
            m.decide(&[], false, &dict, &acts, false, false),
            vec![HotKeyEvent::StopRecording]
        );
    }

    #[test]
    fn toggle_ignores_autorepeat_and_unrelated_keys() {
        let mut m = Matcher::default();
        let dict = Binding::new(vec![R_CMD]);
        let acts: Vec<(String, Binding)> = Vec::new();
        assert_eq!(
            m.decide(&[R_CMD], true, &dict, &acts, false, true),
            vec![HotKeyEvent::StartRecording]
        );
        assert!(m
            .decide(&[R_CMD], true, &dict, &acts, true, true)
            .is_empty());
        assert!(m
            .decide(&[KEY_C, R_CMD], true, &dict, &acts, true, true)
            .is_empty());
    }

    /// Посторонние клавиши не должны ничего запускать.
    #[test]
    fn чужие_клавиши_игнорируются() {
        let mut m = Matcher::default();
        let dict = Binding::new(vec![R_CMD]);
        let acts = actions(&[("перевод", &[L_CMD, L_OPT, KEY_C])]);

        assert!(m
            .decide(&[L_CMD, KEY_C], true, &dict, &acts, false, false)
            .is_empty());
        assert!(m
            .decide(&[SPACE], true, &dict, &acts, false, false)
            .is_empty());
    }

    /// Три клавиши, нажатые по очереди, должны дойти все.
    #[test]
    fn ловит_три_клавиши() {
        let mut c = Capture::default();
        assert_eq!(c.update(&[54], true), Some(vec![54]));
        assert_eq!(c.update(&[54, 60], true), Some(vec![54, 60]));
        assert_eq!(c.update(&[14, 54, 60], true), Some(vec![14, 54, 60]));
    }

    /// Клавиши отпускаются вразнобой — итог не должен рассыпаться.
    #[test]
    fn отпускание_не_обрезает_набор() {
        let mut c = Capture::default();
        c.update(&[54], true);
        c.update(&[54, 60], true);
        c.update(&[14, 54, 60], true);

        assert_eq!(c.update(&[54, 60], false), None);
        assert_eq!(c.update(&[54], false), None);
        // Финальное подтверждение полного набора.
        assert_eq!(c.update(&[], false), Some(vec![14, 54, 60]));
    }

    /// После полного отпускания новый набор начинается с нуля,
    /// иначе с трёх клавиш нельзя было бы вернуться к двум.
    #[test]
    fn новый_набор_может_быть_короче() {
        let mut c = Capture::default();
        c.update(&[54], true);
        c.update(&[54, 60], true);
        c.update(&[14, 54, 60], true);
        c.update(&[], false);

        assert_eq!(c.update(&[61], true), Some(vec![61]));
        assert_eq!(c.update(&[17, 61], true), Some(vec![17, 61]));
        assert_eq!(c.update(&[], false), Some(vec![17, 61]));
    }

    #[test]
    fn сброс_очищает_набор() {
        let mut c = Capture::default();
        c.update(&[54, 60], true);
        c.reset();
        assert_eq!(c.update(&[], false), None);
    }

    #[test]
    fn действие_не_срабатывает_с_лишним_модификатором() {
        let mut m = Matcher::default();
        let dict = Binding::new(vec![R_CMD]);
        let acts = actions(&[("правка", &[L_OPT, SPACE])]);

        assert!(m
            .decide(&[L_CMD, L_OPT, SPACE], true, &dict, &acts, false, false)
            .is_empty());
    }

    #[test]
    fn keydown_синхронизирует_модификаторы_и_не_добавляет_fn_от_стрелок() {
        let mut held = HeldKeys::default();
        // Пропущен FlagsChanged, но KeyDown несёт флаги L_CMD + L_OPT + бит Fn (как у стрелок).
        let (keys, is_down) = held
            .apply(classify(
                RawKind::KeyDown,
                123, // ←
                flags(&[L_CMD, L_OPT]) | b::modifier_flag_mask(b::K_FN),
            ))
            .unwrap();
        assert!(is_down);
        assert_eq!(keys, vec![L_CMD, L_OPT, 123]);
        assert!(!keys.contains(&b::K_FN));
    }

    #[test]
    fn общий_бит_модификатора_без_стороны_не_теряется() {
        let mut held = HeldKeys::default();
        // Виртуальная/внешняя клавиатура без device-dependent бита стороны: только kCGEventFlagMaskCommand.
        let (keys, _) = held
            .apply(classify(RawKind::FlagsChanged, L_CMD, 0x0010_0000))
            .unwrap();
        assert_eq!(keys, vec![L_CMD]);
    }

    #[test]
    fn carbon_mask_объединяет_стороны_побитовым_или() {
        let both_opt = Binding::new(vec![L_OPT, R_OPT, KEY_C]);
        assert_eq!(both_opt.carbon_mask(), 0x0008_0000);
    }
}
