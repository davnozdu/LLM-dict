//! Вставка текста туда, где стоит курсор.
//!
//! Работает так же, как это делают все диктовки под macOS: текст кладётся в буфер
//! обмена, отправляется синтетическое ⌘V, затем прежнее содержимое буфера
//! возвращается на место. Требует разрешения «Универсальный доступ».

use crate::pasteboard::Snapshot;
use anyhow::Result;
use core_graphics::event::{CGEvent, CGEventFlags, CGEventTapLocation, EventField};
use core_graphics::event_source::{CGEventSource, CGEventSourceStateID};
use std::collections::VecDeque;
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

const KEYCODE_V: u16 = 9;
const KEYCODE_C: u16 = 8;
/// Метка наших синтетических ⌘C / ⌘V, чтобы собственный CGEventTap их не
/// перехватывал и не путал с нажатиями пользователя.
pub const SYNTHETIC_EVENT_TAG: i64 = 0x4C4C_4D44_4943_5401;

static PASTEBOARD: Mutex<()> = Mutex::new(());
static OUR_CHANGES: LazyLock<Mutex<VecDeque<i64>>> = LazyLock::new(|| Mutex::new(VecDeque::new()));
const MAX_TRACKED_CHANGES: usize = 16;

fn record_our_change(change: i64) {
    if change < 0 {
        return;
    }
    let mut ring = OUR_CHANGES.lock().unwrap();
    if ring.contains(&change) {
        return;
    }
    if ring.len() >= MAX_TRACKED_CHANGES {
        ring.pop_front();
    }
    ring.push_back(change);
}

pub fn is_our_change(change: i64) -> bool {
    if change < 0 {
        return false;
    }
    OUR_CHANGES.lock().unwrap().contains(&change)
}

fn owns_change(owned: i64, current: i64) -> bool {
    owned >= 0 && owned == current
}

fn write_unlocked(text: &str) -> Result<i64> {
    arboard::Clipboard::new()?.set_text(text.to_string())?;
    let change = pasteboard_change_count();
    record_our_change(change);
    Ok(change)
}

fn restore_unlocked(previous: &Snapshot, expected: i64) -> Result<()> {
    if owns_change(expected, pasteboard_change_count()) {
        if let Some(change) = previous.restore(expected)? {
            record_our_change(change);
        }
    }
    Ok(())
}

/// Что лежало в буфере до вставки — чтобы показать в истории и вернуть обратно.
pub fn read_clipboard() -> Option<String> {
    arboard::Clipboard::new().ok()?.get_text().ok()
}

/// Программа пометила содержимое буфера как пароль или временное: договорённость
/// менеджеров паролей, nspasteboard.org.
pub fn clipboard_is_secret() -> bool {
    use objc2::{class, msg_send};
    objc2::rc::autoreleasepool(|_| unsafe {
        is_secret(msg_send![class!(NSPasteboard), generalPasteboard])
    })
}

/// `pb` — указатель на `NSPasteboard` или ноль.
unsafe fn is_secret(pb: *mut objc2::runtime::AnyObject) -> bool {
    use objc2::msg_send;
    use objc2::runtime::AnyObject;
    use objc2_foundation::NSString;
    const MARKS: [&str; 3] = [
        "org.nspasteboard.ConcealedType",
        "org.nspasteboard.TransientType",
        "com.agilebits.onepassword",
    ];
    if pb.is_null() {
        return false;
    }
    let types: *mut AnyObject = msg_send![pb, types];
    if types.is_null() {
        return false;
    }
    MARKS.iter().any(|mark| {
        let mark = NSString::from_str(mark);
        let found: bool = msg_send![types, containsObject: &*mark];
        found
    })
}

pub fn write_clipboard(text: &str) -> Result<()> {
    let _lock = PASTEBOARD.lock().unwrap();
    write_unlocked(text)?;
    Ok(())
}

/// Счётчик изменений пастборда. По нему видно, что копирование сработало,
/// — сравнивать тексты ненадёжно: пользователь мог скопировать то же самое.
pub fn pasteboard_change_count() -> i64 {
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};
    objc2::rc::autoreleasepool(|_| unsafe {
        let pb: *mut AnyObject = msg_send![class!(NSPasteboard), generalPasteboard];
        if pb.is_null() {
            return -1;
        }
        msg_send![pb, changeCount]
    })
}

fn press_cmd(keycode: u16) -> Result<()> {
    let source = CGEventSource::new(CGEventSourceStateID::CombinedSessionState)
        .map_err(|_| anyhow::anyhow!("не создать CGEventSource"))?;

    let down = CGEvent::new_keyboard_event(source.clone(), keycode, true)
        .map_err(|_| anyhow::anyhow!("не создать событие нажатия"))?;
    down.set_flags(CGEventFlags::CGEventFlagCommand);
    down.set_integer_value_field(EventField::EVENT_SOURCE_USER_DATA, SYNTHETIC_EVENT_TAG);
    down.post(CGEventTapLocation::HID);

    std::thread::sleep(Duration::from_millis(12));

    let up = CGEvent::new_keyboard_event(source, keycode, false)
        .map_err(|_| anyhow::anyhow!("не создать событие отпускания"))?;
    up.set_flags(CGEventFlags::CGEventFlagCommand);
    up.set_integer_value_field(EventField::EVENT_SOURCE_USER_DATA, SYNTHETIC_EVENT_TAG);
    up.post(CGEventTapLocation::HID);
    Ok(())
}

/// Забирает выделенный в активной программе текст через ⌘C.
///
/// Своего API для «дай выделенное» в macOS нет, поэтому нажатие копирования
/// приходится изображать. Прежнее содержимое буфера возвращается вызывающим:
/// он сам решает, что положить туда в итоге.
pub fn copy_selection() -> Result<(String, Option<String>)> {
    let _lock = PASTEBOARD.lock().unwrap();
    let snapshot = Snapshot::capture()?;
    let previous = read_clipboard();

    // Две попытки: первая может уйти в момент, когда программа-получатель ещё
    // разбирается с отпущенными модификаторами и копирование пропускает.
    for attempt in 0..2 {
        let before = pasteboard_change_count();
        press_cmd(KEYCODE_C)?;

        // Пастборд обновляется асинхронно: ждём, пока счётчик сдвинется.
        let deadline = std::time::Instant::now() + Duration::from_millis(700);
        while std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
            if pasteboard_change_count() != before {
                let copied = pasteboard_change_count();
                record_our_change(copied);
                let text = read_clipboard().unwrap_or_default();
                // Cmd+C — временная операция. Возвращаем буфер до запроса к
                // модели, поэтому любой последующий отказ уже не теряет его.
                restore_unlocked(&snapshot, copied)?;
                if text.trim().is_empty() {
                    anyhow::bail!("выделенный текст пустой");
                }
                return Ok((text, previous));
            }
        }
        log::warn!(
            "копирование выделенного не сработало, попытка {}",
            attempt + 1
        );
    }
    anyhow::bail!(
        "не удалось получить выделенный текст. Проверьте, что текст выделен, \
         а приложению выдан «Универсальный доступ»"
    )
}

fn press_cmd_v() -> Result<()> {
    // Явно ставим только Command: иначе к вставке прилипнут модификаторы,
    // которые пользователь ещё держит.
    press_cmd(KEYCODE_V)
}

/// Вставляет текст под курсором. Возвращает прежнее содержимое буфера и удалось
/// ли вставить: если впереди уже не `target`, текст остаётся в буфере.
pub fn insert(
    text: &str,
    restore_clipboard: bool,
    target: Option<&crate::focus::Target>,
) -> Result<(Option<String>, bool)> {
    let _lock = PASTEBOARD.lock().unwrap();
    let snapshot = restore_clipboard.then(Snapshot::capture).transpose()?;
    let previous = read_clipboard();
    let pasted = paste_unlocked(text, snapshot, target)?;
    Ok((previous, pasted))
}

/// При смене приложения результат остаётся в буфере; чужое окно не меняем.
pub fn insert_into(text: &str, restore: bool, target: &crate::focus::Target) -> Result<bool> {
    let _lock = PASTEBOARD.lock().unwrap();
    let previous = restore.then(Snapshot::capture).transpose()?;
    paste_unlocked(text, previous, Some(target))
}

/// То же, но возвращает в буфер заданное значение, а не то, что там было
/// перед вставкой.
///
/// Нужно для замены выделенного: к этому моменту в буфере лежит само
/// выделение, скопированное нами же, а вернуть надо то, что было у
/// пользователя до всей операции.
fn paste_unlocked(
    text: &str,
    restore: Option<Snapshot>,
    target: Option<&crate::focus::Target>,
) -> Result<bool> {
    let change = write_unlocked(text)?;

    // Пастборд обновляется асинхронно, без паузы приложение-получатель
    // успевает вставить старое содержимое.
    std::thread::sleep(Duration::from_millis(60));
    if !owns_change(change, pasteboard_change_count()) {
        anyhow::bail!("буфер изменился до вставки; текст не вставлен");
    }
    if target.is_some_and(|target| !target.is_current()) {
        return Ok(false);
    }
    if let Err(e) = press_cmd_v() {
        if let Some(previous) = &restore {
            let _ = restore_unlocked(previous, change);
        }
        return Err(e);
    }

    if let Some(prev) = restore {
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(400));
            let _lock = PASTEBOARD.lock().unwrap();
            let _ = restore_unlocked(&prev, change);
        });
    }
    Ok(true)
}

pub fn play_sound(name: &str) {
    let path = format!("/System/Library/Sounds/{name}.aiff");
    if let Ok(mut child) = std::process::Command::new("/usr/bin/afplay")
        .arg(path)
        .spawn()
    {
        std::thread::spawn(move || {
            let _ = child.wait();
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{clipboard_is_secret, is_secret, owns_change};

    /// На отдельном буфере, чтобы не трогать тот, которым пользуются.
    #[test]
    fn passwords_are_recognised() {
        use objc2::runtime::AnyObject;
        use objc2::{class, msg_send};
        use objc2_foundation::NSString;
        objc2::rc::autoreleasepool(|_| unsafe {
            let pb: *mut AnyObject = msg_send![class!(NSPasteboard), pasteboardWithUniqueName];
            let put = |kind: &str| {
                let _: isize = msg_send![pb, clearContents];
                let text = NSString::from_str("текст");
                for kind in ["public.utf8-plain-text", kind] {
                    let kind = NSString::from_str(kind);
                    let _: bool = msg_send![pb, setString: &*text, forType: &*kind];
                }
            };
            put("com.example.other");
            assert!(!is_secret(pb));
            put("org.nspasteboard.ConcealedType");
            assert!(is_secret(pb));
            let _: () = msg_send![pb, releaseGlobally];
            assert!(!is_secret(std::ptr::null_mut()));
        });
        clipboard_is_secret();
    }

    #[test]
    fn restore_only_our_unchanged_pasteboard() {
        assert!(owns_change(10, 10));
        assert!(!owns_change(10, 11)); // В том числе повторное копирование того же текста.
        assert!(!owns_change(-1, -1));
    }
}
