// Скрывает окно консоли — приложение фоновое.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod actions;
mod app;
mod appicon;
mod audio;
mod autostart;
mod beam;
mod binding;
mod chatgpt;
mod clipboard;
mod config;
mod config_writer;
mod conflicts;
mod denoise;
mod dictionary;
mod engine;
mod focus;
mod fonts;
mod gigaam;
mod gigaam_dev;
mod gigaam_format;
mod gigaam_native;
mod history;
mod hotkey;
mod insert;
mod learning;
mod local_llm;
mod logging;
mod macos;
mod models;
mod net;
mod overlay;
mod pasteboard;
mod permissions;
mod persistence;
mod provider;
mod providers;
mod quality;
mod samples;
mod server;
mod shared_clipboard;
mod stt;
mod text_guard;
mod theme;
mod tinyasr_asr;
mod typography;
mod updater;
mod voice;

use std::sync::Arc;

/// Замер локальных движков на готовом файле.
///
/// Нужен, чтобы отвечать на «что быстрее» числами с этой машины, а не
/// оценками по описаниям моделей. Заодно это самая быстрая проверка, что
/// движок вообще заводится, — без запуска интерфейса и микрофона.
fn run_bench(path: &str, language: Option<&str>) -> eframe::Result<()> {
    let mut cfg = config::Config::load().normalized();
    if let Some(lang) = language {
        cfg.stt.language = lang.to_string();
    }
    let samples = match audio::read_wav(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("не прочитать {path}: {e}");
            std::process::exit(1);
        }
    };
    println!(
        "Файл: {path}, {:.2} с речи, {} сэмплов\n",
        audio::duration_secs(&samples),
        samples.len()
    );

    let mut local = stt::LocalEngines::default();
    let key = cfg.load_api_key();

    for engine in models::Engine::ALL {
        let label = engine.label();
        if engine.is_local() {
            let id = stt::model_id_for(&cfg.stt, engine);
            match models::find(id) {
                Some(spec) if !spec.is_installed() => {
                    println!("{label}: модель {id} не скачана, пропускаю\n");
                    continue;
                }
                None => {
                    println!("{label}: модель {id} неизвестна, пропускаю\n");
                    continue;
                }
                _ => {}
            }
            // Загрузку меряем отдельно: она разовая и в задержку диктовки
            // не входит, если модель прогрета заранее.
            let t = std::time::Instant::now();
            local.preload(engine, id);
            println!(
                "{label}: модель загружена за {:.2} с",
                t.elapsed().as_secs_f32()
            );
        }

        let t = std::time::Instant::now();
        match stt::transcribe(&mut local, &cfg, &key, engine, &samples) {
            Ok(text) => {
                let secs = t.elapsed().as_secs_f32();
                let rt = audio::duration_secs(&samples) / secs.max(0.001);
                println!("{label}: {secs:.2} с ({rt:.1}x реального времени)");
                println!("  → {text}\n");
                let polished = local.polish(&cfg.stt, engine, &text);
                if polished != text {
                    println!("  Итог: {polished}\n");
                }
            }
            Err(e) => println!("{label}: ошибка — {e}\n"),
        }
    }
    Ok(())
}

/// Прогоняет действие над заданным текстом, минуя горячие клавиши и буфер.
///
/// Отвечает на вопрос «дело в клавишах или в самом запросе к модели»: здесь
/// не нужны ни разрешения, ни выделение — только поставщик, модель и ключ.
/// Поднимает OpenAI-совместимый эндпоинт и ждёт.
///
/// Проверочный режим: настройки не меняются, ключ при необходимости выдаётся
/// разовый и печатается — так эндпоинт можно опробовать, не включая его
/// насовсем.
fn run_serve() -> eframe::Result<()> {
    let mut cfg = config::Config::load().normalized();
    if cfg.server.api_key.trim().is_empty() {
        cfg.server.api_key = server::new_key();
        println!(
            "разовый ключ (в настройки не сохранён): {}",
            cfg.server.api_key
        );
    }
    println!("адрес: http://127.0.0.1:{}/v1", cfg.server.port);
    println!("модель: {}", cfg.local_llm.model);
    let shared = engine::Shared::new(cfg);
    server::start(shared);
    println!("работает, Ctrl+C для остановки");
    loop {
        std::thread::sleep(std::time::Duration::from_secs(3600));
    }
}

/// Сколько токенов занимает файл у выбранной локальной модели.
///
/// Нужен, чтобы отвечать «влезет ли файл сведений» числом, а не на глаз:
/// в кириллице символов на токен приходится заметно меньше, чем в латинице.
fn run_count_tokens(path: &str) -> eframe::Result<()> {
    let cfg = config::Config::load().normalized();
    let id = cfg.local_llm.model.clone();
    let Some(spec) = models::find(&id).filter(|s| s.is_installed()) else {
        eprintln!("локальная модель не выбрана или не скачана");
        std::process::exit(1);
    };
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("не прочитать {path}: {e}");
            std::process::exit(1);
        }
    };
    let corrector = match local_llm::Corrector::load(&id, &spec.dir().join(spec.files[0].name)) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("не загрузить модель: {e}");
            std::process::exit(1);
        }
    };
    match corrector.count_tokens(&text) {
        Ok(n) => println!(
            "{path}\n  {} символов, {} байт\n  {n} токенов у {}",
            text.chars().count(),
            text.len(),
            spec.title
        ),
        Err(e) => eprintln!("не посчитать: {e}"),
    }
    Ok(())
}

/// Прогон текста через локальную языковую модель.
///
/// Пользуется тем же модулем, что и диктовка, — поэтому проверяет ровно то,
/// что работает в релизе, а не отдельную копию кода.
fn run_local_test(text: &str) -> eframe::Result<()> {
    let cfg = config::Config::load().normalized();
    let id = cfg.local_llm.model.clone();
    if id.is_empty() {
        eprintln!("локальная модель не выбрана в настройках");
        std::process::exit(1);
    }
    let Some(spec) = models::find(&id) else {
        eprintln!("неизвестная модель: {id}");
        std::process::exit(1);
    };
    println!("Модель: {} ({})", spec.title, id);
    if !spec.is_installed() {
        eprintln!("модель не скачана: {}", spec.dir().display());
        std::process::exit(1);
    }

    // Промпт берём у действия после диктовки — как в настоящем конвейере.
    let prompt = cfg
        .actions
        .iter()
        .find(|a| a.enabled && a.after_dictation)
        .map(|a| a.prompt.clone())
        .unwrap_or_else(|| local_llm::CORRECT_PROMPT.to_string());

    let mut llm = local_llm::LocalLlm::default();
    let loaded = std::time::Instant::now();
    if let Err(e) = llm.ensure(&id) {
        eprintln!("не загрузить: {e}");
        std::process::exit(1);
    }
    println!("Загрузка: {:.2} с", loaded.elapsed().as_secs_f32());

    let started = std::time::Instant::now();
    match llm.run(&id, &prompt, None, text, local_llm::Guard::Correction) {
        Ok(out) => {
            println!("\nБыло:  {text}");
            println!("Стало: {out}");
            println!(
                "\nВремя обработки: {:.2} с",
                started.elapsed().as_secs_f32()
            );
            if out == text {
                println!("Модель ничего не изменила.");
            }
        }
        Err(e) => {
            println!("\nБыло:  {text}");
            println!("Отказ: {e}");
            println!("В диктовке это означает вставку исходного текста без изменений.");
        }
    }
    println!("Загружена в памяти: {}", llm.is_loaded());
    llm.unload();
    println!("После выгрузки: {}", llm.is_loaded());
    Ok(())
}

fn run_action_test(name: &str, text: &str, local: bool) -> eframe::Result<()> {
    let cfg = config::Config::load().normalized();
    let Some(action) = cfg
        .actions
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case(name) || a.id == name)
    else {
        eprintln!("не найдено действие «{name}». Есть такие:");
        for a in &cfg.actions {
            eprintln!("  — {}", a.name);
        }
        std::process::exit(1);
    };

    println!(
        "Действие: {}\nПоставщик: {} ({})\nМодель: {}\n",
        action.name,
        action.endpoint.provider.label(),
        action.endpoint.base_url(),
        action.endpoint.model
    );

    let started = std::time::Instant::now();
    let key = action.endpoint.api_key(&cfg);
    let context = match action.load_context() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("файл сведений: {e}");
            std::process::exit(1);
        }
    };
    if let Some(c) = &context {
        println!("Файл сведений: {} символов", c.chars().count());
    }
    if local {
        let id = cfg.local_llm.model.clone();
        let mut llm = local_llm::LocalLlm::default();
        let guard = action.guard();
        match llm.run(&id, &action.prompt, context.as_deref(), text, guard) {
            Ok(out) => println!(
                "Локально за {:.2} с:\n{out}",
                started.elapsed().as_secs_f32()
            ),
            Err(e) => {
                eprintln!("Локальная модель: {e}");
                std::process::exit(1);
            }
        }
        return Ok(());
    }
    match providers::run_prompt(
        &action.endpoint,
        &key,
        &action.prompt,
        context.as_deref(),
        text,
    ) {
        Ok(result) => println!(
            "Готово за {:.2} с:\n{result}",
            started.elapsed().as_secs_f32()
        ),
        Err(e) => {
            eprintln!("Ошибка: {e}");
            std::process::exit(1);
        }
    }
    Ok(())
}

/// Печатает всё, что видит перехватчик, разбирая события тем же кодом, что и
/// приложение. Нужен, чтобы отделить «событие не пришло» от «пришло, но мы
/// его выбросили при разборе».
fn run_watch_keys() -> eframe::Result<()> {
    // Полный путь приложения: перехватчик → канал → рабочий поток → общее
    // состояние → опрос из окна. Прямое чтение канала проверяло только
    // половину, а сочетание могло теряться и дальше.
    let cfg = config::Config::load().normalized();
    let shared = engine::Shared::new(cfg);
    let _tx = engine::spawn(shared.clone());
    // Флаг готовности перехватчика выставляется внутри spawn через 400 мс —
    // ждём дольше, иначе читаем его раньше времени.
    std::thread::sleep(std::time::Duration::from_millis(900));

    if !shared
        .tap_running
        .load(std::sync::atomic::Ordering::Relaxed)
    {
        eprintln!("перехватчик не поднялся — нет «Универсального доступа»");
        std::process::exit(1);
    }
    shared.hotkey_state.set_capturing(true);

    println!("Слушаю 20 секунд. Нажимайте сочетания — покажу всё, что дойдёт.\n");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    let mut seen_last = String::new();
    let mut regular_keys = 0usize;
    let mut max_len = 0usize;

    while std::time::Instant::now() < deadline {
        // Сырые события: печатаем только новые, иначе список повторяется.
        if let Some(line) = shared.hotkey_state.recent_events().into_iter().next() {
            if line != seen_last {
                if line.starts_with("нажатие") {
                    regular_keys += 1;
                }
                println!("  {line}");
                seen_last = line;
            }
        }
        // Ровно то же, что делает окно настроек.
        if let Some(keys) = shared.take_captured() {
            let names: Vec<String> = keys.iter().map(|k| binding::key_label(*k)).collect();
            max_len = max_len.max(keys.len());
            println!("НАБОР ИЗ {} КЛАВИШ: {}", keys.len(), names.join(" + "));
        }
        std::thread::sleep(std::time::Duration::from_millis(16));
    }

    println!("\n--- итог ---");
    println!("Самый длинный набор: {max_len} клавиш");
    if regular_keys == 0 {
        println!("Обычных клавиш (букв, цифр, пробела) не нажималось ни разу —");
        println!("до перехватчика дошли только модификаторы.");
    } else {
        println!("Обычных клавиш получено: {regular_keys}. Перехватчик их видит.");
    }
    Ok(())
}

/// Показывает, что приложение видит об источнике копирования и удаётся ли
/// достать значок программы.
///
/// Проверка без окна: значок вытаскивается рисованием NSImage в свой растр,
/// и убедиться, что оттуда приходят пиксели, а не прозрачная пустота, лучше
/// числами, чем разглядыванием списка.
fn run_icons() -> eframe::Result<()> {
    let front = macos::frontmost_app();
    println!("Впереди сейчас:");
    println!("  имя:          {:?}", front.name);
    println!("  идентификатор: {:?}", front.id);
    println!("  путь:         {:?}\n", front.path);

    let mut paths: Vec<String> = front.path.into_iter().collect();
    for candidate in [
        "/Applications/Safari.app",
        "/System/Applications/Notes.app",
        "/System/Applications/Utilities/Terminal.app",
        "/System/Applications/Mail.app",
    ] {
        if std::path::Path::new(candidate).exists() {
            paths.push(candidate.to_string());
        }
    }

    const SIDE: usize = 64;
    for path in paths {
        match macos::app_icon_rgba(&path, SIDE) {
            Some(rgba) => {
                let expected = SIDE * SIDE * 4;
                let opaque = rgba.chunks_exact(4).filter(|p| p[3] > 8).count();
                let bright: u64 = rgba
                    .chunks_exact(4)
                    .map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]))
                    .sum();
                let share = opaque as f32 / (SIDE * SIDE) as f32 * 100.0;
                println!("{path}");
                println!(
                    "  байт {} из {expected}, непрозрачных точек {share:.0}%, средняя яркость {}",
                    rgba.len(),
                    bright / (SIDE * SIDE * 3) as u64
                );
                if rgba.len() != expected {
                    println!("  ВНИМАНИЕ: размер не совпал");
                }
                if opaque == 0 {
                    println!("  ВНИМАНИЕ: значок пуст — рисование не сработало");
                }
            }
            None => println!("{path}\n  значок не получен"),
        }
    }
    Ok(())
}

fn main() -> eframe::Result<()> {
    logging::init();

    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 4 && args[1] == "--denoise" {
        let result = (|| -> anyhow::Result<()> {
            let samples = audio::read_wav(&args[2])?;
            let started = std::time::Instant::now();
            let mut cleaner = denoise::Denoiser::load()?;
            println!(
                "Загрузка и прогрев: {:.1} мс",
                started.elapsed().as_secs_f64() * 1000.0
            );
            let started = std::time::Instant::now();
            let clean = denoise::soften(&samples, cleaner.enhance(&samples)?);
            let elapsed = started.elapsed().as_secs_f64();
            std::fs::write(&args[3], audio::to_wav(&clean)?)?;
            println!(
                "{:.2} с звука: {:.1} мс ({:.1}x реального времени)",
                audio::duration_secs(&samples),
                elapsed * 1000.0,
                audio::duration_secs(&samples) as f64 / elapsed.max(1e-9)
            );
            Ok(())
        })();
        if let Err(e) = result {
            eprintln!("{e:#}");
            std::process::exit(1);
        }
        return Ok(());
    }
    if args.len() >= 2 && args[1] == "--quality" {
        let dir = args
            .get(2)
            .map_or_else(samples::dir, std::path::PathBuf::from);
        if let Err(e) = quality::run(&config::Config::load(), &dir) {
            eprintln!("{e:#}");
            std::process::exit(1);
        }
        return Ok(());
    }
    if args.len() >= 3 && args[1] == "--bench" {
        return run_bench(&args[2], args.get(3).map(|s| s.as_str()));
    }
    if args.len() >= 2 && args[1] == "--watch-keys" {
        return run_watch_keys();
    }
    if args.len() >= 2 && args[1] == "--icons" {
        return run_icons();
    }
    if args.len() >= 2 && args[1] == "--serve" {
        return run_serve();
    }
    if args.len() >= 3 && args[1] == "--count-tokens" {
        return run_count_tokens(&args[2]);
    }
    if args.len() >= 3 && args[1] == "--test-local" {
        return run_local_test(&args[2..].join(" "));
    }
    if args.len() >= 4 && args[1] == "--test-action" {
        // --local прогоняет действие через локальную модель, минуя облако:
        // так проверяется именно откат, а не поставщик.
        let local = args[2..].iter().any(|a| a == "--local");
        let pos: Vec<&str> = args[2..]
            .iter()
            .filter(|a| a.as_str() != "--local")
            .map(String::as_str)
            .collect();
        if pos.len() >= 2 {
            return run_action_test(pos[0], pos[1], local);
        }
    }

    let cfg = config::Config::load().normalized();
    // Набор действий по умолчанию создаётся в памяти — сохраняем сразу, иначе
    // файл настроек расходится с тем, что видит пользователь.
    if !config::config_path().exists() {
        let _ = cfg.save();
    }
    let show_in_dock = cfg.general.show_in_dock;
    // Без «Мониторинга ввода» macOS отдаёт перехватчику только модификаторы,
    // а нажатия обычных клавиш молча отсекает. Спрашиваем сразу: иначе
    // сочетания с буквами не работают, и понять почему невозможно.
    if permissions::input_monitoring() == permissions::Status::NotAsked {
        permissions::prompt_input_monitoring();
    }

    let shared = engine::Shared::new(cfg);

    // Слушатель клавиши и обработчик поднимаются до окна: диктовка должна
    // работать, даже если окно ни разу не открывали.
    let _hotkey_tx = engine::spawn(shared.clone());

    // Свой OpenAI-совместимый эндпоинт, если включён. Порт читается один
    // раз: менять его на лету — значит уметь ронять чужие соединения из
    // окна настроек.
    server::spawn(shared.clone());

    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("LLM-dict")
            .with_inner_size([600.0, 680.0])
            .with_min_inner_size([480.0, 440.0])
            // Прозрачность нужна списку из буфера: он живёт в этом же окне.
            // Режим смешивания поверхности выбирается при её создании, потом
            // включить его уже нельзя. Обычное окно от этого не меняется —
            // оно заливается непрозрачным цветом (см. `App::clear_color`).
            .with_transparent(true),
        ..Default::default()
    };

    eframe::run_native(
        "LLM-dict",
        options,
        Box::new(move |cc| {
            fonts::install(&cc.egui_ctx);
            theme::install(&cc.egui_ctx);
            macos::set_dock_visible(show_in_dock);
            // Рабочие потоки должны уметь разбудить интерфейс: пока окно
            // скрыто, eframe сам кадры не выполняет, а плашку рисовать надо.
            let ctx = cc.egui_ctx.clone();
            shared.set_wake(Box::new(move || ctx.request_repaint()));
            Ok(Box::new(app::App::new(Arc::clone(&shared))))
        }),
    )
}
