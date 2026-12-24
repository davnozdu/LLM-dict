//! Распознавание речи: облако и локальные движки за общим интерфейсом.
//!
//! Локальная модель весит больше полугигабайта и держится в памяти между
//! диктовками: загрузка занимает секунды, и делать её на каждую фразу
//! бессмысленно. По простою она выгружается — см. `unload`.

use crate::config::{Config, SttConfig};
use crate::models::{self, Engine};
use anyhow::{bail, Context, Result};

/// Загруженная модель. Какая именно — помнит `LocalEngines::loaded`.
enum Loaded {
    Parakeet(Box<parakeet_rs::ParakeetTDT>),
    GigaAm(Box<crate::gigaam::GigaAm>),
    TinyAsr(Box<crate::tinyasr_asr::TinyAsr>),
}

/// Надо ли грузить модель заново.
///
/// Вынесено отдельной функцией, потому что проверить это на самих моделях
/// нельзя: каждая весит сотни мегабайт и требует скачивания.
pub fn needs_reload(current: Option<(Engine, &str)>, engine: Engine, model_id: &str) -> bool {
    !matches!(current, Some((e, id)) if e == engine && id == model_id)
}

#[derive(Default)]
pub struct LocalEngines {
    /// Движок, идентификатор модели и она сама. Идентификатор хранится
    /// рядом, чтобы понимать, не сменился ли выбор в настройках.
    loaded: Option<(Engine, String, Loaded)>,
    /// Когда моделью пользовались в последний раз — по этому отсчитывается
    /// простой перед выгрузкой.
    last_used: Option<std::time::Instant>,
    /// Модель отпечатка голоса.
    speaker: Option<crate::voice::Speaker>,
}

impl LocalEngines {
    fn ensure(&mut self, engine: Engine, model_id: &str) -> Result<()> {
        if !needs_reload(self.current(), engine, model_id) {
            return Ok(());
        }
        let spec =
            models::find(model_id).with_context(|| format!("неизвестная модель: {model_id}"))?;
        if !spec.is_installed() {
            bail!(
                "модель «{}» не скачана — откройте настройки и нажмите «Скачать»",
                spec.title
            );
        }

        // Старую выгружаем до загрузки новой, иначе на пике в памяти окажутся обе.
        self.loaded = None;
        let started = std::time::Instant::now();

        let model = match engine {
            Engine::Parakeet => {
                let model = parakeet_rs::ParakeetTDT::from_pretrained(spec.dir(), None)
                    .map_err(|e| anyhow::anyhow!("не загрузить модель Parakeet: {e}"))?;
                Loaded::Parakeet(Box::new(model))
            }
            Engine::GigaAm => Loaded::GigaAm(Box::new(
                crate::gigaam::GigaAm::load(&spec.dir())
                    .with_context(|| format!("не загрузить модель {model_id}"))?,
            )),
            Engine::TinyAsr => Loaded::TinyAsr(Box::new(
                crate::tinyasr_asr::TinyAsr::load(&spec.dir())
                    .with_context(|| format!("не загрузить модель {model_id}"))?,
            )),
            Engine::Cloud => bail!("облако не требует загрузки модели"),
            Engine::Llm => bail!("языковая модель загружается не здесь"),
        };
        self.loaded = Some((engine, model_id.to_string(), model));

        log::info!(
            "модель {model_id} загружена за {:.1} с",
            started.elapsed().as_secs_f32()
        );
        Ok(())
    }

    /// Язык не принимается: локальные движки его не выбирают, а облако
    /// получает настройку отдельно, в `providers::transcribe`.
    ///
    /// Исключение — tinyasr: у него язык это параметр декодирования, а не
    /// свойство модели, и перебор трёх языков стоит втрое дороже.
    ///
    /// `terms` — слова личного словаря, их принимает только GigaAM.
    fn run(&mut self, samples: &[f32], language: &str, terms: &[String]) -> Result<String> {
        match self.loaded.as_mut() {
            Some((_, _, Loaded::Parakeet(model))) => {
                use parakeet_rs::Transcriber;
                let result = model
                    .transcribe_samples(samples.to_vec(), crate::audio::TARGET_RATE, 1, None)
                    .map_err(|e| anyhow::anyhow!("Parakeet: распознавание не удалось: {e}"))?;
                Ok(result.text.trim().to_string())
            }
            Some((_, _, Loaded::GigaAm(model))) => model.transcribe(samples, terms),
            Some((_, _, Loaded::TinyAsr(model))) => model.transcribe(samples, language),
            None => bail!("локальная модель не загружена"),
        }
    }

    /// Всё, что делается с распознанным текстом на этой машине: правка
    /// и личный словарь. Словарь последний — его слово решающее.
    pub fn polish(&mut self, cfg: &SttConfig, engine: Engine, text: &str) -> String {
        let text = self.format_dictation(cfg, engine, text);
        crate::dictionary::Dictionary::parse(&cfg.dictionary).apply(&text)
    }

    /// Убирает из записи чужую речь. Любая ошибка — запись остаётся как есть:
    /// фильтр не вправе лишить пользователя диктовки.
    pub fn filter_voice(
        &mut self,
        samples: &[f32],
        profile: &[f32],
        threshold: f32,
    ) -> crate::voice::Verdict {
        let result = (|| {
            if self.speaker.is_none() {
                self.speaker = Some(crate::voice::Speaker::load()?);
            }
            let speaker = self.speaker.as_mut().expect("модель загружена выше");
            speaker.filter(samples, profile, threshold)
        })();
        self.last_used = Some(std::time::Instant::now());
        result.unwrap_or_else(|e| {
            log::warn!("фильтр голоса: {e:#}");
            crate::voice::Verdict::Keep(samples.to_vec())
        })
    }

    pub fn format_dictation(&mut self, cfg: &SttConfig, engine: Engine, text: &str) -> String {
        if let Some((Engine::GigaAm, _, Loaded::GigaAm(model))) = self.loaded.as_mut() {
            if engine == Engine::GigaAm && cfg.gigaam_formatting {
                return model.format(text, cfg.edit_margin);
            }
            model.drop_formatter();
        }
        text.to_owned()
    }

    /// Убирает из памяти модель, которую настройки больше не выбирают.
    ///
    /// Иначе прежняя модель жила бы до таймаута простоя или до следующей
    /// диктовки: сменив движок, пользователь продолжал бы платить за старый
    /// сотнями мегабайт. Порог простоя тут ни при чём — эта модель не нужна
    /// уже сейчас, сколько бы ей ни оставалось.
    ///
    /// Возвращает, пришлось ли что-то выгрузить.
    pub fn drop_if_stale(&mut self, cfg: &SttConfig) -> bool {
        if !self.current().is_some_and(|loaded| !is_wanted(cfg, loaded)) {
            return false;
        }
        self.unload();
        true
    }

    /// Выгружает модель из памяти. Файл на диске остаётся: «установлена» и
    /// «загружена» — разные вещи.
    pub fn unload(&mut self) {
        if self.loaded.take().is_some() {
            log::info!("модель распознавания выгружена из памяти");
        }
        self.speaker = None;
        self.last_used = None;
    }

    /// Что сейчас в памяти: движок и модель. Пусто — не загружено ничего.
    pub fn current(&self) -> Option<(Engine, &str)> {
        self.loaded.as_ref().map(|(e, id, _)| (*e, id.as_str()))
    }

    /// Сколько секунд моделью не пользовались.
    pub fn idle_secs(&self) -> Option<u64> {
        self.last_used.map(|t| t.elapsed().as_secs())
    }

    /// Прогревает модель заранее, чтобы первая диктовка не ждала загрузку.
    pub fn preload(&mut self, engine: Engine, model_id: &str) {
        if engine.is_local() {
            match self.ensure(engine, model_id) {
                // Иначе прогретая при запуске модель попала бы под выгрузку
                // сразу же: обращений к ней ещё не было.
                Ok(()) => self.last_used = Some(std::time::Instant::now()),
                Err(e) => log::warn!("предзагрузка {model_id}: {e}"),
            }
        }
    }
}

/// Что выбрано в настройках: движок и его модель.
///
/// У облака модели нет, и это не пробел в данных: по пустому имени видно,
/// что держать в памяти нечего.
pub fn selected(cfg: &SttConfig) -> (Engine, &str) {
    (cfg.engine, model_id_for(cfg, cfg.engine))
}

/// Нужна ли загруженная модель при нынешних настройках.
///
/// Основным движком дело не ограничивается: модель запасного держат в
/// памяти именно на случай отказа основного — выбранной в настройках она
/// не значится никогда, и по одному `selected` выглядела бы лишней.
pub fn is_wanted(cfg: &SttConfig, loaded: (Engine, &str)) -> bool {
    let fallback = cfg.fallback.map(|e| (e, model_id_for(cfg, e)));
    loaded == selected(cfg) || Some(loaded) == fallback
}

/// Какая модель выбрана для движка в настройках.
pub fn model_id_for(cfg: &SttConfig, engine: Engine) -> &str {
    match engine {
        Engine::Parakeet => &cfg.parakeet_model,
        Engine::GigaAm => &cfg.gigaam_model,
        Engine::TinyAsr => &cfg.tinyasr_model,
        Engine::Cloud | Engine::Llm => "",
    }
}

/// Распознаёт запись выбранным движком.
pub fn transcribe(
    local: &mut LocalEngines,
    cfg: &Config,
    api_key: &str,
    engine: Engine,
    samples: &[f32],
) -> Result<String> {
    match engine {
        Engine::Cloud => {
            let wav = crate::audio::to_wav(samples)?;
            crate::providers::transcribe(&cfg.stt, api_key, wav)
        }
        Engine::Parakeet | Engine::GigaAm | Engine::TinyAsr => {
            let model_id = model_id_for(&cfg.stt, engine).to_string();
            local.ensure(engine, &model_id)?;
            let terms = crate::dictionary::Dictionary::parse(&cfg.stt.dictionary).terms;
            let out = local.run(samples, &cfg.stt.language, &terms);
            // Отметка ставится и при отказе: модель всё равно в памяти, и
            // отсчёт простоя должен идти от последнего обращения.
            local.last_used = Some(std::time::Instant::now());
            out
        }
        Engine::Llm => bail!("языковая модель не распознаёт речь"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quality::{normalize, wer};

    /// Модель весит сотни мегабайт, и оставить в памяти прежнюю при смене
    /// выбора значило бы держать две сразу — или, что хуже, распознавать
    /// старой, пока пользователь думает, что переключился.
    #[test]
    fn другая_модель_того_же_движка_требует_перезагрузки() {
        assert!(needs_reload(
            Some((Engine::GigaAm, "gigaam-v3-e2e-ctc-int8")),
            Engine::GigaAm,
            "gigaam-v3-e2e-rnnt-int8",
        ));
    }

    #[test]
    fn смена_движка_требует_перезагрузки() {
        assert!(needs_reload(
            Some((Engine::Parakeet, "parakeet-tdt-0.6b-v3-int8")),
            Engine::GigaAm,
            "gigaam-v3-e2e-ctc-int8",
        ));
    }

    #[test]
    fn та_же_модель_повторно_не_грузится() {
        assert!(!needs_reload(
            Some((Engine::GigaAm, "gigaam-v3-e2e-ctc-int8")),
            Engine::GigaAm,
            "gigaam-v3-e2e-ctc-int8",
        ));
    }

    #[test]
    fn настройки_называют_модель_выбранного_движка() {
        let mut cfg = SttConfig {
            gigaam_model: "gigaam-v3-e2e-ctc-int8".into(),
            parakeet_model: "parakeet-tdt-0.6b-v3-int8".into(),
            engine: Engine::GigaAm,
            ..SttConfig::default()
        };
        assert_eq!(selected(&cfg), (Engine::GigaAm, "gigaam-v3-e2e-ctc-int8"));

        cfg.engine = Engine::Parakeet;
        assert_eq!(
            selected(&cfg),
            (Engine::Parakeet, "parakeet-tdt-0.6b-v3-int8")
        );
    }

    /// У облака модели в памяти нет, и «выбрана» для него — пустая строка:
    /// после перехода на облако локальная модель оказывается лишней.
    #[test]
    fn у_облака_локальной_модели_нет() {
        let cfg = SttConfig {
            engine: Engine::Cloud,
            ..SttConfig::default()
        };
        assert_eq!(selected(&cfg), (Engine::Cloud, ""));
        assert!(needs_reload(
            Some((Engine::GigaAm, "gigaam-v3-e2e-ctc-int8")),
            Engine::Cloud,
            "",
        ));
    }

    /// Сколько памяти занимает процесс, в килобайтах.
    fn память_процесса() -> u64 {
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &std::process::id().to_string()])
            .output()
            .expect("ps не запустился");
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse()
            .expect("ps вернул не число")
    }

    /// Смена модели в настройках должна освобождать память, а не копить
    /// модели: их тут сотни мегабайт каждая.
    ///
    /// Запуск: cargo test смена_модели_освобождает -- --ignored --nocapture
    #[test]
    #[ignore = "нужны скачанные модели обоих движков"]
    fn смена_модели_освобождает_память() {
        let mut local = LocalEngines::default();

        local.preload(Engine::GigaAm, "gigaam-v3-e2e-ctc-int8");
        assert_eq!(
            local.current(),
            Some((Engine::GigaAm, "gigaam-v3-e2e-ctc-int8")),
            "GigaAM не загрузился"
        );
        let с_гигаамом = память_процесса();

        local.unload();
        assert_eq!(local.current(), None, "выгрузка не очистила память движка");
        let после_выгрузки = память_процесса();

        let cfg = SttConfig {
            engine: Engine::Parakeet,
            ..SttConfig::default()
        };
        assert!(
            !local.drop_if_stale(&cfg),
            "выгружать нечего: память уже пуста"
        );
        local.preload(Engine::Parakeet, "parakeet-tdt-0.6b-v3-int8");
        assert_eq!(
            local.current(),
            Some((Engine::Parakeet, "parakeet-tdt-0.6b-v3-int8")),
            "Parakeet не загрузился"
        );
        let с_паракитом = память_процесса();

        // Настройки просят Parakeet, в памяти он и есть — трогать нечего.
        assert!(!local.drop_if_stale(&cfg), "выгрузил нужную модель");
        assert_eq!(local.current().map(|(e, _)| e), Some(Engine::Parakeet));

        // А теперь в настройках снова GigaAM: Parakeet стал лишним.
        let cfg = SttConfig {
            engine: Engine::GigaAm,
            ..SttConfig::default()
        };
        assert!(local.drop_if_stale(&cfg), "устаревшую модель не выгрузил");
        assert_eq!(local.current(), None, "модель осталась в памяти");

        println!(
            "память: GigaAM {} МБ → выгрузка {} МБ → Parakeet {} МБ",
            с_гигаамом / 1024,
            после_выгрузки / 1024,
            с_паракитом / 1024
        );
        assert!(
            после_выгрузки + 100_000 < с_гигаамом,
            "после выгрузки память не освободилась: было {с_гигаамом} КБ, стало {после_выгрузки} КБ"
        );
    }

    /// Модель запасного движка выгружать нельзя: её держат ровно на случай
    /// отказа основного, и у неё нет шанса «быть выбранной» в настройках.
    #[test]
    fn модель_запасного_движка_остаётся_нужной() {
        let cfg = SttConfig {
            engine: Engine::Cloud,
            fallback: Some(Engine::GigaAm),
            ..SttConfig::default()
        };
        assert!(is_wanted(&cfg, (Engine::GigaAm, "gigaam-v3-e2e-ctc-int8")));
        assert!(!is_wanted(
            &cfg,
            (Engine::Parakeet, "parakeet-tdt-0.6b-v3-int8")
        ));
    }

    #[test]
    fn без_запасного_движка_чужая_модель_лишняя() {
        let cfg = SttConfig {
            engine: Engine::Cloud,
            fallback: None,
            ..SttConfig::default()
        };
        assert!(!is_wanted(&cfg, (Engine::GigaAm, "gigaam-v3-e2e-ctc-int8")));
    }

    #[test]
    fn выбранная_модель_нужна() {
        let cfg = SttConfig {
            engine: Engine::GigaAm,
            ..SttConfig::default()
        };
        assert!(is_wanted(&cfg, (Engine::GigaAm, "gigaam-v3-e2e-ctc-int8")));
        assert!(!is_wanted(
            &cfg,
            (Engine::GigaAm, "gigaam-v3-e2e-rnnt-int8")
        ));
    }

    #[test]
    fn пустая_память_требует_загрузки() {
        assert!(needs_reload(None, Engine::GigaAm, "gigaam-v3-e2e-ctc-int8"));
    }

    /// В списке локальных моделей должна гореть ровно одна галочка.
    ///
    /// Пока радиокнопка означала «выбрана в своём движке», активных было
    /// столько же, сколько движков, и по списку нельзя было понять, чем
    /// приложение распознаёт на самом деле.
    #[test]
    fn активная_модель_в_каталоге_ровно_одна() {
        let mut cfg = SttConfig::default();
        for engine in [Engine::GigaAm, Engine::TinyAsr, Engine::Parakeet] {
            cfg.engine = engine;
            let active: Vec<&str> = models::CATALOG
                .iter()
                .filter(|spec| selected(&cfg) == (spec.engine, spec.id))
                .map(|spec| spec.id)
                .collect();
            assert_eq!(active.len(), 1, "{engine:?}: активно {active:?}");
        }
    }

    /// Стенд для сравнения движков: качество, скорость и память на одном и
    /// том же наборе записей.
    ///
    /// Записи — пары `<имя>.wav` (16 кГц, моно) и `<имя>.txt` с эталонным
    /// текстом. Запуск:
    /// `LLM_DICT_BENCH_DIR=/tmp/asrbench cargo test --release --bin llm-dict
    /// замер_движков -- --ignored --nocapture`
    #[test]
    #[ignore = "стенд: нужны скачанные модели и записи в LLM_DICT_BENCH_DIR"]
    fn замер_движков() {
        let dir = std::path::PathBuf::from(
            std::env::var("LLM_DICT_BENCH_DIR").unwrap_or_else(|_| "/tmp/asrbench".into()),
        );
        let mut cases = Vec::new();
        for entry in std::fs::read_dir(&dir).expect("нет папки с записями") {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("wav") {
                continue;
            }
            let reference = std::fs::read_to_string(path.with_extension("txt")).unwrap_or_default();
            let samples = crate::audio::read_wav(&path.to_string_lossy()).expect("wav не читается");
            cases.push((
                path.file_stem().unwrap().to_string_lossy().to_string(),
                samples,
                reference,
            ));
        }
        cases.sort_by(|a, b| a.0.cmp(&b.0));
        let total_audio: f32 = cases
            .iter()
            .map(|(_, s, _)| s.len() as f32 / 16_000.0)
            .sum();
        println!("записей: {}, речи {:.1} с\n", cases.len(), total_audio);

        // Модели разные, а память процесса честно мерится только по одному
        // движку за запуск: освобождённая куча в систему не возвращается.
        let models = [
            (Engine::GigaAm, "gigaam-v3-e2e-ctc-int8", "ru"),
            (Engine::GigaAm, "gigaam-v4-e2e-rnnt-int8", "ru"),
            (Engine::TinyAsr, "tinyasr-en-ru-uk", "ru"),
            (Engine::TinyAsr, "tinyasr-en-ru-uk", "auto"),
            (Engine::GigaAm, "gigaam-v4-e2e-rnnt-c", "ru"),
            (Engine::GigaAm, crate::gigaam_dev::ID, "ru"),
        ];
        let index: usize = std::env::var("LLM_DICT_BENCH_MODEL")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let (engine, id, lang) = models[index];

        let mut local = LocalEngines::default();
        let before = память_процесса();
        let started = std::time::Instant::now();
        local.ensure(engine, id).expect("модель не загрузилась");
        let load = started.elapsed().as_secs_f32();
        let after = память_процесса();

        // Первый вызов дороже остальных: веса подтягиваются с диска по мере
        // обращения, и в медиану он попадать не должен.
        let started = std::time::Instant::now();
        local
            .run(&cases[0].1, lang, &[])
            .expect("распознавание не удалось");
        let first = started.elapsed().as_secs_f32();

        let mut passes = Vec::new();
        let mut texts = Vec::new();
        for pass in 0..3 {
            let mut decode = 0.0f32;
            texts.clear();
            for (_, samples, _) in &cases {
                let started = std::time::Instant::now();
                let text = local
                    .run(samples, lang, &[])
                    .expect("распознавание не удалось");
                decode += started.elapsed().as_secs_f32();
                texts.push(text);
            }
            passes.push(decode);
            println!("  прогон {}: {decode:.2} с", pass + 1);
        }
        passes.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = passes[1];

        let (mut errors, mut words) = (0usize, 0usize);
        for ((name, _, reference), text) in cases.iter().zip(&texts) {
            let (e, n) = wer(&normalize(reference), &normalize(text));
            errors += e;
            words += n;
            println!(
                "  {name}: {:.0}%\n    эталон: {}\n    модель: {text}",
                100.0 * e as f32 / n as f32,
                reference.trim()
            );
        }
        println!(
            "\n{id} ({lang}): загрузка {load:.4} с, первый вызов {first:.3} с, \
             память +{:.0} МБ (процесс {} МБ), декод {median:.2} с на {total_audio:.1} с \
             речи ({:.0}x), WER {:.1}% ({errors} из {words} слов)\n",
            (after as f64 - before as f64) / 1024.0,
            after / 1024,
            total_audio / median,
            100.0 * errors as f32 / words as f32,
        );
    }
}
