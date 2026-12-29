//! Подписка ChatGPT вместо ключа API.
//!
//! OpenAI разрешает открытым приложениям тратить лимиты плана Plus или Pro
//! самого пользователя:
//! <https://developers.openai.com/siwc/token-sharing-open-source>.
//!
//! Вход — OAuth с PKCE через системный браузер, ответ приходит на порт этой
//! машины (`127.0.0.1`). Регистрация динамическая: при первом входе OpenAI сам
//! выдаёт `client_id`, привязанный к этому аккаунту ChatGPT, поэтому ни
//! секрета, ни заранее полученного идентификатора в коде нет.
//!
//! Запросы идут только в Responses API (`POST /v1/responses`) с
//! `store: false` и `stream: true` — других форм этот путь не принимает.

use crate::providers::PromptError;
use anyhow::{anyhow, bail, Result};
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::net::{Ipv4Addr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Адрес API и одновременно `resource`, на который выдаётся токен.
pub const API: &str = "https://api.openai.com/v1";
const ISSUER: &str = "https://auth.openai.com";
const AUTHORIZE: &str = "https://auth.openai.com/api/accounts/authorize";
const TOKEN: &str = "https://auth.openai.com/api/accounts/oauth/token";
const DISCOVERY: &str = "https://auth.openai.com/.well-known/openid-configuration";
/// Точка первой регистрации. Это не идентификатор для обмена кода: настоящий
/// приходит в ответе на вход.
const REGISTER: &str = "dynamic_agent_client";
/// Имя, которое OpenAI покажет на странице согласия. Одно и то же везде.
const APP_NAME: &str = "LLM-dict";
/// Без этого разрешения вход проходит, но тратить план нельзя.
const PLAN_SCOPE: &str = "chatgpt.tokens.use.direct";
const SCOPES: &str =
    "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";
const CALLBACK: &str = "/auth/callback";
/// Порт из примера OpenAI. Занят — берём любой свободный: меняться может
/// только порт, схема, узел и путь обязаны совпадать.
const PORT: u16 = 1455;
/// Где пользователь видит и ограничивает расход плана.
pub const USAGE_URL: &str = "https://chatgpt.com/settings/usage";
/// Запись в связке ключей.
const ACCOUNT: &str = "chatgpt_plan";
const SIGN_IN_TIMEOUT: Duration = Duration::from_secs(10 * 60);
/// Ответы на обновление токена, после которых остаётся только войти заново.
const GONE: [&str; 6] = [
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
];

/// Всё, что нужно помнить между запусками.
///
/// Регистрация (`host`, `client`, `sub`) переживает выход: следующий вход
/// тогда не создаёт новое приложение в аккаунте ChatGPT.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
struct Session {
    /// Постоянный непрозрачный идентификатор этой машины (`ext_agent_host_id`).
    host: String,
    /// Выданный OpenAI `client_id`.
    client: String,
    /// Кто вошёл: проверенный `sub` из ID-токена.
    sub: String,
    email: String,
    access: String,
    refresh: String,
    /// Последний ID-токен — для `id_token_hint` при следующем входе.
    id_token: String,
    /// Когда истекает `access`, секунды Unix.
    expires_at: u64,
    scope: String,
}

/// Состояние в памяти: связка ключей читается один раз, а обновление токена
/// идёт строго по одному — заменённый refresh-токен второй раз не примут.
static STATE: Mutex<Option<Session>> = Mutex::new(None);
/// Нажата «Отменить вход».
static CANCEL: AtomicBool = AtomicBool::new(false);
/// Модели, отказавшиеся от параметра `reasoning`: второй раз не спрашиваем.
static NO_REASONING: Mutex<Option<HashSet<String>>> = Mutex::new(None);

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn loaded(slot: &mut Option<Session>) -> Result<&mut Session> {
    if slot.is_none() {
        let session = match crate::config::secrets::read(ACCOUNT)? {
            Some(text) => serde_json::from_str(&text).unwrap_or_default(),
            None => Session::default(),
        };
        *slot = Some(session);
    }
    Ok(slot.as_mut().expect("состояние только что прочитано"))
}

fn store(session: &Session) -> Result<()> {
    crate::config::secrets::set(ACCOUNT, &serde_json::to_string(session)?)
}

/// Меняет сохранённое состояние под замком и сразу записывает его.
fn update<T>(change: impl FnOnce(&mut Session) -> T) -> Result<T> {
    let mut slot = STATE.lock().unwrap();
    let session = loaded(&mut slot)?;
    let out = change(session);
    store(session)?;
    Ok(out)
}

/// Кто вошёл в ChatGPT: почта или `None`, если входа нет.
pub fn account() -> Result<Option<String>> {
    let mut slot = STATE.lock().unwrap();
    let session = loaded(&mut slot)?;
    Ok(signed_in(session))
}

fn signed_in(session: &Session) -> Option<String> {
    if session.access.is_empty() {
        None
    } else if session.email.is_empty() {
        Some("вход выполнен".to_string())
    } else {
        Some(session.email.clone())
    }
}

fn http() -> Result<reqwest::blocking::Client> {
    static CLIENT: Mutex<Option<reqwest::blocking::Client>> = Mutex::new(None);
    let mut slot = CLIENT.lock().unwrap();
    if let Some(client) = slot.as_ref() {
        return Ok(client.clone());
    }
    // Короткий, как у остальных текстовых запросов: правка стоит между
    // распознаванием и вставкой, и висеть минуту тут нельзя.
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30))
        .connect_timeout(Duration::from_secs(5))
        .build()?;
    *slot = Some(client.clone());
    Ok(client)
}

fn b64(bytes: &[u8]) -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes)
}

fn b64_decode(text: &str) -> Result<Vec<u8>> {
    Ok(base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(text.trim_end_matches('='))?)
}

fn random_bytes<const N: usize>() -> Result<[u8; N]> {
    use ring::rand::SecureRandom;
    let mut bytes = [0u8; N];
    ring::rand::SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| anyhow!("нет источника случайных чисел"))?;
    Ok(bytes)
}

fn secret() -> Result<String> {
    Ok(b64(&random_bytes::<32>()?))
}

/// UUID версии 4 в виде `urn:uuid:…` — один из видов `ext_agent_host_id`,
/// которые принимает OpenAI. Ничего о пользователе в нём нет.
fn new_host_id() -> Result<String> {
    let mut b = random_bytes::<16>()?;
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
    Ok(format!(
        "urn:uuid:{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    ))
}

fn encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

fn form(fields: &[(&str, &str)]) -> String {
    fields
        .iter()
        .map(|(k, v)| format!("{}={}", encode(k), encode(v)))
        .collect::<Vec<_>>()
        .join("&")
}

fn decode(text: &str) -> String {
    let hex = |b: u8| (b as char).to_digit(16).map(|d| d as u8);
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < bytes.len() => match (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                (Some(hi), Some(lo)) => {
                    out.push(hi * 16 + lo);
                    i += 2;
                }
                _ => out.push(b'%'),
            },
            other => out.push(other),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_query(query: &str) -> HashMap<String, String> {
    query
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .map(|(k, v)| (decode(k), decode(v)))
        .collect()
}

/// Отказ сервера авторизации: код из ответа нужен, чтобы отличить «войдите
/// заново» от временной поломки.
#[derive(Debug)]
struct AuthFailure {
    /// `None` — ответа не было вовсе.
    status: Option<u16>,
    code: String,
    message: String,
}

impl std::fmt::Display for AuthFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.status {
            Some(status) => write!(f, "{status}: {}", self.message),
            None => write!(f, "{}", self.message),
        }
    }
}

fn post_form(url: &str, fields: &[(&str, &str)]) -> std::result::Result<Value, AuthFailure> {
    let unreachable = |e: String| AuthFailure {
        status: None,
        code: String::new(),
        message: e,
    };
    let client = http().map_err(|e| unreachable(e.to_string()))?;
    let resp = client
        .post(url)
        .header(
            reqwest::header::CONTENT_TYPE,
            "application/x-www-form-urlencoded",
        )
        .body(form(fields))
        .send()
        .map_err(|e| unreachable(format!("OpenAI не отвечает: {e}")))?;
    let status = resp.status();
    let text = resp.text().unwrap_or_default();
    let json: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    if status.is_success() {
        return Ok(json);
    }
    let code = json["error"]
        .as_str()
        .or_else(|| json["error"]["code"].as_str())
        .unwrap_or_default()
        .to_string();
    let message = json["error_description"]
        .as_str()
        .or_else(|| json["error"]["message"].as_str())
        .map(str::to_string)
        .unwrap_or_else(|| {
            if code.is_empty() {
                text.chars().take(200).collect()
            } else {
                code.clone()
            }
        });
    Err(AuthFailure {
        status: Some(status.as_u16()),
        code,
        message,
    })
}

fn get_json(url: &str) -> Result<Value> {
    let resp = http()?.get(url).send()?;
    let status = resp.status();
    if !status.is_success() {
        bail!("{url}: {}", status.as_u16());
    }
    Ok(resp.json()?)
}

fn discovery(field: &str) -> Result<String> {
    get_json(DISCOVERY)?[field]
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| anyhow!("OpenAI не сообщил {field}"))
}

/// Записывает полученные токены. Новый refresh-токен заменяет старый: тот
/// после обмена уже недействителен.
fn apply_tokens(session: &mut Session, tokens: &Value) -> Result<()> {
    let access = tokens["access_token"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("OpenAI не выдал токен доступа"))?;
    session.access = access.to_string();
    session.expires_at = now() + tokens["expires_in"].as_u64().unwrap_or(3600);
    if let Some(refresh) = tokens["refresh_token"].as_str().filter(|s| !s.is_empty()) {
        session.refresh = refresh.to_string();
    }
    if let Some(id) = tokens["id_token"].as_str().filter(|s| !s.is_empty()) {
        session.id_token = id.to_string();
    }
    if let Some(scope) = tokens["scope"].as_str().filter(|s| !s.is_empty()) {
        session.scope = scope.to_string();
    }
    Ok(())
}

/// С чем начинать вход. Другой аккаунт — новая регистрация у OpenAI, но
/// идентификатор машины прежний: она та же самая.
fn starting_point(saved: &Session, other_account: bool) -> Session {
    if other_account {
        Session {
            host: saved.host.clone(),
            ..Session::default()
        }
    } else {
        saved.clone()
    }
}

/// Помнит ли приложение прежний аккаунт. Замок занят — отвечает «нет»:
/// вопрос задаёт окно, ждать обновления токена ему нельзя.
pub fn remembers_account() -> bool {
    STATE
        .try_lock()
        .is_ok_and(|slot| slot.as_ref().is_some_and(|s| !s.client.is_empty()))
}

/// Полный вход: браузер, согласие, обмен кода, проверка ID-токена.
/// Возвращает почту вошедшего. `other_account` забывает прежний аккаунт,
/// но только если новый вход удался.
pub fn sign_in(other_account: bool) -> Result<String> {
    CANCEL.store(false, Ordering::SeqCst);
    let before = {
        let mut slot = STATE.lock().unwrap();
        starting_point(loaded(&mut slot)?, other_account)
    };
    let host = if before.host.is_empty() {
        let host = new_host_id()?;
        // Сохраняется до первого входа: идентификатор машины не должен
        // меняться между попытками.
        let saved = host.clone();
        update(move |s| s.host = saved)?;
        host
    } else {
        before.host.clone()
    };

    // Слушатель поднимается до открытия браузера, иначе ответ некому принять.
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, PORT))
        .or_else(|_| TcpListener::bind((Ipv4Addr::LOCALHOST, 0)))?;
    let port = listener.local_addr()?.port();
    let redirect = format!("http://127.0.0.1:{port}{CALLBACK}");

    let state = secret()?;
    let nonce = secret()?;
    let verifier = secret()?;
    let challenge = b64(ring::digest::digest(&ring::digest::SHA256, verifier.as_bytes()).as_ref());

    let known = before.client.clone();
    let client_param = if known.is_empty() {
        REGISTER.to_string()
    } else {
        known.clone()
    };
    let mut params: Vec<(&str, &str)> = vec![
        ("client_id", &client_param),
        ("ext_agent_host_id", &host),
        ("response_type", "code"),
        ("redirect_uri", &redirect),
        ("scope", SCOPES),
        ("resource", API),
        ("state", &state),
        ("nonce", &nonce),
        ("code_challenge", &challenge),
        ("code_challenge_method", "S256"),
    ];
    if known.is_empty() {
        params.push(("agent_name_hint", APP_NAME));
    } else if !before.id_token.is_empty() {
        params.push(("id_token_hint", &before.id_token));
    }
    let url = format!("{AUTHORIZE}?{}", form(&params));
    open::that(&url).map_err(|e| anyhow!("не открыть браузер: {e}"))?;

    let answer = wait_callback(&listener)?;
    if answer.get("state") != Some(&state) {
        bail!("ответ пришёл не на этот вход");
    }
    if let Some(error) = answer.get("error") {
        if error == "access_denied" {
            bail!("вы не дали разрешение");
        }
        let why = answer.get("error_description").unwrap_or(error);
        bail!("ChatGPT отказал: {why}");
    }
    let issued = answer.get("client_id").cloned().unwrap_or_default();
    if !known.is_empty() && !issued.is_empty() && issued != known {
        bail!("ответ пришёл для другого приложения");
    }
    let client = if known.is_empty() {
        issued
    } else {
        known.clone()
    };
    if client.is_empty() || client == REGISTER {
        bail!("ChatGPT не завершил регистрацию приложения");
    }
    let code = answer
        .get("code")
        .filter(|c| !c.is_empty())
        .ok_or_else(|| anyhow!("ChatGPT не прислал код входа"))?;

    let tokens = post_form(
        TOKEN,
        &[
            ("grant_type", "authorization_code"),
            ("client_id", &client),
            ("code", code),
            ("code_verifier", &verifier),
            ("redirect_uri", &redirect),
            ("resource", API),
        ],
    )
    .map_err(|e| anyhow!("ChatGPT не выдал токены: {e}"))?;

    let id_token = tokens["id_token"]
        .as_str()
        .ok_or_else(|| anyhow!("ChatGPT не сообщил, кто вошёл"))?;
    let claims = verify_id_token(id_token, &client, &nonce)?;
    let sub = claims["sub"].as_str().unwrap_or_default().to_string();
    if sub.is_empty() {
        bail!("ChatGPT не сообщил, кто вошёл");
    }
    if !known.is_empty() && !before.sub.is_empty() && before.sub != sub {
        bail!("вы вошли другим аккаунтом ChatGPT, чем в прошлый раз — нажмите «Войти другим аккаунтом»");
    }
    let granted = tokens["scope"]
        .as_str()
        .map(str::to_string)
        .or_else(|| answer.get("scope").cloned())
        .unwrap_or_default();
    if !granted.split(' ').any(|s| s == PLAN_SCOPE) {
        bail!("ChatGPT не разрешил тратить план подписки");
    }
    let email = claims["email"].as_str().unwrap_or_default().to_string();

    let shown = email.clone();
    update(move |s| -> Result<()> {
        s.client = client;
        s.sub = sub;
        s.email = email;
        apply_tokens(s, &tokens)?;
        s.scope = granted;
        Ok(())
    })??;
    Ok(if shown.is_empty() {
        "вход выполнен".to_string()
    } else {
        shown
    })
}

/// Прерывает ожидание ответа браузера.
pub fn cancel_sign_in() {
    CANCEL.store(true, Ordering::SeqCst);
}

/// Ждёт, пока браузер вернётся на наш порт с кодом.
fn wait_callback(listener: &TcpListener) -> Result<HashMap<String, String>> {
    listener.set_nonblocking(true)?;
    let until = Instant::now() + SIGN_IN_TIMEOUT;
    while Instant::now() < until {
        if CANCEL.load(Ordering::SeqCst) {
            bail!("вход отменён");
        }
        match listener.accept() {
            Ok((stream, _)) => {
                if let Some(query) = answer_browser(stream) {
                    return Ok(parse_query(&query));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(200));
            }
            Err(e) => return Err(e.into()),
        }
    }
    bail!("вход не завершён за 10 минут")
}

/// Отвечает браузеру и возвращает строку запроса, если это наш адрес.
/// Прочие запросы (значок сайта и т. п.) получают 404 и пропускаются.
fn answer_browser(stream: TcpStream) -> Option<String> {
    // Принятое соединение наследует неблокирующий режим слушателя.
    stream.set_nonblocking(false).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    let mut line = String::new();
    BufReader::new(&stream).read_line(&mut line).ok()?;
    let target = line.split(' ').nth(1).unwrap_or_default();
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let ours = path == CALLBACK;
    let (status, body) = if ours {
        (
            "200 OK",
            "<!doctype html><meta charset=utf-8><body style=\"font:18px -apple-system,sans-serif;padding:2em\">\
             Готово. Можно закрыть страницу и вернуться в LLM-dict.",
        )
    } else {
        ("404 Not Found", "")
    };
    let mut stream = stream;
    let _ = write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.flush();
    ours.then(|| query.to_string())
}

/// Проверяет ID-токен: подпись по ключам OpenAI, издатель, получатель, срок
/// и `nonce` этой попытки.
fn verify_id_token(jwt: &str, client: &str, nonce: &str) -> Result<Value> {
    let parts: Vec<&str> = jwt.split('.').collect();
    let [head, payload, signature] = parts.as_slice() else {
        bail!("ChatGPT прислал испорченный ID-токен");
    };
    let header: Value = serde_json::from_slice(&b64_decode(head)?)?;
    if header["alg"].as_str() != Some("RS256") {
        bail!("вход не прошёл проверку: неизвестная подпись");
    }
    let kid = header["kid"].as_str().unwrap_or_default();
    let jwks = get_json(&discovery("jwks_uri")?)?;
    let key = jwks["keys"]
        .as_array()
        .and_then(|keys| keys.iter().find(|k| k["kid"].as_str() == Some(kid)))
        .ok_or_else(|| anyhow!("вход не прошёл проверку: ключ подписи не найден"))?;
    let n = b64_decode(key["n"].as_str().unwrap_or_default())?;
    let e = b64_decode(key["e"].as_str().unwrap_or_default())?;
    let message = format!("{head}.{payload}");
    ring::signature::RsaPublicKeyComponents {
        n: n.as_slice(),
        e: e.as_slice(),
    }
    .verify(
        &ring::signature::RSA_PKCS1_2048_8192_SHA256,
        message.as_bytes(),
        &b64_decode(signature)?,
    )
    .map_err(|_| anyhow!("вход не прошёл проверку: подпись не сходится"))?;

    let claims: Value = serde_json::from_slice(&b64_decode(payload)?)?;
    let issuer_ok = claims["iss"].as_str().map(|s| s.trim_end_matches('/')) == Some(ISSUER);
    let audience_ok = match &claims["aud"] {
        Value::String(aud) => aud == client,
        Value::Array(list) => list.iter().any(|a| a.as_str() == Some(client)),
        _ => false,
    };
    let fresh = claims["exp"].as_u64().is_some_and(|exp| exp > now());
    let same_try = claims["nonce"].as_str() == Some(nonce);
    if !(issuer_ok && audience_ok && fresh && same_try) {
        bail!("вход не прошёл проверку");
    }
    Ok(claims)
}

/// Выход: токены стираются здесь и отзываются у OpenAI. Регистрация
/// остаётся — следующий вход не заводит новое приложение.
pub fn sign_out() -> Result<()> {
    let (client, refresh) = update(|s| {
        s.access.clear();
        s.id_token.clear();
        s.expires_at = 0;
        (s.client.clone(), std::mem::take(&mut s.refresh))
    })?;
    if refresh.is_empty() {
        return Ok(());
    }
    let revoked = discovery("revocation_endpoint").and_then(|url| {
        post_form(
            &url,
            &[
                ("token", &refresh),
                ("token_type_hint", "refresh_token"),
                ("client_id", &client),
            ],
        )
        .map(|_| ())
        .map_err(|e| anyhow!("{e}"))
    });
    revoked.map_err(|e| {
        anyhow!(
            "здесь вы вышли, но OpenAI не подтвердил отзыв ({e}). \
             Отключите LLM-dict в настройках ChatGPT"
        )
    })
}

/// Действующий токен доступа; при `renew` — обновлённый, даже если старый
/// ещё не истёк (его могли отозвать раньше срока).
fn access_token(renew: bool) -> std::result::Result<String, PromptError> {
    let mut slot = STATE.lock().unwrap();
    let session = loaded(&mut slot).map_err(PromptError::rejected)?;
    if session.access.is_empty() {
        return Err(PromptError::rejected(anyhow!(
            "вход в ChatGPT не выполнен: откройте действие в настройках и нажмите «Продолжить с ChatGPT»"
        )));
    }
    if !renew && now() + 120 < session.expires_at {
        return Ok(session.access.clone());
    }
    if session.refresh.is_empty() {
        return Err(PromptError::rejected(anyhow!(
            "вход в ChatGPT устарел: войдите снова в настройках действия"
        )));
    }
    let refreshed = post_form(
        TOKEN,
        &[
            ("grant_type", "refresh_token"),
            ("client_id", &session.client),
            ("refresh_token", &session.refresh),
            ("resource", API),
        ],
    );
    match refreshed {
        Ok(tokens) => {
            apply_tokens(session, &tokens).map_err(PromptError::unavailable)?;
            // Новый refresh-токен терять нельзя: старый уже погашен.
            if let Err(e) = store(session) {
                log::warn!("ChatGPT: не сохранить обновлённый вход: {e}");
            }
            Ok(session.access.clone())
        }
        Err(f) if GONE.contains(&f.code.as_str()) => {
            session.access.clear();
            session.refresh.clear();
            session.expires_at = 0;
            let _ = store(session);
            Err(PromptError::rejected(anyhow!(
                "вход в ChatGPT устарел: войдите снова в настройках действия"
            )))
        }
        Err(f) if f.status.is_none_or(|s| s >= 500 || s == 429) => {
            Err(PromptError::unavailable(anyhow!("ChatGPT: {f}")))
        }
        Err(f) => Err(PromptError::rejected(anyhow!(
            "ChatGPT не обновил вход: {f}"
        ))),
    }
}

/// Отказ запроса к модели вместе с HTTP-кодом и кодом ошибки OpenAI.
struct PlanError {
    status: u16,
    code: String,
    message: String,
    /// Сеть или сервис, а не сам запрос.
    temporary: bool,
}

impl PlanError {
    fn network(message: String) -> Self {
        Self {
            status: 0,
            code: String::new(),
            message,
            temporary: true,
        }
    }

    fn from_error(status: u16, error: &Value) -> Self {
        let code = error["code"].as_str().unwrap_or_default().to_string();
        let raw = error["message"]
            .as_str()
            .or_else(|| error["detail"].as_str())
            .unwrap_or_default()
            .chars()
            .take(300)
            .collect::<String>();
        let (message, temporary) = match code.as_str() {
            "subscription_sharing_usage_limit_exceeded" => (
                "лимит плана ChatGPT для LLM-dict исчерпан. Он виден и настраивается \
                 в ChatGPT: «Настройки» → «Использование»"
                    .to_string(),
                true,
            ),
            "subscription_sharing_user_not_eligible" => (
                "ChatGPT не разрешает тратить ваш план в LLM-dict. Проверьте подписку \
                 и раздел «Использование» в настройках ChatGPT"
                    .to_string(),
                false,
            ),
            "subscription_sharing_usage_unavailable" | "subscription_sharing_user_unavailable" => (
                "ChatGPT сейчас недоступен, попробуйте позже".to_string(),
                true,
            ),
            _ => (
                format!(
                    "ChatGPT ответил ошибкой {status}: {}",
                    if raw.is_empty() {
                        code.as_str()
                    } else {
                        raw.as_str()
                    }
                ),
                status >= 500 || status == 429,
            ),
        };
        Self {
            status,
            code,
            message: if message.is_empty() { raw } else { message },
            temporary,
        }
    }

    fn from_body(status: u16, body: &str) -> Self {
        let json: Value = serde_json::from_str(body).unwrap_or(Value::Null);
        let error = match &json["error"] {
            Value::Object(_) => json["error"].clone(),
            // Отказ до начала потока может прийти как {"detail": "..."}.
            _ => json.clone(),
        };
        let mut e = Self::from_error(status, &error);
        if e.message.ends_with(": ") {
            e.message
                .push_str(&body.chars().take(200).collect::<String>());
        }
        e
    }

    /// Отказ из-за параметра `reasoning`: модель не умеет думать по заказу.
    fn about_reasoning(&self) -> bool {
        self.status == 400
            && (self.message.contains("reasoning") || self.message.contains("effort"))
    }

    fn into_prompt_error(self) -> PromptError {
        let error = anyhow!("{}", self.message);
        if self.temporary {
            PromptError::unavailable(error)
        } else {
            PromptError::rejected(error)
        }
    }
}

fn request_body(
    model: &str,
    instructions: &str,
    context: Option<&str>,
    text: &str,
    reasoning: bool,
) -> Value {
    let mut input = Vec::new();
    // Системных сообщений этот путь не принимает: инструкция идёт в
    // `instructions`, а сведения — сообщением разработчика.
    if let Some(context) = context.filter(|c| !c.trim().is_empty()) {
        input.push(json!({
            "role": "developer",
            "content": format!("Сведения, на которые нужно опираться:\n\n{context}"),
        }));
    }
    input.push(json!({ "role": "user", "content": text }));
    let mut body = json!({
        "model": model,
        "instructions": instructions,
        "input": input,
        "store": false,
        "stream": true,
    });
    if reasoning {
        // Правка и перевод — короткая работа: долгое обдумывание только
        // задержало бы вставку.
        body["reasoning"] = json!({ "effort": "low" });
    }
    body
}

/// Один запрос с разбором потока событий до `response.completed`.
fn send(body: &Value, token: &str) -> std::result::Result<String, PlanError> {
    let client = http().map_err(|e| PlanError::network(e.to_string()))?;
    let resp = client
        .post(format!("{API}/responses"))
        .bearer_auth(token)
        .json(body)
        .send()
        .map_err(|e| {
            if e.is_timeout() || e.is_connect() {
                crate::net::mark_offline();
                PlanError::network("ChatGPT не отвечает".to_string())
            } else {
                PlanError::network(e.to_string())
            }
        })?;
    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().unwrap_or_default();
        return Err(PlanError::from_body(status.as_u16(), &text));
    }
    let mut out = String::new();
    for line in BufReader::new(resp).lines() {
        let line = line.map_err(|_| PlanError::network("ответ ChatGPT оборвался".to_string()))?;
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let Ok(event) = serde_json::from_str::<Value>(data.trim()) else {
            continue;
        };
        match event["type"].as_str().unwrap_or_default() {
            "response.output_text.delta" => {
                out.push_str(event["delta"].as_str().unwrap_or_default())
            }
            "response.completed" => return Ok(out),
            "response.incomplete" => {
                let reason = event["response"]["incomplete_details"]["reason"]
                    .as_str()
                    .unwrap_or("причина не названа");
                return Err(PlanError {
                    status: 200,
                    code: "incomplete".to_string(),
                    message: format!("ChatGPT не закончил ответ: {reason}"),
                    temporary: false,
                });
            }
            "response.failed" => {
                return Err(PlanError::from_error(200, &event["response"]["error"]));
            }
            "error" => {
                let error = match &event["error"] {
                    Value::Object(_) => &event["error"],
                    _ => &event,
                };
                return Err(PlanError::from_error(200, error));
            }
            _ => {}
        }
    }
    // Поток кончился без `response.completed` — ответ не засчитывается.
    Err(PlanError::network("ответ ChatGPT оборвался".to_string()))
}

/// Обработка текста моделью из плана ChatGPT.
pub fn run_prompt(
    model: &str,
    instructions: &str,
    context: Option<&str>,
    text: &str,
) -> std::result::Result<String, PromptError> {
    let model = model.trim();
    if model.is_empty() {
        return Err(PromptError::rejected(anyhow!(
            "не выбрана модель ChatGPT: нажмите «Считать модели» и выберите её"
        )));
    }
    let mut reasoning = !NO_REASONING
        .lock()
        .unwrap()
        .as_ref()
        .is_some_and(|set| set.contains(model));
    let mut token = access_token(false)?;
    let mut renewed = false;
    loop {
        let body = request_body(model, instructions, context, text, reasoning);
        match send(&body, &token) {
            Ok(out) => return Ok(out),
            // Токен могли отозвать раньше срока: обновляем один раз.
            Err(e) if e.status == 401 && !renewed => {
                renewed = true;
                token = access_token(true)?;
            }
            Err(e) if reasoning && e.about_reasoning() => {
                log::info!("ChatGPT: модель {model} не принимает reasoning, повторяю без него");
                reasoning = false;
                NO_REASONING
                    .lock()
                    .unwrap()
                    .get_or_insert_with(HashSet::new)
                    .insert(model.to_string());
            }
            Err(e) => {
                log::warn!("ChatGPT: отказ {} {}: {}", e.status, e.code, e.message);
                return Err(e.into_prompt_error());
            }
        }
    }
}

/// Модели, которые план этого аккаунта предлагает, в порядке сервера.
pub fn list_models() -> Result<Vec<String>> {
    let fetch = |token: &str| -> std::result::Result<Vec<String>, PlanError> {
        let client = http().map_err(|e| PlanError::network(e.to_string()))?;
        let resp = client
            .get(format!("{API}/models"))
            .bearer_auth(token)
            .send()
            .map_err(|e| PlanError::network(e.to_string()))?;
        let status = resp.status();
        let text = resp.text().unwrap_or_default();
        if !status.is_success() {
            return Err(PlanError::from_body(status.as_u16(), &text));
        }
        let json: Value = serde_json::from_str(&text)
            .map_err(|e| PlanError::network(format!("неожиданный ответ /models: {e}")))?;
        Ok(json["models"]
            .as_array()
            .map(|list| {
                list.iter()
                    .filter(|m| m["visibility"].as_str() == Some("list"))
                    .filter_map(|m| m["slug"].as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default())
    };
    let token = access_token(false).map_err(anyhow::Error::from)?;
    match fetch(&token) {
        Ok(models) => Ok(models),
        Err(e) if e.status == 401 => {
            let token = access_token(true).map_err(anyhow::Error::from)?;
            fetch(&token).map_err(|e| anyhow!("{}", e.message))
        }
        Err(e) => Err(anyhow!("{}", e.message)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn строка_запроса_разбирается() {
        let q = parse_query("code=a%2Fb&state=x+y&client_id=app_1&scope=openid%20email");
        assert_eq!(q["code"], "a/b");
        assert_eq!(q["state"], "x y");
        assert_eq!(q["client_id"], "app_1");
        assert_eq!(q["scope"], "openid email");
    }

    #[test]
    fn оборванный_процент_не_падает() {
        assert_eq!(decode("a%2"), "a%2");
        assert_eq!(decode("%"), "%");
        assert_eq!(decode("%zz"), "%zz");
    }

    #[test]
    fn кодирование_обратимо() {
        let raw = "http://127.0.0.1:1455/auth/callback?x=1 & y";
        assert_eq!(decode(&encode(raw)), raw);
        assert!(!encode(raw).contains(':'));
    }

    #[test]
    fn идентификатор_машины_это_uuid4() {
        let id = new_host_id().unwrap();
        let uuid = id.strip_prefix("urn:uuid:").unwrap();
        assert_eq!(uuid.len(), 36);
        assert_eq!(&uuid[14..15], "4");
        assert!(matches!(&uuid[19..20], "8" | "9" | "a" | "b"));
    }

    #[test]
    fn другой_аккаунт_регистрируется_заново_на_той_же_машине() {
        let saved = Session {
            host: "urn:uuid:1".into(),
            client: "oaiapp_1".into(),
            sub: "user-1".into(),
            id_token: "jwt".into(),
            ..Session::default()
        };
        let same = starting_point(&saved, false);
        assert_eq!(same.client, "oaiapp_1");
        assert_eq!(same.sub, "user-1");
        let other = starting_point(&saved, true);
        assert_eq!(other.host, "urn:uuid:1");
        assert!(other.client.is_empty() && other.sub.is_empty() && other.id_token.is_empty());
    }

    #[test]
    fn запрос_в_форме_responses() {
        let body = request_body("m", "правь", Some("словарь"), "текст", true);
        assert_eq!(body["store"], false);
        assert_eq!(body["stream"], true);
        assert_eq!(body["instructions"], "правь");
        assert_eq!(body["input"][0]["role"], "developer");
        assert_eq!(body["input"][1]["role"], "user");
        assert_eq!(body["reasoning"]["effort"], "low");
        for forbidden in ["temperature", "max_output_tokens", "top_p", "user"] {
            assert!(body.get(forbidden).is_none(), "{forbidden} запрещён");
        }
        let plain = request_body("m", "правь", None, "текст", false);
        assert_eq!(plain["input"].as_array().unwrap().len(), 1);
        assert!(plain.get("reasoning").is_none());
    }

    #[test]
    fn лимит_плана_временный_а_отказ_в_праве_нет() {
        let limit = PlanError::from_body(
            429,
            r#"{"error":{"code":"subscription_sharing_usage_limit_exceeded","message":"x"}}"#,
        );
        assert!(limit.temporary);
        let denied = PlanError::from_body(
            403,
            r#"{"error":{"code":"subscription_sharing_user_not_eligible","message":"x"}}"#,
        );
        assert!(!denied.temporary);
        let detail = PlanError::from_body(503, r#"{"detail":"direct routing unavailable"}"#);
        assert!(detail.temporary);
        assert!(detail.message.contains("direct routing unavailable"));
    }
}
