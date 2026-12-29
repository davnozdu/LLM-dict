//! Общий буфер обмена с клавиатурой Dictator на телефоне.
//!
//! Устройства обмениваются записями через маленького посредника на Cloudflare
//! (`tools/clipboard-relay` в репозитории клавиатуры). Записи шифруются
//! ключом, который есть только в ссылке, связывающей устройства: посредник
//! передаёт то, чего не может прочитать.
//!
//! Ссылка: `dictator://clipboard/<адрес>#<32 байта, base64url>`. Из ключа через
//! HKDF-SHA256 без соли получаются пропуск к посреднику и ключ записей. Запись
//! запечатана AES-256-GCM: 12 байт nonce, шифртекст, 16 байт метки. То же самое
//! делает `ClipboardLink.kt` в клавиатуре — менять можно только вместе.

use anyhow::{anyhow, bail, Result};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD as BASE64, Engine};
use ring::{aead, hkdf, rand::SecureRandom};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};
use tungstenite::{client::IntoClientRequest, stream::MaybeTlsStream, Message, WebSocket};

pub const PREFIX: &str = "dictator://clipboard/";
/// Имя записи в связке ключей.
pub const ACCOUNT: &str = "clipboard_link";

const PURPOSE: &[u8] = b"dictator clipboard 1";
/// Посредник не принимает записей больше.
const MAX_SEALED: usize = 128 * 1024;
const MAX_OUTGOING: usize = 20;
/// Перед каждой записью посредник пишет её номер и время, по 8 байт.
const HEADER: usize = 16;

pub struct Link {
    pub host: String,
    key: [u8; 32],
    token: String,
    sealing: aead::LessSafeKey,
}

impl Link {
    pub fn parse(text: &str) -> Option<Self> {
        let (host, key) = text.trim().strip_prefix(PREFIX)?.split_once('#')?;
        let labels = host.split('.').collect::<Vec<_>>();
        let plain = |l: &&str| {
            !l.is_empty()
                && l.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        };
        if labels.len() < 2 || !labels.iter().all(plain) || key.len() != 43 {
            return None;
        }
        let key: [u8; 32] = BASE64.decode(key).ok()?.try_into().ok()?;
        let sealing = aead::UnboundKey::new(
            &aead::AES_256_GCM,
            &derived(&key, b"dictator clipboard key"),
        )
        .ok()?;
        Some(Self {
            host: host.to_string(),
            key,
            token: BASE64.encode(derived(&key, b"dictator clipboard token")),
            sealing: aead::LessSafeKey::new(sealing),
        })
    }

    fn seal(&self, entry: &[u8]) -> Result<Vec<u8>> {
        let mut nonce = [0u8; aead::NONCE_LEN];
        ring::rand::SystemRandom::new()
            .fill(&mut nonce)
            .map_err(|_| anyhow!("нет случайных чисел"))?;
        let mut body = entry.to_vec();
        self.sealing
            .seal_in_place_append_tag(
                aead::Nonce::assume_unique_for_key(nonce),
                aead::Aad::from(PURPOSE),
                &mut body,
            )
            .map_err(|_| anyhow!("не зашифровать запись"))?;
        Ok([&nonce[..], &body].concat())
    }

    /// `None` — запечатано другим ключом или повреждено.
    fn open(&self, sealed: &[u8]) -> Option<Vec<u8>> {
        let (nonce, body) = sealed.split_at_checked(aead::NONCE_LEN)?;
        let mut body = body.to_vec();
        let plain = self
            .sealing
            .open_in_place(
                aead::Nonce::try_assume_unique_for_key(nonce).ok()?,
                aead::Aad::from(PURPOSE),
                &mut body,
            )
            .ok()?;
        Some(plain.to_vec())
    }
}

impl std::fmt::Display for Link {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{PREFIX}{}#{}", self.host, BASE64.encode(self.key))
    }
}

fn derived(key: &[u8], info: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    hkdf::Salt::new(hkdf::HKDF_SHA256, &[])
        .extract(key)
        .expand(&[info], hkdf::HKDF_SHA256)
        .and_then(|okm| okm.fill(&mut out))
        .expect("32 байта — допустимая длина HKDF-SHA256");
    out
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Clip {
    pub id: String,
    pub device: String,
    /// Когда скопировано, в миллисекундах, по часам того устройства.
    pub at: i64,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub enum Status {
    #[default]
    Off,
    Connecting,
    Connected,
    /// Нет связи; попытки продолжаются.
    Unreachable(String),
    /// Посредник больше не принимает эту ссылку.
    Refused,
}

enum Command {
    Join(Option<Box<Link>>),
    Send(Clip),
}

/// Наш конец общего буфера. Соединение держит отдельный поток.
pub struct Sharing {
    commands: Mutex<mpsc::Sender<Command>>,
    status: Mutex<Status>,
    link: Mutex<Option<String>>,
    /// Когда в последний раз скопировали здесь: более старая запись с телефона
    /// не должна подменить то, что человек только что скопировал.
    copied_at: AtomicI64,
}

impl Sharing {
    /// `received` получает записи других устройств, от старых к новым.
    pub fn new(received: impl Fn(&Sharing, Vec<Clip>) + Send + 'static) -> Arc<Self> {
        let (tx, rx) = mpsc::channel();
        let sharing = Arc::new(Self {
            commands: Mutex::new(tx),
            status: Mutex::default(),
            link: Mutex::default(),
            copied_at: AtomicI64::new(0),
        });
        let worker = sharing.clone();
        std::thread::spawn(move || Worker::new(&worker, &received).run(&rx));
        sharing
    }

    pub fn join(&self, link: Option<Link>) {
        *self.link.lock().unwrap() = link.as_ref().map(ToString::to_string);
        self.command(Command::Join(link.map(Box::new)));
    }

    pub fn link(&self) -> Option<String> {
        self.link.lock().unwrap().clone()
    }

    pub fn is_on(&self) -> bool {
        self.link.lock().unwrap().is_some()
    }

    pub fn status(&self) -> Status {
        self.status.lock().unwrap().clone()
    }

    /// На этом компьютере что-то скопировали. `secret` — программа пометила
    /// содержимое как пароль: оно остаётся здесь.
    pub fn copied(&self, text: &str, secret: bool) {
        let at = now_ms();
        self.copied_at.store(at, Ordering::Relaxed);
        if secret || !self.is_on() || text.contains(PREFIX) {
            return;
        }
        self.command(Command::Send(Clip {
            id: new_id(),
            device: device(),
            at,
            text: text.to_string(),
        }));
    }

    pub fn copied_at(&self) -> i64 {
        self.copied_at.load(Ordering::Relaxed)
    }

    fn command(&self, command: Command) {
        let _ = self.commands.lock().unwrap().send(command);
    }
}

type Socket = WebSocket<MaybeTlsStream<TcpStream>>;

struct Worker<'a> {
    sharing: &'a Sharing,
    received: &'a dyn Fn(&Sharing, Vec<Clip>),
    link: Option<Box<Link>>,
    socket: Option<Socket>,
    /// Номер последней прочитанной записи.
    number: u64,
    /// Отправленное хранится, пока посредник не пришлёт его обратно.
    outgoing: VecDeque<(String, Vec<u8>)>,
    seen: VecDeque<String>,
    failures: usize,
    retry_at: Instant,
    heard_at: Instant,
    pinged_at: Instant,
}

impl<'a> Worker<'a> {
    const TICK: Duration = Duration::from_millis(200);
    const PING: Duration = Duration::from_secs(25);
    const SILENCE: Duration = Duration::from_secs(60);
    const RETRY: [u64; 5] = [1, 3, 10, 30, 60];

    fn new(sharing: &'a Sharing, received: &'a dyn Fn(&Sharing, Vec<Clip>)) -> Self {
        let now = Instant::now();
        Self {
            sharing,
            received,
            link: None,
            socket: None,
            number: 0,
            outgoing: VecDeque::new(),
            seen: VecDeque::new(),
            failures: 0,
            retry_at: now,
            heard_at: now,
            pinged_at: now,
        }
    }

    fn run(mut self, commands: &mpsc::Receiver<Command>) {
        let mut clock = (Instant::now(), SystemTime::now());
        loop {
            // Без ссылки поток просто ждёт. Со ссылкой — слушает соединение, и
            // паузу между проверками команд даёт само чтение из него.
            let command = if self.link.is_none() {
                match commands.recv() {
                    Ok(command) => Some(command),
                    Err(_) => return,
                }
            } else if self.socket.is_none() {
                match commands.recv_timeout(Self::TICK) {
                    Ok(command) => Some(command),
                    Err(mpsc::RecvTimeoutError::Timeout) => None,
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            } else {
                commands.try_recv().ok()
            };
            match command {
                Some(Command::Join(link)) => self.join(link),
                Some(Command::Send(clip)) => self.send(&clip),
                None => {}
            }

            // Ноутбук спал: часы ушли вперёд, а отсчёт стоял. Старое соединение
            // мертво, хотя об этом ещё никто не сказал.
            let (tick, wall) = (Instant::now(), SystemTime::now());
            let slept = wall.duration_since(clock.1).unwrap_or_default()
                > tick.duration_since(clock.0) + Duration::from_secs(10);
            clock = (tick, wall);
            if slept {
                self.socket = None;
                self.failures = 0;
                self.retry_at = tick;
            }

            if self.link.is_none() {
                continue;
            }
            let step = if self.socket.is_some() {
                self.listen()
            } else if tick >= self.retry_at {
                self.connect()
            } else {
                Ok(())
            };
            if let Err(e) = step {
                self.lost(&e);
            }
        }
    }

    fn join(&mut self, link: Option<Box<Link>>) {
        self.close();
        self.outgoing.clear();
        // Номера у каждого посредника свои.
        let known = std::fs::read_to_string(cursor_path()).ok();
        let known = known.as_deref().and_then(|t| t.trim().split_once(' '));
        self.number = match (&link, known) {
            (Some(link), Some((host, number))) if host == link.host => number.parse().unwrap_or(0),
            _ => 0,
        };
        self.failures = 0;
        self.retry_at = Instant::now();
        self.status(if link.is_some() {
            Status::Connecting
        } else {
            Status::Off
        });
        self.link = link;
    }

    fn send(&mut self, clip: &Clip) {
        let Some(link) = &self.link else { return };
        let sealed = serde_json::to_vec(clip)
            .map_err(anyhow::Error::from)
            .and_then(|plain| link.seal(&plain));
        let sealed = match sealed {
            Ok(sealed) if sealed.len() <= MAX_SEALED => sealed,
            Ok(_) => return,
            Err(e) => return log::warn!("общий буфер: {e}"),
        };
        if self.outgoing.len() >= MAX_OUTGOING {
            self.outgoing.pop_front();
        }
        self.outgoing.push_back((clip.id.clone(), sealed.clone()));
        let sent = match &mut self.socket {
            Some(socket) => socket.send(Message::binary(sealed)),
            None => Ok(()),
        };
        if let Err(e) = sent {
            self.lost(&e.into());
        }
    }

    fn connect(&mut self) -> Result<()> {
        let Some(link) = &self.link else {
            return Ok(());
        };
        let mut socket = open(link, self.number)?;
        for (_, sealed) in &self.outgoing {
            socket.send(Message::binary(sealed.clone()))?;
        }
        self.socket = Some(socket);
        self.failures = 0;
        self.heard_at = Instant::now();
        self.pinged_at = self.heard_at;
        self.status(Status::Connected);
        Ok(())
    }

    fn listen(&mut self) -> Result<()> {
        let mut clips = Vec::new();
        loop {
            let Some(socket) = &mut self.socket else {
                return Ok(());
            };
            match socket.read() {
                Ok(Message::Binary(frame)) => {
                    self.heard_at = Instant::now();
                    clips.extend(self.read(&frame));
                }
                Ok(Message::Close(_)) => bail!("посредник закрыл соединение"),
                Ok(_) => self.heard_at = Instant::now(),
                Err(tungstenite::Error::Io(e))
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    break;
                }
                Err(e) => return Err(e.into()),
            }
        }
        if !clips.is_empty() {
            (self.received)(self.sharing, clips);
        }
        let now = Instant::now();
        if now - self.heard_at > Self::SILENCE {
            bail!("посредник не отвечает");
        }
        if now - self.pinged_at > Self::PING {
            self.pinged_at = now;
            if let Some(socket) = &mut self.socket {
                socket.send(Message::Ping(Default::default()))?;
            }
        }
        Ok(())
    }

    fn read(&mut self, frame: &[u8]) -> Option<Clip> {
        let (header, sealed) = frame.split_at_checked(HEADER)?;
        let number = u64::from_be_bytes(header[..8].try_into().ok()?);
        if number <= self.number {
            return None;
        }
        self.number = number;
        let link = self.link.as_ref()?;
        let _ = std::fs::write(cursor_path(), format!("{} {number}", link.host));
        let clip: Clip = serde_json::from_slice(&link.open(sealed)?).ok()?;
        self.outgoing.retain(|(id, _)| *id != clip.id);
        // Запись приходит дважды, если связь оборвалась раньше, чем
        // отправитель узнал, что она дошла.
        if clip.device == device() || self.seen.contains(&clip.id) {
            return None;
        }
        self.seen.push_back(clip.id.clone());
        if self.seen.len() > MAX_OUTGOING * 2 {
            self.seen.pop_front();
        }
        Some(clip)
    }

    fn lost(&mut self, e: &anyhow::Error) {
        self.socket = None;
        let refused = matches!(
            e.downcast_ref::<tungstenite::Error>(),
            Some(tungstenite::Error::Http(response)) if response.status() == 403
        );
        let wait = if refused {
            Self::RETRY[Self::RETRY.len() - 1]
        } else {
            Self::RETRY[self.failures.min(Self::RETRY.len() - 1)]
        };
        self.failures += 1;
        self.retry_at = Instant::now() + Duration::from_secs(wait);
        self.status(if refused {
            Status::Refused
        } else {
            Status::Unreachable(e.to_string())
        });
    }

    fn close(&mut self) {
        if let Some(mut socket) = self.socket.take() {
            let _ = socket.close(None);
            let _ = socket.flush();
        }
    }

    fn status(&self, status: Status) {
        *self.sharing.status.lock().unwrap() = status;
    }
}

fn open(link: &Link, since: u64) -> Result<Socket> {
    const TIMEOUT: Duration = Duration::from_secs(10);
    let mut request = format!("wss://{}/?since={since}", link.host).into_client_request()?;
    request
        .headers_mut()
        .insert("Authorization", format!("Bearer {}", link.token).parse()?);
    let mut last = anyhow!("адрес не найден");
    let stream = (link.host.as_str(), 443)
        .to_socket_addrs()?
        .find_map(|address| {
            TcpStream::connect_timeout(&address, TIMEOUT)
                .map_err(|e| last = e.into())
                .ok()
        });
    let stream = stream.ok_or(last)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(TIMEOUT))?;
    stream.set_write_timeout(Some(TIMEOUT))?;
    let roots = rustls::RootCertStore {
        roots: webpki_roots::TLS_SERVER_ROOTS.to_vec(),
    };
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()?
        .with_root_certificates(roots)
        .with_no_client_auth();
    let connector = tungstenite::Connector::Rustls(Arc::new(config));
    let (socket, _) = tungstenite::client_tls_with_config(request, stream, None, Some(connector))
        .map_err(|e| match e {
        tungstenite::HandshakeError::Failure(e) => anyhow::Error::from(e),
        tungstenite::HandshakeError::Interrupted(_) => anyhow!("посредник не отвечает"),
    })?;
    match socket.get_ref() {
        MaybeTlsStream::Rustls(tls) => tls.sock.set_read_timeout(Some(Worker::TICK))?,
        _ => bail!("соединение без шифрования"),
    }
    Ok(socket)
}

fn cursor_path() -> std::path::PathBuf {
    crate::config::config_dir().join("clipboard-cursor")
}

fn now_ms() -> i64 {
    chrono::Utc::now().timestamp_millis()
}

fn new_id() -> String {
    let mut bytes = [0u8; 16];
    // Без случайных чисел не выйдет и шифрование, запись просто не уйдёт.
    let _ = ring::rand::SystemRandom::new().fill(&mut bytes);
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Как компьютер называется на телефоне.
fn device() -> String {
    "Mac".to_string()
}

/// Код со ссылкой для камеры телефона: сторона и клетки, тёмные — `true`.
pub fn qr(link: &str) -> Result<(usize, Vec<bool>)> {
    let code = qrcode::QrCode::new(link).map_err(|e| anyhow!("не построить код: {e}"))?;
    let dark = code
        .to_colors()
        .into_iter()
        .map(|c| c == qrcode::Color::Dark)
        .collect();
    Ok((code.width(), dark))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str =
        "dictator://clipboard/clip.example.workers.dev#AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8";

    /// Те же числа стоят в `ClipboardLinkTest.kt`: стороны обязаны понимать
    /// друг друга.
    #[test]
    fn link_matches_the_phone() {
        let link = Link::parse(&format!("  {TEXT}\n")).unwrap();
        assert_eq!(link.host, "clip.example.workers.dev");
        assert_eq!(link.token, "-7OkB9TqpUZwMvf18A5S7yR52xXx-BtHsZyzvwYcQV0");
        assert_eq!(link.to_string(), TEXT);
        let sealed = BASE64
            .decode("ZGVmZ2hpamtsbW5v0EjpSdQKiJCydMPn_YTG63nN59ImuQjEhuOtWB7tUicPQ_-USOhdb1A")
            .unwrap();
        assert_eq!(link.open(&sealed).unwrap(), "Привет, буфер!".as_bytes());
    }

    #[test]
    fn changed_or_foreign_entries_do_not_open() {
        let link = Link::parse(TEXT).unwrap();
        let sealed = link.seal("пароль".as_bytes()).unwrap();
        assert_eq!(link.open(&sealed).unwrap(), "пароль".as_bytes());
        for i in 0..sealed.len() {
            let mut changed = sealed.clone();
            changed[i] ^= 1;
            assert!(link.open(&changed).is_none());
        }
        assert!(link.open(&[0; 10]).is_none());
        let other = Link::parse(&TEXT.replace("AAEC", "BAEC")).unwrap();
        assert!(other.open(&sealed).is_none());
    }

    #[test]
    fn other_links_are_refused() {
        let wrong = [
            String::new(),
            "https://example.com".into(),
            TEXT[..TEXT.len() - 1].into(),
            format!("{TEXT}="),
            TEXT.replace('#', "/x#"),
            TEXT.replace(".workers", ":80.workers"),
        ];
        for text in wrong {
            assert!(Link::parse(&text).is_none(), "{text}");
        }
    }

    #[test]
    fn code_holds_the_link() {
        let (side, dark) = qr(TEXT).unwrap();
        assert_eq!(dark.len(), side * side);
        assert!(dark.iter().any(|d| *d) && !dark.iter().all(|d| *d));
    }

    /// Обмен с клавиатурой через настоящего посредника: та отвечает на запись
    /// «с Mac» своей. Ссылка там же, где у следующей проверки.
    #[test]
    #[ignore]
    fn phone_answers() {
        let file = std::env::var("CLIPBOARD_LINK_FILE").unwrap();
        let link = Link::parse(&std::fs::read_to_string(file).unwrap()).unwrap();
        let (tx, rx) = mpsc::channel();
        let sharing = Sharing::new(move |_, clips| tx.send(clips).unwrap());
        sharing.join(Some(link));
        std::thread::sleep(Duration::from_secs(3));
        assert_eq!(sharing.status(), Status::Connected);
        let started = Instant::now();
        sharing.copied("пароль", true);
        sharing.copied("с Mac", false);
        let clips = rx.recv_timeout(Duration::from_secs(10)).unwrap();
        eprintln!("ответ через {} мс", started.elapsed().as_millis());
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].text, "ответ на: с Mac");
        assert_eq!(clips[0].device, "Телефон");
    }

    /// Проверка на настоящем посреднике: ссылка в файле, имя файла — в
    /// `CLIPBOARD_LINK_FILE`.
    #[test]
    #[ignore]
    fn relay_brings_back_what_was_sent() {
        let file = std::env::var("CLIPBOARD_LINK_FILE").unwrap();
        let link = Link::parse(&std::fs::read_to_string(file).unwrap()).unwrap();
        let mut socket = open(&link, 1 << 50).unwrap();
        let clip = Clip {
            id: new_id(),
            device: "проверка".into(),
            at: now_ms(),
            text: "запись с Mac".into(),
        };
        let started = Instant::now();
        socket
            .send(Message::binary(
                link.seal(&serde_json::to_vec(&clip).unwrap()).unwrap(),
            ))
            .unwrap();
        while started.elapsed() < Duration::from_secs(5) {
            if let Ok(Message::Binary(frame)) = socket.read() {
                let back: Clip =
                    serde_json::from_slice(&link.open(&frame[HEADER..]).unwrap()).unwrap();
                assert_eq!(back, clip);
                eprintln!("вернулась через {} мс", started.elapsed().as_millis());
                return;
            }
        }
        panic!("запись не вернулась");
    }
}
