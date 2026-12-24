//! Декодирование RNN-T на стороне Rust: жадное и поиск по
//! нескольким вариантам с подсказками личного словаря.
//!
//! Подсказки работают по буквам, а не по токенам: одно и то же слово модель
//! вправе собрать из разных кусков, и разбиение термина угадывать не нужно.

use std::collections::HashMap;
use std::rc::Rc;

/// Шаги декодера модели.
pub trait Transducer {
    type State;
    fn frames(&self) -> usize;
    fn blank(&self) -> usize;
    /// Состояние предиктора после токена; `None` — начало фразы.
    fn predict(&self, state: Option<&Self::State>, token: usize) -> Self::State;
    fn logits(&self, frame: usize, state: &Self::State, out: &mut Vec<f32>);
}

pub fn greedy<T: Transducer>(model: &T, max_tokens: usize) -> Vec<usize> {
    let blank = model.blank();
    let mut state = model.predict(None, blank);
    let mut logits = Vec::new();
    let mut out = Vec::new();
    for frame in 0..model.frames() {
        for _ in 0..max_tokens {
            model.logits(frame, &state, &mut logits);
            // При равенстве берётся первый класс — как в `gigaam_transcribe`.
            let best = (1..logits.len()).fold(0, |b, i| if logits[i] > logits[b] { i } else { b });
            if best == blank {
                break;
            }
            out.push(best);
            state = model.predict(Some(&state), best);
        }
    }
    out
}

fn log_softmax(logits: &mut [f32]) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|v| (v - max).exp()).sum();
    let norm = max + sum.ln();
    logits.iter_mut().for_each(|v| *v -= norm);
}

/// Сколько вариантов держать.
const BEAM: usize = 4;
/// Прибавка к логарифму вероятности за каждую совпавшую букву термина.
const BONUS: f32 = 0.6;

/// Термины словаря деревом по буквам.
pub struct Hotwords {
    nodes: Vec<Node>,
    /// Токены словаря модели строчными буквами, «▁» — пробел.
    pieces: Vec<Vec<char>>,
}

#[derive(Default)]
struct Node {
    next: HashMap<char, usize>,
    end: bool,
}

fn fold(c: char) -> char {
    match c.to_lowercase().next().unwrap_or(c) {
        'ё' => 'е',
        '▁' => ' ',
        c => c,
    }
}

impl Hotwords {
    pub fn new<'a>(terms: impl IntoIterator<Item = &'a str>, tokens: &[String]) -> Self {
        let mut nodes = vec![Node::default()];
        for term in terms {
            let mut at = 0;
            for c in term.trim().chars().map(fold) {
                at = match nodes[at].next.get(&c) {
                    Some(&next) => next,
                    None => {
                        nodes.push(Node::default());
                        let next = nodes.len() - 1;
                        nodes[at].next.insert(c, next);
                        next
                    }
                };
            }
            if at != 0 {
                nodes[at].end = true;
            }
        }
        Self {
            nodes,
            pieces: tokens
                .iter()
                .map(|t| t.chars().map(fold).collect())
                .collect(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.len() == 1
    }

    fn advance(&self, mut m: Match, token: usize) -> (Match, f32) {
        let mut gain = 0.0;
        for &c in &self.pieces[token] {
            if let Some(node) = m.node {
                // Пробел перед первым словом термина остаётся в корне.
                if node == 0 && c == ' ' {
                    continue;
                }
                if let Some(&next) = self.nodes[node].next.get(&c) {
                    gain += BONUS;
                    m.pending += BONUS;
                    m.node = Some(next);
                    if self.nodes[next].end {
                        // Слово сказано; окончание («коммитов») премии не отменяет.
                        m.pending = 0.0;
                        m.hits += 1;
                    }
                    continue;
                }
                gain -= std::mem::take(&mut m.pending);
            }
            // Термин ищется только с начала слова.
            m.node = (!c.is_alphanumeric()).then_some(0);
        }
        (m, gain)
    }
}

/// Где вариант находится внутри термина.
#[derive(Clone, Copy)]
struct Match {
    node: Option<usize>,
    /// Премия за недосказанный термин: вернётся, если он не сложится.
    pending: f32,
    hits: usize,
}

struct Hyp<S> {
    tokens: Vec<usize>,
    score: f32,
    state: Rc<S>,
    hot: Match,
}

impl<S> Clone for Hyp<S> {
    fn clone(&self) -> Self {
        Self {
            tokens: self.tokens.clone(),
            score: self.score,
            state: Rc::clone(&self.state),
            hot: self.hot,
        }
    }
}

/// Поиск с подсказками. `None` — ни один термин в лучший вариант не попал, и
/// менять обычный результат незачем.
pub fn search<T: Transducer>(model: &T, hot: &Hotwords, max_tokens: usize) -> Option<Vec<usize>> {
    let blank = model.blank();
    let mut beam = vec![Hyp {
        tokens: Vec::new(),
        score: 0.0,
        state: Rc::new(model.predict(None, blank)),
        hot: Match {
            node: Some(0),
            pending: 0.0,
            hits: 0,
        },
    }];
    let mut logits = Vec::new();
    for frame in 0..model.frames() {
        let mut done: Vec<Hyp<T::State>> = Vec::new();
        let mut active = beam;
        for step in 0..=max_tokens {
            // (вариант, токен, оценка, место в термине)
            let mut grown: Vec<(usize, usize, f32, Match)> = Vec::new();
            for (i, hyp) in active.iter().enumerate() {
                model.logits(frame, &hyp.state, &mut logits);
                log_softmax(&mut logits);
                finish(&mut done, hyp, hyp.score + logits[blank]);
                if step == max_tokens {
                    continue;
                }
                for (token, &lp) in logits.iter().enumerate() {
                    // Премия одного токена не вытянет вариант вдвое дальше.
                    if token == blank || lp < -12.0 {
                        continue;
                    }
                    let (place, gain) = hot.advance(hyp.hot, token);
                    grown.push((i, token, hyp.score + lp + gain, place));
                }
            }
            grown.sort_by(|a, b| b.2.total_cmp(&a.2));
            grown.truncate(BEAM);
            done.sort_by(|a, b| b.score.total_cmp(&a.score));
            // Дальше имеет смысл лишь то, что ещё может войти в лучшие.
            let bar = done.get(BEAM - 1).map_or(f32::NEG_INFINITY, |h| h.score);
            active = grown
                .into_iter()
                .filter(|g| g.2 > bar)
                .map(|(i, token, score, place)| {
                    let mut tokens = active[i].tokens.clone();
                    tokens.push(token);
                    Hyp {
                        tokens,
                        score,
                        state: Rc::new(model.predict(Some(&active[i].state), token)),
                        hot: place,
                    }
                })
                .collect();
            if active.is_empty() {
                break;
            }
        }
        done.sort_by(|a, b| b.score.total_cmp(&a.score));
        done.truncate(BEAM);
        beam = done;
    }
    beam.into_iter()
        .max_by(|a, b| (a.score - a.hot.pending).total_cmp(&(b.score - b.hot.pending)))
        .filter(|best| best.hot.hits > 0)
        .map(|best| best.tokens)
}

/// Вариант дождался конца кадра. Одинаковые тексты складываются: это разные
/// выравнивания одной и той же фразы.
fn finish<S>(done: &mut Vec<Hyp<S>>, hyp: &Hyp<S>, score: f32) {
    if let Some(same) = done.iter_mut().find(|h| h.tokens == hyp.tokens) {
        let (high, low) = (same.score.max(score), same.score.min(score));
        same.score = high + (low - high).exp().ln_1p();
        return;
    }
    let mut hyp = hyp.clone();
    hyp.score = score;
    done.push(hyp);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Модель-таблица: на каждом кадре свои логиты до первого токена, потом blank.
    struct Table {
        frames: Vec<Vec<f32>>,
    }

    impl Transducer for Table {
        type State = usize;
        fn frames(&self) -> usize {
            self.frames.len()
        }
        fn blank(&self) -> usize {
            self.frames[0].len() - 1
        }
        fn predict(&self, state: Option<&usize>, _: usize) -> usize {
            state.map_or(0, |n| n + 1)
        }
        fn logits(&self, frame: usize, state: &usize, out: &mut Vec<f32>) {
            out.clone_from(&self.frames[frame]);
            if *state > frame {
                *out.last_mut().unwrap() = 20.0;
            }
        }
    }

    fn tokens(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    // «▁ко», «мит», «ммит», «▁дом», blank
    const VOCAB: [&str; 5] = ["▁ко", "мит", "ммит", "▁дом", "<blk>"];

    fn heard_komit() -> Table {
        Table {
            frames: vec![vec![6.0, 0.0, 0.0, 0.0, 0.0], vec![0.0, 5.0, 4.0, 0.0, 0.0]],
        }
    }

    #[test]
    fn greedy_takes_the_loudest_token() {
        assert_eq!(greedy(&heard_komit(), 3), [0, 1]);
    }

    #[test]
    fn hint_turns_near_miss_into_term() {
        let hot = Hotwords::new(["коммит"], &tokens(&VOCAB));
        assert_eq!(search(&heard_komit(), &hot, 3), Some(vec![0, 2]));
    }

    #[test]
    fn hint_without_acoustic_support_changes_nothing() {
        let hot = Hotwords::new(["дом"], &tokens(&VOCAB));
        assert_eq!(search(&heard_komit(), &hot, 3), None);
        assert!(Hotwords::new(["  "], &tokens(&VOCAB)).is_empty());
    }

    #[test]
    fn unfinished_term_returns_its_bonus() {
        let hot = Hotwords::new(["код ревью"], &tokens(&["▁код", "▁дом", "а"]));
        let start = Match {
            node: Some(0),
            pending: 0.0,
            hits: 0,
        };
        let (m, gain) = hot.advance(start, 0);
        assert!((gain - 3.0 * BONUS).abs() < 1e-5);
        let (m, gain) = hot.advance(m, 1);
        assert!((gain + 3.0 * BONUS).abs() < 1e-5, "{gain}");
        assert_eq!((m.hits, m.pending), (0, 0.0));
        // внутри слова термин не ищется
        let (m, _) = hot.advance(start, 2);
        assert_eq!(hot.advance(m, 2).1, 0.0);
    }
}
