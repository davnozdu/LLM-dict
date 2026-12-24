//! Личный словарь: термины и замены, которые пользователь задал сам.
//!
//! Строка словаря — либо термин («Kubernetes»), либо замена («комит = коммит»,
//! слева можно несколько вариантов через запятую). Термины и правые части замен
//! подсказываются распознаванию, замены применяются к готовому тексту.

use crate::text_guard::{core, lev_str, opcodes, translit_ok, Op};

#[derive(Debug, Default, PartialEq)]
pub struct Dictionary {
    pub terms: Vec<String>,
    /// Слова слева в виде для сравнения и текст справа, длинные впереди.
    replacements: Vec<(Vec<String>, String)>,
}

fn key(word: &str) -> String {
    core(word).replace('ё', "е")
}

impl Dictionary {
    pub fn parse(text: &str) -> Self {
        let mut out = Self::default();
        for line in text.lines().map(str::trim) {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let term = match line.split_once('=') {
                None => line,
                Some((left, right)) => {
                    let right = right.trim();
                    if right.is_empty() {
                        continue;
                    }
                    for heard in left.split(',') {
                        let words: Vec<String> = heard
                            .split_whitespace()
                            .map(key)
                            .filter(|w| !w.is_empty())
                            .collect();
                        if !words.is_empty() {
                            out.replacements.push((words, right.to_owned()));
                        }
                    }
                    right
                }
            };
            if !out.terms.iter().any(|t| t == term) {
                out.terms.push(term.to_owned());
            }
        }
        out.replacements
            .sort_by_key(|(w, _)| std::cmp::Reverse(w.len()));
        out
    }

    /// Применяет замены к целым словам. Знаки вокруг и пробелы сохраняются.
    pub fn apply(&self, text: &str) -> String {
        if self.replacements.is_empty() {
            return text.to_owned();
        }
        let words = words(text);
        let mut out = String::with_capacity(text.len());
        let mut copied = 0;
        let mut i = 0;
        while i < words.len() {
            let found = self.replacements.iter().find(|(heard, _)| {
                words.get(i..i + heard.len()).is_some_and(|part| {
                    part.iter().zip(heard).all(|(w, h)| key(w.text) == *h)
                        // Термин не продолжается через запятую или точку.
                        && part[..part.len() - 1].iter().all(|w| w.after().is_empty())
                        && part[1..].iter().all(|w| w.before().is_empty())
                })
            });
            let Some((heard, right)) = found else {
                i += 1;
                continue;
            };
            let (first, last) = (&words[i], &words[i + heard.len() - 1]);
            out.push_str(&text[copied..first.at]);
            out.push_str(first.before());
            out.push_str(&with_case(first.body(), right));
            out.push_str(last.after());
            copied = last.at + last.text.len();
            i += heard.len();
        }
        out.push_str(&text[copied..]);
        out
    }
}

/// Есть ли в тексте эти слова подряд.
pub fn contains(text: &str, phrase: &str) -> bool {
    let keys = |t: &str| t.split_whitespace().map(key).collect::<Vec<_>>();
    let phrase = keys(phrase);
    !phrase.is_empty() && keys(text).windows(phrase.len()).any(|w| w == phrase)
}

struct Word<'a> {
    at: usize,
    text: &'a str,
}

impl<'a> Word<'a> {
    fn before(&self) -> &'a str {
        let body = self.text.trim_start_matches(|c: char| !c.is_alphanumeric());
        &self.text[..self.text.len() - body.len()]
    }
    fn after(&self) -> &'a str {
        let body = self.text.trim_end_matches(|c: char| !c.is_alphanumeric());
        &self.text[body.len()..]
    }
    fn body(&self) -> &'a str {
        self.text.trim_matches(|c: char| !c.is_alphanumeric())
    }
}

fn words(text: &str) -> Vec<Word<'_>> {
    text.split_whitespace()
        .map(|w| Word {
            at: w.as_ptr() as usize - text.as_ptr() as usize,
            text: w,
        })
        .collect()
}

/// Замена строчными буквами в начале предложения получает заглавную.
fn with_case(raw: &str, right: &str) -> String {
    let raised = raw.chars().next().is_some_and(char::is_uppercase);
    let mut chars = right.chars();
    match chars.next() {
        Some(first) if raised && right.chars().all(|c| !c.is_uppercase()) => {
            first.to_uppercase().chain(chars).collect()
        }
        _ => right.to_owned(),
    }
}

/// Какие замены предложить по исправлению пользователя: только созвучные, а не
/// любая правка — переписанная мысль в словарь попадать не должна.
pub fn suggest(was: &str, now: &str) -> Vec<(String, String)> {
    let a: Vec<&str> = was.split_whitespace().collect();
    let b: Vec<&str> = now.split_whitespace().collect();
    let ka: Vec<String> = a.iter().map(|w| key(w)).collect();
    let kb: Vec<String> = b.iter().map(|w| key(w)).collect();
    let bare = |words: &[&str]| -> String {
        words
            .join(" ")
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_owned()
    };
    let mut out: Vec<(String, String)> = Vec::new();
    for op in opcodes(&ka, &kb) {
        let Op::Replace(a1, a2, b1, b2) = op else {
            continue;
        };
        if a2 - a1 > 3 || b2 - b1 > 3 {
            continue;
        }
        let (heard, meant) = (bare(&a[a1..a2]).to_lowercase(), bare(&b[b1..b2]));
        let (x, y) = (ka[a1..a2].concat(), kb[b1..b2].concat());
        let longest = x.chars().count().max(y.chars().count());
        let close = longest >= 4 && lev_str(&x, &y) * 5 <= longest * 2;
        if (close || translit_ok(&a[a1..a2], &b[b1..b2]))
            && !heard.contains([',', '=', '\n'])
            && !meant.contains(['=', '\n'])
        {
            out.push((heard, meant));
        }
    }
    out
}

/// Дописывает замену в текст словаря, если её там ещё нет.
pub fn add(dictionary: &mut String, heard: &str, meant: &str) {
    let line = format!("{heard} = {meant}");
    if dictionary.lines().any(|l| l.trim() == line) {
        return;
    }
    if !dictionary.is_empty() && !dictionary.ends_with('\n') {
        dictionary.push('\n');
    }
    dictionary.push_str(&line);
    dictionary.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_terms_replacements_and_comments() {
        let d =
            Dictionary::parse("Kubernetes\n# заметка\nкомит, камит = коммит\n= пусто\nслово =\n");
        assert_eq!(d.terms, ["Kubernetes", "коммит", "пусто"]);
        assert_eq!(d.replacements.len(), 2);
    }

    #[test]
    fn replaces_whole_words_and_keeps_marks_case_and_spacing() {
        let d =
            Dictionary::parse("комит = коммит\nпауэр банк = power bank\nпул реквиз = pull request");
        assert_eq!(d.apply("Делай комит."), "Делай коммит.");
        assert_eq!(
            d.apply("Комит готов,  \"комит\"!"),
            "Коммит готов,  \"коммит\"!"
        );
        assert_eq!(d.apply("комитет не трогай"), "комитет не трогай");
        assert_eq!(
            d.apply("к пауэр банку и пауэр банк, да"),
            "к пауэр банку и power bank, да"
        );
        assert_eq!(d.apply("пауэр, банк"), "пауэр, банк");
        assert_eq!(d.apply("Пул реквиз"), "Pull request");
        assert_eq!(d.apply(""), "");
    }

    #[test]
    fn suggests_only_similar_sounding_fixes() {
        let pair = |a: &str, b: &str| (a.to_owned(), b.to_owned());
        assert_eq!(
            suggest("Делай комит.", "Делай коммит."),
            [pair("комит", "коммит")]
        );
        assert_eq!(
            suggest("Открой гитхаб, быстро.", "Открой GitHub, быстро."),
            [pair("гитхаб", "GitHub")]
        );
        assert_eq!(suggest("Удали всё сейчас.", "Удали старое потом."), []);
        assert_eq!(suggest("Да стала тишина", "Да, стала тишина."), []);
    }

    #[test]
    fn adds_each_replacement_once() {
        let mut text = "Kubernetes".to_owned();
        add(&mut text, "комит", "коммит");
        add(&mut text, "комит", "коммит");
        assert_eq!(text, "Kubernetes\nкомит = коммит\n");
    }
}
