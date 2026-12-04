//! Tokenizer + classic Porter stemmer, matching SQLite FTS5's
//! `porter unicode61 remove_diacritics 2` so ranking stays identical after
//! dropping SQLite. Verified token-for-token against SQLite (see tests and
//! `bench/` notes in the README).

/// SQLite's porter tokenizer leaves tokens outside 3..=64 bytes unstemmed.
const MIN_STEM: usize = 3;
const MAX_STEM: usize = 64;

/// Fold a Latin letter with a diacritic to its base letter (unicode61 remove_diacritics).
fn fold(c: char) -> char {
    const MAP: &[(&str, char)] = &[
        ("àáâãäåāăą", 'a'),
        ("çćĉċč", 'c'),
        ("ď", 'd'),
        ("èéêëēĕėęě", 'e'),
        ("ĝğġģ", 'g'),
        ("ĥ", 'h'),
        ("ìíîïĩīĭįİ", 'i'),
        ("ĵ", 'j'),
        ("ķ", 'k'),
        ("ĺļľ", 'l'),
        ("ñńņň", 'n'),
        ("òóôõöōŏő", 'o'),
        ("ŕŗř", 'r'),
        ("śŝşš", 's'),
        ("ţť", 't'),
        ("ùúûüũūŭůűų", 'u'),
        ("ŵ", 'w'),
        ("ýÿŷ", 'y'),
        ("źżž", 'z'),
    ];
    if c.is_ascii() {
        return c;
    }
    MAP.iter()
        .find(|(set, _)| set.contains(c))
        .map(|(_, b)| *b)
        .unwrap_or(c)
}

/// Append `ch` to `cur` if it is a token character (unicode61: letters and
/// digits), folding it and lower-casing; returns false for a separator.
fn push_token_char(ch: char, cur: &mut String) -> bool {
    // ASCII fast path: no folding, no combining marks, 1:1 lower-casing.
    if ch.is_ascii() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
            return true;
        }
        return false;
    }
    if !ch.is_alphanumeric() {
        return false;
    }
    // Fold before lower-casing so İ → i (Rust would give i + U+0307).
    let ch = match ch {
        '\u{00B5}' => '\u{03BC}', // micro sign → Greek mu (Unicode case folding)
        '\u{017F}' => 's',        // long s → s (Unicode case folding)
        c => fold(c),
    };
    for l in ch.to_lowercase() {
        if !('\u{0300}'..='\u{036F}').contains(&l) {
            cur.push(fold(l));
        }
    }
    true
}

/// unicode61: letters and digits are token characters, everything else separates;
/// lower-cased and with diacritics removed. Streamed (no per-token allocation).
pub fn for_each_raw_token(text: &str, f: &mut impl FnMut(&str)) {
    let mut cur = String::new();
    for ch in text.chars() {
        if !push_token_char(ch, &mut cur) && !cur.is_empty() {
            f(&cur);
            cur.clear();
        }
    }
    if !cur.is_empty() {
        f(&cur);
    }
}

/// The same tokens, Porter-stemmed in a single reused buffer.
pub fn for_each_token(text: &str, f: &mut impl FnMut(&str)) {
    let mut cur = String::new();
    for ch in text.chars() {
        if !push_token_char(ch, &mut cur) && !cur.is_empty() {
            stem_in_place(&mut cur);
            f(&cur);
            cur.clear();
        }
    }
    if !cur.is_empty() {
        stem_in_place(&mut cur);
        f(&cur);
    }
}

/// Stem `cur` and append it to `arena`, recording its span.
fn emit(cur: &mut String, arena: &mut String, spans: &mut Vec<(u32, u32)>) {
    stem_in_place(cur);
    spans.push((arena.len() as u32, cur.len() as u32));
    arena.push_str(cur);
    cur.clear();
}

/// Append each token of `text`, Porter-stemmed, to `arena` and record its byte
/// span in `spans`: tokenizing a whole column with no per-token allocation.
pub fn token_spans(text: &str, arena: &mut String, spans: &mut Vec<(u32, u32)>) {
    let bytes = text.as_bytes();
    let mut cur = String::new();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii() {
            if !b.is_ascii_alphanumeric() {
                i += 1;
                if !cur.is_empty() {
                    emit(&mut cur, arena, spans);
                }
                continue;
            }
            // Whole ASCII run at once: lower-cased in place when it already is.
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_alphanumeric() {
                i += 1;
            }
            let run = &text[start..i];
            if run.bytes().any(|b| b.is_ascii_uppercase()) {
                cur.extend(run.chars().map(|c| c.to_ascii_lowercase()));
            } else {
                cur.push_str(run);
            }
            continue;
        }
        let ch = text[i..].chars().next().expect("char boundary");
        i += ch.len_utf8();
        if !push_token_char(ch, &mut cur) && !cur.is_empty() {
            emit(&mut cur, arena, spans);
        }
    }
    if !cur.is_empty() {
        emit(&mut cur, arena, spans);
    }
}

pub fn raw_tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for_each_raw_token(text, &mut |t| out.push(t.to_string()));
    out
}

/// Tokens as stored in the index: unicode61 tokens, Porter-stemmed.
pub fn tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for_each_token(text, &mut |t| out.push(t.to_string()));
    out
}

/// Classic Porter (1980) stemmer as implemented by SQLite FTS5.
pub fn stem(word: &str) -> String {
    let mut w = word.to_string();
    stem_in_place(&mut w);
    w
}

/// Stem `w` in place. Every edit is ASCII (truncate/pop/push_str), so the string
/// stays valid UTF-8 and `w` keeps its buffer for reuse.
pub fn stem_in_place(w: &mut String) {
    if !(MIN_STEM..=MAX_STEM).contains(&w.len()) {
        return;
    }
    step1ab(w);
    step1c(w);
    step2(w);
    step3(w);
    step4(w);
    step5(w);
}

/// Is b[i] a consonant? `y` is a consonant at the start or after a vowel.
fn cons(b: &[u8], i: usize) -> bool {
    match b[i] {
        b'a' | b'e' | b'i' | b'o' | b'u' => false,
        b'y' => i == 0 || !cons(b, i - 1),
        _ => true,
    }
}

/// m(): the number of VC sequences in b[..len].
fn measure(b: &[u8], len: usize) -> usize {
    let mut n = 0;
    let mut i = 0;
    while i < len && cons(b, i) {
        i += 1;
    }
    loop {
        while i < len && !cons(b, i) {
            i += 1;
        }
        if i >= len {
            return n;
        }
        while i < len && cons(b, i) {
            i += 1;
        }
        n += 1;
        if i >= len {
            return n;
        }
    }
}

fn has_vowel(b: &[u8], len: usize) -> bool {
    (0..len).any(|i| !cons(b, i))
}

/// Ends in a double consonant.
fn double_cons(b: &[u8], len: usize) -> bool {
    len >= 2 && b[len - 1] == b[len - 2] && cons(b, len - 1)
}

/// consonant-vowel-consonant ending, last consonant not w, x or y.
fn cvc(b: &[u8], len: usize) -> bool {
    if len < 3 || !cons(b, len - 1) || cons(b, len - 2) || !cons(b, len - 3) {
        return false;
    }
    !matches!(b[len - 1], b'w' | b'x' | b'y')
}

/// Replace `suffix` with `rep` if the stem before it has m() > `min_m`.
fn replace_if(w: &mut String, suffix: &str, rep: &str, min_m: usize) -> bool {
    if !w.ends_with(suffix) {
        return false;
    }
    let stem_len = w.len() - suffix.len();
    if measure(w.as_bytes(), stem_len) > min_m {
        w.truncate(stem_len);
        w.push_str(rep);
    }
    true
}

fn step1ab(w: &mut String) {
    if w.ends_with("sses") || w.ends_with("ies") {
        w.truncate(w.len() - 2);
    } else if w.ends_with("ss") {
    } else if w.ends_with("s") {
        w.pop();
    }
    if w.ends_with("eed") {
        if measure(w.as_bytes(), w.len() - 3) > 0 {
            w.pop();
        }
        return;
    }
    let cut = if w.ends_with("ed") && has_vowel(w.as_bytes(), w.len() - 2) {
        2
    } else if w.ends_with("ing") && has_vowel(w.as_bytes(), w.len() - 3) {
        3
    } else {
        return;
    };
    w.truncate(w.len() - cut);
    if w.ends_with("at") || w.ends_with("bl") || w.ends_with("iz") {
        w.push('e');
    } else if double_cons(w.as_bytes(), w.len()) && !matches!(w.as_bytes()[w.len() - 1], b'l' | b's' | b'z') {
        w.pop();
    } else if measure(w.as_bytes(), w.len()) == 1 && cvc(w.as_bytes(), w.len()) {
        w.push('e');
    }
}

fn step1c(w: &mut String) {
    let n = w.len();
    if n > 1 && w.ends_with('y') && has_vowel(w.as_bytes(), n - 1) {
        w.truncate(n - 1);
        w.push('i');
    }
}

fn step2(w: &mut String) {
    // Rules grouped by their last byte: a rule can only match when that byte
    // matches, so trying just the group keeps the table's first-match order.
    const L: &[(&str, &str)] = &[("ational", "ate"), ("tional", "tion")];
    const I: &[(&str, &str)] = &[
        ("enci", "ence"),
        ("anci", "ance"),
        ("bli", "ble"),
        ("alli", "al"),
        ("entli", "ent"),
        ("eli", "e"),
        ("ousli", "ous"),
        ("aliti", "al"),
        ("iviti", "ive"),
        ("biliti", "ble"),
        ("logi", "log"),
    ];
    const N: &[(&str, &str)] = &[("ization", "ize"), ("ation", "ate")];
    const R: &[(&str, &str)] = &[("izer", "ize"), ("ator", "ate")];
    const S: &[(&str, &str)] = &[("iveness", "ive"), ("fulness", "ful"), ("ousness", "ous")];
    const M: &[(&str, &str)] = &[("alism", "al")];
    let rules: &[(&str, &str)] = match w.as_bytes().last() {
        Some(b'l') => L,
        Some(b'i') => I,
        Some(b'n') => N,
        Some(b'r') => R,
        Some(b's') => S,
        Some(b'm') => M,
        _ => return,
    };
    for (s, r) in rules {
        if replace_if(w, s, r, 0) {
            return;
        }
    }
}

fn step3(w: &mut String) {
    const E: &[(&str, &str)] = &[("icate", "ic"), ("ative", ""), ("alize", "al")];
    const L: &[(&str, &str)] = &[("ical", "ic"), ("ful", "")];
    let rules: &[(&str, &str)] = match w.as_bytes().last() {
        Some(b'e') => E,
        Some(b'l') => L,
        Some(b'i') => &[("iciti", "ic")],
        Some(b's') => &[("ness", "")],
        _ => return,
    };
    for (s, r) in rules {
        if replace_if(w, s, r, 0) {
            return;
        }
    }
}

fn step4(w: &mut String) {
    // Grouped by last byte, in table order (longest first where it matters).
    const E: &[&str] = &["ance", "ence", "able", "ible", "ate", "ive", "ize"];
    const T: &[&str] = &["ant", "ement", "ment", "ent"];
    let sufs: &[&str] = match w.as_bytes().last() {
        Some(b'e') => E,
        Some(b't') => T,
        Some(b'l') => &["al"],
        Some(b'r') => &["er"],
        Some(b'c') => &["ic"],
        Some(b'n') => &["ion"],
        Some(b'u') => &["ou"],
        Some(b'm') => &["ism"],
        Some(b'i') => &["iti"],
        Some(b's') => &["ous"],
        _ => return,
    };
    for s in sufs {
        if !w.ends_with(s) {
            continue;
        }
        let stem_len = w.len() - s.len();
        // "ion" only after s or t.
        if *s == "ion" && !(stem_len > 0 && matches!(w.as_bytes()[stem_len - 1], b's' | b't')) {
            return;
        }
        if measure(w.as_bytes(), stem_len) > 1 {
            w.truncate(stem_len);
        }
        return;
    }
}

fn step5(w: &mut String) {
    let b = w.as_bytes();
    let n = b.len();
    if b[n - 1] == b'e' {
        let m = measure(b, n - 1);
        if m > 1 || (m == 1 && !cvc(b, n - 1)) {
            w.pop();
        }
    }
    let b = w.as_bytes();
    let n = b.len();
    if n > 1 && b[n - 1] == b'l' && double_cons(b, n) && measure(b, n) > 1 {
        w.pop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn porter_reference_vocabulary() {
        // From Martin Porter's published test vocabulary.
        for (w, s) in [
            ("caresses", "caress"),
            ("ponies", "poni"),
            ("ties", "ti"),
            ("cats", "cat"),
            ("feed", "feed"),
            ("agreed", "agre"),
            ("plastered", "plaster"),
            ("motoring", "motor"),
            ("sing", "sing"),
            ("conflated", "conflat"),
            ("troubled", "troubl"),
            ("sized", "size"),
            ("hopping", "hop"),
            ("falling", "fall"),
            ("filing", "file"),
            ("happy", "happi"),
            ("sky", "sky"),
            ("relational", "relat"),
            ("conditional", "condit"),
            ("digitizer", "digit"),
            ("generalizations", "gener"),
            ("oscillators", "oscil"),
            ("electrical", "electr"),
            ("hopefulness", "hope"),
            ("adjustment", "adjust"),
            ("adoption", "adopt"),
            ("controll", "control"),
            ("daily", "daili"),
            ("was", "wa"),
            ("running", "run"),
            ("runner", "runner"),
        ] {
            assert_eq!(stem(w), s, "{w}");
        }
    }

    #[test]
    fn unicode61_tokens() {
        assert_eq!(
            raw_tokens("Résumé café, naïve snake_case 203.0.113.7"),
            ["resume", "cafe", "naive", "snake", "case", "203", "0", "113", "7"]
        );
        assert_eq!(
            raw_tokens("İstanbul Øresund Łódź 5µs"),
            ["istanbul", "øresund", "łodz", "5μs"]
        );
        assert_eq!(stem("5μs"), "5μ");
    }
}
