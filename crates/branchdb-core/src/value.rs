//! Schema-less `Value` & `Document` model with compact binary serialization,
//! built-in JSON parser/formatter, and order-preserving index key encoding.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::error::{CoreError, Result};

/// Dynamic multi-model value stored in documents and graph edge properties.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Bytes(Vec<u8>),
    Array(Vec<Value>),
    Object(BTreeMap<String, Value>),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Float(v) => Some(*v),
            Value::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
        match self {
            Value::Object(m) => Some(m),
            _ => None,
        }
    }

    /// Compare two scalar values for filter predicates (`Eq`, `Gt`, `Lt`, etc.).
    /// Supports cross-type numeric comparisons (`Int` vs `Float`).
    pub fn compare_scalar(&self, other: &Value) -> Option<Ordering> {
        match (self, other) {
            (Value::Null, Value::Null) => Some(Ordering::Equal),
            (Value::Bool(a), Value::Bool(b)) => Some(a.cmp(b)),
            (Value::Int(a), Value::Int(b)) => Some(a.cmp(b)),
            (Value::Float(a), Value::Float(b)) => a.partial_cmp(b),
            (Value::Int(a), Value::Float(b)) => (*a as f64).partial_cmp(b),
            (Value::Float(a), Value::Int(b)) => a.partial_cmp(&(*b as f64)),
            (Value::String(a), Value::String(b)) => Some(a.cmp(b)),
            (Value::Bytes(a), Value::Bytes(b)) => Some(a.cmp(b)),
            _ => None,
        }
    }

    /// Extract all searchable text from a value (supports `String` and `Array<String>`).
    pub fn extract_text(&self, out: &mut String) {
        match self {
            Value::String(s) => {
                if !out.is_empty() {
                    out.push(' ');
                }
                out.push_str(s);
            }
            Value::Array(items) => {
                for item in items {
                    item.extract_text(out);
                }
            }
            _ => {}
        }
    }

    /// Encode scalar values into **order-preserving, self-delimiting bytes** suitable
    /// for B+Tree secondary index range scans.
    ///
    /// Returns `None` for non-scalar values (`Array`, `Object`) or `NaN`.
    pub fn encode_sortable(&self) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        match self {
            Value::Null => out.push(0x00),
            Value::Bool(b) => {
                out.push(0x01);
                out.push(u8::from(*b));
            }
            Value::Int(i) => {
                out.push(0x02);
                out.extend_from_slice(&encode_f64_sortable(*i as f64));
            }
            Value::Float(f) => {
                if f.is_nan() {
                    return None;
                }
                out.push(0x02);
                out.extend_from_slice(&encode_f64_sortable(*f));
            }
            Value::String(s) => {
                out.push(0x03);
                encode_escaped_bytes(s.as_bytes(), &mut out);
            }
            Value::Bytes(b) => {
                out.push(0x04);
                encode_escaped_bytes(b, &mut out);
            }
            Value::Array(_) | Value::Object(_) => return None,
        }
        Some(out)
    }

    /// Compact deterministic binary encoding.
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        self.encode_into(&mut buf);
        buf
    }

    fn encode_into(&self, buf: &mut Vec<u8>) {
        match self {
            Value::Null => buf.push(0),
            Value::Bool(b) => {
                buf.push(1);
                buf.push(u8::from(*b));
            }
            Value::Int(i) => {
                buf.push(2);
                buf.extend_from_slice(&i.to_le_bytes());
            }
            Value::Float(f) => {
                buf.push(3);
                buf.extend_from_slice(&f.to_le_bytes());
            }
            Value::String(s) => {
                buf.push(4);
                buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            }
            Value::Bytes(b) => {
                buf.push(5);
                buf.extend_from_slice(&(b.len() as u32).to_le_bytes());
                buf.extend_from_slice(b);
            }
            Value::Array(items) => {
                buf.push(6);
                buf.extend_from_slice(&(items.len() as u32).to_le_bytes());
                for item in items {
                    item.encode_into(buf);
                }
            }
            Value::Object(map) => {
                buf.push(7);
                buf.extend_from_slice(&(map.len() as u32).to_le_bytes());
                for (k, v) in map {
                    buf.extend_from_slice(&(k.len() as u32).to_le_bytes());
                    buf.extend_from_slice(k.as_bytes());
                    v.encode_into(buf);
                }
            }
        }
    }

    pub fn decode(buf: &[u8]) -> Result<Self> {
        let mut pos = 0;
        let val = Self::decode_at(buf, &mut pos)?;
        if pos != buf.len() {
            return Err(CoreError::InvalidEncoding(
                "trailing bytes after Value".into(),
            ));
        }
        Ok(val)
    }

    fn decode_at(buf: &[u8], pos: &mut usize) -> Result<Self> {
        let need = |p: usize, n: usize| -> Result<()> {
            if p + n > buf.len() {
                Err(CoreError::InvalidEncoding("unexpected EOF in Value".into()))
            } else {
                Ok(())
            }
        };

        need(*pos, 1)?;
        let tag = buf[*pos];
        *pos += 1;

        match tag {
            0 => Ok(Value::Null),
            1 => {
                need(*pos, 1)?;
                let b = buf[*pos] != 0;
                *pos += 1;
                Ok(Value::Bool(b))
            }
            2 => {
                need(*pos, 8)?;
                let i = i64::from_le_bytes(buf[*pos..*pos + 8].try_into().unwrap());
                *pos += 8;
                Ok(Value::Int(i))
            }
            3 => {
                need(*pos, 8)?;
                let f = f64::from_le_bytes(buf[*pos..*pos + 8].try_into().unwrap());
                *pos += 8;
                Ok(Value::Float(f))
            }
            4 => {
                need(*pos, 4)?;
                let len = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap()) as usize;
                *pos += 4;
                need(*pos, len)?;
                let s = String::from_utf8(buf[*pos..*pos + len].to_vec())
                    .map_err(|_| CoreError::InvalidEncoding("invalid UTF-8 string".into()))?;
                *pos += len;
                Ok(Value::String(s))
            }
            5 => {
                need(*pos, 4)?;
                let len = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap()) as usize;
                *pos += 4;
                need(*pos, len)?;
                let b = buf[*pos..*pos + len].to_vec();
                *pos += len;
                Ok(Value::Bytes(b))
            }
            6 => {
                need(*pos, 4)?;
                let count = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap()) as usize;
                *pos += 4;
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(Self::decode_at(buf, pos)?);
                }
                Ok(Value::Array(items))
            }
            7 => {
                need(*pos, 4)?;
                let count = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap()) as usize;
                *pos += 4;
                let mut map = BTreeMap::new();
                for _ in 0..count {
                    need(*pos, 4)?;
                    let klen = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap()) as usize;
                    *pos += 4;
                    need(*pos, klen)?;
                    let k = String::from_utf8(buf[*pos..*pos + klen].to_vec())
                        .map_err(|_| CoreError::InvalidEncoding("invalid UTF-8 key".into()))?;
                    *pos += klen;
                    let v = Self::decode_at(buf, pos)?;
                    map.insert(k, v);
                }
                Ok(Value::Object(map))
            }
            other => Err(CoreError::InvalidEncoding(format!(
                "unknown Value tag {other}"
            ))),
        }
    }

    /// Parse standard JSON into a `Value`.
    pub fn from_json(input: &str) -> Result<Self> {
        let mut parser = JsonParser::new(input);
        let val = parser.parse_value()?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err(CoreError::InvalidJson(format!(
                "unexpected trailing input at byte {}",
                parser.pos
            )));
        }
        Ok(val)
    }

    /// Serialize `Value` into compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Int(i) => out.push_str(&i.to_string()),
            Value::Float(f) => {
                if f.is_finite() {
                    out.push_str(&f.to_string());
                } else {
                    out.push_str("null");
                }
            }
            Value::String(s) => write_json_string(s, out),
            Value::Bytes(b) => {
                out.push('[');
                for (i, byte) in b.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&byte.to_string());
                }
                out.push(']');
            }
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            Value::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_string(k, out);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

impl From<&str> for Value {
    fn from(s: &str) -> Self {
        Value::String(s.to_string())
    }
}

impl From<String> for Value {
    fn from(s: String) -> Self {
        Value::String(s)
    }
}

impl From<i64> for Value {
    fn from(i: i64) -> Self {
        Value::Int(i)
    }
}

impl From<f64> for Value {
    fn from(f: f64) -> Self {
        Value::Float(f)
    }
}

impl From<bool> for Value {
    fn from(b: bool) -> Self {
        Value::Bool(b)
    }
}

/// Top-level JSON-like document stored in a collection.
#[derive(Debug, Clone, PartialEq)]
pub struct Document {
    pub id: String,
    pub fields: BTreeMap<String, Value>,
}

impl Document {
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            fields: BTreeMap::new(),
        }
    }

    pub fn with_field(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.fields.insert(key.into(), value.into());
        self
    }

    pub fn from_json(id: impl Into<String>, json: &str) -> Result<Self> {
        let val = Value::from_json(json)?;
        match val {
            Value::Object(fields) => Ok(Self {
                id: id.into(),
                fields,
            }),
            _ => Err(CoreError::InvalidJson(
                "document payload must be a JSON object".into(),
            )),
        }
    }

    pub fn get(&self, field: &str) -> Option<&Value> {
        // Support nested dotted paths such as "meta.author".
        let mut parts = field.split('.');
        let first = parts.next()?;
        let mut current = self.fields.get(first)?;
        for part in parts {
            current = current.as_object()?.get(part)?;
        }
        Some(current)
    }

    pub fn to_json(&self) -> String {
        Value::Object(self.fields.clone()).to_json()
    }

    pub fn encode(&self) -> Vec<u8> {
        Value::Object(self.fields.clone()).encode()
    }

    pub fn decode(id: String, buf: &[u8]) -> Result<Self> {
        match Value::decode(buf)? {
            Value::Object(fields) => Ok(Self { id, fields }),
            _ => Err(CoreError::InvalidEncoding(
                "decoded document is not an Object".into(),
            )),
        }
    }
}

/// IEEE-754 order-preserving 64-bit float encoding:
/// negative floats invert all bits; non-negative floats invert only the sign bit.
pub fn encode_f64_sortable(v: f64) -> [u8; 8] {
    let mut bits = if v == 0.0 {
        0.0f64.to_bits()
    } else {
        v.to_bits()
    };
    if bits & (1u64 << 63) != 0 {
        bits = !bits;
    } else {
        bits ^= 1u64 << 63;
    }
    bits.to_be_bytes()
}

/// Order-preserving, self-delimiting byte-slice encoding (`0x00` -> `[0x00, 0xFF]`, terminated by `[0x00, 0x00]`).
pub fn encode_escaped_bytes(bytes: &[u8], out: &mut Vec<u8>) {
    for &b in bytes {
        if b == 0x00 {
            out.push(0x00);
            out.push(0xFF);
        } else {
            out.push(b);
        }
    }
    out.push(0x00);
    out.push(0x00);
}

fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self) -> Result<Value> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| CoreError::InvalidJson("unexpected EOF".into()))?;
        match b {
            b'n' => self.parse_literal(b"null", Value::Null),
            b't' => self.parse_literal(b"true", Value::Bool(true)),
            b'f' => self.parse_literal(b"false", Value::Bool(false)),
            b'"' => Ok(Value::String(self.parse_string()?)),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(CoreError::InvalidJson(format!(
                "unexpected byte '{}' at {}",
                other as char, self.pos
            ))),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], val: Value) -> Result<Value> {
        if self.bytes[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(val)
        } else {
            Err(CoreError::InvalidJson(format!(
                "expected '{}' at byte {}",
                String::from_utf8_lossy(expected),
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.peek() != Some(b'"') {
            return Err(CoreError::InvalidJson("expected '\"'".into()));
        }
        self.pos += 1;
        let mut out = String::new();
        while !self.is_eof() {
            let ch = self.next_char()?;
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let esc = self.next_char()?;
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{0008}'),
                        'f' => out.push('\u{000C}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let code = self.parse_hex4()?;
                            let c = char::from_u32(code).ok_or_else(|| {
                                CoreError::InvalidJson("invalid \\u escape".into())
                            })?;
                            out.push(c);
                        }
                        other => {
                            return Err(CoreError::InvalidJson(format!(
                                "invalid escape '\\{other}'"
                            )));
                        }
                    }
                }
                c => out.push(c),
            }
        }
        Err(CoreError::InvalidJson("unterminated string".into()))
    }

    fn next_char(&mut self) -> Result<char> {
        let rest = std::str::from_utf8(&self.bytes[self.pos..])
            .map_err(|_| CoreError::InvalidJson("invalid UTF-8".into()))?;
        let ch = rest
            .chars()
            .next()
            .ok_or_else(|| CoreError::InvalidJson("unexpected EOF in string".into()))?;
        self.pos += ch.len_utf8();
        Ok(ch)
    }

    fn parse_hex4(&mut self) -> Result<u32> {
        if self.pos + 4 > self.bytes.len() {
            return Err(CoreError::InvalidJson("truncated \\u escape".into()));
        }
        let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| CoreError::InvalidJson("invalid \\u escape".into()))?;
        self.pos += 4;
        u32::from_str_radix(hex, 16)
            .map_err(|_| CoreError::InvalidJson(format!("invalid hex '{hex}'")))
    }

    fn parse_number(&mut self) -> Result<Value> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let mut is_float = false;
        while let Some(b) = self.peek() {
            match b {
                b'0'..=b'9' => self.pos += 1,
                b'.' | b'e' | b'E' => {
                    is_float = true;
                    self.pos += 1;
                    if matches!(b, b'e' | b'E') && matches!(self.peek(), Some(b'+' | b'-')) {
                        self.pos += 1;
                    }
                }
                _ => break,
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| CoreError::InvalidJson("invalid number".into()))?;
        if is_float {
            let f: f64 = slice
                .parse()
                .map_err(|_| CoreError::InvalidJson(format!("invalid float '{slice}'")))?;
            Ok(Value::Float(f))
        } else {
            let i: i64 = slice
                .parse()
                .map_err(|_| CoreError::InvalidJson(format!("invalid int '{slice}'")))?;
            Ok(Value::Int(i))
        }
    }

    fn parse_array(&mut self) -> Result<Value> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Value::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Value::Array(items));
                }
                _ => return Err(CoreError::InvalidJson("expected ',' or ']' in array".into())),
            }
        }
    }

    fn parse_object(&mut self) -> Result<Value> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Value::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(CoreError::InvalidJson("expected ':' in object".into()));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Value::Object(map));
                }
                _ => {
                    return Err(CoreError::InvalidJson(
                        "expected ',' or '}' in object".into(),
                    ));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_and_binary_roundtrip() {
        let json = r#"{"title":"BranchDB 内核","score":95,"ratio":0.75,"ok":true,"tags":["rust","ai"]}"#;
        let doc = Document::from_json("doc1", json).unwrap();
        assert_eq!(doc.get("title").and_then(Value::as_str), Some("BranchDB 内核"));
        assert_eq!(doc.get("score").and_then(Value::as_i64), Some(95));
        assert_eq!(doc.get("ratio").and_then(Value::as_f64), Some(0.75));
        assert_eq!(doc.get("ok").and_then(Value::as_bool), Some(true));

        let decoded = Document::decode("doc1".into(), &doc.encode()).unwrap();
        assert_eq!(doc, decoded);

        let reparsed = Document::from_json("doc1", &doc.to_json()).unwrap();
        assert_eq!(doc, reparsed);
    }

    #[test]
    fn order_preserving_numeric_and_string_keys() {
        let nums = [-1000.5, -10.0, -0.001, 0.0, 0.001, 10.0, 95.0, 1000.5];
        let encoded: Vec<Vec<u8>> = nums
            .iter()
            .map(|&n| Value::Float(n).encode_sortable().unwrap())
            .collect();
        for w in encoded.windows(2) {
            assert!(w[0] < w[1]);
        }
        // Int(95) and Float(95.0) produce identical sortable index keys!
        assert_eq!(
            Value::Int(95).encode_sortable().unwrap(),
            Value::Float(95.0).encode_sortable().unwrap()
        );

        let s1 = Value::from("a").encode_sortable().unwrap();
        let s2 = Value::from("a\0").encode_sortable().unwrap();
        let s3 = Value::from("ab").encode_sortable().unwrap();
        assert!(s1 < s2 && s2 < s3);
    }
}
