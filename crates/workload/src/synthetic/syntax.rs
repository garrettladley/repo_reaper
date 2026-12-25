//! Small excerpts. The generator also emits unfinished constructs to exercise
//! fallback parsers, so these are search inputs rather than buildable packages.

use std::fmt::Write;

pub(super) struct Syntax {
    pub ext: &'static str,
    pub emit: fn(&mut String, &str, &str),
}

// Keep the language names and the renderers in the same order. Formatting
// literal syntax once per statement avoids a search/replace for placeholders.
macro_rules! syntax {
    ($($language:literal, $ext:literal, $line:literal;)+) => {
        /// Languages that cases and tasks cycle through, as used in
        /// [`Case::language`](super::Case::language).
        pub const LANGUAGES: &[&str] = &[$($language,)+];
        pub(super) const SYNTAX: &[Syntax] = &[$(Syntax {
            ext: $ext,
            emit: |out, name, text| write!(out, $line, name=name, text=text).unwrap(),
        },)+];
    };
}

syntax! {
    "rust", "rs", r#"pub async fn {name}() -> Result<&'static str, Error> {{ Ok("{text}") }}"#;
    "python", "py", "@router.get('/{name}')\ndef {name}():\n    return {{'detail': '{text}'}}";
    "javascript", "js", "app.get('/{name}', (req, res) => res.json({{msg:'{text}'}}));";
    "typescript", "ts", "export const {name} = (ctx: Context): string => ctx.fallback ?? '{text}';";
    "tsx", "tsx", r#"export function {name}() {{ return <Banner title="{text}" />; }}"#;
    "go", "go", r#"func (s *Service) {name}(ctx context.Context) string {{ return "{text}" }}"#;
    "ruby", "rb", "def {name}\n  render json: {{ error: '{text}' }}\nend";
    "java", "java", r#"@GetMapping("/{name}") public String {name}() {{ return "{text}"; }}"#;
    "kotlin", "kt", r#"suspend fun {name}(ctx: Context) = ctx.message ?: "{text}""#;
    "c++", "cpp", r#"constexpr std::string_view {name}() noexcept {{ return "{text}"; }}"#;
    "swift", "swift", r#"func {name}() async throws -> String {{ return "{text}" }}"#;
    "lua", "lua", "local function {name}(ctx) return ctx.message or '{text}' end";
    "elixir", "ex", r#"def {name}(_ctx), do: {{:ok, "{text}"}}"#;
    "markdown", "md", "### {name}\n\n> {text}\n";
    "toml", "toml", r#"[services.{name}]
message = "{text}""#;
    "postgresql", "sql", "CREATE FUNCTION {name}(k text) RETURNS text LANGUAGE SQL STABLE AS $$ SELECT coalesce(k, '{text}') $$;";
    "shell", "sh", r#"{name}() {{ printf '%s\n' '{text}'; }}"#;
    "scala", "scala", r#"def {name}(ctx: Option[String]): String = ctx.getOrElse("{text}")"#;
    "php", "php", "Route::get('/{name}', fn () => response()->json(['msg' => '{text}']));";
    "csharp", "cs", r#"public static string {name}(string? msg) => msg ?? "{text}";"#;
    "fsharp", "fs", r#"let {name} msg = Option.defaultValue "{text}" msg"#;
    "dart", "dart", "Widget {name}(BuildContext context) => const Text('{text}');";
    "zig", "zig", r#"pub fn {name}() []const u8 {{ return "{text}"; }}"#;
    "haskell", "hs", r#"{name} x = maybe "{text}" id x"#;
    "c", "c", r#"static const char *{name}(void) {{ return "{text}"; }}"#;
    "vue", "vue", r#"<template><section v-if="{name}">{{{{ t('{text}') }}}}</section></template>"#;
    "css", "css", r#".{name}:is(:hover, :focus)::after {{ content: "{text}"; }}"#;
    "yaml", "yaml", "  - name: {name}\n    env:\n      MESSAGE: '{text}'";
    "json", "json", r#"{{"key":"{name}","attributes":{{"message":"{text}"}}}}"#;
    "terraform", "tf", "variable \"{name}\" {{\n  type = string\n  default = \"{text}\"\n}}";
    "xml", "xml", r#"<property name="{name}"><value>{text}</value></property>"#;
    "sql", "sql", "WITH {name} AS (SELECT id FROM events WHERE status = '{text}') SELECT * FROM {name} ORDER BY id DESC;";
}
